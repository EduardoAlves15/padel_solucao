"""Estudo de ablacao dos filtros do pipeline (P0).

Compara quatro configuracoes sobre os mesmos frames de
``data/trajetorias_completas.json``:

  C0  Raw / baseline antigo  -- sem slots persistentes (atribuicao gulosa ao
                                vizinho mais proximo), sem filtro de
                                meio-campo, sem gates, sem EMA e sem deadband;
  C1  Slots 2x2 sem filtro   -- associacao por proximidade 2x2 com gate de
                                2.5 m, mas sem filtro de meio-campo;
  C2  Meio-campo puro       -- filtro de meio-campo ativo, metricas cruas;
  C3  Pipeline final P0     -- meio-campo + gate 0.25 m + EMA da posicao
                                (alpha=0.5) + EMA da velocidade (alpha=0.25)
                                + deadband 0.005 m.

Para cada configuracao mede distancia total, velocidade maxima, saltos
superiores a 2.0 m (teleportes) e frames no meio-campo adversario
(contaminacoes). Para a C3 decompoe ainda a distancia e o tempo em tres
zonas de intensidade: caminhada (<6 km/h), trote (6-12 km/h) e sprint
(>12 km/h).

Grava ``data/ablation_results.json`` e imprime as tabelas na consola.

Executar a partir da raiz do repositorio:
    python src/ablation_eval.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from padel_core.association import (  # noqa: E402
    Detection,
    assign_slots,
    build_team_state,
)
from padel_core.config import (  # noqa: E402
    SIDE_SLOTS,
    SLOT_KEYS,
    TEL_JSON,
    TRAJ_JSON,
    PipelineConfig,
    ensure_output_dirs,
)
from padel_core.metrics import INTENSITY_BANDS, MetricsEngine  # noqa: E402

OUT_JSON = TRAJ_JSON.parent / "ablation_results.json"

TELEPORT_THRESHOLD_M = 2.0
ADVERSE_HALF_M = 0.5
PROGRESS_EVERY = 5000


@dataclass(frozen=True)
class AblationConfig:
    ident: str
    name: str
    description: str
    use_slots: bool
    half_court: bool
    association_gate: bool
    metric_gate: bool
    position_ema: bool
    deadband: bool

    def association_config(self, base: PipelineConfig) -> PipelineConfig:
        if self.half_court:
            half_cam1 = base.half_court_y_max_cam1
            half_cam2 = base.half_court_y_min_cam2
        else:
            # Limites fora do campo: nenhuma deteção e filtrada.
            half_cam1 = 10.5
            half_cam2 = -10.5
        return replace(
            base,
            half_court_y_max_cam1=half_cam1,
            half_court_y_min_cam2=half_cam2,
            max_jump_m=base.max_jump_m if self.association_gate else 1e6,
        )

    def metric_config(self, base: PipelineConfig) -> PipelineConfig:
        return replace(
            base,
            max_step_m=base.max_step_m if self.metric_gate else 1e6,
            pos_ema_alpha=base.pos_ema_alpha if self.position_ema else 1.0,
            vel_ema_alpha=base.vel_ema_alpha if self.position_ema else 1.0,
            deadband_m=base.deadband_m if self.deadband else 0.0,
        )

    def parameters(self, base: PipelineConfig) -> dict:
        assoc = self.association_config(base)
        metric = self.metric_config(base)
        return {
            "slots_persistentes": self.use_slots,
            "filtro_meio_campo": self.half_court,
            "limites_meio_campo": {
                "cam1_y_max": assoc.half_court_y_max_cam1,
                "cam2_y_min": assoc.half_court_y_min_cam2,
            },
            "gate_associacao_m": assoc.max_jump_m,
            "gate_metrico_m": metric.max_step_m,
            "ema_posicao_alpha": metric.pos_ema_alpha,
            "ema_velocidade_alpha": metric.vel_ema_alpha,
            "deadband_m": metric.deadband_m,
        }


CONFIGS: tuple[AblationConfig, ...] = (
    AblationConfig(
        ident="C0",
        name="Raw (baseline antigo)",
        description=(
            "sem slots persistentes (vizinho mais proximo guloso), sem filtro "
            "de meio-campo, sem gates cinematicos, sem EMA e sem deadband"
        ),
        use_slots=False,
        half_court=False,
        association_gate=False,
        metric_gate=False,
        position_ema=False,
        deadband=False,
    ),
    AblationConfig(
        ident="C1",
        name="Slots 2x2 sem filtro",
        description=(
            "associacao por proximidade 2x2 com gate de 2.5 m, "
            "mas sem filtro de meio-campo"
        ),
        use_slots=True,
        half_court=False,
        association_gate=True,
        metric_gate=False,
        position_ema=False,
        deadband=False,
    ),
    AblationConfig(
        ident="C2",
        name="Meio-campo puro",
        description=(
            "filtro de meio-campo ativo, mas metricas euclidianas brutas "
            "(sem EMA e sem deadband)"
        ),
        use_slots=True,
        half_court=True,
        association_gate=True,
        metric_gate=False,
        position_ema=False,
        deadband=False,
    ),
    AblationConfig(
        ident="C3",
        name="Pipeline final P0 (gate 0.25 m + EMA + deadband)",
        description=(
            "meio-campo + gate de 0.25 m + EMA da posicao (alpha=0.5) + "
            "EMA da velocidade (alpha=0.25) + deadband de 0.005 m"
        ),
        use_slots=True,
        half_court=True,
        association_gate=True,
        metric_gate=True,
        position_ema=True,
        deadband=True,
    ),
)


class RawBaseline:
    """Baseline sem IDs: cada slot segue a deteção mais proxima no frame.

    Nao ha gate cinematico, nem filtro de meio-campo, nem memoria de track ID:
    e a versao "gulosa" antiga, que serve de referencia inferior ao pipeline.
    """

    def __init__(self) -> None:
        self.previous: dict[str, tuple[float, float]] = {}

    def assign(self, detections: list[Detection], side: str) -> dict[str, tuple[float, float]]:
        keys = SIDE_SLOTS[side]
        active: dict[str, tuple[float, float]] = {}
        used: set[int] = set()

        if len(self.previous) < len(keys):
            ordered = sorted(detections, key=lambda det: (det.x, det.track_id))
            for key, det in zip(keys, ordered[:2]):
                self.previous[key] = (det.x, det.y)
                active[key] = (det.x, det.y)
                used.add(det.track_id)
            return active

        for key in keys:
            anchor = self.previous.get(key)
            if anchor is None:
                continue
            candidates = [
                det for det in detections if det.track_id not in used
            ]
            if not candidates:
                continue
            best = min(
                candidates,
                key=lambda det: math.hypot(det.x - anchor[0], det.y - anchor[1]),
            )
            active[key] = (best.x, best.y)
            self.previous[key] = (best.x, best.y)
            used.add(best.track_id)
        return active


# ---------------------------------------------------------------------------
# Execucao de uma configuracao
# ---------------------------------------------------------------------------


def load_frames() -> list[dict]:
    with open(TRAJ_JSON, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data["frames"]


def run_config(
    frames: list[dict],
    ablation: AblationConfig,
    base: PipelineConfig,
) -> dict:
    assoc_cfg = ablation.association_config(base)
    metric_cfg = ablation.metric_config(base)

    if ablation.use_slots:
        states = {"cam1": build_team_state("cam1"), "cam2": build_team_state("cam2")}
    else:
        states = {"cam1": RawBaseline(), "cam2": RawBaseline()}
    engine = MetricsEngine(metric_cfg)

    teleports = {key: 0 for key in SLOT_KEYS}
    adverse_frames = {key: 0 for key in SLOT_KEYS}
    max_step = {key: 0.0 for key in SLOT_KEYS}
    previous: dict[str, tuple[int, float, float]] = {}

    for frame_idx, frame in enumerate(frames):
        active: dict[str, tuple[float, float]] = {}
        invalidated: set[str] = set()
        for camera in ("cam1", "cam2"):
            detections = [
                Detection(float(pos["x"]), float(pos["y"]), int(track_id))
                for track_id, pos in frame[camera].items()
            ]
            if ablation.use_slots:
                result = assign_slots(
                    states[camera], detections, frame_idx, assoc_cfg
                )
                states[camera] = result.state
                active.update(result.active)
                invalidated.update(result.invalidated)
            else:
                active.update(states[camera].assign(detections, camera))

        current = engine.update(active, invalidated, frame_idx)

        for key, data in current.items():
            x, y = data["pos"]
            adverse = (
                (key in ("A1", "A2") and y > ADVERSE_HALF_M)
                or (key in ("B1", "B2") and y < -ADVERSE_HALF_M)
            )
            if adverse:
                adverse_frames[key] += 1

            prior = previous.get(key)
            if prior is not None and frame_idx == prior[0] + 1:
                step = math.hypot(x - prior[1], y - prior[2])
                max_step[key] = max(max_step[key], step)
                if step > TELEPORT_THRESHOLD_M:
                    teleports[key] += 1
            previous[key] = (frame_idx, x, y)

        if frame_idx and frame_idx % PROGRESS_EVERY == 0:
            print(f"  {ablation.ident}: {frame_idx}/{len(frames)} frames...")

    if ablation.use_slots:
        switches = {**states["cam1"].switches, **states["cam2"].switches}
    else:
        switches = {}
    slots: dict[str, dict] = {}
    for key in SLOT_KEYS:
        player = engine.players[key]
        slots[key] = {
            "distancia_total_m": round(player.dist_m, 2),
            "velocidade_maxima_kmh": round(player.vel_max, 2),
            "saltos_gt_2m": teleports[key],
            "frames_meio_campo_adverso": adverse_frames[key],
            "frames_ativos": player.active_frames,
            "trocas_identidade": (
                int(switches.get(key, 0)) if ablation.use_slots else None
            ),
            "passo_maximo_m": round(max_step[key], 3),
        }

    totals = {
        "distancia_total_m": round(
            sum(s["distancia_total_m"] for s in slots.values()), 2
        ),
        "velocidade_maxima_kmh": max(
            s["velocidade_maxima_kmh"] for s in slots.values()
        ),
        "saltos_gt_2m": sum(s["saltos_gt_2m"] for s in slots.values()),
        "frames_meio_campo_adverso": sum(
            s["frames_meio_campo_adverso"] for s in slots.values()
        ),
    }

    result = {
        "id": ablation.ident,
        "nome": ablation.name,
        "descricao": ablation.description,
        "parametros": ablation.parameters(base),
        "slots": slots,
        "totais": totals,
    }

    if ablation.ident == "C3":
        result["intensidade"] = intensity_report(engine, frames)

    return result


def intensity_report(engine: MetricsEngine, frames: list[dict]) -> dict:
    fps = engine.cfg.fps
    slots: dict[str, dict] = {}
    total = {band: {"dist_m": 0.0, "frames": 0} for band in INTENSITY_BANDS}

    for key in SLOT_KEYS:
        player = engine.players[key]
        bands: dict[str, dict] = {}
        for band in INTENSITY_BANDS:
            raw = player.intensity[band]
            bands[band] = {
                "distancia_m": round(raw["dist_m"], 2),
                "frames": int(raw["frames"]),
                "tempo_s": round(raw["frames"] / fps, 2),
                "pct_distancia": (
                    round(raw["dist_m"] / player.dist_m * 100.0, 2)
                    if player.dist_m > 0
                    else 0.0
                ),
                "pct_tempo": (
                    round(raw["frames"] / player.active_frames * 100.0, 2)
                    if player.active_frames > 0
                    else 0.0
                ),
            }
            total[band]["dist_m"] += raw["dist_m"]
            total[band]["frames"] += raw["frames"]
        slots[key] = bands

    overall: dict[str, dict] = {}
    total_frames = sum(total[band]["frames"] for band in INTENSITY_BANDS)
    total_dist = sum(total[band]["dist_m"] for band in INTENSITY_BANDS)
    for band in INTENSITY_BANDS:
        overall[band] = {
            "distancia_m": round(total[band]["dist_m"], 2),
            "frames": int(total[band]["frames"]),
            "tempo_s": round(total[band]["frames"] / fps, 2),
            "pct_distancia": (
                round(total[band]["dist_m"] / total_dist * 100.0, 2)
                if total_dist > 0
                else 0.0
            ),
            "pct_tempo": (
                round(total[band]["frames"] / total_frames * 100.0, 2)
                if total_frames > 0
                else 0.0
            ),
        }

    return {
        "limites_kmh": {
            "caminhada": [0.0, 6.0],
            "trote": [6.0, 12.0],
            "sprint": [12.0, None],
        },
        "duracao_total_s": round(len(frames) / fps, 3),
        "slots": slots,
        "total": overall,
    }


# ---------------------------------------------------------------------------
# Relatorio
# ---------------------------------------------------------------------------


def print_config(result: dict) -> None:
    print(f"\n{result['id']} -- {result['nome']}")
    print(f"  {result['descricao']}")
    print(
        f"  {'Slot':5s} {'Distancia(m)':>13s} {'Vmax(km/h)':>11s} "
        f"{'Saltos>2m':>10s} {'Adverso(f)':>11s} {'Ativo(f)':>9s} "
        f"{'Trocas':>7s}"
    )
    for key in SLOT_KEYS:
        slot = result["slots"][key]
        switches = slot["trocas_identidade"]
        switches_text = "--" if switches is None else str(switches)
        print(
            f"  {key:5s} {slot['distancia_total_m']:>13.2f} "
            f"{slot['velocidade_maxima_kmh']:>11.2f} "
            f"{slot['saltos_gt_2m']:>10d} "
            f"{slot['frames_meio_campo_adverso']:>11d} "
            f"{slot['frames_ativos']:>9d} {switches_text:>7s}"
        )
    totals = result["totais"]
    print(
        f"  {'TOTAL':5s} {totals['distancia_total_m']:>13.2f} "
        f"{totals['velocidade_maxima_kmh']:>11.2f} "
        f"{totals['saltos_gt_2m']:>10d} "
        f"{totals['frames_meio_campo_adverso']:>11d}"
    )


def print_intensity(intensity: dict) -> None:
    print("\n=== GRANULARIDADE DE ESFORCO -- CONFIG C3 ===")
    print(
        f"{'Slot':5s} "
        f"{'Caminhada <6 km/h':>25s} {'Trote 6-12 km/h':>25s} "
        f"{'Sprint >12 km/h':>25s}"
    )
    print(
        f"{'':5s} {'m':>9s} {'s':>7s} {'%d':>6s}  "
        f"{'m':>9s} {'s':>7s} {'%d':>6s}  {'m':>9s} {'s':>7s} {'%d':>6s}"
    )
    for key in SLOT_KEYS:
        cells = []
        for band in INTENSITY_BANDS:
            data = intensity["slots"][key][band]
            cells.append(
                f"{data['distancia_m']:>9.2f} {data['tempo_s']:>7.1f} "
                f"{data['pct_distancia']:>6.1f}"
            )
        print(f"{key:5s} " + "  ".join(cells))

    print(f"\n  {'Total':5s}")
    for band in INTENSITY_BANDS:
        data = intensity["total"][band]
        print(
            f"    {band:10s} {data['distancia_m']:>9.2f} m | "
            f"{data['tempo_s']:>7.1f} s | {data['pct_distancia']:>5.1f}% "
            f"da distancia | {data['pct_tempo']:>5.1f}% do tempo"
        )


def check_against_telemetry(result: dict) -> dict | None:
    if not TEL_JSON.exists():
        return None
    with open(TEL_JSON, "r", encoding="utf-8") as handle:
        telemetry = json.load(handle)
    reference = telemetry.get("estatisticas_globais", {}).get("players", {})
    deltas: dict[str, dict] = {}
    ok = True
    for key in SLOT_KEYS:
        ref = reference.get(key, {})
        got = result["slots"][key]
        ref_dist = ref.get("distancia_total_m")
        ref_vel = ref.get("velocidade_maxima_kmh")
        if ref_dist is None or ref_vel is None:
            continue
        d_dist = round(got["distancia_total_m"] - ref_dist, 3)
        d_vel = round(got["velocidade_maxima_kmh"] - ref_vel, 3)
        deltas[key] = {"delta_distancia_m": d_dist, "delta_vel_max_kmh": d_vel}
        if abs(d_dist) > 0.02 or abs(d_vel) > 0.02:
            ok = False
    return {"consistente": ok, "deltas": deltas}


def main() -> None:
    if not TRAJ_JSON.exists():
        print(f"Erro: {TRAJ_JSON} nao existe. Corre a Opcao [1] primeiro.")
        return

    print(f"A carregar {TRAJ_JSON}...")
    frames = load_frames()
    base = PipelineConfig()
    duration = len(frames) / base.fps
    print(f"{len(frames)} frames ({duration:.1f} s a {base.fps:.0f} FPS)")

    results = {
        "schema_version": "1.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "generator": "src/ablation_eval.py",
        "source": str(TRAJ_JSON).replace("\\", "/"),
        "frames": len(frames),
        "duracao_s": round(duration, 3),
        "fps": base.fps,
        "limites": {
            "teleporte_m": TELEPORT_THRESHOLD_M,
            "meio_campo_adverso_m": ADVERSE_HALF_M,
        },
        "configuracoes": [],
    }

    for ablation in CONFIGS:
        print(f"\nA correr {ablation.ident} -- {ablation.name}...")
        result = run_config(frames, ablation, base)
        results["configuracoes"].append(result)
        print_config(result)

    check = check_against_telemetry(results["configuracoes"][-1])
    if check is not None:
        results["consistencia_com_telemetria"] = check
        status = "OK" if check["consistente"] else "DIVERGENTE"
        print(f"\nConsistencia C3 vs telemetria_completa.json: {status}")
        for key, delta in check["deltas"].items():
            print(
                f"  {key}: dDist {delta['delta_distancia_m']:+.3f} m | "
                f"dVmax {delta['delta_vel_max_kmh']:+.3f} km/h"
            )

    print_intensity(results["configuracoes"][-1]["intensidade"])

    ensure_output_dirs()
    with open(OUT_JSON, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=4, ensure_ascii=True)
    print(f"\n[SUCESSO] Resultados guardados em {OUT_JSON}")


if __name__ == "__main__":
    main()
