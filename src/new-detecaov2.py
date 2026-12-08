"""Deteção, telemetria e visualização de partidas de padel.

Modos:
  [1] Deteção por IA (YOLO pose + ByteTrack) -> data/trajetorias_completas.json
  [2] Telemetria + render do dashboard       -> data/telemetria_completa.json
                                                data/dashboard_completo.mp4
  [3] Visualizador multipáginas (dashboard ja gerado)
  [4] Telemetria apenas (sem renderizar video)
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

# Garante que `padel_core` e importavel independentemente do diretorio atual.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from padel_core.association import Detection, assign_slots, build_team_state
from padel_core.config import (
    CAM_PREVIEW_SIZE,
    DASH_MP4,
    HOMOG_JSON,
    MODEL_POSE,
    SLOT_KEYS,
    SOURCE_VIDEO_SIZE,
    TEAM_SLOTS,
    TEL_JSON,
    TRAJ_JSON,
    VIDEO_CAM1,
    VIDEO_CAM2,
    PipelineConfig,
    backup_file,
    build_meta,
    ensure_output_dirs,
)
from padel_core.metrics import MetricsEngine
from padel_core.report import get_report_cached

WINDOW_NAME = "UC Padel - Visualizador do Dashboard"
TRACKBAR_NAME = "Progresso"
DASHBOARD_SIZE = (1900, 400)
HELP_BAR_HEIGHT = 30
SPEEDS = (0.25, 0.5, 1.0, 1.25, 1.5, 2.0)
DIAG_FIELDS = (
    "labeled",
    "half_court_rejected",
    "gate_rejected_known",
    "timeout_invalidated",
    "gate_invalidated",
    "initialized",
    "reassigned",
    "ghosts_ignored",
)
PLAYER_COLORS = {
    "A1": (0, 255, 0),
    "A2": (255, 0, 255),
    "B1": (0, 165, 255),
    "B2": (255, 255, 0),
}
PLAYER_NAMES = {"A1": "Preto", "A2": "Rosa", "B1": "Verde", "B2": "Azul"}


# ---------------------------------------------------------------------------
# Utilitarios
# ---------------------------------------------------------------------------


def ask_max_frames() -> int | None:
    answer = input(
        "Quantos frames deseja processar? (Enter para o video todo): "
    ).strip()
    if not answer:
        return None
    try:
        return int(answer)
    except ValueError:
        print("Valor invalido; a usar o video todo.")
        return None


def load_homographies() -> dict[str, np.ndarray]:
    with open(HOMOG_JSON, "r", encoding="utf-8") as handle:
        matrices = json.load(handle)
    h1 = np.array(matrices["H1"], dtype=float)
    h2 = np.array(matrices["H2"], dtype=float)
    return {
        "H1": h1,
        "H2": h2,
        "H1_inv": np.linalg.inv(h1),
        "H2_inv": np.linalg.inv(h2),
    }


def extract_detections(frame_data: dict, camera: str) -> list[Detection]:
    return [
        Detection(float(pos["x"]), float(pos["y"]), int(track_id))
        for track_id, pos in frame_data.get(camera, {}).items()
    ]


def accumulate_diagnostics(accumulator: dict, diagnostics) -> None:
    for name in DIAG_FIELDS:
        accumulator[name] += getattr(diagnostics, name)


def fit_to_max(image: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(max_w / width, max_h / height, 1.0)
    if scale >= 1.0:
        return image
    return cv2.resize(
        image,
        (int(round(width * scale)), int(round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


# ---------------------------------------------------------------------------
# Desenho do dashboard
# ---------------------------------------------------------------------------


def draw_field(cfg: PipelineConfig):
    field_image = np.zeros((400, 330, 3), dtype=np.uint8) + 40
    scale = cfg.map_px_per_m

    def to_px(x_m: float, y_m: float) -> tuple[int, int]:
        return int(165 + x_m * scale), int(200 - y_m * scale)

    cv2.rectangle(field_image, to_px(-5, 10), to_px(5, -10), (255, 255, 255), 2)
    cv2.line(field_image, to_px(-5, 0), to_px(5, 0), (0, 0, 255), 2)
    cv2.line(field_image, to_px(-5, -6.95), to_px(5, -6.95), (255, 255, 255), 1)
    cv2.line(field_image, to_px(-5, 6.95), to_px(5, 6.95), (255, 255, 255), 1)
    cv2.line(field_image, to_px(0, -6.95), to_px(0, 6.95), (255, 255, 255), 1)
    cv2.putText(
        field_image, "MAPA TACTICO 2D", (90, 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
    )
    return field_image, to_px


def project_to_pixels(
    position: tuple[float, float], homography_inv: np.ndarray, side: str
) -> tuple[int, int]:
    x_world = -position[0] if side == "cam2" else position[0]
    pixel = homography_inv @ np.array([x_world, position[1], 1.0])
    pixel /= pixel[2]
    u = int(pixel[0] * CAM_PREVIEW_SIZE[0] / SOURCE_VIDEO_SIZE[0])
    v = int(pixel[1] * CAM_PREVIEW_SIZE[1] / SOURCE_VIDEO_SIZE[1])
    return u, v


def _draw_player_label(
    image: np.ndarray, u: int, v: int, key: str, velocity: float
) -> None:
    """Desenha o rotulo do jogador sem sair da imagem."""
    label = f"ID {key} | {velocity:.1f} km/h"
    (text_w, text_h), _ = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1
    )
    text_x = min(max(u + 8, 2), image.shape[1] - text_w - 2)
    text_y = max(v - 8, text_h + 2)
    cv2.putText(
        image, label, (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.4, PLAYER_COLORS[key], 1,
    )


def _percentage(count: int, total: int) -> float:
    return (count / total * 100.0) if total > 0 else 0.0


def build_stats_panel(
    cfg: PipelineConfig,
    metrics: MetricsEngine,
    team_frame: dict[str, dict],
) -> np.ndarray:
    panel = np.zeros((400, 290, 3), dtype=np.uint8) + 40
    cv2.putText(
        panel, "ESTATISTICAS DE JOGO (REAL-TIME)", (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
    )
    cv2.line(panel, (10, 42), (280, 42), (100, 100, 100), 1)

    cv2.putText(
        panel, "EQUIPA A (Preto/Rosa)", (15, 70),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
    )
    _draw_player_rows(panel, metrics, ("A1", "A2"), start_y=95)
    _draw_cohesion(panel, cfg, team_frame["A"], y=172, label="COESAO DUPLA")
    cv2.line(panel, (15, 185), (275, 185), (70, 70, 70), 1)

    cv2.putText(
        panel, "EQUIPA B (Verde/Azul)", (15, 215),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
    )
    _draw_player_rows(panel, metrics, ("B1", "B2"), start_y=240)
    _draw_cohesion(panel, cfg, team_frame["B"], y=317, label="COESAO DUPLA")
    cv2.line(panel, (15, 330), (275, 330), (70, 70, 70), 1)

    cv2.putText(
        panel, "Def: % tempo na Defesa (> 6.95m)", (15, 360),
        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (150, 150, 150), 1, cv2.LINE_AA,
    )
    cv2.putText(
        panel, "Rede: % tempo na Rede (< 3.00m)", (15, 380),
        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (150, 150, 150), 1, cv2.LINE_AA,
    )
    return panel


def _draw_player_rows(
    panel: np.ndarray,
    metrics: MetricsEngine,
    keys: tuple[str, str],
    start_y: int,
) -> None:
    for row, key in enumerate(keys):
        player = metrics.players[key]
        total = player.active_frames
        color = PLAYER_COLORS[key]
        y = start_y + row * 37
        cv2.putText(
            panel,
            f"  {key} ({PLAYER_NAMES[key]}): {player.dist_m:.1f}m | "
            f"Vel. Max: {player.vel_max:.1f} km/h",
            (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA,
        )
        defense = _percentage(player.zones["defesa"], total)
        net = _percentage(player.zones["rede"], total)
        cv2.putText(
            panel, f"    Def: {defense:.0f}% | Rede: {net:.0f}%",
            (15, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.33,
            (150, 150, 150), 1, cv2.LINE_AA,
        )


def _draw_cohesion(
    panel: np.ndarray,
    cfg: PipelineConfig,
    team_data: dict,
    y: int,
    label: str,
) -> None:
    cohesion = team_data["cohesion"]
    if cohesion is None or (isinstance(cohesion, float) and math.isnan(cohesion)):
        text = f"  {label}: N/D"
        color = (200, 200, 200)
    else:
        alert = cohesion > cfg.cohesion_gap_m
        text = f"  {label}: {cohesion:.2f} m" + (" [GAP]" if alert else "")
        color = (0, 0, 255) if alert else (200, 200, 200)
    cv2.putText(
        panel, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA
    )


# ---------------------------------------------------------------------------
# Opcao 1 - deteção por IA
# ---------------------------------------------------------------------------


def run_detection(cfg: PipelineConfig) -> None:
    from ultralytics import YOLO

    if not MODEL_POSE.exists():
        print(f"Erro: modelo nao encontrado em {MODEL_POSE}")
        return
    for name, path in (("CAM1", VIDEO_CAM1), ("CAM2", VIDEO_CAM2)):
        if not path.exists():
            print(f"Erro: video {name} nao encontrado em {path}")
            print("Define PADEL_VIDEO_CAM1 / PADEL_VIDEO_CAM2 se necessario.")
            return

    max_frames = ask_max_frames()
    model_pose1 = YOLO(str(MODEL_POSE))
    model_pose2 = YOLO(str(MODEL_POSE))

    dados_trajetorias = {
        "point_id": "match_20260624_completo",
        "frames": [],
    }

    cap1 = cv2.VideoCapture(str(VIDEO_CAM1))
    cap2 = cv2.VideoCapture(str(VIDEO_CAM2))
    for _ in range(cfg.offset_frames):
        cap1.read()

    matrices = load_homographies()
    h1, h2 = matrices["H1"], matrices["H2"]

    print("\nProcessando IA com Filtro Geografico... Aguarde.")
    frame_idx = 0
    try:
        while True:
            ret1, frame1 = cap1.read()
            ret2, frame2 = cap2.read()
            if not ret1 or not ret2:
                break

            timestamp = round(frame_idx / cfg.fps, 3)
            jogadores_frame = {"timestamp": timestamp, "cam1": {}, "cam2": {}}

            # CAM1
            results1 = model_pose1.track(
                frame1, persist=True, tracker="bytetrack.yaml", imgsz=640, verbose=False
            )
            if results1[0].boxes.id is not None:
                ids1 = results1[0].boxes.id.cpu().numpy().astype(int)
                boxes1 = results1[0].boxes.xyxy.cpu().numpy()
                for index, track_id in enumerate(ids1):
                    x1, y1, x2, y2 = boxes1[index]
                    pixel = np.array([(x1 + x2) / 2, y2, 1.0])
                    real = np.dot(h1, pixel)
                    real /= real[2]
                    x_m, y_m = float(real[0]), float(real[1])
                    if -5.5 <= x_m <= 5.5 and -10.5 <= y_m <= 10.5:
                        jogadores_frame["cam1"][int(track_id)] = {
                            "x": round(x_m, 2),
                            "y": round(y_m, 2),
                        }

            # CAM2
            results2 = model_pose2.track(
                frame2, persist=True, tracker="bytetrack.yaml", imgsz=640, verbose=False
            )
            if results2[0].boxes.id is not None:
                ids2 = results2[0].boxes.id.cpu().numpy().astype(int)
                boxes2 = results2[0].boxes.xyxy.cpu().numpy()
                for index, track_id in enumerate(ids2):
                    x1, y1, x2, y2 = boxes2[index]
                    pixel = np.array([(x1 + x2) / 2, y2, 1.0])
                    real = np.dot(h2, pixel)
                    real /= real[2]
                    x_m, y_m = -float(real[0]), float(real[1])
                    if -5.5 <= x_m <= 5.5 and -10.5 <= y_m <= 10.5:
                        jogadores_frame["cam2"][int(track_id)] = {
                            "x": round(x_m, 2),
                            "y": round(y_m, 2),
                        }

            dados_trajetorias["frames"].append(jogadores_frame)
            frame_idx += 1
            if frame_idx % 500 == 0:
                print(f"IA: {frame_idx} frames processados...")
            if max_frames is not None and frame_idx >= max_frames:
                break
    finally:
        cap1.release()
        cap2.release()

    ensure_output_dirs()
    backup_file(TRAJ_JSON)
    with open(TRAJ_JSON, "w", encoding="utf-8") as handle:
        json.dump(dados_trajetorias, handle, indent=4)
    print(f"\nIA concluida! Ficheiro gravado em {TRAJ_JSON}")


# ---------------------------------------------------------------------------
# Opcao 2/4 - associação, metricas e dashboard
# ---------------------------------------------------------------------------


def run_render(cfg: PipelineConfig, render_video: bool = True) -> None:
    if not TRAJ_JSON.exists():
        print(f"Erro: {TRAJ_JSON} nao existe. Corre a Opcao [1] primeiro.")
        return

    with open(TRAJ_JSON, "r", encoding="utf-8") as handle:
        dados_trajetorias = json.load(handle)
    total_json = len(dados_trajetorias["frames"])
    max_frames = ask_max_frames()
    total = min(max_frames, total_json) if max_frames else total_json

    matrices = load_homographies()
    h1_inv, h2_inv = matrices["H1_inv"], matrices["H2_inv"]

    cap1 = cap2 = None
    writer = None
    if render_video:
        for name, path in (("CAM1", VIDEO_CAM1), ("CAM2", VIDEO_CAM2)):
            if not path.exists():
                print(f"Erro: video {name} nao encontrado em {path}")
                print("Corre o modo [4] para recalcular apenas a telemetria.")
                return
        cap1 = cv2.VideoCapture(str(VIDEO_CAM1))
        cap2 = cv2.VideoCapture(str(VIDEO_CAM2))
        for _ in range(cfg.offset_frames):
            cap1.read()
        ensure_output_dirs()
        backup_file(DASH_MP4)
        writer = cv2.VideoWriter(
            str(DASH_MP4),
            cv2.VideoWriter_fourcc(*"mp4v"),
            cfg.fps,
            DASHBOARD_SIZE,
        )
        if not writer.isOpened():
            print(f"Erro: nao foi possivel criar {DASH_MP4}")
            cap1.release()
            cap2.release()
            return
        print(
            f"\nGravando dashboard avancado ({total} frames) em {DASH_MP4}..."
        )
    else:
        print(f"\nA recalcular telemetria ({total} frames, sem video)...")

    ensure_output_dirs()
    backup_file(TEL_JSON)

    state_cam1 = build_team_state("cam1")
    state_cam2 = build_team_state("cam2")
    metrics = MetricsEngine(cfg)
    trails = {key: deque(maxlen=cfg.trail_frames) for key in SLOT_KEYS}
    diagnostics_total = {
        side: {name: 0 for name in DIAG_FIELDS} for side in ("cam1", "cam2")
    }
    telemetry_frames: list[dict] = []
    field_base, to_px = draw_field(cfg)
    frames_done = 0

    try:
        for frame_idx in range(total):
            frame_data = dados_trajetorias["frames"][frame_idx]

            # Ler video primeiro, para que telemetria e video fiquem sincronizados.
            if render_video:
                ret1, frame1 = cap1.read()
                ret2, frame2 = cap2.read()
                if not ret1 or not ret2:
                    print("Aviso: o video terminou antes do JSON; a interromper.")
                    break
                frame_cam1 = cv2.resize(frame1, CAM_PREVIEW_SIZE)
                frame_cam2 = cv2.resize(frame2, CAM_PREVIEW_SIZE)

            result_cam1 = assign_slots(
                state_cam1, extract_detections(frame_data, "cam1"), frame_idx, cfg
            )
            result_cam2 = assign_slots(
                state_cam2, extract_detections(frame_data, "cam2"), frame_idx, cfg
            )
            state_cam1, state_cam2 = result_cam1.state, result_cam2.state
            accumulate_diagnostics(diagnostics_total["cam1"], result_cam1.diagnostics)
            accumulate_diagnostics(diagnostics_total["cam2"], result_cam2.diagnostics)

            active = {**result_cam1.active, **result_cam2.active}
            invalidated = result_cam1.invalidated | result_cam2.invalidated
            current = metrics.update(active, invalidated, frame_idx)
            team_data = metrics.team_frame(current)
            cohesion_a = team_data["A"]["cohesion"]
            cohesion_b = team_data["B"]["cohesion"]
            formation_a = team_data["A"]["formation"]
            formation_b = team_data["B"]["formation"]

            # Telemetria continua (None em vez de NaN -> JSON valido).
            players = {}
            track_ids = {**result_cam1.track_ids, **result_cam2.track_ids}
            for key, info in current.items():
                x_pos, y_pos = info["pos"]
                players[key] = {
                    "x": round(x_pos, 2),
                    "y": round(y_pos, 2),
                    "velocidade_kmh": round(info["vel"], 1),
                    "zona": info["zone"],
                    "track_id": track_ids.get(key),
                }
            telemetry_frames.append(
                {
                    "frame": frame_idx,
                    "timestamp": round(frame_idx / cfg.fps, 3),
                    "coesao_A": None if math.isnan(cohesion_a) else round(cohesion_a, 2),
                    "coesao_B": None if math.isnan(cohesion_b) else round(cohesion_b, 2),
                    "formacao_A": formation_a,
                    "formacao_B": formation_b,
                    "jogadores": players,
                }
            )

            if render_video:
                field_image = field_base.copy()
                for key, info in current.items():
                    trails[key].append(
                        (info["pos"][0], info["pos"][1], frame_idx)
                    )

                for key in SLOT_KEYS:
                    points = list(trails[key])
                    color = PLAYER_COLORS[key]
                    for index in range(1, len(points)):
                        x1, y1, f1 = points[index - 1]
                        x2, y2, f2 = points[index]
                        if f2 != f1 + 1:
                            continue
                        if math.hypot(x2 - x1, y2 - y1) > 1.0:
                            continue
                        cv2.line(field_image, to_px(x1, y1), to_px(x2, y2), color, 2)
                    if points:
                        last = points[-1]
                        point = to_px(last[0], last[1])
                        cv2.circle(field_image, point, 5, color, -1)
                        cv2.putText(
                            field_image, key, (point[0] + 6, point[1] - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1,
                        )

                # Pontos projetados nas imagens das cameras.
                for key in TEAM_SLOTS["A"]:
                    if key not in current:
                        continue
                    u, v = project_to_pixels(current[key]["pos"], h1_inv, "cam1")
                    if 0 < u < CAM_PREVIEW_SIZE[0] and 0 < v < CAM_PREVIEW_SIZE[1]:
                        cv2.circle(frame_cam1, (u, v), 6, PLAYER_COLORS[key], -1)
                        _draw_player_label(
                            frame_cam1, u, v, key, current[key]["vel"]
                        )
                for key in TEAM_SLOTS["B"]:
                    if key not in current:
                        continue
                    u, v = project_to_pixels(current[key]["pos"], h2_inv, "cam2")
                    if 0 < u < CAM_PREVIEW_SIZE[0] and 0 < v < CAM_PREVIEW_SIZE[1]:
                        cv2.circle(frame_cam2, (u, v), 6, PLAYER_COLORS[key], -1)
                        _draw_player_label(
                            frame_cam2, u, v, key, current[key]["vel"]
                        )

                stats_panel = build_stats_panel(cfg, metrics, team_data)
                dashboard = np.hstack(
                    (frame_cam1, frame_cam2, field_image, stats_panel)
                )
                writer.write(dashboard)

            frames_done += 1
            progress_step = 500 if render_video else 2000
            if frame_idx % progress_step == 0 and frame_idx > 0:
                print(f"Processados: {frame_idx}/{total} frames...")
    finally:
        if cap1 is not None:
            cap1.release()
        if cap2 is not None:
            cap2.release()
        if writer is not None:
            writer.release()

    switches = {**state_cam1.switches, **state_cam2.switches}
    estatisticas = metrics.estatisticas_globais(switches)
    slots_diag = {
        key: {
            "active_frames": metrics.players[key].active_frames,
            "identity_switches": int(switches.get(key, 0)),
        }
        for key in SLOT_KEYS
    }
    diagnostics = {
        "frames_processed": frames_done,
        "cam1": diagnostics_total["cam1"],
        "cam2": diagnostics_total["cam2"],
        "slots": slots_diag,
        "metrics": metrics.diagnostics(),
    }
    telemetry = {
        "point_id": dados_trajetorias.get("point_id", "unknown"),
        "meta": build_meta(cfg, frames_done, total, TRAJ_JSON, diagnostics),
        "estatisticas_globais": estatisticas,
        "telemetria_continua": telemetry_frames,
    }

    with open(TEL_JSON, "w", encoding="utf-8") as handle:
        json.dump(telemetry, handle, indent=4, allow_nan=False)

    print_diagnostics(diagnostics, estatisticas, frames_done, total)
    print(f"\n[SUCESSO] Telemetria guardada em {TEL_JSON}")
    if render_video:
        print(f"[SUCESSO] Dashboard guardado em {DASH_MP4}")


def print_diagnostics(
    diagnostics: dict,
    estatisticas: dict,
    frames_done: int,
    total: int,
) -> None:
    print("\n=== DIAGNOSTICO P0 ===")
    print(f"Frames processados: {frames_done} (pedidos: {total})")
    for side, label in (("cam1", "CAM1"), ("cam2", "CAM2")):
        counters = diagnostics[side]
        print(
            f"{label}: {counters['labeled']} detecoes | "
            f"meio-campo: {counters['half_court_rejected']} | "
            f"gate(conhecido): {counters['gate_rejected_known']} | "
            f"timeouts: {counters['timeout_invalidated']} | "
            f"init: {counters['initialized']} | "
            f"reatribuicoes: {counters['reassigned']} | "
            f"fantasmas: {counters['ghosts_ignored']}"
        )

    print("Slots:")
    for key in SLOT_KEYS:
        player = estatisticas["players"][key]
        print(
            f"  {key}: {player['frames_ativos']} frames ativos | "
            f"{player['distancia_total_m']} m | "
            f"{player['velocidade_maxima_kmh']} km/h | "
            f"{player['trocas_identidade']} trocas | "
            f"{player['rejeicoes_gate']} rejeicoes de gate"
        )

    metric_diag = diagnostics["metrics"]
    print(
        f"Metricas: {metric_diag['gate_rejections']} passos rejeitados | "
        f"deadband: {metric_diag['deadband_steps']} | "
        f"recovery: {metric_diag['recovery_clamps']} | "
        f"picos >35 km/h: {metric_diag['over_35_kmh']} | "
        f"coesoes invalidas: {metric_diag['cohesion_invalid_frames']}"
    )
    for team, name in (("A", "Equipa_A"), ("B", "Equipa_B")):
        team_stats = estatisticas["teams"][name]
        print(
            f"  {name}: coesao media "
            f"{team_stats['coesao_media_m']} m | "
            f"defesa {team_stats['distribuicao_formacoes']['defesa_percentagem']}% | "
            f"transicao {team_stats['distribuicao_formacoes']['transicao_percentagem']}% | "
            f"ataque {team_stats['distribuicao_formacoes']['ataque_percentagem']}%"
        )


# ---------------------------------------------------------------------------
# Opcao 3 - visualizador multipaginas
# ---------------------------------------------------------------------------


@dataclass
class ViewerState:
    page: int = 1
    frame_idx: int = 0
    displayed_frame: int = 0
    paused: bool = False
    trackbar_moved: bool = False
    page1_dirty: bool = True
    frame_image: np.ndarray | None = None
    show_cam1: bool = True
    show_cam2: bool = True
    show_map: bool = True
    show_stats: bool = True
    speed_index: int = 2
    updating_trackbar: bool = False
    realtime: bool = False
    realtime_anchor_time: float | None = None
    realtime_anchor_frame: int = 0
    window_shape: tuple[int, int] | None = None


def run_viewer(cfg: PipelineConfig) -> None:
    if not DASH_MP4.exists() or not TEL_JSON.exists():
        print(
            "Erro: ficheiros do dashboard ausentes. "
            "Corre a Opcao [2] primeiro."
        )
        return

    cap_dashboard = cv2.VideoCapture(str(DASH_MP4))
    total_frames = int(cap_dashboard.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        print(f"Erro: nao foi possivel ler {DASH_MP4}")
        cap_dashboard.release()
        return

    state = ViewerState()
    # WINDOW_NORMAL + resize para o canvas real: a janela acompanha o tamanho
    # do conteudo (<= 1280x720) em vez de abrir com uma area fixa que deixa
    # faixas cinzentas ao maximizar em ecras de alta resolucao.
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    def on_trackbar(value: int) -> None:
        if state.updating_trackbar:
            return
        state.frame_idx = int(value)
        state.trackbar_moved = True

    cv2.createTrackbar(
        TRACKBAR_NAME, WINDOW_NAME, 0, max(total_frames - 1, 1), on_trackbar
    )

    print("\nVisualizador multipaginas iniciado.")
    print(
        "TAB: paginas | 1-4: paineis | W/S: velocidade | "
        "R: tempo real | ESPACO: pausa | Q: sair"
    )

    try:
        while True:
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            speed = SPEEDS[state.speed_index]
            realtime_target: int | None = None
            if state.page == 1:
                if state.trackbar_moved:
                    cap_dashboard.set(cv2.CAP_PROP_POS_FRAMES, state.frame_idx)
                    state.trackbar_moved = False
                    state.page1_dirty = False
                    state.realtime_anchor_time = None
                    need_read = True
                elif state.paused:
                    need_read = state.page1_dirty
                    if need_read:
                        cap_dashboard.set(cv2.CAP_PROP_POS_FRAMES, state.frame_idx)
                        state.page1_dirty = False
                else:
                    need_read = True
                    state.page1_dirty = False

                if need_read and state.realtime and not state.paused:
                    # Relogio de parede: alvo = ancora + tempo decorrido * fps * velocidade.
                    if state.realtime_anchor_time is None:
                        state.realtime_anchor_time = time.perf_counter()
                        state.realtime_anchor_frame = state.frame_idx
                    elapsed = time.perf_counter() - state.realtime_anchor_time
                    realtime_target = min(
                        state.realtime_anchor_frame
                        + int(elapsed * cfg.fps * speed),
                        total_frames - 1,
                    )
                    if state.frame_idx > realtime_target:
                        # Ainda vamos adiantados face ao relogio: esperar.
                        need_read = False

                if need_read:
                    frame = None
                    if realtime_target is not None:
                        # Salta frames (grab sem decode) se o processamento
                        # ficou atras do relogio, mantendo 1x = tempo real.
                        while (
                            state.frame_idx < realtime_target
                            and cap_dashboard.grab()
                        ):
                            state.frame_idx += 1
                    ret, frame = cap_dashboard.read()
                    if not ret:
                        state.paused = True
                        state.realtime_anchor_time = None
                        state.frame_idx = total_frames - 1
                        cap_dashboard.set(
                            cv2.CAP_PROP_POS_FRAMES, state.frame_idx
                        )
                        ret, frame = cap_dashboard.read()
                        if not ret:
                            frame = None
                    if frame is not None:
                        state.frame_image = frame.copy()
                        state.displayed_frame = state.frame_idx
                        if not state.paused:
                            state.frame_idx += 1

                if state.frame_image is not None:
                    frame_image = state.frame_image
                    cam1_part = frame_image[:, 0:640]
                    cam2_part = frame_image[:, 640:1280]
                    map_part = frame_image[:, 1280:1610]
                    stats_part = frame_image[:, 1610:1900]

                    parts = []
                    if state.show_cam1:
                        parts.append(cam1_part)
                    if state.show_cam2:
                        parts.append(cam2_part)
                    if state.show_map:
                        parts.append(map_part)
                    if state.show_stats:
                        parts.append(stats_part)

                    if parts:
                        dashboard_final = np.hstack(parts)
                    else:
                        dashboard_final = np.zeros((400, 640, 3), dtype=np.uint8)
                        cv2.putText(
                            dashboard_final, "Nenhum painel ativo (1/2/3/4)",
                            (80, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 1, cv2.LINE_AA,
                        )

                    help_bar = np.zeros(
                        (HELP_BAR_HEIGHT, dashboard_final.shape[1], 3),
                        dtype=np.uint8,
                    )
                    speed = SPEEDS[state.speed_index]
                    realtime_label = "ON" if state.realtime else "OFF"
                    cv2.putText(
                        help_bar,
                        "PAGINA 1: LIVE STREAM | [TAB] Relatorio | "
                        f"Layout: [1/2/3/4] | Velocidade [W/S]: {speed}x | "
                        f"[R] Tempo Real: {realtime_label}",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (255, 255, 255), 1,
                    )
                    image = np.vstack((dashboard_final, help_bar))
                    image = fit_to_max(
                        image, cfg.display_max_w, cfg.display_max_h
                    )
                    window_shape = (image.shape[1], image.shape[0])
                    if state.window_shape != window_shape:
                        cv2.resizeWindow(WINDOW_NAME, *window_shape)
                        state.window_shape = window_shape
                    cv2.imshow(WINDOW_NAME, image)

                    current_trackbar = cv2.getTrackbarPos(
                        TRACKBAR_NAME, WINDOW_NAME
                    )
                    if current_trackbar != state.displayed_frame:
                        state.updating_trackbar = True
                        cv2.setTrackbarPos(
                            TRACKBAR_NAME, WINDOW_NAME, state.displayed_frame
                        )
                        state.updating_trackbar = False
            else:
                report = get_report_cached(TEL_JSON)
                if report is None:
                    print("Erro: nao foi possivel gerar o relatorio.")
                    break
                help_bar = np.zeros(
                    (HELP_BAR_HEIGHT, report.shape[1], 3), dtype=np.uint8
                )
                cv2.putText(
                    help_bar,
                    "PAGINA 2: RELATORIO TATICO E FISICO | "
                    "[TAB] Voltar | [Q] Sair",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 255, 255), 1,
                )
                image = np.vstack((report, help_bar))
                image = fit_to_max(image, cfg.display_max_w, cfg.display_max_h)
                window_shape = (image.shape[1], image.shape[0])
                if state.window_shape != window_shape:
                    cv2.resizeWindow(WINDOW_NAME, *window_shape)
                    state.window_shape = window_shape
                cv2.imshow(WINDOW_NAME, image)

            if state.paused:
                delay = 30
            elif state.realtime and realtime_target is not None:
                ahead = state.frame_idx - realtime_target
                delay = max(1, min(int(ahead * 1000.0 / (cfg.fps * speed)), 50))
            else:
                delay = max(1, int(1000.0 / (cfg.fps * speed)))
            key = cv2.waitKey(delay) & 0xFF

            if key == 9:  # TAB
                state.page = 2 if state.page == 1 else 1
                state.page1_dirty = True
                state.realtime_anchor_time = None
            elif key in (ord("q"), 27):
                break
            elif state.page == 1:
                if key in (83, ord("d")):
                    state.frame_idx = min(state.frame_idx + 100, total_frames - 1)
                    state.trackbar_moved = True
                    state.page1_dirty = True
                elif key in (81, ord("a")):
                    state.frame_idx = max(state.frame_idx - 100, 0)
                    state.trackbar_moved = True
                    state.page1_dirty = True
                elif key == ord("1"):
                    state.show_cam1 = not state.show_cam1
                    state.page1_dirty = True
                elif key == ord("2"):
                    state.show_cam2 = not state.show_cam2
                    state.page1_dirty = True
                elif key == ord("3"):
                    state.show_map = not state.show_map
                    state.page1_dirty = True
                elif key == ord("4"):
                    state.show_stats = not state.show_stats
                    state.page1_dirty = True
                elif key == ord("w"):
                    state.speed_index = min(
                        state.speed_index + 1, len(SPEEDS) - 1
                    )
                    state.realtime_anchor_time = None
                elif key == ord("s"):
                    state.speed_index = max(state.speed_index - 1, 0)
                    state.realtime_anchor_time = None
                elif key == ord("r"):
                    state.realtime = not state.realtime
                    state.realtime_anchor_time = None
                    state.page1_dirty = True
                elif key == ord(" "):
                    state.paused = not state.paused
                    state.realtime_anchor_time = None
                    if not state.paused:
                        state.page1_dirty = True
    finally:
        cap_dashboard.release()
        cv2.destroyAllWindows()
    print("\nVisualizador encerrado.")


# ---------------------------------------------------------------------------
# Entrada
# ---------------------------------------------------------------------------


def main() -> None:
    print("\n=== UC Padel ===")
    print("Selecione o modo de execucao:")
    print("  [1] Correr detecao de IA (gera data/trajetorias_completas.json)")
    print("  [2] Gerar telemetria + video do dashboard")
    print("  [3] Abrir visualizador multipaginas")
    print("  [4] Recalcular telemetria (sem video)")
    mode = input("Opcao (1/2/3/4): ").strip()

    ensure_output_dirs()
    cfg = PipelineConfig()

    if mode == "1":
        run_detection(cfg)
    elif mode == "2":
        run_render(cfg, render_video=True)
    elif mode == "3":
        run_viewer(cfg)
    elif mode == "4":
        run_render(cfg, render_video=False)
    else:
        print("Opcao invalida.")


if __name__ == "__main__":
    main()
