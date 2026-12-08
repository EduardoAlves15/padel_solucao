"""Metricas fisicas e taticas calculadas frame a frame.

Regras (P0):
  * so se contabilizam frames em que o slot esta ativo nesse frame;
  * o gate de outliers (passo maximo) e aplicado a posicao crua antes de
    qualquer suavizacao;
  * a posicao e suavizada com EMA e so depois se aplica o deadband;
  * distancia apenas entre frames consecutivos ativos (sem pontes);
  * coesao de dupla e formacao sao ``nan`` quando falta um jogador.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from padel_core.config import PipelineConfig, SLOT_KEYS, TEAM_SLOTS

# Limites das 3 zonas de intensidade fisica (km/h).
INTENSITY_BANDS: tuple[str, ...] = ("caminhada", "trote", "sprint")
INTENSITY_SPLIT_KMH: tuple[float, float] = (6.0, 12.0)


@dataclass
class PlayerMetrics:
    key: str
    active_frames: int = 0
    dist_m: float = 0.0
    vel_ema: float = 0.0
    vel_samples: int = 0
    vel_max: float = 0.0
    zones: dict[str, int] = field(
        default_factory=lambda: {"rede": 0, "transicao": 0, "defesa": 0}
    )
    intensity: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            band: {"dist_m": 0.0, "frames": 0} for band in INTENSITY_BANDS
        }
    )
    prev_raw: tuple[float, float] | None = None
    prev_smoothed: tuple[float, float] | None = None
    prev_active: bool = False
    pos_ema: tuple[float, float] | None = None
    gate_rejections: int = 0
    deadband_steps: int = 0
    recovery_clamps: int = 0
    over_35: int = 0
    invalidations: int = 0


class MetricsEngine:
    """Acumula metricas por slot e por dupla ao longo do video."""

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.players = {key: PlayerMetrics(key) for key in SLOT_KEYS}
        self.formation: dict[str, dict[str, int]] = {
            team: {"defesa": 0, "transicao": 0, "ataque": 0} for team in ("A", "B")
        }
        self.team_frames: dict[str, int] = {"A": 0, "B": 0}
        self.cohesion_values: dict[str, list[float]] = {"A": [], "B": []}
        self.cohesion_invalid_frames: dict[str, int] = {"A": 0, "B": 0}
        self.frames_processed = 0

    # ------------------------------------------------------------------
    # Atualizacao por frame
    # ------------------------------------------------------------------
    def update(
        self,
        active: dict[str, tuple[float, float]],
        invalidated: frozenset[str] | set[str],
        frame_idx: int,
    ) -> dict[str, dict]:
        """Atualiza as metricas e devolve a posicao/velocidade a apresentar."""
        for key in invalidated:
            player = self.players[key]
            player.prev_raw = None
            player.prev_smoothed = None
            player.prev_active = False
            player.pos_ema = None
            player.vel_ema = 0.0
            player.vel_samples = 0
            player.invalidations += 1

        current: dict[str, dict] = {}
        for key in SLOT_KEYS:
            player = self.players[key]
            position = active.get(key)
            if position is None:
                # Slot inativo: nao ha continuidade de posicao nem de velocidade.
                player.prev_raw = None
                player.prev_smoothed = None
                player.prev_active = False
                player.pos_ema = None
                player.vel_ema = 0.0
                player.vel_samples = 0
                continue

            player.active_frames += 1
            raw = (float(position[0]), float(position[1]))
            frame_step = 0.0

            # 1) Gate de outliers sobre a posicao crua.
            gate_ok = True
            raw_step = 0.0
            if player.prev_active and player.prev_raw is not None:
                raw_step = math.hypot(
                    raw[0] - player.prev_raw[0], raw[1] - player.prev_raw[1]
                )
                if raw_step > self.cfg.max_step_m:
                    gate_ok = False
                    player.gate_rejections += 1

            if not gate_ok:
                # Observacao rejeitada: mantem a ultima posicao suavizada e a
                # ultima velocidade, mas o slot continua ativo (a deteção
                # existe). O `prev_raw` avanca para evitar bloqueios em cadeia.
                #
                # A referencia de movimento e tambem reposta: caso contrario o
                # EMA "recupera" a posicao real no frame seguinte e esse salto
                # de recuperacao era contabilizado como distancia/velocidade
                # (picos artificiais acima de 45 km/h).
                player.prev_raw = raw
                player.prev_smoothed = None
                displayed = player.pos_ema or raw
                zone = self._zone(displayed[1])
                player.zones[zone] += 1
                self._register_intensity(player, 0.0)
                current[key] = {
                    "pos": displayed,
                    "vel": player.vel_ema,
                    "zone": zone,
                }
                continue

            # 2) Suavizacao EMA da posicao.
            if player.pos_ema is None:
                player.pos_ema = raw
            else:
                alpha = self.cfg.pos_ema_alpha
                player.pos_ema = (
                    alpha * raw[0] + (1.0 - alpha) * player.pos_ema[0],
                    alpha * raw[1] + (1.0 - alpha) * player.pos_ema[1],
                )
            displayed = player.pos_ema

            # 3) Passo sobre a posicao suavizada -> deadband -> distancia/velocidade.
            if player.prev_active and player.prev_smoothed is not None:
                step = math.hypot(
                    displayed[0] - player.prev_smoothed[0],
                    displayed[1] - player.prev_smoothed[1],
                )
                if step > self.cfg.max_step_m:
                    # Recuperacao depois de uma rejeicao: o EMA pode "saltar"
                    # ao reaproximar-se da posicao verdadeira. Limita ao passo
                    # cru validado para nao inflacionar distancia/velocidade.
                    step = min(raw_step, self.cfg.max_step_m)
                    player.recovery_clamps += 1
                if step < self.cfg.deadband_m:
                    step = 0.0
                    player.deadband_steps += 1
                player.dist_m += step
                frame_step = step

                if step > 0.0:
                    v_raw = step * self.cfg.fps * 3.6
                    if v_raw > 35.0:
                        player.over_35 += 1
                    if player.vel_samples == 0:
                        player.vel_ema = v_raw
                    else:
                        alpha_v = self.cfg.vel_ema_alpha
                        player.vel_ema = (
                            alpha_v * v_raw + (1.0 - alpha_v) * player.vel_ema
                        )
                    player.vel_samples += 1
                    if player.vel_ema > player.vel_max:
                        player.vel_max = player.vel_ema
                else:
                    # Sem movimento liquido: a velocidade decai para zero.
                    if player.vel_samples > 0:
                        player.vel_ema *= 1.0 - self.cfg.vel_ema_alpha
                        if player.vel_ema < 0.01:
                            player.vel_ema = 0.0

            player.prev_raw = raw
            player.prev_smoothed = displayed
            player.prev_active = True

            zone = self._zone(displayed[1])
            player.zones[zone] += 1
            self._register_intensity(player, frame_step)
            current[key] = {
                "pos": displayed,
                "vel": player.vel_ema,
                "zone": zone,
            }

        self.frames_processed += 1
        return current

    # ------------------------------------------------------------------
    # Coesao e formacao
    # ------------------------------------------------------------------
    def team_frame(
        self, current: dict[str, dict]
    ) -> dict[str, dict[str, float | str | None]]:
        result: dict[str, dict[str, float | str | None]] = {}
        for team, keys in TEAM_SLOTS.items():
            first = current.get(keys[0])
            second = current.get(keys[1])
            if first is None or second is None:
                self.cohesion_invalid_frames[team] += 1
                result[team] = {"cohesion": math.nan, "formation": None}
                continue

            pos_a = first["pos"]
            pos_b = second["pos"]
            cohesion = math.hypot(pos_a[0] - pos_b[0], pos_a[1] - pos_b[1])
            self.cohesion_values[team].append(cohesion)

            y_a = abs(pos_a[1])
            y_b = abs(pos_b[1])
            if y_a > self.cfg.zone_def_min_m and y_b > self.cfg.zone_def_min_m:
                formation = "defesa"
            elif (
                y_a < self.cfg.formation_attack_max_m
                and y_b < self.cfg.formation_attack_max_m
            ):
                formation = "ataque"
            else:
                formation = "transicao"
            self.formation[team][formation] += 1
            self.team_frames[team] += 1
            result[team] = {"cohesion": cohesion, "formation": formation}
        return result

    # ------------------------------------------------------------------
    # Sumarizacao
    # ------------------------------------------------------------------
    def estatisticas_globais(
        self, identity_switches: dict[str, int] | None = None
    ) -> dict:
        switches = identity_switches or {}
        players: dict[str, dict] = {}
        for key in SLOT_KEYS:
            player = self.players[key]
            total = player.active_frames
            players[key] = {
                "distancia_total_m": round(player.dist_m, 2),
                "velocidade_maxima_kmh": round(player.vel_max, 2),
                "frames_ativos": total,
                "trocas_identidade": int(switches.get(key, 0)),
                "rejeicoes_gate": player.gate_rejections,
                "distribuicao_zonas": {
                    "defesa_percentagem": _pct(player.zones["defesa"], total),
                    "transicao_percentagem": _pct(player.zones["transicao"], total),
                    "rede_percentagem": _pct(player.zones["rede"], total),
                },
            }

        teams: dict[str, dict] = {}
        for team, name in (("A", "Equipa_A"), ("B", "Equipa_B")):
            values = self.cohesion_values[team]
            frames = self.team_frames[team]
            counts = self.formation[team]
            teams[name] = {
                "coesao_media_m": (
                    round(float(sum(values) / len(values)), 2) if values else None
                ),
                "distribuicao_formacoes": {
                    "defesa_percentagem": _pct(counts["defesa"], frames),
                    "ataque_percentagem": _pct(counts["ataque"], frames),
                    "transicao_percentagem": _pct(counts["transicao"], frames),
                },
            }
        return {"teams": teams, "players": players}

    def diagnostics(self) -> dict:
        gate = sum(player.gate_rejections for player in self.players.values())
        deadband = sum(player.deadband_steps for player in self.players.values())
        recovery = sum(player.recovery_clamps for player in self.players.values())
        over_35 = sum(player.over_35 for player in self.players.values())
        invalidations = sum(player.invalidations for player in self.players.values())
        return {
            "frames_processed": self.frames_processed,
            "gate_rejections": gate,
            "deadband_steps": deadband,
            "recovery_clamps": recovery,
            "over_35_kmh": over_35,
            "invalidations": invalidations,
            "cohesion_invalid_frames": dict(self.cohesion_invalid_frames),
        }

    # ------------------------------------------------------------------
    def _register_intensity(self, player: PlayerMetrics, step: float) -> None:
        """Acumula o passo e o tempo do frame na zona de intensidade atual."""
        band = self._intensity_band(player.vel_ema)
        player.intensity[band]["dist_m"] += step
        player.intensity[band]["frames"] += 1

    @staticmethod
    def _intensity_band(velocity_kmh: float) -> str:
        if velocity_kmh < INTENSITY_SPLIT_KMH[0]:
            return "caminhada"
        if velocity_kmh <= INTENSITY_SPLIT_KMH[1]:
            return "trote"
        return "sprint"

    def _zone(self, y: float) -> str:
        y_abs = abs(y)
        if y_abs < self.cfg.zone_net_max_m:
            return "rede"
        if y_abs <= self.cfg.zone_def_min_m:
            return "transicao"
        return "defesa"


def _pct(count: int, total: int) -> float | None:
    if total <= 0:
        return None
    return round(count / total * 100.0, 1)
