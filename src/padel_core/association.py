"""Atribuicao de detecoes aos 4 slots persistentes (2 por meio-campo).

O algoritmo e uma funcao pura: recebe o estado da equipa e as detecoes de um
frame e devolve um novo estado, sem tocar em variaveis globais. E usado de
forma identica para a CAM1 (slots A1/A2) e para a CAM2 (slots B1/B2).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations, permutations
from math import hypot, isfinite

from padel_core.config import PipelineConfig, SIDE_SLOTS


# ---------------------------------------------------------------------------
# Estruturas de dados
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Detection:
    """Deteção projetada no plano do campo (metros)."""

    x: float
    y: float
    track_id: int


@dataclass(frozen=True)
class Slot:
    """Estado de um slot persistente.

    ``pos`` persiste enquanto o slot estiver dentro do timeout (mesmo sem
    deteção neste frame) e serve de ancora para o gate de salto. ``last_id``
    guarda o ultimo track id atribuido, sobrevivendo a invalidacoes, para
    contar trocas de identidade.
    """

    key: str
    pos: tuple[float, float] | None = None
    track_id: int | None = None
    last_seen: int = -1
    last_id: int | None = None


@dataclass(frozen=True)
class TeamState:
    side: str
    slots: tuple[Slot, ...]
    id_to_slot: dict[int, str] = field(default_factory=dict)
    switches: dict[str, int] = field(default_factory=dict)


@dataclass
class FrameDiagnostics:
    labeled: int = 0
    half_court_rejected: int = 0
    gate_rejected_known: int = 0
    timeout_invalidated: int = 0
    gate_invalidated: int = 0
    initialized: int = 0
    reassigned: int = 0
    ghosts_ignored: int = 0

    def as_dict(self) -> dict:
        return {
            "labeled": self.labeled,
            "half_court_rejected": self.half_court_rejected,
            "gate_rejected_known": self.gate_rejected_known,
            "timeout_invalidated": self.timeout_invalidated,
            "gate_invalidated": self.gate_invalidated,
            "initialized": self.initialized,
            "reassigned": self.reassigned,
            "ghosts_ignored": self.ghosts_ignored,
        }


@dataclass(frozen=True)
class AssignmentResult:
    state: TeamState
    active: dict[str, tuple[float, float]]
    track_ids: dict[str, int]
    invalidated: frozenset[str]
    diagnostics: FrameDiagnostics


# ---------------------------------------------------------------------------
# API publica
# ---------------------------------------------------------------------------


def build_team_state(side: str) -> TeamState:
    keys = SIDE_SLOTS[side]
    return TeamState(
        side=side,
        slots=tuple(Slot(key=key) for key in keys),
        id_to_slot={},
        switches={key: 0 for key in keys},
    )


def assign_slots(
    state: TeamState,
    detections: list[Detection],
    frame_idx: int,
    cfg: PipelineConfig,
) -> AssignmentResult:
    """Atribui as deteções de uma camara aos seus dois slots persistentes."""
    diag = FrameDiagnostics(labeled=len(detections))
    slots: list[Slot] = list(state.slots)
    id_to_slot: dict[int, str] = dict(state.id_to_slot)
    switches: dict[str, int] = dict(state.switches)
    invalidated: set[str] = set()
    active: dict[str, tuple[float, float]] = {}
    used_ids: set[int] = set()

    # ------------------------------------------------------------------
    # Fase 0 - filtro de meio-campo
    # ------------------------------------------------------------------
    dets: list[Detection] = []
    for det in detections:
        if not (isfinite(det.x) and isfinite(det.y)):
            diag.half_court_rejected += 1
            continue
        if not _passes_half_court(det, state.side, cfg):
            diag.half_court_rejected += 1
            continue
        dets.append(det)

    # ------------------------------------------------------------------
    # Fase 1 - timeout dos slots
    # ------------------------------------------------------------------
    for index, slot in enumerate(slots):
        if slot.pos is None:
            continue
        if frame_idx - slot.last_seen <= cfg.slot_timeout_frames:
            continue
        if slot.track_id is not None:
            id_to_slot.pop(slot.track_id, None)
        slots[index] = Slot(key=slot.key, last_id=slot.last_id)
        invalidated.add(slot.key)
        diag.timeout_invalidated += 1

    # ------------------------------------------------------------------
    # Fase 2 - IDs ja mapeados (com gate)
    # ------------------------------------------------------------------
    det_by_id = {det.track_id: det for det in dets}
    for index, slot in enumerate(slots):
        if slot.track_id is None:
            continue
        det = det_by_id.get(slot.track_id)
        if det is None:
            # Jogador nao detetado neste frame: mantem a ancora ate ao timeout.
            continue
        if slot.pos is None:  # defensivo: nao deveria acontecer
            id_to_slot.pop(slot.track_id, None)
            slots[index] = Slot(key=slot.key, last_id=slot.last_id)
            invalidated.add(slot.key)
            diag.gate_invalidated += 1
            continue

        distance = hypot(det.x - slot.pos[0], det.y - slot.pos[1])
        if distance <= cfg.max_jump_m:
            slots[index] = replace(
                slot,
                pos=(det.x, det.y),
                last_seen=frame_idx,
                last_id=det.track_id,
            )
            active[slot.key] = (det.x, det.y)
            used_ids.add(det.track_id)
        else:
            # Salto fisicamente implausivel: perde o mapeamento, mas conserva
            # a ultima posicao como ancora para o gate da reatribuicao.
            id_to_slot.pop(slot.track_id, None)
            slots[index] = replace(slot, track_id=None)
            invalidated.add(slot.key)
            diag.gate_rejected_known += 1
            diag.gate_invalidated += 1

    # ------------------------------------------------------------------
    # Fase 3 - inicializacao a frio (precisa do par)
    # ------------------------------------------------------------------
    remaining = [det for det in dets if det.track_id not in used_ids]
    cold_start = not active and all(slot.pos is None for slot in slots)
    if cold_start and len(remaining) >= 2:
        pair = _choose_initial_pair(remaining, state.side, cfg)
        pair = sorted(pair, key=lambda det: (det.x, det.track_id))
        for index, det in enumerate(pair):
            _apply_assignment(
                slots, index, det, frame_idx, id_to_slot, switches, active
            )
            used_ids.add(det.track_id)
            diag.initialized += 1
        remaining = [det for det in remaining if det.track_id not in used_ids]

    # ------------------------------------------------------------------
    # Fase 4 - preenchimento de slots livres
    # ------------------------------------------------------------------
    free = [slot for slot in slots if slot.track_id is None]
    if not cold_start and free and remaining:
        subset, chosen = _select_assignment(free, remaining, state.side, cfg)
        if subset is not None:
            for slot, det in zip(subset, chosen):
                index = slots.index(slot)
                _apply_assignment(
                    slots, index, det, frame_idx, id_to_slot, switches, active
                )
                used_ids.add(det.track_id)
                diag.reassigned += 1

    # ------------------------------------------------------------------
    # Fecho
    # ------------------------------------------------------------------
    diag.ghosts_ignored = len(dets) - len(used_ids)
    track_ids = {
        slot.key: slot.track_id for slot in slots if slot.key in active
    }

    return AssignmentResult(
        state=replace(
            state,
            slots=tuple(slots),
            id_to_slot=id_to_slot,
            switches=switches,
        ),
        active=active,
        track_ids=track_ids,
        invalidated=frozenset(invalidated),
        diagnostics=diag,
    )


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------


def _passes_half_court(
    det: Detection, side: str, cfg: PipelineConfig
) -> bool:
    operator, limit = cfg.half_court_limit(side)
    if operator == "<=":
        return det.y <= limit
    return det.y >= limit


def _choose_initial_pair(
    detections: list[Detection],
    side: str,
    cfg: PipelineConfig,
) -> list[Detection]:
    """Escolhe o par da equipa quando ha 3+ detecoes no meio-campo."""
    if len(detections) == 2:
        return list(detections)
    ref_x, ref_y = cfg.team_reference(side)
    best = min(
        combinations(detections, 2),
        key=lambda pair: (
            sum(hypot(det.x - ref_x, det.y - ref_y) for det in pair),
            tuple(det.track_id for det in pair),
        ),
    )
    return list(best)


def _assignment_cost(
    slot: Slot,
    det: Detection,
    side: str,
    cfg: PipelineConfig,
) -> float | None:
    """Custo de emparelhar ``det`` com ``slot``; ``None`` se violar o gate."""
    if slot.pos is None:
        # Slot frio (sem ancora): cost minimo por distancia a referencia da
        # equipa, o que evita escolher um adversario junto a rede.
        ref_x, ref_y = cfg.team_reference(side)
        return hypot(det.x - ref_x, det.y - ref_y)
    distance = hypot(det.x - slot.pos[0], det.y - slot.pos[1])
    if distance > cfg.max_jump_m:
        return None
    return distance


def _select_assignment(
    free_slots: list[Slot],
    detections: list[Detection],
    side: str,
    cfg: PipelineConfig,
) -> tuple[tuple[Slot, ...] | None, tuple[Detection, ...]]:
    """Enumeracao otima de todas as combinacoes slot<->detecao.

    Ha no maximo 2 slots e poucas deteções por frame, pelo que a enumeracao
    exaustiva (``permutations``) e barata e garante o custo global minimo.
    """
    size = min(len(free_slots), len(detections))
    best_key: tuple | None = None
    best_subset: tuple[Slot, ...] | None = None
    best_chosen: tuple[Detection, ...] = ()

    # Prioriza o maior numero de emparelhamentos viaveis; dentro desse
    # tamanho, minimiza o custo total. Assim um fantasma sem par valido nao
    # impede a atribuicao da outra deteção.
    for size in range(size, 0, -1):
        for subset in combinations(free_slots, size):
            for chosen in permutations(detections, size):
                total = 0.0
                feasible = True
                for slot, det in zip(subset, chosen):
                    cost = _assignment_cost(slot, det, side, cfg)
                    if cost is None:
                        feasible = False
                        break
                    total += cost
                if not feasible:
                    continue
                key = (
                    round(total, 9),
                    tuple(det.track_id for det in chosen),
                    tuple(slot.key for slot in subset),
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_subset = subset
                    best_chosen = tuple(chosen)
        if best_subset is not None:
            break

    if best_subset is None:
        return None, ()
    return best_subset, best_chosen


def _apply_assignment(
    slots: list[Slot],
    index: int,
    det: Detection,
    frame_idx: int,
    id_to_slot: dict[int, str],
    switches: dict[str, int],
    active: dict[str, tuple[float, float]],
) -> None:
    slot = slots[index]
    if slot.track_id is not None and slot.track_id != det.track_id:
        id_to_slot.pop(slot.track_id, None)
    if slot.last_id is not None and slot.last_id != det.track_id:
        switches[slot.key] = switches.get(slot.key, 0) + 1
    id_to_slot[det.track_id] = slot.key
    slots[index] = replace(
        slot,
        pos=(det.x, det.y),
        track_id=det.track_id,
        last_seen=frame_idx,
        last_id=det.track_id,
    )
    active[slot.key] = (det.x, det.y)
