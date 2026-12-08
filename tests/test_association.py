"""Testes da associacao 2x2 (unittest, sem dependencias externas).

Executar a partir da raiz do repositorio:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from padel_core.association import Detection, assign_slots, build_team_state
from padel_core.config import PipelineConfig

CFG = PipelineConfig()


def det(x: float, y: float, track_id: int) -> Detection:
    return Detection(x=x, y=y, track_id=track_id)


def run_frames(side: str, frames: list[list[Detection]]):
    state = build_team_state(side)
    results = []
    for index, detections in enumerate(frames):
        result = assign_slots(state, detections, index, CFG)
        state = result.state
        results.append(result)
    return results, state


class AssociationTests(unittest.TestCase):
    def test_half_court_filter_cam1(self) -> None:
        results, _ = run_frames(
            "cam1",
            [[det(0, -8, 1), det(3, -8, 2), det(0, 2, 3)]],
        )
        self.assertEqual(results[0].diagnostics.half_court_rejected, 1)
        self.assertEqual(set(results[0].active), {"A1", "A2"})

    def test_initial_pair_orders_by_x(self) -> None:
        results, state = run_frames(
            "cam1",
            [[det(3, -7, 1), det(1, -8, 2)]],
        )
        self.assertEqual(results[0].active["A1"], (1.0, -8.0))
        self.assertEqual(results[0].active["A2"], (3.0, -7.0))
        self.assertEqual(state.id_to_slot, {2: "A1", 1: "A2"})

    def test_single_detection_waits_for_pair(self) -> None:
        results, state = run_frames("cam1", [[det(0, -8, 1)]])
        self.assertEqual(results[0].active, {})
        self.assertEqual(results[0].diagnostics.initialized, 0)
        self.assertIsNone(state.slots[0].track_id)

    def test_three_detections_choose_team_pair(self) -> None:
        results, state = run_frames(
            "cam1",
            [[det(0, -8.5, 1), det(3, -8.5, 2), det(0, -0.2, 3)]],
        )
        self.assertEqual(set(results[0].active), {"A1", "A2"})
        self.assertEqual(state.id_to_slot, {1: "A1", 2: "A2"})

    def test_timeout_invalidates_slot(self) -> None:
        frames = [
            [det(0, -8, 1), det(3, -8, 2)],
        ] + [[] for _ in range(CFG.slot_timeout_frames + 2)]
        results, state = run_frames("cam1", frames)
        self.assertIsNone(state.slots[0].pos)
        self.assertIsNone(state.slots[1].pos)
        self.assertEqual(state.id_to_slot, {})
        self.assertTrue(
            any(result.diagnostics.timeout_invalidated >= 1 for result in results)
        )

    def test_gate_rejects_known_id_jump(self) -> None:
        frames = [
            [det(0, -8, 1), det(3, -8, 2)],
            [det(0, -4, 1), det(3, -8, 2)],
        ]
        results, state = run_frames("cam1", frames)
        self.assertEqual(results[1].diagnostics.gate_rejected_known, 1)
        self.assertEqual(set(results[1].active), {"A2"})
        self.assertIsNone(state.slots[0].track_id)
        self.assertNotIn(1, state.id_to_slot)

    def test_reassignment_with_one_detection_and_two_free_slots(self) -> None:
        frames = [
            [det(0, -8, 1), det(3, -8, 2)],
            # Ambos os IDs teleportam: gate invalida os dois slots.
            [det(0, -2, 1), det(3, -2, 2)],
            # Apenas uma deteção nova, perto da ancora do A1.
            [det(-0.2, -7.9, 5), det(3, -2, 2)],
        ]
        results, state = run_frames("cam1", frames)
        self.assertEqual(results[1].active, {})
        self.assertEqual(set(results[2].active), {"A1"})
        self.assertAlmostEqual(results[2].active["A1"][1], -7.9)
        self.assertEqual(state.id_to_slot.get(5), "A1")

    def test_stale_id_cannot_reclaim_slot(self) -> None:
        frames = [
            [det(0, -8, 1), det(3, -8, 2)],
            [det(0, -4, 1), det(3, -8, 2)],  # id 1 viola o gate
            [det(0, -7.5, 3), det(3, -8, 2)],  # id 3 ocupa o A1
            [det(0, -7.5, 3), det(0, -7.4, 1), det(3, -8, 2)],  # id 1 reaparece
        ]
        results, state = run_frames("cam1", frames)
        self.assertEqual(results[3].active.get("A1"), (0.0, -7.5))
        self.assertEqual(state.id_to_slot.get(3), "A1")
        self.assertNotIn(1, state.id_to_slot)

    def test_cam2_half_court_and_mirroring(self) -> None:
        results, _ = run_frames(
            "cam2",
            [[det(0, 8, 10), det(-3, 8, 11), det(0, -2, 12)]],
        )
        self.assertEqual(results[0].diagnostics.half_court_rejected, 1)
        self.assertEqual(set(results[0].active), {"B1", "B2"})


if __name__ == "__main__":
    unittest.main()
