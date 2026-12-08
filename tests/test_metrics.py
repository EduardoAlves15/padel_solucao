"""Testes das metricas (gate, deadband, coesao) com dados sinteticos."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from padel_core.config import PipelineConfig
from padel_core.metrics import MetricsEngine

CFG = PipelineConfig()


class MetricsTests(unittest.TestCase):
    def test_gate_rejects_teleport(self) -> None:
        metrics = MetricsEngine(CFG)
        metrics.update({"A1": (0.0, -8.0)}, set(), 0)
        metrics.update({"A1": (0.01, -8.0)}, set(), 1)
        before = metrics.players["A1"].dist_m
        metrics.update({"A1": (0.0, -5.0)}, set(), 2)  # 3 m num frame
        player = metrics.players["A1"]
        self.assertEqual(player.gate_rejections, 1)
        self.assertAlmostEqual(player.dist_m, before, places=9)

    def test_deadband_suppresses_jitter(self) -> None:
        metrics = MetricsEngine(CFG)
        metrics.update({"A1": (0.0, -8.0)}, set(), 0)
        for index in range(1, 30):
            jitter = 0.001 if index % 2 else -0.001
            metrics.update({"A1": (jitter, -8.0)}, set(), index)
        self.assertLess(metrics.players["A1"].dist_m, 0.01)

    def test_walking_distance_is_positive(self) -> None:
        metrics = MetricsEngine(CFG)
        for index in range(20):
            metrics.update({"A1": (0.02 * index, -8.0)}, set(), index)
        player = metrics.players["A1"]
        self.assertGreater(player.dist_m, 0.15)
        self.assertGreater(player.vel_max, 1.0)
        self.assertLess(player.vel_max, 6.0)

    def test_cohesion_nan_when_player_missing(self) -> None:
        metrics = MetricsEngine(CFG)
        current = metrics.update({"A1": (0.0, -8.0)}, set(), 0)
        team = metrics.team_frame(current)
        self.assertTrue(math.isnan(team["A"]["cohesion"]))
        self.assertIsNone(team["A"]["formation"])
        self.assertTrue(math.isnan(team["B"]["cohesion"]))

    def test_cohesion_and_formation_when_both_present(self) -> None:
        metrics = MetricsEngine(CFG)
        current = metrics.update(
            {"A1": (-1.0, -8.0), "A2": (1.0, -8.0)}, set(), 0
        )
        team = metrics.team_frame(current)
        self.assertAlmostEqual(team["A"]["cohesion"], 2.0, places=6)
        self.assertEqual(team["A"]["formation"], "defesa")

    def test_recovery_after_gate_rejection_does_not_spike(self) -> None:
        metrics = MetricsEngine(CFG)
        metrics.update({"A1": (0.0, -8.0)}, set(), 0)
        metrics.update({"A1": (0.01, -8.0)}, set(), 1)
        before = metrics.players["A1"].dist_m
        metrics.update({"A1": (0.30, -8.0)}, set(), 2)  # rejeitado
        vel_after_reject = metrics.players["A1"].vel_ema
        metrics.update({"A1": (0.32, -8.0)}, set(), 3)  # recuperacao do EMA
        player = metrics.players["A1"]
        # O salto de recuperacao nao pode ser contabilizado como movimento.
        self.assertAlmostEqual(player.dist_m, before, places=9)
        self.assertLessEqual(player.vel_ema, vel_after_reject + 1e-9)
        self.assertLess(player.vel_ema, 10.0)

    def test_intensity_buckets_cover_all_frames_and_distance(self) -> None:
        metrics = MetricsEngine(CFG)
        for index in range(30):
            metrics.update({"A1": (0.002 * index, -8.0)}, set(), index)
        player = metrics.players["A1"]
        frames = sum(band["frames"] for band in player.intensity.values())
        distance = sum(band["dist_m"] for band in player.intensity.values())
        self.assertEqual(frames, player.active_frames)
        self.assertAlmostEqual(distance, player.dist_m, places=9)
        self.assertEqual(
            MetricsEngine._intensity_band(3.0), "caminhada"
        )
        self.assertEqual(MetricsEngine._intensity_band(9.0), "trote")
        self.assertEqual(MetricsEngine._intensity_band(20.0), "sprint")

    def test_invalidation_resets_velocity_continuity(self) -> None:
        metrics = MetricsEngine(CFG)
        for index in range(10):
            metrics.update({"A1": (0.02 * index, -8.0)}, set(), index)
        metrics.update({}, {"A1"}, 10)
        self.assertIsNone(metrics.players["A1"].prev_raw)
        self.assertEqual(metrics.players["A1"].vel_ema, 0.0)
        self.assertEqual(metrics.players["A1"].invalidations, 1)


if __name__ == "__main__":
    unittest.main()
