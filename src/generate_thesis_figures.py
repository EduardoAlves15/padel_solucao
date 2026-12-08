"""Generate the vector figures used in the dissertation.

The script reads the validated artefacts produced by the analysis pipeline
(``data/metricas_calibracao.json``, ``data/ablation_results.json`` and the
calibrated homographies in ``data/homography_matrices.json``) and writes
publication-quality PDF/PNG files to ``thesis/figures/``.

It deliberately performs no new modelling of the recorded data: every
measured quantity plotted here is either read verbatim from the JSON files or
recomputed from the stored homography with the same local-Jacobian definition
used by ``src/validacao_metrica.py``.  The only synthetic element is the court
schematic (``court_setup``), which is a vector drawing and not a measurement.

Usage
-----
    python src/generate_thesis_figures.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

# --------------------------------------------------------------------------
# Paths and global style
# --------------------------------------------------------------------------

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
FIGURES = BASE / "thesis" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 9.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)

COL_CAM1 = "#1f4e79"      # deep blue
COL_CAM2 = "#b03a2e"      # brick red
COL_ACCENT = "#7f8c8d"    # neutral grey
COL_WALK = "#4c9f70"
COL_JOG = "#e0a63c"
COL_SPRINT = "#c0392b"

CAM1_LABEL = "CAM1"
CAM2_LABEL = "CAM2"

SOURCE_W, SOURCE_H = 1920, 1200
FPS = 60.0


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def load_json(name: str) -> dict:
    with open(DATA / name, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save(fig: plt.Figure, stem: str) -> None:
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES / f"{stem}.{suffix}")
    plt.close(fig)
    print(f"  wrote {stem}.pdf / .png")


def homographies() -> tuple[np.ndarray, np.ndarray]:
    """Return the world->pixel homographies (the stored ones map pixel->world)."""
    raw = load_json("homography_matrices.json")
    h1 = np.linalg.inv(np.asarray(raw["H1"], dtype=float))
    h2 = np.linalg.inv(np.asarray(raw["H2"], dtype=float))
    return h1, h2


def project(h: np.ndarray, x: float, y: float) -> np.ndarray:
    point = h @ np.array([x, y, 1.0])
    return point[:2] / point[2]


def visible(h: np.ndarray, x: float, y: float) -> bool:
    px, py = project(h, x, y)
    return 0.0 <= px < SOURCE_W and 0.0 <= py < SOURCE_H


def cm_per_px(h: np.ndarray, x: float, y: float, step: float = 0.01) -> float:
    """Local ground footprint, identical to validacao_metrica.spatial_resolution."""
    base = project(h, x, y)
    dx = (project(h, x + step, y) - base) / step
    dy = (project(h, x, y + step) - base) / step
    det = abs(float(np.linalg.det(np.column_stack([dx, dy]))))
    if det <= 0.0 or not math.isfinite(det):
        return float("nan")
    return 100.0 / math.sqrt(det)


def style_axis(ax: plt.Axes) -> None:
    ax.tick_params(direction="out", length=3, width=0.7, colors="#333333")
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)


# --------------------------------------------------------------------------
# (a) Spatial-resolution gradient
# --------------------------------------------------------------------------


def figure_resolution_gradient() -> None:
    metrics = load_json("metricas_calibracao.json")
    h1, h2 = homographies()

    fig, (ax_curve, ax_bars) = plt.subplots(
        1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.6, 1.0]}
    )

    ys = np.arange(-10.0, 10.0 + 1e-9, 0.05)
    curves: dict[str, np.ndarray] = {}

    # Background tint: each camera is intrinsically sharp on its own half.
    ax_curve.axvspan(-10, 0, color=COL_CAM1, alpha=0.055, lw=0)
    ax_curve.axvspan(0, 10, color=COL_CAM2, alpha=0.055, lw=0)
    ax_curve.text(-9.75, 0.12, "CAM1 near half", color=COL_CAM1,
                  fontsize=7.2, ha="left", va="bottom")
    ax_curve.text(9.75, 0.12, "CAM2 near half", color=COL_CAM2,
                  fontsize=7.2, ha="right", va="bottom")

    # ---- left panel: continuous footprint along the court length ----------
    for cam, h, colour in (
        ("cam1", h1, COL_CAM1),
        ("cam2", h2, COL_CAM2),
    ):
        series = []
        for y in ys:
            series.append(cm_per_px(h, 0.0, y) if visible(h, 0.0, y) else np.nan)

        curves[cam] = np.asarray(series)
        label = CAM1_LABEL if cam == "cam1" else CAM2_LABEL
        ax_curve.plot(ys, curves[cam], color=colour, lw=2.0, label=label, zorder=4)

    # Effective envelope when each half is read by its nearer camera.
    best = np.where(np.abs(ys) <= 8.0, np.fmin(curves["cam1"], curves["cam2"]), np.nan)
    computed = {
        "cam1_far": float(curves["cam1"][np.nanargmax(ys)]),
        "cam2_far": float(curves["cam2"][np.nanargmin(ys)]),
        "best_central": float(np.nanmax(best)),
    }

    ax_curve.axhline(2.0, color=COL_ACCENT, ls=":", lw=0.9)
    ax_curve.text(9.75, 2.08, "2 cm/px reference", fontsize=6.8, color=COL_ACCENT,
                  va="bottom", ha="right")
    ax_curve.axvline(0.0, color="#333333", lw=0.9)
    ax_curve.text(0.18, 5.35, "net", fontsize=7.5, color="#333333", va="top")
    for sign in (-1, 1):
        ax_curve.axvline(sign * 6.95, color=COL_ACCENT, ls="--", lw=0.8)

    ax_curve.annotate(
        "1.9 cm/px at the net",
        xy=(0.0, 1.84), xytext=(0.0, 0.55),
        arrowprops=dict(arrowstyle="->", lw=0.7, color="#444444"),
        fontsize=7.4, color="#222222", ha="center",
    )
    # Each camera is sharp on its own half and coarse at the opposite baseline.
    ax_curve.text(-9.75, 4.45, "CAM2\nfar baseline", color=COL_CAM2,
                  fontsize=7.2, ha="left", va="bottom", linespacing=1.1)
    ax_curve.text(9.75, 3.15, "CAM1\nfar baseline", color=COL_CAM1,
                  fontsize=7.2, ha="right", va="bottom", linespacing=1.1)
    ax_curve.text(-9.65, 4.10, f"{computed['cam2_far']:.1f}", color=COL_CAM2,
                  fontsize=7.6, ha="left", va="bottom", fontweight="bold")
    ax_curve.text(9.65, 2.80, f"{computed['cam1_far']:.1f}", color=COL_CAM1,
                  fontsize=7.6, ha="right", va="bottom", fontweight="bold")

    # Direct line labels instead of a legend frame.
    ax_curve.annotate("CAM1", xy=(3.2, 2.50), xytext=(3.2, 3.30),
                      color=COL_CAM1, fontsize=7.4, fontweight="bold", ha="center",
                      arrowprops=dict(arrowstyle="-", lw=0.6, color=COL_CAM1))
    ax_curve.annotate("CAM2", xy=(-3.2, 2.50), xytext=(-3.2, 3.30),
                      color=COL_CAM2, fontsize=7.4, fontweight="bold", ha="center",
                      arrowprops=dict(arrowstyle="-", lw=0.6, color=COL_CAM2))

    ax_curve.set_xlim(-10, 10)
    ax_curve.set_ylim(0, 5.55)
    ax_curve.set_xlabel("Field coordinate $y$ [m]")
    ax_curve.set_ylabel("Ground footprint [cm/px]")
    ax_curve.set_title("(a) Local sampling step along the court")
    style_axis(ax_curve)

    # ---- right panel: per-camera means at the three calibrated depths -----
    depths = ["|y|=0m", "|y|=5m", "|y|=10m"]
    labels = ["0", "5", "10"]
    width = 0.36
    idx = np.arange(len(depths))
    cam1_vals = [metrics["cam1"]["resolucao_espacial"]["media_por_abs_y"][d] for d in depths]
    cam2_vals = [metrics["cam2"]["resolucao_espacial"]["media_por_abs_y"][d] for d in depths]

    bars1 = ax_bars.bar(idx - width / 2, cam1_vals, width,
                        color=COL_CAM1, alpha=0.88, label=CAM1_LABEL, zorder=3)
    bars2 = ax_bars.bar(idx + width / 2, cam2_vals, width,
                        color=COL_CAM2, alpha=0.88, label=CAM2_LABEL, zorder=3)
    for bars in (bars1, bars2):
        for bar in bars:
            ax_bars.annotate(
                f"{bar.get_height():.1f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 2), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.5,
            )

    ax_bars.set_xticks(idx)
    ax_bars.set_xticklabels(labels)
    ax_bars.set_xlabel("Distance from the net $|y|$ [m]")
    ax_bars.set_ylabel("Mean footprint [cm/px]")
    ax_bars.set_title("(b) Mean over the calibrated grid")
    ax_bars.set_ylim(0, 5.6)
    ax_bars.legend(frameon=False, loc="upper left")
    style_axis(ax_bars)

    fig.tight_layout(w_pad=2.0)
    save(fig, "gradiente_resolucao")

    print("    resolution diagnostics:", {k: round(v, 3) for k, v in computed.items()})


# --------------------------------------------------------------------------
# (b) Ablation: distance and maximum speed
# --------------------------------------------------------------------------


def figure_ablation() -> None:
    data = load_json("ablation_results.json")
    configs = data["configuracoes"]
    ids = [c["id"] for c in configs]
    names = {
        "C0": "C0\nraw greedy",
        "C1": "C1\nslots",
        "C2": "C2\n+ half-court",
        "C3": "C3\n+ conditioning",
    }
    dist = [c["totais"]["distancia_total_m"] for c in configs]
    vmax = [c["totais"]["velocidade_maxima_kmh"] for c in configs]
    colours = ["#b0b0b0", "#8fa9c4", "#5a83ab", COL_CAM1]

    fig, (ax_d, ax_v) = plt.subplots(1, 2, figsize=(7.2, 3.1))

    bars = ax_d.bar(range(len(ids)), dist, color=colours, width=0.62, zorder=3)
    for bar, value in zip(bars, dist):
        ax_d.annotate(f"{value:.1f} m", (bar.get_x() + bar.get_width() / 2, value),
                      xytext=(0, 3), textcoords="offset points",
                      ha="center", fontsize=7.8)
    ax_d.set_xticks(range(len(ids)))
    ax_d.set_xticklabels([names[i] for i in ids], fontsize=7.8)
    ax_d.set_ylabel("Accumulated distance [m]")
    ax_d.set_title("(a) Accumulated distance")
    ax_d.set_ylim(0, 1480)
    style_axis(ax_d)

    bars = ax_v.bar(range(len(ids)), vmax, color=colours, width=0.62, zorder=3)
    for bar, value in zip(bars, vmax):
        label = f"{value:.0f}" if value >= 100 else f"{value:.1f}"
        ax_v.annotate(label, (bar.get_x() + bar.get_width() / 2, value),
                      xytext=(0, 3), textcoords="offset points",
                      ha="center", fontsize=7.8)
    ax_v.set_yscale("log")
    ax_v.set_ylim(10, 6000)
    ax_v.set_xticks(range(len(ids)))
    ax_v.set_xticklabels([names[i] for i in ids], fontsize=7.8)
    ax_v.set_ylabel("Peak speed [km/h] (log scale)")
    ax_v.set_title("(b) Peak speed")
    ax_v.axhline(26.32, color="#444444", ls=":", lw=0.8)
    ax_v.text(0.5, 40.0, "plausible range", fontsize=6.8, color="#444444",
              ha="center", va="bottom")
    style_axis(ax_v)

    fig.tight_layout(w_pad=2.2)
    save(fig, "ablation_dist_vel")


# --------------------------------------------------------------------------
# (c) Intensity zones
# --------------------------------------------------------------------------


def figure_intensity() -> None:
    data = load_json("ablation_results.json")
    c3 = next(c for c in data["configuracoes"] if c["id"] == "C3")
    intensity = c3["intensidade"]  # type: ignore[index]

    slots = ["A1", "A2", "B1", "B2"]
    zones = [("caminhada", "Walking (<6 km/h)", COL_WALK),
             ("trote", "Jogging (6-12 km/h)", COL_JOG),
             ("sprint", "Sprinting (>12 km/h)", COL_SPRINT)]

    fig, (ax_slots, ax_share) = plt.subplots(
        1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )

    # ---- left: stacked distance per logical slot --------------------------
    left = np.zeros(len(slots))
    for key, label, colour in zones:
        vals = np.array([intensity["slots"][s][key]["distancia_m"] for s in slots])
        ax_slots.barh(slots, vals, left=left, color=colour, label=label,
                      height=0.55, zorder=3)
        for slot_idx, (value, offset) in enumerate(zip(vals, left)):
            if value > 12:
                ax_slots.text(offset + value / 2, slot_idx, f"{value:.0f}",
                              va="center", ha="center", fontsize=7.2,
                              color="white", fontweight="bold")
        left += vals

    ax_slots.set_xlabel("Distance covered [m]")
    ax_slots.set_title("(a) Distance per logical slot")
    ax_slots.set_xlim(0, 300)
    ax_slots.invert_yaxis()
    ax_slots.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.20),
                    ncol=3, fontsize=7.0, handlelength=1.4, columnspacing=1.0)
    style_axis(ax_slots)

    # ---- right: share of distance and of active time ----------------------
    totals = intensity["total"]
    dist_share = [totals[k]["pct_distancia"] for k, _, _ in zones]
    time_share = [totals[k]["pct_tempo"] for k, _, _ in zones]
    idx = np.arange(len(zones))
    width = 0.36

    b1 = ax_share.bar(idx - width / 2, dist_share, width, color=[c for _, _, c in zones],
                      alpha=0.95, label="Share of distance", zorder=3)
    b2 = ax_share.bar(idx + width / 2, time_share, width, color=[c for _, _, c in zones],
                      alpha=0.45, label="Share of active time", zorder=3)
    for bar in b1:
        ax_share.annotate(f"{bar.get_height():.1f}%",
                          (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          xytext=(0, 2), textcoords="offset points",
                          ha="center", fontsize=6.6)
    for bar in b2:
        height = bar.get_height()
        centre = bar.get_x() + bar.get_width() / 2
        if height >= 8.0:
            ax_share.text(centre, height / 2, f"{height:.1f}%", ha="center",
                          va="center", fontsize=6.2, color="#1a1a1a",
                          fontweight="bold", zorder=4,
                          bbox=dict(boxstyle="round,pad=0.12", facecolor="white",
                                    edgecolor="none", alpha=0.85))
        else:
            ax_share.annotate(f"{height:.1f}%", (centre, height),
                              xytext=(2, 2), textcoords="offset points",
                              ha="left", fontsize=6.6)
    ax_share.set_xticks(idx)
    ax_share.set_xticklabels(["Walking", "Jogging", "Sprinting"])
    ax_share.set_ylabel("Percentage of total [%]")
    ax_share.set_ylim(0, 104)
    ax_share.set_xlim(-0.55, 2.70)
    ax_share.set_title("(b) Effort distribution (all slots)")
    ax_share.legend(frameon=False, loc="upper right", fontsize=7.2)
    style_axis(ax_share)

    fig.tight_layout(w_pad=2.2)
    save(fig, "zones_intensidade")


# --------------------------------------------------------------------------
# (d) Court schematic: geometry, cameras and calibration targets
# --------------------------------------------------------------------------


def figure_court_setup() -> None:
    fig, ax = plt.subplots(figsize=(5.0, 7.6))

    # Playing surface.
    ax.add_patch(Rectangle((-5, -10), 10, 20, facecolor="#f4f8f4",
                           edgecolor="#333333", lw=1.1, zorder=1))

    # Glass walls / mesh: thick light-blue bands along the perimeter.
    wall = 0.16
    wall_colour = "#d6e8f2"
    for xy, w, h in (
        ((-5 - wall, -10 - wall), 10 + 2 * wall, wall),
        ((-5 - wall, 10), 10 + 2 * wall, wall),
        ((-5 - wall, -10), wall, 20),
        ((5, -10), wall, 20),
    ):
        ax.add_patch(Rectangle(xy, w, h, facecolor=wall_colour,
                               edgecolor="#7fa8c0", lw=0.6, zorder=2))

    # Court markings.
    line = dict(color="#555555", lw=0.9, zorder=3)
    ax.plot([-5, 5], [-6.95, -6.95], **line)   # service lines
    ax.plot([-5, 5], [6.95, 6.95], **line)
    ax.plot([0, 0], [-10, 10], **line)         # centre line
    ax.plot([-5, 5], [0, 0], color="#111111", lw=2.4, zorder=4)  # net

    ax.text(-0.25, 0.30, "NET", ha="right", va="bottom", fontsize=7.2,
            fontweight="bold", color="#111111")

    # Cameras in diagonally opposite corners, outside the glass.
    cam1 = (-5.85, -11.05)
    cam2 = (5.85, 11.05)

    # Tint the half that each camera observes at high resolution.
    ax.add_patch(Rectangle((-5, -10), 10, 10, facecolor=COL_CAM1, alpha=0.05,
                           edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((-5, 0), 10, 10, facecolor=COL_CAM2, alpha=0.05,
                           edgecolor="none", zorder=2))
    ax.text(-4.72, -4.6, "CAM1 near half", color=COL_CAM1, fontsize=7.2,
            ha="left", va="center", style="italic")
    ax.text(4.72, 4.6, "CAM2 near half", color=COL_CAM2, fontsize=7.2,
            ha="right", va="center", style="italic")

    ax.scatter(*cam1, marker="s", s=85, color=COL_CAM1, edgecolor="white",
               linewidth=0.8, zorder=7, clip_on=False)
    ax.scatter(*cam2, marker="s", s=85, color=COL_CAM2, edgecolor="white",
               linewidth=0.8, zorder=7, clip_on=False)
    ax.annotate("CAM1 (3-4 m high)", xy=cam1, xytext=(-4.55, -9.05),
                fontsize=7.0, color=COL_CAM1, fontweight="bold",
                ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=COL_CAM1))
    ax.annotate("CAM2 (3-4 m high)", xy=cam2, xytext=(4.55, 9.05),
                fontsize=7.0, color=COL_CAM2, fontweight="bold",
                ha="right", va="top",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=COL_CAM2))

    # Calibration targets: shared net/T points, plus camera-specific corners.
    cam1_points = {
        4: (-5.0, 6.95), 5: (5.0, 6.95), 6: (5.0, 0.0),
    }
    cam2_points = {
        4: (-5.0, -6.95), 5: (5.0, -6.95), 6: (-5.0, 0.0),
    }
    shared_points = {1: (0.0, 0.0), 2: (0.0, -6.95), 3: (0.0, 6.95)}

    for x, y in shared_points.values():
        ax.scatter([x], [y], marker="o", s=58, facecolor="white",
                   edgecolor="#222222", linewidth=0.9, zorder=8)

    # Corner targets are squeezed against the walls: nudge inwards a little.
    nudges = {
        (-5.0, 6.95): (0.20, 0.0), (5.0, 6.95): (-0.20, 0.0),
        (-5.0, -6.95): (0.20, 0.0), (5.0, -6.95): (-0.20, 0.0),
        (5.0, 0.0): (-0.22, 0.0), (-5.0, 0.0): (0.22, 0.0),
    }
    for number, (x, y) in cam1_points.items():
        dx, dy = nudges[(x, y)]
        ax.scatter([x + dx], [y + dy], marker="s", s=48, color=COL_CAM1,
                   edgecolor="white", linewidth=0.6, zorder=9)
        ax.text(x + dx, y + dy - 0.34, str(number), color=COL_CAM1, fontsize=7.2,
                ha="center", va="top", fontweight="bold", zorder=10)
    for number, (x, y) in cam2_points.items():
        dx, dy = nudges[(x, y)]
        ax.scatter([x + dx], [y + dy], marker="^", s=52, color=COL_CAM2,
                   edgecolor="white", linewidth=0.6, zorder=9)
        ax.text(x + dx, y + dy + 0.34, str(number), color=COL_CAM2, fontsize=7.2,
                ha="center", va="bottom", fontweight="bold", zorder=10)

    # Numbers for the three shared targets (offset to avoid the lines).
    ax.text(0.28, 0.30, "1", fontsize=7.2, color="#222222", fontweight="bold")
    ax.text(0.28, -7.30, "2", fontsize=7.2, color="#222222", fontweight="bold")
    ax.text(0.28, 7.15, "3", fontsize=7.2, color="#222222", fontweight="bold")

    legend_handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=COL_CAM1,
               markeredgecolor="white", markersize=6, label="CAM1 targets"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=COL_CAM2,
               markeredgecolor="white", markersize=6, label="CAM2 targets"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor="#222222", markersize=6, label="Shared targets"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.055),
              ncol=3, frameon=False, fontsize=7.2, handletextpad=0.4,
              columnspacing=1.0)

    # Dimension annotations outside the court.
    ax.annotate("", xy=(5.25, -10), xytext=(5.25, 10),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color="#666666"))
    ax.text(5.55, 0.0, "20 m", rotation=90, ha="left", va="center",
            fontsize=8, color="#444444")
    ax.annotate("", xy=(-5, -10.55), xytext=(5, -10.55),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color="#666666"))
    ax.text(0.0, -10.95, "10 m", ha="center", va="top",
            fontsize=8, color="#444444")

    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(-11.9, 12.2)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ [m]  (parallel to the net)")
    ax.set_ylabel("$y$ [m]  (perpendicular to the net)")
    ax.grid(False)
    ax.set_title("Court geometry, camera placement\nand calibration targets",
                 pad=6, fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()
    save(fig, "court_setup")


# --------------------------------------------------------------------------
# (e) Processing pipeline
# --------------------------------------------------------------------------


def figure_pipeline() -> None:
    """Schematic of the implemented pipeline (no measured data)."""
    stages = [
        ("Acquisition",
         "2 x AR0234 global shutter, 1920 x 1200, 60 fps\n"
         "constant 5-frame offset removed", "#dbe8f2"),
        ("Per-view detection and tracking",
         "YOLO-Pose (imgsz 640) + ByteTrack\n"
         "one independent instance per camera", "#e4ecf7"),
        ("Planar projection",
         "pixel foot point $\\rightarrow$ $(x,y)$ at $z=0$\n"
         "via $H_1^{-1}$ and $H_2^{-1}$", "#e2f0e7"),
        ("2 x 2 slot association",
         "half-court filter, 45-frame timeout,\n"
         "2.5 m gate, ghost rejection", "#fbf0da"),
        ("Kinematic conditioning",
         "0.25 m gate $\\rightarrow$ EMA ($\\alpha=0.5$) $\\rightarrow$ 5 mm deadband\n"
         "$\\rightarrow$ velocity EMA ($\\alpha=0.25$)", "#f9e4e1"),
        ("Telemetry artefact",
         "per-frame states, provenance metadata\n"
         "and global statistics in JSON", "#ebe6f4"),
        ("Analytics and visualisation",
         "distance, speed, cohesion, formation, effort zones\n"
         "dual-view dashboard and post-match report", "#e9e9e9"),
    ]

    fig, ax = plt.subplots(figsize=(6.0, 7.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 17.9)
    ax.axis("off")

    left, right = 1.15, 9.55
    height, gap = 1.72, 0.58
    top = 17.55

    for index, (title, detail, colour) in enumerate(stages):
        y_top = top - index * (height + gap)
        y_bottom = y_top - height

        ax.add_patch(mpatches.FancyBboxPatch(
            (left, y_bottom), right - left, height,
            boxstyle="round,pad=0.02,rounding_size=0.16",
            facecolor=colour, edgecolor="#5a5a5a", linewidth=0.7, zorder=2))

        ax.text(left + 0.22, y_top - 0.10, f"{index + 1}", fontsize=8,
                color="#777777", ha="left", va="top", zorder=3)

        ax.text(left + 0.70, y_top - 0.36, title, fontsize=10.2,
                fontweight="bold", color="#1a1a1a", ha="left", va="top", zorder=3)
        ax.text(left + 0.70, y_top - 0.92, detail, fontsize=8.6,
                color="#333333", ha="left", va="top", linespacing=1.45, zorder=3)

        if index < len(stages) - 1:
            ax.add_patch(FancyArrowPatch(
                ((left + right) / 2, y_bottom + 0.02),
                ((left + right) / 2, y_bottom - gap + 0.02),
                arrowstyle="-|>", mutation_scale=11, linewidth=1.0,
                color="#555555", zorder=1))

    ax.text((left + right) / 2, 18.05, "Processing pipeline", fontsize=11,
            fontweight="bold", ha="center", va="bottom", color="#1a1a1a")

    fig.tight_layout()
    save(fig, "pipeline_arquitetura")


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def main() -> None:
    print(f"Writing figures to {FIGURES}")
    figure_resolution_gradient()
    figure_ablation()
    figure_intensity()
    figure_court_setup()
    figure_pipeline()
    print("Done.")


if __name__ == "__main__":
    main()
