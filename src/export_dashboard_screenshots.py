"""Export the two dashboard pages as screenshots for the dissertation.

The interactive visualiser composes each page as a content canvas (a frame of
the rendered dashboard video, or the Matplotlib post-match report) followed by
a 30-pixel help bar.  This script rebuilds exactly those two canvases from the
delivered artefacts and writes them to ``thesis/figures/`` so that the figures
in the dissertation are reproducible from the repository and not pasted from
an external screenshot tool.

Usage
-----
    python src/export_dashboard_screenshots.py
    python src/export_dashboard_screenshots.py --frame 13000

Inputs
------
``data/dashboard_completo.mp4``   rendered Page 1 (1900 x 400)
``data/telemetria_completa.json`` source of the Page 2 report

Outputs
-------
``thesis/figures/dashboard_live_page1.png``
``thesis/figures/dashboard_report_page2.png``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

from padel_core.config import DASH_MP4, TEL_JSON  # noqa: E402
from padel_core.report import get_report_cached  # noqa: E402

FIGURES = BASE / "thesis" / "figures"
HELP_BAR_HEIGHT = 30


def make_help_bar(width: int, text: str) -> np.ndarray:
    """Black help bar drawn under each page, as in ``new-detecaov2.py``."""
    bar = np.zeros((HELP_BAR_HEIGHT, width, 3), dtype=np.uint8)
    cv2.putText(
        bar,
        text,
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 255, 255),
        1,
    )
    return bar


def read_dashboard_frame(frame_index: int | None) -> tuple[np.ndarray, int]:
    """Read one frame from the rendered dashboard video."""
    cap = cv2.VideoCapture(str(DASH_MP4))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open {DASH_MP4}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError("The dashboard video reports no frames.")
    if frame_index is None:
        frame_index = int(round(total * 0.65))
    frame_index = max(0, min(frame_index, total - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not decode frame {frame_index}.")
    return frame, frame_index


def export_page1(frame_index: int | None) -> Path:
    frame, used = read_dashboard_frame(frame_index)
    bar = make_help_bar(
        frame.shape[1],
        "PAGINA 1: LIVE STREAM | [TAB] Relatorio | Layout: [1/2/3/4] | "
        "Velocidade [W/S]: 1.0x | [R] Tempo Real: OFF",
    )
    page = np.vstack((frame, bar))
    destination = FIGURES / "dashboard_live_page1.png"
    if not cv2.imwrite(str(destination), page):
        raise RuntimeError(f"Could not write {destination}")
    print(f"  Page 1 -> {destination} (frame {used} of the dashboard video)")
    return destination


def export_page2() -> Path:
    report = get_report_cached(TEL_JSON)
    if report is None:
        raise FileNotFoundError(f"Could not build the report from {TEL_JSON}")
    bar = make_help_bar(
        report.shape[1],
        "PAGINA 2: RELATORIO TATICO E FISICO | [TAB] Voltar | [Q] Sair",
    )
    page = np.vstack((report, bar))
    destination = FIGURES / "dashboard_report_page2.png"
    if not cv2.imwrite(str(destination), page):
        raise RuntimeError(f"Could not write {destination}")
    print(f"  Page 2 -> {destination}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frame",
        type=int,
        default=None,
        help="Frame index for Page 1 (default: 65%% of the video).",
    )
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    print(f"Writing dashboard screenshots to {FIGURES}")
    export_page1(args.frame)
    export_page2()
    print("Done.")


if __name__ == "__main__":
    main()
