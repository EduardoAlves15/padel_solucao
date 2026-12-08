<div align="center">

# Low-Cost Dual-Camera Computer Vision System for Metric and Tactical Analysis in Padel

**MSc Dissertation** · Master in Artificial Intelligence and Data Science<br>
Department of Informatics Engineering (DEI) · Faculty of Sciences and Technology · University of Coimbra

**Author:** Eduardo Alves · **Advisors:** Prof. Catarina Silva and Prof. Jacinto Estima

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv8-Pose](https://img.shields.io/badge/YOLOv8--Pose-Ultralytics-00A3E0)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10%2B-5C3EE8?logo=opencv&logoColor=white)
![Tests](https://img.shields.io/badge/tests-17%20passing-brightgreen)
[![License](https://img.shields.io/badge/license-Academic%20Use-lightgrey)](#license)

</div>

---

## Overview

This repository contains the full implementation and experimental artefacts of a non-invasive, low-cost computer vision system that turns two fixed camera views of a padel court into **metric and tactical telemetry**. Two global-shutter cameras are mounted in diagonally opposite corners at 3–4 m, each calibrated independently with six ground control points. Per-view detections are projected onto the court plane ($z=0$), fused by an identity-preserving $2\times2$ slot association, conditioned by a kinematic cascade, and exported as a frame-level JSON artefact.

The system reports player trajectories in metres, total distance, instantaneous and peak speed, partner cohesion, tactical formation (defence / transition / attack), spatial occupation zones and effort bands (walking / jogging / sprinting). It ships with a real-time dual-view dashboard, an interactive multi-page visualiser and a post-match report.

**Validated results on the recorded session (20,000 frames ≈ 333.3 s):**

| Quantity | Result |
|---|---|
| Calibration MRE | CAM1 $1.91 \pm 1.01$ px · CAM2 $2.09 \pm 0.92$ px |
| Metric residual | CAM1 $4.18 \pm 1.25$ cm · CAM2 $6.06 \pm 2.78$ cm |
| Accumulated distance (4 slots) | $939.23$ m |
| Peak speed | $26.32$ km/h |
| Teleports $> 2$ m | $0$ |
| Ablation consistency | C3 reproduces the delivered telemetry with $0.000$ m / $0.000$ km/h delta |

> **Scope.** The system deliberately performs **planar player tracking**, not continuous 3D ball tracking. Two 60 fps cameras are not sufficient for reliable 3D ball triangulation (the ball is only 2–3 px at the far baseline and moves ~46 cm per frame at 100 km/h). This physical limit is documented as a negative result and future work in the dissertation.

---

## Visual Highlights

### Page 1 — Real-time dashboard

![Dashboard page 1](docs/dashboard_live_page1.png)

*Synchronised CAM1 / CAM2 views with slot labels and trails, the 2D tactical map with the four conditioned positions, and the running statistics panel. The help bar lists the interactive controls.*

### Page 2 — Post-match report

![Dashboard page 2](docs/dashboard_report_page2.png)

*Distance and peak speed per slot, stacked formation distribution and partner cohesion over the full session. Rendered by Matplotlib from `data/telemetria_completa.json` and cached by the file modification time.*

### Court geometry and camera placement

<div align="center">
  <img src="docs/court_setup.png" alt="Court geometry, camera placement and six-point calibration targets" width="420">
</div>

*Official FIP dimensions ($20 \times 10$ m), diagonally opposite cameras, and the six calibration targets used per view. CAM1 owns the negative-$y$ half and CAM2 the positive-$y$ half; CAM2's 180° symmetry is handled explicitly by the pipeline.*

---

## Key Features

- **Two independent YOLO-Pose + ByteTrack instances**, one per camera, so tracker state from one view cannot contaminate the other.
- **Planar homography projection** from the foot point of each bounding box to metric court coordinates.
- **Identity-preserving $2\times2$ slot association** with half-court filtering, 45-frame timeouts, a 2.5 m identity gate and ghost rejection.
- **Kinematic conditioning cascade**: 0.25 m metric gate → position EMA ($\alpha=0.5$) → 5 mm deadband → velocity EMA ($\alpha=0.25$).
- **Structured telemetry artefact** with provenance metadata, global statistics and per-frame records.
- **Two visualisation tools**: a $1900 \times 400$ rendered dashboard video and an interactive OpenCV visualiser with a real-time mode.
- **Scientific validation scripts** for in-sample/out-of-sample calibration error, Monte Carlo sensitivity, spatial resolution, and a controlled C0–C3 ablation.
- **Reproducible figures** generated from the stored artefacts — no manual screenshots required.

---

## Repository Structure

```text
padel_solucao/
├── requirements.txt              # Python dependencies
├── README.md
├── src/
│   ├── new-detecaov2.py          # Entry point: modes [1]–[4]
│   ├── padel_core/
│   │   ├── config.py             # Paths, PipelineConfig, provenance metadata, backups
│   │   ├── association.py        # Pure 2×2 slot association (CAM1 / CAM2)
│   │   ├── metrics.py            # Gate → EMA → deadband, cohesion, formation, effort
│   │   └── report.py             # Page 2 Matplotlib report (Agg + mtime cache)
│   ├── validacao_metrica.py      # MRE, Leave-One-Out, Monte Carlo, spatial resolution
│   ├── ablation_eval.py          # C0–C3 ablation and intensity decomposition
│   ├── generate_thesis_figures.py # Vector figures for the dissertation
│   ├── export_dashboard_screenshots.py # Page 1 / Page 2 screenshots for the thesis
│   ├── 2-homografias.py          # Six-point calibration points and homography fitting
│   ├── 1-sync.py                 # Interactive point picker for calibration frames
│   ├── 0-nframes.py              # Video inspection and reference-frame extraction
│   └── 4-matrizprojecao.py       # Archived 3D projection-matrix experiment (PnP)
├── data/
│   ├── trajetorias_completas.json    # Option [1] output: raw projected detections
│   ├── telemetria_completa.json      # Option [2]/[4] output: telemetry artefact
│   ├── dashboard_completo.mp4        # Option [2] output: rendered dashboard
│   ├── homography_matrices.json      # Calibrated pixel→world homographies H1 / H2
│   ├── metricas_calibracao.json      # Calibration validation results
│   ├── ablation_results.json         # C0–C3 ablation results
│   ├── projection_matrices_3d.json   # Archived PnP experiment
│   └── backup/                       # Last three timestamped copies of each artefact
├── models/
│   ├── rc8m-pose.pt                  # Active YOLO-Pose weights
│   └── rc100-4080m-1280-final.pt     # Archived ball-detection weights
├── tests/
│   ├── test_association.py           # Association invariants (9 tests)
│   └── test_metrics.py               # Metric accumulation and conditioning (8 tests)
├── docs/                             # Screenshots used in this README
└── archive/                          # Historical material (not used by the pipeline)
```

---

## Installation

**Validated environment:** Python 3.10.7 · OpenCV 4.13.0 · NumPy 2.2.6 · Matplotlib 3.10.8 · Ultralytics 8.4.55 · PyTorch 2.5.1 + CUDA 12.1 (Windows).

```powershell
# 1. Clone the repository
git clone https://github.com/EduardoAlves15/padel_solucao.git
cd padel_solucao

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate       # Linux / macOS

# 3. Install the dependencies
pip install -r requirements.txt
```

`requirements.txt` installs a CPU-compatible PyTorch build. For GPU inference, install the CUDA build first, following the official instructions at <https://pytorch.org/>. The project was validated with PyTorch 2.5.1 + CUDA 12.1.

### Model Weights & YOLO-Pose

The repository ships the pre-processed trajectories (`data/trajetorias_completas.json`) so that the telemetry, ablation and report stages can be reproduced immediately. That artefact is a convenience, not a limitation: the system is designed to be re-run from scratch on **your own recordings of any padel court**, with Mode [1] performing detection and projection on the raw videos.

Mode [1] requires the YOLO-Pose weights at `models/rc8m-pose.pt`. The path is defined as `MODEL_POSE` in `src/padel_core/config.py`, and the file is intentionally not versioned (it exceeds the 50 MB repository budget). Place the weights in `models/` before running detection. If you do not have the project-specific weights, the official Ultralytics YOLOv8-Pose model is a drop-in fallback:

```powershell
# Download the official COCO YOLOv8-Pose weights (auto-download on first use)
pip install ultralytics
python -c "from ultralytics import YOLO; YOLO('yolov8m-pose.pt')"

# Place them where the pipeline expects them
New-Item -ItemType Directory -Force models | Out-Null
Move-Item yolov8m-pose.pt models\rc8m-pose.pt
```

Alternatively, keep the downloaded filename and update `MODEL_POSE` in `src/padel_core/config.py`. Any Ultralytics pose checkpoint works, but the project-specific `rc8m-pose.pt` is the one validated in the dissertation; the COCO model is a generic fallback and may be less accurate on padel footage.

**Input videos.** The original recordings are not versioned with the code. Point the pipeline to them with environment variables:

```powershell
$env:PADEL_VIDEO_CAM1 = "D:\padel\2026-06-24\cam1.mp4"
$env:PADEL_VIDEO_CAM2 = "D:\padel\2026-06-24\cam2.mp4"
```

```bash
# Linux / macOS
export PADEL_VIDEO_CAM1=/data/padel/cam1.mp4
export PADEL_VIDEO_CAM2=/data/padel/cam2.mp4
```

---

## Usage

Start the interactive menu from the repository root:

```bash
python src/new-detecaov2.py
```

| Mode | Purpose | Output |
|:---:|---|---|
| **[1]** | Detection with YOLO-Pose + ByteTrack and planar projection | `data/trajetorias_completas.json` |
| **[2]** | Telemetry, 2×2 association and dashboard rendering | `data/telemetria_completa.json` + `data/dashboard_completo.mp4` |
| **[3]** | Interactive multi-page visualiser over the rendered dashboard | OpenCV window |
| **[4]** | Telemetry only, without rendering the video | `data/telemetria_completa.json` |

Modes [2] and [4] can process a subset of frames: the menu prompts for a maximum frame count. Use [1] once per recording, then [2] or [4] as often as needed — the analysis stages read the stored trajectories and do not repeat inference. Mode [4] is useful when the original videos are not mounted.

### Interactive visualiser controls

| Key | Action |
|:---:|---|
| **TAB** | Switch between Page 1 (live stream) and Page 2 (post-match report) |
| **1** | Show / hide the CAM1 panel |
| **2** | Show / hide the CAM2 panel |
| **3** | Show / hide the 2D tactical map |
| **4** | Show / hide the statistics panel |
| **W / S** | Increase / decrease playback speed (0.25× → 2.0×) |
| **R** | Toggle real-time mode (1.0× follows the wall clock; frames are dropped with `grab()` if decoding falls behind) |
| **SPACE** | Pause / resume |
| **A / D** (or ← / →) | Jump 100 frames backwards / forwards |
| **Q** or **ESC** | Quit |
| Progress bar | Seek to any frame |

The window uses `WINDOW_NORMAL` and is resized to the real canvas (up to $1280 \times 720$), so no grey bands appear on high-resolution displays. Page 2 is cached by the modification time of the telemetry JSON and is regenerated only when the data change.

---

## Running Inference on New Footprint / Videos

Nothing in the pipeline is hard-wired to the validated session. Given two synchronised recordings and the matching homographies, the same code produces a complete new set of trajectories, telemetry and dashboard for **any padel court**. The recommended workflow is:

1. **Record the new session.** Use two identical cameras in diagonally opposite corners, at 3–4 m, with the six calibration targets visible in both views. Record a clear synchronisation event (a hand clap or a deliberate ball hit) at the start. Keep the roles used by the code: CAM1 on the negative-$y$ half, CAM2 on the positive-$y$ half. See [Deploying to a New Court](#deploying-to-a-new-court) for the full mounting and calibration procedure.

2. **Calibrate the new installation.** If the cameras were moved to a different court, regenerate `data/homography_matrices.json` and validate it with `python src/validacao_metrica.py` before processing the match. For the same fixed installation, the existing calibration remains valid — skip this step.

3. **Point the pipeline to the new videos.** The recordings are read from two environment variables, so no code changes are needed:

   ```powershell
   $env:PADEL_VIDEO_CAM1 = "D:\padel\new-court\cam1.mp4"
   $env:PADEL_VIDEO_CAM2 = "D:\padel\new-court\cam2.mp4"
   ```

   ```bash
   # Linux / macOS
   export PADEL_VIDEO_CAM1=/data/padel/new-court/cam1.mp4
   export PADEL_VIDEO_CAM2=/data/padel/new-court/cam2.mp4
   ```

4. **Run Mode [1] to extract the raw trajectories.** Start the menu and choose `[1]`:

   ```bash
   python src/new-detecaov2.py
   # [1] detection -> data/trajetorias_completas.json
   ```

   This runs two independent YOLO-Pose + ByteTrack instances (one per camera), projects the foot point of each detection onto the court plane with `H1`/`H2`, applies the geographic filter and writes a **fresh** `data/trajetorias_completas.json`. The previous version is copied to `data/backup/` before being overwritten. This is the only expensive stage: it is the one that actually decodes the videos and runs inference.

5. **Generate the new telemetry and dashboard.** Choose `[2]` to build the telemetry and render the dashboard video, or `[4]` to recompute only the telemetry when the videos are not mounted:

   ```bash
   python src/new-detecaov2.py
   # [2] telemetry + dashboard -> data/telemetria_completa.json + data/dashboard_completo.mp4
   # [4] telemetry only        -> data/telemetria_completa.json
   ```

   Both modes read the trajectories produced in step 4; they never repeat inference, so they can be re-run as often as needed while tuning the analysis.

6. **Inspect the result.** Run `[3]` for the interactive multi-page visualiser over the new dashboard, and use the post-match report (Page 2) to check distance, peak speed, formation and cohesion for the new session.

> **Before the first run on a new recording:** confirm the temporal offset. The pipeline assumes CAM1 is the reference and discards `offset_frames` frames from its start (validated session: 5 frames). If your cameras lead/lag differently, update `offset_frames` in `PipelineConfig` (`src/padel_core/config.py`). The value is specific to each recording pair.

---

## Scientific Reproduction

Every number in the dissertation is produced by a script in `src/` from the stored artefacts. Run the following from the repository root:

```bash
# Calibration validation (MRE, Leave-One-Out, Monte Carlo, spatial resolution)
python src/validacao_metrica.py
# -> data/metricas_calibracao.json

# Controlled ablation C0–C3 and effort decomposition
python src/ablation_eval.py
# -> data/ablation_results.json

# Vector figures used in the dissertation (local, non-versioned thesis/figures/)
python src/generate_thesis_figures.py
# -> thesis/figures/*.pdf and *.png

# Dashboard screenshots (the copies used in this README live in docs/)
python src/export_dashboard_screenshots.py
# -> thesis/figures/dashboard_live_page1.png
# -> thesis/figures/dashboard_report_page2.png

# Test suite (17 tests) and syntax check
python -m unittest discover -s tests -v
python -m compileall src tests
```

The test suite covers the association invariants (half-court filtering, initial pairing, timeout, identity gate, stale-ID reclaim, CAM2 mirroring) and the metric accumulation rules (gate, deadband, cohesion gaps, formation, intensity buckets, recovery after rejection).

---

## Deploying to a New Court

The pipeline is calibration-driven: moving to another court requires a new physical installation and a new homography pair, but **no code changes**. The court dimensions are the official FIP dimensions (20 m × 10 m), so the world coordinates of the six targets remain the same; only their pixel coordinates change.

### 1. Mount the two cameras

- Use two identical global-shutter cameras (validated: Arducam 2.3 MP AR0234, 1920 × 1200, 60 fps) with M12 lenses.
- Mount them in **diagonally opposite corners**, at **3–4 m above the floor**, with a clear view of the court plane. Higher mounting improves the resolution at the far baseline.
- Point each camera so that it sees its own half plus the net, while keeping the six calibration points visible. Avoid the net posts, glass reflections and spectators blocking those points.
- Use rigid clamps (validated: SmallRig 4193 + super clamps) so that the cameras cannot move during the session. **Any movement invalidates the calibration.**
- Connect the cameras with USB 3.0 optical-fibre extensions (validated: 30 m / 100 ft) directly to the recording machine, avoiding unpowered hubs. Record to a fast SSD.
- Keep the role assignment used by the code: **CAM1 on the negative-$y$ half** and **CAM2 on the positive-$y$ half**. If you install them the other way around, you must mirror the calibration points and the slot labels; the simplest deployment is to preserve the roles.

### 2. Establish the temporal offset

The two cameras are not genlocked. Record a clear synchronisation event (a hand clap or a deliberate ball hit) visible in both views, then inspect the same event in both videos.

- The pipeline assumes **CAM1 is the reference** and discards `offset_frames` frames from the start of CAM1.
- If CAM1 leads CAM2 by $N$ frames, set `offset_frames = N` in `PipelineConfig` (`src/padel_core/config.py`).
- The validated session used `offset_frames = 5` (CAM1 ahead by 5 frames ≈ 0.083 s). **Do not reuse this value blindly** — it is specific to that recording.
- If CAM2 is the camera that starts earlier, swap the physical roles (and recalibrate) so that CAM1 is the reference, or trim the videos before processing.

You can extract reference frames with `src/0-nframes.py`; `src/1-sync.py` provides an interactive point picker for those images.

### 3. Capture a calibration frame per camera

Choose a frame in which all six targets are clearly visible and the court is free of players near the target points. Save one reference image per camera:

```bash
python -c "import cv2; cap=cv2.VideoCapture('cam1.mp4'); cap.set(cv2.CAP_PROP_POS_FRAMES, 1000); ok, img=cap.read(); assert ok; cv2.imwrite('calib_cam1.png', img)"
python -c "import cv2; cap=cv2.VideoCapture('cam2.mp4'); cap.set(cv2.CAP_PROP_POS_FRAMES, 1000); ok, img=cap.read(); assert ok; cv2.imwrite('calib_cam2.png', img)"
```

For a GUI point picker, open `src/1-sync.py`, set `image_path` to your reference image, run it, and click the six points **in the order below**. The script prints the pixel coordinates.

### 4. Click the six points in the correct order

Each camera uses six targets on the ground plane. The world coordinates are the same for every FIP court:

| Order | Target | World $(x, y)$ [m] |
|:---:|---|---|
| 1 | Centre of the net | $(0,\ 0)$ |
| 2 | Service-line T on the CAM1 side | $(0,\ -6.95)$ |
| 3 | Service-line T on the CAM2 side | $(0,\ +6.95)$ |
| 4 | CAM1: far-left corner (banner) · CAM2: far-left corner (banner) | CAM1 $(-5,\ +6.95)$ · CAM2 $(-5,\ -6.95)$ |
| 5 | CAM1: far-right corner (logos) · CAM2: far-right corner (logos) | CAM1 $(+5,\ +6.95)$ · CAM2 $(+5,\ -6.95)$ |
| 6 | CAM1: right net-post base · CAM2: left net-post base | CAM1 $(+5,\ 0)$ · CAM2 $(-5,\ 0)$ |

Open `src/2-homografias.py` and replace only the pixel arrays:

```python
pts_cam1_2d = np.array([(u1, v1), (u2, v2), (u3, v3),
                        (u4, v4), (u5, v5), (u6, v6)], dtype=np.float32)
pts_cam2_2d = np.array([(u1, v1), (u2, v2), (u3, v3),
                        (u4, v4), (u5, v5), (u6, v6)], dtype=np.float32)
```

Keep the order and the existing 3D arrays. The CAM2 world points already encode the camera's **180° symmetry**: the pipeline flips the projected $x$ coordinate for CAM2, so the points must stay in that convention. Do not negate the $x$ values in `pts_cam2_3d` by hand — the sign is applied in `new-detecaov2.py` (`x_m = -real[0]`). If your court does not follow the official dimensions, update both the 2D points and the corresponding 3D coordinates consistently.

> **Important:** the six-point calibration is at the lower limit of robustness. The corners closest to each camera are often clipped by the framing or the net posts, which is why only six shared/visible points are used. If one point is badly clicked, the whole metric scale is affected.

### 5. Generate the new homographies

Back up the current matrices, then run the calibration from the `data/` directory so that the output lands in the right place:

```powershell
New-Item -ItemType Directory -Force data\backup | Out-Null
Copy-Item data\homography_matrices.json data\backup\homography_matrices_previous.json
cd data
python ..\src\2-homografias.py
cd ..
```

The script prints the mean pixel→world residual for each camera and writes `data/homography_matrices.json` with `H1` and `H2`. As a sanity check, the residual should be on the order of a few centimetres (the validated installation achieved 4.2 cm for CAM1 and 6.1 cm for CAM2). A residual above ~10 cm means the points are inconsistent and should be re-clicked.

### 6. Validate the calibration before recording a match

```bash
python src/validacao_metrica.py
```

Open `data/metricas_calibracao.json` and check:

- **MRE** (world→pixel reprojection) — target around 2 px, as in the validated installation.
- **Metric residual** (pixel→world) — target below 10 cm.
- **Leave-One-Out** — a large maximum indicates that the calibration depends too much on a single point.
- **Monte Carlo** — p50 / p95 describe the uncertainty introduced by clicking noise ($\sigma = 2$ px).

If the metrics are poor, re-click the six points; do not compensate by changing the pipeline thresholds.

### 7. Run the pipeline on the new court

```bash
# Set the new video paths (see Installation) and run:
python src/new-detecaov2.py
#   [1] detect and project the new recording
#   [2] build telemetry and render the dashboard
#   [3] inspect the result interactively
```

Because the homographies now describe the new court, the metric output is immediately valid. Re-run [4] whenever the analysis thresholds change; re-run [1] only when the source video changes.

### Deployment checklist

- [ ] Two cameras rigidly mounted in diagonally opposite corners at 3–4 m.
- [ ] Full court plane visible; six targets unobstructed.
- [ ] Both cameras recording at 1920 × 1200 and 60 fps.
- [ ] Synchronisation offset measured and set in `PipelineConfig`.
- [ ] Six pixel points clicked per camera, in the documented order.
- [ ] `data/homography_matrices.json` regenerated and backed up.
- [ ] `validacao_metrica.py` reports an acceptable MRE and metric residual.
- [ ] A short test clip processed through modes [1] → [2] → [3] before the full session.

---

## Data Artefacts

| File | Description |
|---|---|
| `data/trajetorias_completas.json` | Raw per-frame projected detections per camera (mode [1]). Treated as a fixed input by the analysis stages. |
| `data/telemetria_completa.json` | Final telemetry with `meta`, `estatisticas_globais` and `telemetria_continua` (modes [2]/[4]). |
| `data/dashboard_completo.mp4` | $1900 \times 400$ rendered dashboard at 60 fps (mode [2]). |
| `data/homography_matrices.json` | Pixel→world homographies `H1` (CAM1) and `H2` (CAM2). |
| `data/metricas_calibracao.json` | MRE, metric residuals, Leave-One-Out, Monte Carlo and spatial-resolution diagnostics. |
| `data/ablation_results.json` | C0–C3 ablation, teleport counts, adverse-half frames and effort decomposition. |

`null` values in `coesao_A/B` and `formacao_A/B` mean that one player of the pair was not active in that frame. The report converts them to `np.nan` to preserve the gaps instead of interpolating. Before an artefact is overwritten, the previous version is copied to `data/backup/` with a timestamp, and the three most recent copies are retained.

---

## Limitations

- **No motion-capture ground truth.** The recordings were made without a MoCap system. Validation relies on the known court geometry, Leave-One-Out and Monte Carlo stability, internal consistency between the telemetry and the per-frame data, and physical plausibility.
- **Planar, player-only tracking.** The system does not reconstruct continuous 3D ball trajectories, estimate 3D player pose, or classify strokes. These directions were evaluated and rejected for this hardware; they are documented as future work.
- **Single session, single pair, single venue.** The reported tactical indicators describe one amateur–intermediate match and are not presented as population statistics.
- **Tracker limitations propagate.** The original tracker occasionally samples a track irregularly (for example, alternating ~0.5 m and ~0.1 m steps in one CAM2 track). The metric gate removes the resulting outliers, but the underlying sampling limitation is documented rather than hidden.
- **Calibration is sensitive to the six points.** The six-point solution is the minimum for a robust planar homography in this framing; a badly clicked point affects the metric scale everywhere.

---

## License

The source code is provided for **academic and research use**. The dissertation text, figures and the recorded data are © 2026 Eduardo Alves. For commercial use or redistribution of the data, please contact the author.

## Citation

If you use this system or its results in academic work, please cite the dissertation:

```bibtex
@mastersthesis{alves2026padel,
  author  = {Eduardo Alves},
  title   = {A Low-Cost Dual-Camera Computer Vision System for Metric and Tactical Analysis in Padel},
  school  = {Department of Informatics Engineering, University of Coimbra},
  year    = {2026},
  type    = {Master's Dissertation}
}
```

## Acknowledgements

This work was developed at the Department of Informatics Engineering (DEI) of the Faculty of Sciences and Technology, University of Coimbra, under the supervision of Prof. Catarina Silva and Prof. Jacinto Estima. The author also thanks the padel club and players who made the recordings possible.
