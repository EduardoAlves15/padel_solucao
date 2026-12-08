"""Configuracao central do pipeline de analise de padel.

Todos os caminhos internos ao repositorio sao resolvidos a partir de
``BASE`` (a raiz do projeto), pelo que o script funciona a partir de
qualquer diretorio de trabalho. Os videos originais vivem fora do
repositorio e podem ser apontados com as variaveis de ambiente
``PADEL_VIDEO_CAM1`` / ``PADEL_VIDEO_CAM2``.
"""

from __future__ import annotations

import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------
BASE = Path(__file__).resolve().parents[2]  # src/padel_core/config.py -> raiz
SRC_DIR = BASE / "src"
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
BACKUP_DIR = DATA_DIR / "backup"

TRAJ_JSON = DATA_DIR / "trajetorias_completas.json"
TEL_JSON = DATA_DIR / "telemetria_completa.json"
DASH_MP4 = DATA_DIR / "dashboard_completo.mp4"
HOMOG_JSON = DATA_DIR / "homography_matrices.json"
PROJ3D_JSON = DATA_DIR / "projection_matrices_3d.json"
MODEL_POSE = MODELS_DIR / "rc8m-pose.pt"
MODEL_POSE_ARCHIVE = MODELS_DIR / "rc100-4080m-1280-final.pt"

DEFAULT_VIDEO_CAM1 = r"C:\Users\edual\Downloads\videos cam1\2026-06-24 19-13-24.mp4"
DEFAULT_VIDEO_CAM2 = r"C:\Users\edual\Downloads\videos cam2\2026-06-24 19-13-24.mp4"

VIDEO_CAM1 = Path(os.environ.get("PADEL_VIDEO_CAM1", DEFAULT_VIDEO_CAM1))
VIDEO_CAM2 = Path(os.environ.get("PADEL_VIDEO_CAM2", DEFAULT_VIDEO_CAM2))

# ---------------------------------------------------------------------------
# Constantes do dominio
# ---------------------------------------------------------------------------
SLOT_KEYS: tuple[str, ...] = ("A1", "A2", "B1", "B2")
SIDE_SLOTS: dict[str, tuple[str, str]] = {
    "cam1": ("A1", "A2"),
    "cam2": ("B1", "B2"),
}
TEAM_SLOTS: dict[str, tuple[str, str]] = {
    "A": ("A1", "A2"),
    "B": ("B1", "B2"),
}
TEAM_NAMES: dict[str, str] = {"A": "Equipa_A", "B": "Equipa_B"}

COURT_WIDTH_M = 10.0
COURT_LENGTH_M = 20.0
SERVICE_LINE_M = 6.95
SOURCE_VIDEO_SIZE = (1920, 1200)

# Resolucao de cada camera no video do dashboard e do painel lateral.
CAM_PREVIEW_SIZE = (640, 400)
MAP_PANEL_SIZE = (330, 400)
STATS_PANEL_SIZE = (290, 400)

# ---------------------------------------------------------------------------
# Parametros do pipeline
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PipelineConfig:
    """Todos os thresholds num unico objeto, refletido no ``meta`` do JSON."""

    fps: float = 60.0
    offset_frames: int = 5

    # Associacao
    half_court_y_max_cam1: float = 0.5
    half_court_y_min_cam2: float = -0.5
    slot_timeout_frames: int = 45
    max_jump_m: float = 2.5

    # Metricas
    max_step_m: float = 0.25  # ~54 km/h a 60 FPS: rejeita teleportes/ruido
    deadband_m: float = 0.005  # aplicado depois da suavizacao da posicao
    pos_ema_alpha: float = 0.5
    vel_ema_alpha: float = 0.25
    vel_window: int = 10  # mantido para compatibilidade / sensibilidade

    # Zonas e formacoes
    zone_net_max_m: float = 3.0
    zone_def_min_m: float = 6.95
    formation_attack_max_m: float = 3.5
    cohesion_gap_m: float = 4.5

    # Visualizacao
    trail_frames: int = 40
    map_px_per_m: int = 16
    display_max_w: int = 1280
    display_max_h: int = 720

    # ------------------------------------------------------------------
    def team_reference(self, side: str) -> tuple[float, float]:
        """Ponto de referencia da equipa para inicializacao / slots frios."""
        return (0.0, -5.0) if side == "cam1" else (0.0, 5.0)

    def half_court_limit(self, side: str) -> tuple[str, float]:
        """Devolve (operador, limite) do filtro de meio-campo.

        cam1 aceita ``y <= +0.5``; cam2 aceita ``y >= -0.5``.
        """
        if side == "cam1":
            return "<=", self.half_court_y_max_cam1
        return ">=", self.half_court_y_min_cam2

    def to_meta(self) -> dict:
        """Parametros serializaveis para o bloco ``meta`` do JSON."""
        data = asdict(self)
        return {
            "fps": data["fps"],
            "offset_frames": data["offset_frames"],
            "half_court": {
                "cam1_y_max": data["half_court_y_max_cam1"],
                "cam2_y_min": data["half_court_y_min_cam2"],
            },
            "slot_timeout_frames": data["slot_timeout_frames"],
            "max_jump_m": data["max_jump_m"],
            "max_step_m_per_frame": data["max_step_m"],
            "deadband_m": data["deadband_m"],
            "position_smoothing": {
                "mode": "ema",
                "alpha": data["pos_ema_alpha"],
            },
            "velocity": {
                "mode": "ema",
                "alpha": data["vel_ema_alpha"],
                "window_reference": data["vel_window"],
            },
            "zones": {
                "net_max_m": data["zone_net_max_m"],
                "defense_min_m": data["zone_def_min_m"],
            },
            "formation": {"attack_max_m": data["formation_attack_max_m"]},
            "cohesion_gap_m": data["cohesion_gap_m"],
            "trail_frames": data["trail_frames"],
            "map_px_per_m": data["map_px_per_m"],
        }


def build_meta(
    cfg: PipelineConfig,
    frames_processed: int,
    frames_requested: int | None,
    source: Path | str,
    diagnostics: dict | None = None,
) -> dict:
    """Metadados de proveniencia e parametros, escritos no topo da telemetria."""
    meta = {
        "schema_version": "2.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "generator": "src/new-detecaov2.py",
        "source_json": str(source).replace("\\", "/"),
        "frames_processed": int(frames_processed),
        "frames_requested": frames_requested,
        "parameters": cfg.to_meta(),
    }
    if diagnostics is not None:
        meta["diagnostics"] = diagnostics
    return meta


# ---------------------------------------------------------------------------
# Helpers de ficheiros
# ---------------------------------------------------------------------------


def ensure_output_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)


def backup_file(path: Path, keep: int = 3) -> Path | None:
    """Copia ``path`` para ``data/backup`` com timestamp antes de o sobrescrever.

    Mantem no maximo ``keep`` copias por ficheiro. Devolve o destino ou None
    se o ficheiro de origem nao existir.
    """
    path = Path(path)
    if not path.exists():
        return None
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    destination = BACKUP_DIR / f"{path.stem}_{stamp}{path.suffix}"
    suffix = 1
    while destination.exists():
        destination = BACKUP_DIR / f"{path.stem}_{stamp}_{suffix}{path.suffix}"
        suffix += 1
    shutil.copy2(path, destination)

    copies = sorted(
        BACKUP_DIR.glob(f"{path.stem}_*{path.suffix}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old in copies[keep:]:
        try:
            old.unlink()
        except OSError:
            pass
    return destination


def require_files(paths: dict[str, Path]) -> None:
    missing = [f"{name}: {path}" for name, path in paths.items() if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(
            "Ficheiros em falta:\n  " + "\n  ".join(missing)
        )
