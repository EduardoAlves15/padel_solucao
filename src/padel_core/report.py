"""Pagina 2 do visualizador: relatorio Matplotlib (post-match).

O backend ``Agg`` e forcado no import para nunca conflituar com as janelas
OpenCV. A imagem e convertida com ``buffer_rgba()`` (nunca
``tostring_rgb``, removido nas versoes recentes do Matplotlib) e cacheada
por ``mtime`` do JSON, para nao ser recalculada em cada frame ou TAB.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import cv2
import matplotlib.pyplot as plt
import numpy as np

from padel_core.config import TEL_JSON

_REPORT_SIZE = (1400, 800)
_CACHE: dict[str, object] = {"path": None, "mtime": None, "img": None}

PLAYER_LABELS = ["A1 (Preto)", "A2 (Rosa)", "B1 (Verde)", "B2 (Azul)"]
PLAYER_COLORS = ["#00FF00", "#FF00FF", "#FFA500", "#FFFF00"]
SLOTS = ["A1", "A2", "B1", "B2"]


def get_report_cached(path: Path | str = TEL_JSON) -> np.ndarray | None:
    """Devolve a imagem da Pagina 2, reconstruindo-a so se o JSON mudou."""
    path = Path(path)
    if not path.exists():
        return None
    mtime = path.stat().st_mtime_ns
    if (
        _CACHE["img"] is not None
        and _CACHE["path"] == str(path)
        and _CACHE["mtime"] == mtime
    ):
        return _CACHE["img"]  # type: ignore[return-value]

    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    image = build_report_image(data)
    _CACHE.update({"path": str(path), "mtime": mtime, "img": image})
    return image


def build_report_image(
    data: dict, size: tuple[int, int] = _REPORT_SIZE
) -> np.ndarray:
    globais = data.get("estatisticas_globais", {})
    continua = data.get("telemetria_continua", [])
    players = globais.get("players", {})
    teams = globais.get("teams", {})

    distances = [float(players.get(key, {}).get("distancia_total_m") or 0.0) for key in SLOTS]
    speeds = [
        float(players.get(key, {}).get("velocidade_maxima_kmh") or 0.0)
        for key in SLOTS
    ]

    formation_a = teams.get("Equipa_A", {}).get("distribuicao_formacoes", {})
    formation_b = teams.get("Equipa_B", {}).get("distribuicao_formacoes", {})
    defense = [
        float(formation_a.get("defesa_percentagem") or 0.0),
        float(formation_b.get("defesa_percentagem") or 0.0),
    ]
    transition = [
        float(formation_a.get("transicao_percentagem") or 0.0),
        float(formation_b.get("transicao_percentagem") or 0.0),
    ]
    attack = [
        float(formation_a.get("ataque_percentagem") or 0.0),
        float(formation_b.get("ataque_percentagem") or 0.0),
    ]

    timestamps = [frame.get("timestamp", 0.0) for frame in continua]
    cohesion_a = _series(continua, "coesao_A")
    cohesion_b = _series(continua, "coesao_B")

    mean_a = teams.get("Equipa_A", {}).get("coesao_media_m")
    mean_b = teams.get("Equipa_B", {}).get("coesao_media_m")

    fig = None
    try:
        with plt.style.context("dark_background"):
            fig, axs = plt.subplots(2, 2, figsize=(15, 9))
            fig.suptitle(
                "UC PADEL - RELATORIO DE ANALISE TATICA E FISICA (POST-MATCH)",
                fontsize=16,
                color="white",
                weight="bold",
            )

            # 1. Distancia total -------------------------------------------------
            axs[0, 0].bar(
                PLAYER_LABELS, distances, color=PLAYER_COLORS,
                edgecolor="white", width=0.5,
            )
            axs[0, 0].set_title("Distancia Total Coberta (metros)", fontsize=11, weight="bold")
            axs[0, 0].grid(axis="y", linestyle=":", alpha=0.5)
            offset = max(distances) * 0.02 if max(distances) > 0 else 0.5
            for index, value in enumerate(distances):
                axs[0, 0].text(
                    index, value + offset, f"{value:.1f}m",
                    ha="center", fontsize=9, color="white", weight="bold",
                )

            # 2. Velocidade maxima ----------------------------------------------
            axs[0, 1].bar(
                PLAYER_LABELS, speeds, color=PLAYER_COLORS,
                edgecolor="white", width=0.5,
            )
            axs[0, 1].set_title("Picos de Velocidade Maxima (km/h)", fontsize=11, weight="bold")
            axs[0, 1].grid(axis="y", linestyle=":", alpha=0.5)
            offset = max(speeds) * 0.02 if max(speeds) > 0 else 0.5
            for index, value in enumerate(speeds):
                axs[0, 1].text(
                    index, value + offset, f"{value:.1f} km/h",
                    ha="center", fontsize=9, color="white", weight="bold",
                )

            # 3. Formacao tatica ------------------------------------------------
            team_labels = ["Equipa A (Preto/Rosa)", "Equipa B (Verde/Azul)"]
            axs[1, 0].bar(
                team_labels, defense, label="Ambos no Fundo (Defesa)",
                color="#444444", edgecolor="white", width=0.4,
            )
            axs[1, 0].bar(
                team_labels, transition, bottom=defense,
                label="Transicao (Desfasados)", color="#0000FF",
                edgecolor="white", width=0.4,
            )
            axs[1, 0].bar(
                team_labels, attack,
                bottom=np.array(defense) + np.array(transition),
                label="Ambos na Rede (Ataque)", color="#FF0000",
                edgecolor="white", width=0.4,
            )
            axs[1, 0].set_title("Organizacao de Formacao Tatica de Equipa (%)", fontsize=11, weight="bold")
            axs[1, 0].set_ylim(0, 115)
            axs[1, 0].legend(loc="upper right", fontsize=8)
            axs[1, 0].grid(axis="y", linestyle=":", alpha=0.3)

            # 4. Coesao ao longo do tempo ---------------------------------------
            axs[1, 1].plot(
                timestamps, cohesion_a, color="#00FF00",
                label=f"Equipa A (Media: {_fmt_mean(mean_a)})", linewidth=1.5,
            )
            axs[1, 1].plot(
                timestamps, cohesion_b, color="#FFA500",
                label=f"Equipa B (Media: {_fmt_mean(mean_b)})", linewidth=1.5,
            )
            axs[1, 1].set_title("Coesao de Dupla ao Longo do Tempo (metros)", fontsize=11, weight="bold")
            axs[1, 1].set_xlabel("Tempo (segundos)", fontsize=9)
            axs[1, 1].legend(loc="upper right", fontsize=8)
            axs[1, 1].grid(linestyle=":", alpha=0.5)

            fig.tight_layout()
            fig.canvas.draw()
            rgba_buffer = fig.canvas.buffer_rgba()
            width, height = fig.canvas.get_width_height()
            rgba = np.frombuffer(rgba_buffer, dtype=np.uint8).reshape((height, width, 4))
            image_bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    finally:
        if fig is not None:
            plt.close(fig)

    return cv2.resize(image_bgr, size, interpolation=cv2.INTER_AREA)


def _series(frames: list[dict], key: str) -> np.ndarray:
    """Converte ``None`` (jogador em falta) em ``np.nan`` para criar lacunas."""
    return np.array(
        [np.nan if frame.get(key) is None else frame.get(key) for frame in frames],
        dtype=float,
    )


def _fmt_mean(value: float | None) -> str:
    return "N/D" if value is None else f"{value} m"
