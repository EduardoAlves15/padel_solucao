"""Validacao geometrica e calibracao das homografias (CAM1 / CAM2).

Gera os numeros formais usados no Capitulo 5 da tese:

  a) erro in-sample: MRE em pixeis (media +- desvio) e residuo metrico
     euclidiano em centimetros;
  b) validacao out-of-sample Leave-One-Out (LOO), com 5 pontos por ajuste;
  c) sensibilidade a ruido de clique por Monte Carlo (sigma = 2.0 px,
     1000 iteracoes), com desvio metrico p50 / p95;
  d) gradiente de resolucao espacial (cm/px) no chao do campo.

Le as matrizes de ``data/homography_matrices.json`` e os pontos de
``src/2-homografias.py`` e grava ``data/metricas_calibracao.json``.

Executar a partir da raiz do repositorio:
    python src/validacao_metrica.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from padel_core.config import HOMOG_JSON, DATA_DIR, SOURCE_VIDEO_SIZE  # noqa: E402

SRC_HOMOGRAFIAS = Path(__file__).resolve().with_name("2-homografias.py")
OUT_JSON = DATA_DIR / "metricas_calibracao.json"

SIGMA_PX = 2.0
MONTE_CARLO_ITERATIONS = 1000
MONTE_CARLO_SEED = 20260624
RESOLUTION_STEP_M = 0.01


# ---------------------------------------------------------------------------
# Carregamento dos pontos e ajuste das homografias
# ---------------------------------------------------------------------------


def load_calibration() -> dict[str, dict[str, np.ndarray]]:
    spec = importlib.util.spec_from_file_location("homografias2", SRC_HOMOGRAFIAS)
    if spec is None or spec.loader is None:
        raise ImportError(f"Nao foi possivel importar {SRC_HOMOGRAFIAS}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return {
        "cam1": {
            "pixels": module.pts_cam1_2d.astype(float),
            "world": module.pts_cam1_3d.astype(float),
        },
        "cam2": {
            "pixels": module.pts_cam2_2d.astype(float),
            "world": module.pts_cam2_3d.astype(float),
        },
    }


def fit_homography(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    matrix, _ = cv2.findHomography(
        source.astype(np.float32), target.astype(np.float32)
    )
    return matrix.astype(float)


def apply_homography(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack([points, np.ones(len(points))])
    projected = (matrix @ homogeneous.T).T
    return projected[:, :2] / projected[:, 2:3]


def stored_homographies() -> dict[str, np.ndarray]:
    with open(HOMOG_JSON, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return {"cam1": np.array(data["H1"], dtype=float),
            "cam2": np.array(data["H2"], dtype=float)}


# ---------------------------------------------------------------------------
# a) Erro in-sample
# ---------------------------------------------------------------------------


def in_sample(pixels: np.ndarray, world: np.ndarray) -> dict:
    to_world = fit_homography(pixels, world)
    to_pixels = fit_homography(world, pixels)

    world_pred = apply_homography(to_world, pixels)
    world_error_m = np.linalg.norm(world_pred - world, axis=1)

    pixels_pred = apply_homography(to_pixels, world)
    pixel_error_px = np.linalg.norm(pixels_pred - pixels, axis=1)

    return {
        "por_ponto": [
            {
                "ponto": index + 1,
                "pixel": [round(float(v), 3) for v in pixels[index]],
                "mundo_esperado_m": [round(float(v), 4) for v in world[index]],
                "mundo_estimado_m": [round(float(v), 4) for v in world_pred[index]],
                "erro_metrico_cm": round(float(world_error_m[index]) * 100.0, 3),
                "erro_pixel_px": round(float(pixel_error_px[index]), 3),
            }
            for index in range(len(pixels))
        ],
        "mre_px_media": round(float(pixel_error_px.mean()), 3),
        "mre_px_std": round(float(pixel_error_px.std()), 3),
        "residuo_metrico_cm_media": round(float(world_error_m.mean()) * 100.0, 3),
        "residuo_metrico_cm_std": round(float(world_error_m.std()) * 100.0, 3),
        "residuo_metrico_cm_max": round(float(world_error_m.max()) * 100.0, 3),
        "_matriz_px_para_m": to_world,
        "_matriz_m_para_px": to_pixels,
    }


# ---------------------------------------------------------------------------
# b) Leave-One-Out
# ---------------------------------------------------------------------------


def leave_one_out(pixels: np.ndarray, world: np.ndarray) -> dict:
    metric_errors: list[float] = []
    pixel_errors: list[float] = []
    rows: list[dict] = []

    for index in range(len(pixels)):
        keep = [i for i in range(len(pixels)) if i != index]
        to_world = fit_homography(pixels[keep], world[keep])
        to_pixels = fit_homography(world[keep], pixels[keep])

        estimated = apply_homography(
            to_world, pixels[index : index + 1]
        )[0]
        projected = apply_homography(
            to_pixels, world[index : index + 1]
        )[0]

        metric_error = float(np.linalg.norm(estimated - world[index]))
        pixel_error = float(np.linalg.norm(projected - pixels[index]))
        metric_errors.append(metric_error)
        pixel_errors.append(pixel_error)
        rows.append(
            {
                "ponto_excluido": index + 1,
                "mundo_estimado_m": [round(float(v), 4) for v in estimated],
                "erro_metrico_cm": round(metric_error * 100.0, 3),
                "erro_pixel_px": round(pixel_error, 3),
            }
        )

    metric = np.array(metric_errors)
    return {
        "por_ponto": rows,
        "erro_metrico_cm_media": round(float(metric.mean()) * 100.0, 3),
        "erro_metrico_cm_max": round(float(metric.max()) * 100.0, 3),
        "erro_pixel_px_media": round(float(np.mean(pixel_errors)), 3),
        "erro_pixel_px_max": round(float(np.max(pixel_errors)), 3),
    }


# ---------------------------------------------------------------------------
# c) Monte Carlo
# ---------------------------------------------------------------------------


def monte_carlo(
    pixels: np.ndarray,
    world: np.ndarray,
    to_world: np.ndarray,
    to_pixels: np.ndarray,
) -> dict:
    """Perturba os cliques, reajusta H e mede o desvio no plano do campo.

    Para cada iteracao, os 6 pontos sao perturbados com ruido gaussiano
    (sigma em pixeis) e a homografia e reajustada. O desvio metrico e medido
    numa grelha fixa do campo, comparando o mapeamento perturbado com o de
    referencia -- quantifica a incerteza de calibracao propagada ao campo.
    A grelha e limitada aos pontos que caem dentro da imagem da camara.
    """
    rng = np.random.default_rng(MONTE_CARLO_SEED)
    grid = np.array(
        [
            (x, y)
            for y in (-10.0, -5.0, 0.0, 5.0, 10.0)
            for x in (-5.0, -2.5, 0.0, 2.5, 5.0)
        ]
    )
    grid_pixels = apply_homography(to_pixels, grid)
    visible = (
        (grid_pixels[:, 0] >= 0.0)
        & (grid_pixels[:, 0] < SOURCE_VIDEO_SIZE[0])
        & (grid_pixels[:, 1] >= 0.0)
        & (grid_pixels[:, 1] < SOURCE_VIDEO_SIZE[1])
    )
    grid = grid[visible]
    grid_pixels = grid_pixels[visible]

    deviations: list[np.ndarray] = []
    for _ in range(MONTE_CARLO_ITERATIONS):
        noisy_pixels = pixels + rng.normal(0.0, SIGMA_PX, pixels.shape)
        perturbed = fit_homography(noisy_pixels, world)
        estimate = apply_homography(perturbed, grid_pixels)
        deviations.append(np.linalg.norm(estimate - grid, axis=1))

    pooled = np.concatenate(deviations) * 100.0  # cm
    per_iteration_p95 = np.array([np.percentile(d, 95) * 100.0 for d in deviations])

    return {
        "sigma_px": SIGMA_PX,
        "iteracoes": MONTE_CARLO_ITERATIONS,
        "seed": MONTE_CARLO_SEED,
        "pontos_avaliacao": int(len(grid)),
        "pontos_totais_grelha": 25,
        "desvio_cm_p50": round(float(np.percentile(pooled, 50)), 3),
        "desvio_cm_p95": round(float(np.percentile(pooled, 95)), 3),
        "desvio_cm_p99": round(float(np.percentile(pooled, 99)), 3),
        "desvio_cm_media": round(float(pooled.mean()), 3),
        "desvio_cm_std": round(float(pooled.std()), 3),
        "p95_por_iteracao_cm_mediana": round(
            float(np.median(per_iteration_p95)), 3
        ),
    }


# ---------------------------------------------------------------------------
# d) Gradiente de resolucao espacial
# ---------------------------------------------------------------------------


def spatial_resolution(to_pixels: np.ndarray) -> dict:
    rows: list[dict] = []
    for y in (-10.0, -5.0, 0.0, 5.0, 10.0):
        for x in (-5.0, 0.0, 5.0):
            point = np.array([[x, y]])
            pixel = apply_homography(to_pixels, point)[0]
            visible = (
                0.0 <= pixel[0] < SOURCE_VIDEO_SIZE[0]
                and 0.0 <= pixel[1] < SOURCE_VIDEO_SIZE[1]
            )
            if not visible:
                rows.append(
                    {
                        "x_m": x,
                        "y_m": y,
                        "abs_y_m": abs(y),
                        "visivel": False,
                        "cm_por_px": None,
                    }
                )
                continue

            base = pixel
            dx = (
                apply_homography(to_pixels, point + [RESOLUTION_STEP_M, 0.0])[0]
                - base
            ) / RESOLUTION_STEP_M
            dy = (
                apply_homography(to_pixels, point + [0.0, RESOLUTION_STEP_M])[0]
                - base
            ) / RESOLUTION_STEP_M

            jacobian = np.column_stack([dx, dy])
            pixels_per_m = math.sqrt(abs(float(np.linalg.det(jacobian))))
            rows.append(
                {
                    "x_m": x,
                    "y_m": y,
                    "abs_y_m": abs(y),
                    "visivel": True,
                    "cm_por_px": round(100.0 / pixels_per_m, 3)
                    if pixels_per_m > 0
                    else None,
                }
            )

    by_abs_y: dict[str, float] = {}
    for level in (0.0, 5.0, 10.0):
        values = [
            row["cm_por_px"]
            for row in rows
            if row["abs_y_m"] == level and row["cm_por_px"] is not None
        ]
        by_abs_y[f"|y|={level:g}m"] = round(float(np.mean(values)), 3)

    return {
        "passo_m": RESOLUTION_STEP_M,
        "pontos": rows,
        "media_por_abs_y": by_abs_y,
    }


# ---------------------------------------------------------------------------
# Relatorio
# ---------------------------------------------------------------------------


def analyse_camera(
    pixels: np.ndarray, world: np.ndarray, stored: np.ndarray
) -> dict:
    sample = in_sample(pixels, world)
    to_world = sample.pop("_matriz_px_para_m")
    to_pixels = sample.pop("_matriz_m_para_px")
    sample["diferenca_matriz_guardada_max"] = round(
        float(np.max(np.abs(to_world - stored))), 6
    )

    return {
        "in_sample": sample,
        "leave_one_out": leave_one_out(pixels, world),
        "monte_carlo": monte_carlo(pixels, world, to_world, to_pixels),
        "resolucao_espacial": spatial_resolution(to_pixels),
    }


def print_report(result: dict) -> None:
    print("\n=== VALIDACAO GEOMETRICA E CALIBRACAO ===")
    print(f"Fonte de pontos: {SRC_HOMOGRAFIAS}")
    print(f"Matrizes: {HOMOG_JSON}")

    print("\n[a] Erro in-sample (6 pontos)")
    print(
        f"{'Camara':7s} {'MRE px (media +- std)':22s} "
        f"{'Residuo metrico cm (media +- std)':34s} {'max cm':>8s} {'|dH|max':>9s}"
    )
    for name in ("cam1", "cam2"):
        sample = result[name]["in_sample"]
        print(
            f"{name.upper():7s} "
            f"{sample['mre_px_media']:6.3f} +- {sample['mre_px_std']:<6.3f}      "
            f"{sample['residuo_metrico_cm_media']:8.3f} +- "
            f"{sample['residuo_metrico_cm_std']:<8.3f}          "
            f"{sample['residuo_metrico_cm_max']:8.3f} "
            f"{sample['diferenca_matriz_guardada_max']:9.2e}"
        )

    print("\n[b] Validacao out-of-sample Leave-One-Out (5 pontos por ajuste)")
    print(
        f"{'Camara':7s} {'Erro metrico cm medio':>23s} {'max':>8s} "
        f"{'Erro px medio':>15s} {'max':>8s}"
    )
    for name in ("cam1", "cam2"):
        loo = result[name]["leave_one_out"]
        print(
            f"{name.upper():7s} {loo['erro_metrico_cm_media']:>23.2f} "
            f"{loo['erro_metrico_cm_max']:>8.2f} "
            f"{loo['erro_pixel_px_media']:>15.2f} {loo['erro_pixel_px_max']:>8.2f}"
        )

    print(
        f"\n[c] Monte Carlo (sigma={SIGMA_PX:.1f} px, "
        f"{MONTE_CARLO_ITERATIONS} iteracoes, grelha 5x5 visivel no campo)"
    )
    print(
        f"{'Camara':7s} {'pontos':>7s} {'p50 (cm)':>10s} {'p95 (cm)':>10s} "
        f"{'p99 (cm)':>10s} {'media':>8s} {'std':>8s}"
    )
    for name in ("cam1", "cam2"):
        mc = result[name]["monte_carlo"]
        print(
            f"{name.upper():7s} {mc['pontos_avaliacao']:>7d} "
            f"{mc['desvio_cm_p50']:>10.2f} "
            f"{mc['desvio_cm_p95']:>10.2f} {mc['desvio_cm_p99']:>10.2f} "
            f"{mc['desvio_cm_media']:>8.2f} {mc['desvio_cm_std']:>8.2f}"
        )

    print("\n[d] Resolucao espacial no chao (cm/px) -- media por |y|")
    print(f"{'Camara':7s} {'|y|=0m':>9s} {'|y|=5m':>9s} {'|y|=10m':>10s}")
    for name in ("cam1", "cam2"):
        media = result[name]["resolucao_espacial"]["media_por_abs_y"]
        print(
            f"{name.upper():7s} {media['|y|=0m']:>9.2f} "
            f"{media['|y|=5m']:>9.2f} {media['|y|=10m']:>10.2f}"
        )

    print("\nResolucao detalhada (cm/px) por ponto do campo")
    header = "y\\x     " + "".join(f"{x:>10.1f}" for x in (-5.0, 0.0, 5.0))
    print(header)
    for name in ("cam1", "cam2"):
        print(f"  {name.upper()}")
        for y in (-10.0, -5.0, 0.0, 5.0, 10.0):
            values = [
                row["cm_por_px"]
                for row in result[name]["resolucao_espacial"]["pontos"]
                if row["y_m"] == y
            ]
            cells = "".join(
                f"{value:>10.2f}" if value is not None else f"{'--':>10s}"
                for value in values
            )
            print(f"{y:>7.1f} {cells}")


def main() -> None:
    calibration = load_calibration()
    stored = stored_homographies()

    result: dict = {
        "schema_version": "1.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "generator": "src/validacao_metrica.py",
        "fonte_pontos": str(SRC_HOMOGRAFIAS).replace("\\", "/"),
        "fonte_matrizes": str(HOMOG_JSON).replace("\\", "/"),
        "definicoes": {
            "mre_px": (
                "erro de reprojeccao em pixeis: homografia mundo->pixel "
                "ajustada de forma independente, avaliada nos 6 pontos"
            ),
            "residuo_metrico_cm": (
                "|H(px) - mundo| para H px->m ajustada nos 6 pontos"
            ),
            "loo": "ajuste com 5 pontos, avaliacao no ponto excluido",
            "monte_carlo": (
                "cliques perturbados com N(0, sigma_px), H reajustada e "
                "desvio medido numa grelha 5x5 do campo (pontos visiveis)"
            ),
            "resolucao_espacial": "cm/px local via Jacobiano de mundo->pixel",
        },
    }

    for name in ("cam1", "cam2"):
        result[name] = analyse_camera(
            calibration[name]["pixels"],
            calibration[name]["world"],
            stored[name],
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=4, ensure_ascii=False)

    print_report(result)
    print(f"\n[SUCESSO] Metricas guardadas em {OUT_JSON}")


if __name__ == "__main__":
    main()
