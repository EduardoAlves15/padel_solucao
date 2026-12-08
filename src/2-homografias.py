"""Pontos de calibracao e homografias do campo (CAM1 e CAM2).

Este modulo guarda apenas os dados e funcoes de apoio: importa-lo nao grava
nem imprime nada, para que possa ser reutilizado por ``validacao_metrica.py``.
Correr diretamente mantem o comportamento original (calcula as matrizes e
grava ``homography_matrices.json`` no diretorio de trabalho).
"""

import json

import cv2
import numpy as np

# pontos clicados por ti (2D)
pts_cam1_2d = np.array(
    [(860, 546), (1529, 817), (644, 457), (268, 519), (945, 406), (1248, 461)],
    dtype=np.float32,
)
pts_cam2_2d = np.array(
    [(712, 576), (486, 495), (1378, 821), (79, 569), (796, 437), (113, 729)],
    dtype=np.float32,
)

# coordenadas reais correspondentes em metros (3D flat Z=0)
pts_cam1_3d = np.array(
    [
        (0.0, 0.0),  # 1: Centro da rede
        (0.0, -6.95),  # 2: T perto
        (0.0, 6.95),  # 3: T longe
        (-5.0, 6.95),  # 4: Canto longe esquerdo (banner)
        (5.0, 6.95),  # 5: Canto longe direito (logos)
        (5.0, 0.0),  # 6: Base poste direito
    ],
    dtype=np.float32,
)

pts_cam2_3d = np.array(
    [
        (0.0, 0.0),  # 1: Centro da rede
        (0.0, -6.95),  # 2: T perto (banner)
        (0.0, 6.95),  # 3: T longe (logos)
        (-5.0, -6.95),  # 4: Canto longe esquerdo (banner)
        (5.0, -6.95),  # 5: Canto longe direito (logos - corrigido)
        (-5.0, 0.0),  # 6: Base poste esquerdo (banner)
    ],
    dtype=np.float32,
)


# funcao para calcular erro medio de reprojeccao em metros
def calcular_erro(pts_2d, pts_3d, H):
    erros = []
    for p2d, p3d in zip(pts_2d, pts_3d):
        p_homo = np.array([p2d[0], p2d[1], 1.0])
        p_real = np.dot(H, p_homo)
        p_real /= p_real[2]  # normalizar
        dist = np.linalg.norm(p_real[:2] - p3d)
        erros.append(dist)
    return np.mean(erros)


def main():
    # calcular as matrizes de homografia
    H1, _ = cv2.findHomography(pts_cam1_2d, pts_cam1_3d)
    H2, _ = cv2.findHomography(pts_cam2_2d, pts_cam2_3d)

    erro1 = calcular_erro(pts_cam1_2d, pts_cam1_3d, H1)
    erro2 = calcular_erro(pts_cam2_2d, pts_cam2_3d, H2)

    print(f"Erro medio CAM1: {erro1:.3f} metros ({erro1 * 100:.1f} cm)")
    print(f"Erro medio CAM2: {erro2:.3f} metros ({erro2 * 100:.1f} cm)")

    # guardar matrizes para usar nos passos seguintes de tracking 3D
    output_data = {"H1": H1.tolist(), "H2": H2.tolist()}

    with open("homography_matrices.json", "w") as f:
        json.dump(output_data, f, indent=4)
    print("matrizes guardadas em homography_matrices.json")


if __name__ == "__main__":
    main()
