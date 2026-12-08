import cv2
import numpy as np
import json

# Pontos 2D que clicaste
pts1_2d = np.array([(860, 546), (1529, 817), (644, 457), (268, 519), (945, 406), (1248, 461)], dtype=np.float32)
pts2_2d = np.array([(712, 576), (486, 495), (1378, 821), (79, 569), (796, 437), (113, 729)], dtype=np.float32)

# Coordenadas reais 3D (X, Y, Z=0)
pts1_3d = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -6.95, 0.0),
    (0.0, 6.95, 0.0),
    (-5.0, 6.95, 0.0),
    (5.0, 6.95, 0.0),
    (5.0, 0.0, 0.0)
], dtype=np.float32)

pts2_3d = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -6.95, 0.0),
    (0.0, 6.95, 0.0),
    (-5.0, -6.95, 0.0),
    (5.0, -6.95, 0.0),
    (-5.0, 0.0, 0.0)
], dtype=np.float32)

# Definição aproximada da matriz intrínseca K para sensor 1920x1200
f = 1000.0  # distância focal aproximada em píxeis
cx = 1920.0 / 2
cy = 1200.0 / 2
K = np.array([[f, 0, cx],
              [0, f, cy],
              [0, 0, 1]], dtype=np.float32)
dist_coeffs = np.zeros(4, dtype=np.float32)

def calcular_matriz_pnp(pts_2d, pts_3d, K, dist):
    # Encontrar vetores de rotação (rvec) e translação (tvec)
    _, rvec, tvec = cv2.solvePnP(pts_3d, pts_2d, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    R, _ = cv2.Rodrigues(rvec)
    Rt = np.hstack((R, tvec))
    P = np.dot(K, Rt)
    return P

# Calcular matrizes de projeção 3D usando solvePnP
P1 = calcular_matriz_pnp(pts1_2d, pts1_3d, K, dist_coeffs)
P2 = calcular_matriz_pnp(pts2_2d, pts2_3d, K, dist_coeffs)

# Guardar matrizes 3D
output_data = {
    "P1": P1.tolist(),
    "P2": P2.tolist()
}
with open("projection_matrices_3d.json", "w") as f_out:
    json.dump(output_data, f_out, indent=4)
print("Matrizes 3D salvas com solvePnP")

# Função de teste de triangulação
def triangular_ponto(u1, v1, u2, v2, P1, P2):
    p1 = np.array([[u1], [v1]], dtype=np.float32)
    p2 = np.array([[u2], [v2]], dtype=np.float32)
    pts4d = cv2.triangulatePoints(P1, P2, p1, p2)
    pts3d = pts4d[:3] / pts4d[3]
    return pts3d.flatten()

# Testar a reconstrução do Ponto 3 (T longe de serviço)
coord_3d_estimada = triangular_ponto(644, 457, 1378, 821, P1, P2)

print("\n=== Teste de Triangulação 3D com solvePnP ===")
print(f"Coordenada real esperada: [0.0, 6.95, 0.0]")
print(f"Coordenada reconstruída:  [{coord_3d_estimada[0]:.3f}, {coord_3d_estimada[1]:.3f}, {coord_3d_estimada[2]:.3f}]")