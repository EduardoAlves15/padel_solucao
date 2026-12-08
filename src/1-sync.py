import cv2

# "sync_test_cam1.jpg" e depois para "sync_test_cam2.jpg"
image_path = "sync_test_cam2.jpg"
img = cv2.imread(image_path)
pontos = []

def clique(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        pontos.append((x, y))
        print(f"Ponto {len(pontos)}: {x}, {y}")
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(img, str(len(pontos)), (x + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("Selecione os 6 pontos de calibracao", img)

cv2.imshow("Selecione os 6 pontos de calibracao", img)
cv2.setMouseCallback("Selecione os 6 pontos de calibracao", clique)
cv2.waitKey(0)
cv2.destroyAllWindows()

print(f"\nLista de pontos para {image_path}:")
print(pontos)