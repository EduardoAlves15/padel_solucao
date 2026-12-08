import cv2

video1_path = r"C:\Users\edual\Downloads\videos cam1\2026-06-24 19-13-24.mp4"
video2_path = r"C:\Users\edual\Downloads\videos cam2\2026-06-24 19-13-24.mp4"

cap1 = cv2.VideoCapture(video1_path)
cap2 = cv2.VideoCapture(video2_path)

fps1 = cap1.get(cv2.CAP_PROP_FPS)
fps2 = cap2.get(cv2.CAP_PROP_FPS)
frames1 = cap1.get(cv2.CAP_PROP_FRAME_COUNT)
frames2 = cap2.get(cv2.CAP_PROP_FRAME_COUNT)

print(f"CAM1 FPS: {fps1} Frames: {frames1}")
print(f"CAM2 FPS: {fps2} Frames: {frames2}")

# cam1 está adiantada 5 frames por isso somamos 5 ao frame de teste
target_frame_cam2 = 1000
target_frame_cam1 = target_frame_cam2 + 5

cap1.set(cv2.CAP_PROP_POS_FRAMES, target_frame_cam1)
cap2.set(cv2.CAP_PROP_POS_FRAMES, target_frame_cam2)

ret1, frame1 = cap1.read()
ret2, frame2 = cap2.read()

if ret1 and ret2:
    cv2.imwrite("sync_test_cam1.jpg", frame1)
    cv2.imwrite("sync_test_cam2.jpg", frame2)
    print("imagens de teste guardadas")
else:
    print("erro ao ler os frames")

cap1.release()
cap2.release()