import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,       # 视频流模式
    max_num_hands=2,               # 最多识别两只手
    min_detection_confidence=0.5,  # 检测可信度阈值
    min_tracking_confidence=0.5,    # 跟踪可信度阈值
)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("无法读取摄像头帧")
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

    cv2.imshow("MediaPipe Hands Demo", image)
    if cv2.waitKey(5) & 0xFF == 27:  # 按 ESC 退出
        break

cap.release()
cv2.destroyAllWindows()
