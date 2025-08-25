import cv2
import mediapipe as mp

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1)

# Distance calculation between two landmarks
def calc_distance(p1, p2):
    return ((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2) ** 0.5

# Detect finger states (open/closed)
def get_finger_states(landmarks):
    states = []

    # Thumb (x-axis)
    if landmarks[4].x < landmarks[3].x:
        states.append(1)  # Open
    else:
        states.append(0)  # Closed

    # Other fingers (y-axis)
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    for tip, pip in zip(finger_tips, finger_pips):
        if landmarks[tip].y < landmarks[pip].y:
            states.append(1)
        else:
            states.append(0)

    return states  # [thumb, index, middle, ring, pinky]

# Detect gesture based on states and distances
def detect_gesture(states, landmarks):
    t, i, m, r, p = states

    # Distances for special gestures
    dist_thumb_index = calc_distance(landmarks[4], landmarks[8])
    dist_thumb_pinky = calc_distance(landmarks[4], landmarks[20])

    if states == [0, 0, 0, 0, 0]:
        return "Fist ✊"
    elif states == [1, 1, 1, 1, 1]:
        return "Open Palm ✋"
    elif states == [1, 0, 0, 0, 0]:
        return "Thumbs Up 👍"
    elif states == [0, 1, 1, 0, 0]:
        return "Victory ✌️"
    elif states == [0, 1, 0, 0, 0]:
        return "Pointing 👆"
    elif states == [1, 1, 0, 0, 0] and dist_thumb_index < 0.05:
        return "OK Sign 👌"
    elif states == [1, 0, 0, 0, 1] and dist_thumb_pinky < 0.06:
        return "Pinch 🤏"
    elif states == [1, 1, 0, 0, 1]:
        return "I Love You 🤟"
    else:
        return "Gesture: Unknown"

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get finger states and gesture
            finger_states = get_finger_states(hand_landmarks.landmark)
            gesture = detect_gesture(finger_states, hand_landmarks.landmark)

            # Show gesture
            cv2.putText(frame, gesture, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)

            # Show each finger state (for debug)
            for i, state in enumerate(finger_states):
                txt = f"{['Thumb','Index','Middle','Ring','Pinky'][i]}: {'Open' if state else 'Closed'}"
                cv2.putText(frame, txt, (10, 80 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.imshow("Hand Gesture Detection - Divya's Project", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
