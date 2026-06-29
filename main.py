import cv2
import json
import numpy as np
import os
from tensorflow.keras.models import load_model
from utils.Live_traslation import mp_holistic,mediapipe_detection,draw_styled_landmarks,extract_landmarks,prob_viz,draw_thai_text
from utils.gemini import translate_sign_to_sentence

# โหลด actions พร้อมตำแหน่งจากไฟล์ JSON
actions_path = os.path.join('models','index.json')
with open(actions_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

# แปลงเป็น numpy array ของชื่อ action
actions = np.array([item['action'] for item in data])

# ถ้าต้องการตำแหน่ง ก็เข้าถึง item['position'] ได้เลย เช่น
positions = np.array([item['position'] for item in data])

model = load_model(os.path.join('models','action.h5'))

# 1. New detection variables
import time
from collections import deque, Counter

sequence = []
sentence = []
threshold = 0.8
frame_counter = 0
thai_sentence = ""


# ปรับค่าตามต้องการ
stability_frames = 8       # พิจารณา N เฟรมล่าสุด
required_count = 6         # ต้องมีคำเดียวกันอย่างน้อย 6 ใน 8 เฟรม
cooldown_time = 2         # วินาที หยุดรับคำใหม่หลังยอมรับแล้ว
pred_buffer = deque(maxlen=stability_frames)  # เก็บ label ที่โมเดลทาย
last_detected_time = 0
last_action = None

cap = cv2.VideoCapture(0)

# Set mediapipe model 
with mp_holistic.Holistic(min_detection_confidence=0.5,
                          min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():

        # Read feed
        ret, frame = cap.read()

        # Make detections
        image, results = mediapipe_detection(frame, holistic)
        
        # Draw landmarks
        draw_styled_landmarks(image, results)
        
        # 2. Prediction logic
        keypoints = extract_landmarks(results)

        if keypoints is not None and np.any(keypoints != 0):
            sequence.append(keypoints)
            sequence = sequence[-30:]   # เก็บล่าสุด 30 เฟรม
        else:
            # ถ้าไม่เจอมือ -> reset
            sequence = []
            pred_buffer.clear()
            last_action = None
                            
        if len(sequence) == 30:
            res = model.predict(np.expand_dims(sequence, axis=0))[0]
            pred_idx = int(np.argmax(res))
            pred_label = actions[pred_idx]
            pred_conf = float(res[pred_idx])

            # เก็บ prediction ปัจจุบัน (หรือ None ถ้า confidence ต่ำกว่าค่า threshold)
            if pred_conf > threshold and pred_label != 'None':
                pred_buffer.append(pred_label)
            else:
                pred_buffer.append(None)

            # ตรวจสอบ stability / majority vote
            if len(pred_buffer) == stability_frames:
                counts = Counter(pred_buffer)
                most_common_label, cnt = counts.most_common(1)[0]

                if (most_common_label is not None and
                    most_common_label != 'None' and
                    cnt >= required_count and
                    most_common_label != last_action and
                    (time.time() - last_detected_time) > cooldown_time):

                    # ยอมรับคำ
                    sentence.append(most_common_label)
                    last_action = most_common_label
                    last_detected_time = time.time()

                    # กันซ้ำทันที
                    sequence = []
                    pred_buffer.clear()

            # Viz probabilities
            image = prob_viz(res, actions, image, frame_counter, threshold)
            frame_counter += 1

        # 3. แสดงผลข้อความ
        cv2.rectangle(image, (0,0), (640, 40), (144, 0, 91), -1)
        image = draw_thai_text(image, ' '.join(sentence), (10, 5),
                                font_size=32, color=(255,255,255))

        if thai_sentence:
            image = draw_thai_text(image, thai_sentence, (300, 400),
                                    font_size=48, color=(255,255,255),
                                   bottom=True, center=True)

        # Show to screen
        cv2.imshow('OpenCV Feed', image)

        key = cv2.waitKey(10) & 0xFF

        # Break gracefully
        if key == ord('q'):
            break
        elif key == ord('t'):  # กด t เพื่อแปล
            if len(sentence) > 0:
                thai_sentence = translate_sign_to_sentence(sentence)
                print("แปลเป็นประโยค:", thai_sentence)
                sentence = []  # ล้างคำดิบหลังแปล
        elif key == ord('d'):  # กด d เพื่อลบทีละคำ
            if len(sentence) > 0:
                sentence.pop()
        elif key == ord('a'):  # กด a เพื่อลบทั้งหมด
            sentence = []
        elif cv2.getWindowProperty("OpenCV Feed", cv2.WND_PROP_VISIBLE) < 1:
            break

        # ✅ จำกัดจำนวนคำในประโยคไม่เกิน 5
        if len(sentence) > 5:
            sentence = sentence[-5:]

    cap.release()
    cv2.destroyAllWindows()
