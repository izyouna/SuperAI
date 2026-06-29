import cv2
import numpy as np
import os
from matplotlib import pyplot as plt
import time
import mediapipe as mp
import sklearn
import tensorflow
from PIL import ImageFont, ImageDraw, Image
from utils.Live_traslation import mp_holistic,mp_drawing,mediapipe_detection,draw_landmarks,draw_styled_landmarks,draw_thai_text,extract_keypoints,extract_landmarks

def DataCapture(DATA_PATH,VIDEO_PATH,KEYPOINT_PATH,actions,no_sequences,sequence_length,start_folder):
    cap = cv2.VideoCapture(0)
    # Set mediapipe model 
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        
        # NEW LOOP
        # Loop through actions
        for action in actions:
            # Loop through sequences aka videos
            for sequence in range(start_folder, start_folder+no_sequences):

                # ตรวจสอบ keypoints ครบหรือ video มีอยู่แล้ว
                npy_folder = os.path.join(KEYPOINT_PATH, action, str(sequence))
                npy_files = [os.path.join(npy_folder, f"{i}.npy") for i in range(sequence_length)]
                video_path = os.path.join(VIDEO_PATH, action, f'{action}_video{sequence}.mp4')

                if all(os.path.exists(f) for f in npy_files) or os.path.exists(video_path):
                    print(f"Sequence {sequence} ของ action '{action}' มีอยู่แล้ว → ข้ามไป")
                    continue

                if sequence % 10 == 0 or sequence == start_folder:
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        frame = draw_thai_text(frame, f"หยุดพัก: sequence {sequence} ของ {action}", (50, 100), font_size=36, color=(0,255,255))
                        frame = draw_thai_text(frame, "กด C เพื่อเริ่มบันทึกต่อ", (50, 160), font_size=28, color=(0,255,0))
                        cv2.imshow('OpenCV Feed', frame)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord('c'):
                            break
                        elif key == ord('q'):  # เผื่อกดออก
                            cap.release()
                            cv2.destroyAllWindows()
                            return


                # สร้าง VideoWriter
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_path = os.path.join(VIDEO_PATH, action,f'{action}_video{sequence}.mp4')
                frame_width = int(cap.get(3))
                frame_height = int(cap.get(4))
                out = cv2.VideoWriter(video_path, fourcc, 10.0, (frame_width, frame_height))

                start_time = time.time()

                # Loop through video length aka sequence length
                for frame_num in range(sequence_length):

                    # Read feed
                    ret, frame = cap.read()

                    # Make detections
                    image, results = mediapipe_detection(frame, holistic)

                    # Draw landmarks
                    draw_styled_landmarks(image, results)


                    # NEW Apply wait logic
                    if frame_num == 0: 
                        image = draw_thai_text(image, 'เริ่มต้นเก็บข้อมูล', (120, 200), font_size=36, color=(0,255,0))

                        image = draw_thai_text(image, f'กำลังเก็บข้อมูล {action} วิดีโอลำดับ {sequence}', (15, 12), font_size=28, color=(0,0,255))

                        # Show to screen
                        cv2.imshow('OpenCV Feed', image)
                        cv2.waitKey(500)
                    else: 
                        image = draw_thai_text(image, f'กำลังเก็บข้อมูล {action} วิดีโอลำดับ {sequence}', (15, 12), font_size=28, color=(0,0,255))

                        # Show to screen
                        cv2.imshow('OpenCV Feed', image)
                    
                    out.write(frame) #บันทึกวิดีโอ

                    # NEW Export keypoints
                    keypoints = extract_landmarks(results)
                    npy_path = os.path.join(KEYPOINT_PATH, action, str(sequence), str(frame_num))
                    np.save(npy_path, keypoints)

                    # Break gracefully
                    if cv2.waitKey(10) & 0xFF == ord('q'):
                        break

                end_time = time.time()
                elapsed_time = end_time - start_time
                print(elapsed_time)
                # ปิด video writer หลังจบ sequence
                out.release()
                        
        cap.release()
        cv2.destroyAllWindows()

