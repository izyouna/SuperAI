import cv2
import numpy as np
import os
from matplotlib import pyplot as plt
import time
import mediapipe as mp
import sklearn
import tensorflow
from PIL import ImageFont, ImageDraw, Image
from tqdm import tqdm

mp_holistic = mp.solutions.holistic # Holistic model
mp_drawing = mp.solutions.drawing_utils # Drawing utilities

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # เปลี่ยนสี BGR 2 RGB
    image.flags.writeable = False                  # ภาพไม่สามารถเขียนได้
    results = model.process(image)                 # Make prediction
    image.flags.writeable = True                   # ภาพที่เขียนได้
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) # COLOR COVERSION RGB 2 BGR
    return image, results

def draw_landmarks(image, results):
    mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION) # Draw face connections
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS) # Draw pose connections
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS) # Draw left hand connections
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS) # Draw right hand connections

def draw_styled_landmarks(image, results):
    # Draw face connections
    mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION, 
                             mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1), 
                             mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1)
                             ) 
    # Draw pose connections
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                             mp_drawing.DrawingSpec(color=(80,22,10), thickness=2, circle_radius=4), 
                             mp_drawing.DrawingSpec(color=(80,44,121), thickness=2, circle_radius=2)
                             ) 
    # Draw left hand connections
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                             mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4), 
                             mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2)
                             ) 
    # Draw right hand connections  
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                             mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4), 
                             mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
                             ) 
    
def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, face, lh, rh])

def draw_thai_text(img, text, position, font_path='./angsana.ttc', font_size=32, color=(0,255,0), bottom=False, center=False):
    # แปลงจาก OpenCV (BGR) เป็น Pillow (RGB)
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    # โหลดฟอนต์
    font = ImageFont.truetype(font_path, font_size)

    # ใช้ textbbox แทน textsize
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    img_w, img_h = img_pil.size

    if bottom:  # subtitle style
        margin = 30  # ระยะห่างจากขอบล่าง
        x = (img_w - text_w) // 2 if center else 10
        y = img_h - text_h - margin
        position = (x, y)
    elif center:  # กลางจอเป๊ะ
        position = ((img_w - text_w) // 2, (img_h - text_h) // 2)
    elif position is None:
        position = (10, 10)  # default มุมซ้ายบน

    # วาดข้อความ
    draw.text(position, text, font=font, fill=color)

    # แปลงกลับเป็น OpenCV
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def prob_viz(res, actions, input_frame, frame_counter, threshold):
    output_frame = input_frame.copy()
    res = res.flatten()
    num_classes = min(len(res), len(actions))

    def get_bar_color(prob):
        if prob < 0.25:
            return (0, 0, 255)       # แดง
        elif prob < 0.5:
            return (0, 165, 255)     # ส้ม
        elif prob < 0.75:
            return (0, 255, 255)     # เหลือง
        else:
            return (0, 255, 0)       # เขียว

    max_prob = max(res)
    max_index = res.argmax()

    if max_prob > threshold:
        prob = float(res[max_index])
        bar_color = get_bar_color(prob)
        cv2.rectangle(output_frame, (0, 60), (int(prob * 100), 90), bar_color, -1)
        output_frame = draw_thai_text(output_frame, actions[max_index], (5, 50), font_path='./angsana.ttc', font_size=36, color=(255,255,255))
    else:
        current_action = frame_counter // 10 % num_classes
        prob = float(res[current_action])
        bar_color = get_bar_color(prob)
        cv2.rectangle(output_frame, (0, 60), (int(prob * 100), 90), bar_color, -1)
        output_frame = draw_thai_text(output_frame, actions[current_action], (5, 50), font_path='./angsana.ttc', font_size=36, color=(255,255,255))

    return output_frame

def extract_landmarks(results):
    """
    Extract reduced landmarks (pose, hands, selected face points)
    keeping only x,y (no z, no visibility).
    """
    important_face_landmarks = [
        33, 133, 159, 145, 153, 144,          # Right eye
        362, 263, 386, 374, 380, 373,         # Left eye
        70, 63, 105, 66, 107,                 # Right eyebrow
        295, 282, 320, 285, 318,              # Left eyebrow
        1, 168, 197, 4,                       # Nose bridge and tip
        78, 308, 13, 14, 81, 311              # Mouth and lips
    ]

    # Pose indices (remove lower body + head extra points)
    indices_to_remove1 = np.arange(23, 33)
    indices_to_remove2 = np.arange(0, 11)
    pose_indices_to_keep = [i for i in range(33) if i not in indices_to_remove1 and i not in indices_to_remove2]

    # Pose
    if results.pose_landmarks:
        pose = [(lm.x, lm.y) for i, lm in enumerate(results.pose_landmarks.landmark) if i in pose_indices_to_keep]
    else:
        pose = [(0,0)] * len(pose_indices_to_keep)

    # Face
    if results.face_landmarks:
        face_all = results.face_landmarks.landmark
        face = [(face_all[i].x, face_all[i].y) for i in important_face_landmarks]
    else:
        face = [(0,0)] * len(important_face_landmarks)

    # Hands
    if results.left_hand_landmarks:
        left_hand = [(lm.x, lm.y) for lm in results.left_hand_landmarks.landmark]
    else:
        left_hand = [(0,0)] * 21

    if results.right_hand_landmarks:
        right_hand = [(lm.x, lm.y) for lm in results.right_hand_landmarks.landmark]
    else:
        right_hand = [(0,0)] * 21

    combined = np.array(pose + left_hand + right_hand + face).flatten()
    return combined

def transform_keypoints(old_keypoints):
    """
    แปลง keypoints (1662 features) จาก extract_keypoints
    ให้เหลือ subset แบบ extract_landmarks (pose, face selected, hands)
    """
    # ----- 1. Pose (33 x 4) -----
    pose = old_keypoints[:33*4].reshape(33, 4)   # (33, [x,y,z,v])
    indices_to_remove1 = np.arange(23, 33)
    indices_to_remove2 = np.arange(0, 11)
    pose_indices_to_keep = [i for i in range(33) if i not in indices_to_remove1 and i not in indices_to_remove2]
    pose_xy = pose[pose_indices_to_keep, :2]     # เอาเฉพาะ (x,y)

    # ----- 2. Face (468 x 3) -----
    face = old_keypoints[33*4 : 33*4 + 468*3].reshape(468, 3)   # (468, [x,y,z])
    important_face_landmarks = [
        33, 133, 159, 145, 153, 144,          # Right eye
        362, 263, 386, 374, 380, 373,         # Left eye
        70, 63, 105, 66, 107,                 # Right eyebrow
        295, 282, 320, 285, 318,              # Left eyebrow
        1, 168, 197, 4,                       # Nose bridge and tip
        78, 308, 13, 14, 81, 311              # Mouth and lips
    ]
    face_xy = face[important_face_landmarks, :2]

    # ----- 3. Left hand (21 x 3) -----
    lh = old_keypoints[33*4 + 468*3 : 33*4 + 468*3 + 21*3].reshape(21, 3)
    lh_xy = lh[:, :2]

    # ----- 4. Right hand (21 x 3) -----
    rh = old_keypoints[-63:].reshape(21, 3)
    rh_xy = rh[:, :2]

    # Combine
    combined = np.concatenate([pose_xy, lh_xy, rh_xy, face_xy], axis=0).flatten()
    return combined

def convert_dataset(KEYPOINT_PATH, NEW_KEYPOINT_PATH, actions, num_sequences, sequence_length):
    for action in actions:
        for seq in range(num_sequences):
            old_folder = os.path.join(KEYPOINT_PATH, action, str(seq))
            new_folder = os.path.join(NEW_KEYPOINT_PATH, action, str(seq))
            os.makedirs(new_folder, exist_ok=True)

            for frame_num in range(sequence_length):
                old_path = os.path.join(old_folder, f"{frame_num}.npy")
                new_path = os.path.join(new_folder, f"{frame_num}.npy")

                if os.path.exists(old_path):
                    old_kp = np.load(old_path)
                    new_kp = transform_keypoints(old_kp)
                    np.save(new_path, new_kp)



