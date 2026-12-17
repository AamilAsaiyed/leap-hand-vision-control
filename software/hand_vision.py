"""
hand_vision.py  —  Webcam → MediaPipe (Tasks API, v0.10.x) → flex ratios

FIRST RUN ONLY: downloads hand_landmarker.task model (~8 MB) automatically.
Can be run standalone to test camera without LEAP connected.
"""

import cv2
import mediapipe as mp
import numpy as np
import urllib.request
import os

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker, HandLandmarkerOptions, RunningMode,
    HandLandmarksConnections, drawing_utils, drawing_styles,
)

# ── Model file (downloaded once) ─────────────────────────────────────────────
MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading hand landmark model (~8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")

# ── Landmark indices for each finger (base, mid1, mid2, tip) ─────────────────
FINGER_LM = {
    "Index":  [5,  6,  7,  8],
    "Middle": [9,  10, 11, 12],
    "Ring":   [13, 14, 15, 16],
    "Thumb":  [1,  2,  3,  4],
}

def angle_between(a, b, c):
    """Angle at b in the a-b-c chain (degrees)."""
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos_val = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0)))

def compute_flex_ratios(landmarks):
    """
    landmarks: list of NormalizedLandmark (from result.hand_landmarks[0])
    Returns dict: finger_name -> flex ratio [0.0=open, 1.0=closed]
    """
    ratios = {}
    for name, ids in FINGER_LM.items():
        p = [(landmarks[i].x, landmarks[i].y, landmarks[i].z) for i in ids]
        a1 = angle_between(p[0], p[1], p[2])
        a2 = angle_between(p[1], p[2], p[3])
        def to_ratio(a):
            return 1.0 - float(np.clip((a - 70.0) / (160.0 - 70.0), 0.0, 1.0))
        ratios[name] = (to_ratio(a1) + to_ratio(a2)) / 2.0
    return ratios


class HandVision:
    def __init__(self, camera_index=0, show_window=True):
        ensure_model()
        self.show_window   = show_window
        self.hand_detected = False
        self.latest_ratios = {name: 0.0 for name in FINGER_LM}

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = HandLandmarker.create_from_options(options)
        self.cap = cv2.VideoCapture(camera_index)

    def update(self):
        """Call once per loop. Returns False if camera read fails."""
        ret, frame = self.cap.read()
        if not ret:
            return False

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = self.detector.detect(mp_image)

        if result.hand_landmarks:
            self.hand_detected = True
            lm = result.hand_landmarks[0]
            self.latest_ratios = compute_flex_ratios(lm)

            if self.show_window:
                # Draw landmarks on frame
                drawing_utils.draw_landmarks(
                    frame, lm,
                    HandLandmarksConnections.HAND_CONNECTIONS,
                )
                for i, (name, ratio) in enumerate(self.latest_ratios.items()):
                    bar = int(ratio * 150)
                    cv2.rectangle(frame, (10, 30 + i*30), (10 + bar, 52 + i*30), (0, 200, 100), -1)
                    cv2.putText(frame, f"{name}: {ratio:.2f}", (170, 48 + i*30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        else:
            self.hand_detected = False

        if self.show_window:
            label = "Hand detected" if self.hand_detected else "No hand"
            color = (0, 200, 100) if self.hand_detected else (0, 0, 220)
            cv2.putText(frame, label, (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imshow("LEAP Hand Mirror", frame)

        return True

    def release(self):
        self.cap.release()
        cv2.destroyAllWindows()
        self.detector.close()


# ── Standalone camera test ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Camera test — press Q to quit.")
    vision = HandVision(camera_index=0, show_window=True)
    while True:
        vision.update()
        print("\r" + "  ".join(f"{k}:{v:.2f}" for k, v in vision.latest_ratios.items()), end="")
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    vision.release()
