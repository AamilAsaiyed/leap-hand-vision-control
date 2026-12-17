"""
rps_vision.py  —  Rock/Paper/Scissors gesture classifier
Uses MediaPipe hand landmarks to classify gesture with high accuracy.

Classification logic:
- Counts extended fingers using fingertip-vs-knuckle vertical comparison
- Rock   = 0 fingers extended
- Scissors = 2 fingers extended (index + middle only)
- Paper  = 4+ fingers extended
- Uses stability buffer: gesture must hold for N frames before confirmed
"""

import cv2
import mediapipe as mp
import numpy as np
import urllib.request
import os
from collections import deque

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker, HandLandmarkerOptions, RunningMode,
    HandLandmarksConnections, drawing_utils, drawing_styles,
)

MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand landmark model (~8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Done.")

GESTURES    = ["Rock", "Paper", "Scissors"]
WINS_AGAINST = {
    "Rock":     "Paper",
    "Paper":    "Scissors",
    "Scissors": "Rock",
}
EMOJI = {"Rock": "✊", "Paper": "🖐", "Scissors": "✌"}

# Fingertip and PIP landmark IDs
FINGERTIPS = [8, 12, 16, 20]   # Index, Middle, Ring, Pinky
FINGER_PIP = [6, 10, 14, 18]   # corresponding PIP joints
THUMB_TIP  = 4
THUMB_IP   = 3
THUMB_MCP  = 2


def finger_extended(landmarks, tip_id, pip_id):
    """
    A finger is extended if its tip is further from wrist than its PIP joint.
    Uses y-coordinate (lower y = higher on screen = more extended).
    """
    tip = landmarks[tip_id]
    pip = landmarks[pip_id]
    return tip.y < pip.y


def thumb_extended(landmarks):
    """
    Thumb extension: tip x is far from MCP x (works for right hand front-facing).
    Falls back to y comparison if ambiguous.
    """
    tip  = landmarks[THUMB_TIP]
    ip   = landmarks[THUMB_IP]
    mcp  = landmarks[THUMB_MCP]
    # Use distance from wrist as proxy
    wrist = landmarks[0]
    tip_dist = abs(tip.x - wrist.x)
    mcp_dist = abs(mcp.x - wrist.x)
    return tip_dist > mcp_dist * 1.2


def classify_gesture(landmarks):
    """
    Returns (gesture_name, extended_fingers_list, confidence)
    confidence: 0.0–1.0 based on how clear the shape is
    """
    extended = []
    for tip, pip in zip(FINGERTIPS, FINGER_PIP):
        extended.append(finger_extended(landmarks, tip, pip))

    # extended = [Index, Middle, Ring, Pinky]
    n_extended = sum(extended)
    idx, mid, ring, pinky = extended

    # ── Classify ──────────────────────────────────────────────────────────────
    if n_extended == 0:
        # Rock: all fingers curled
        gesture = "Rock"
        confidence = 1.0

    elif n_extended >= 3:
        # Paper: most fingers open
        gesture = "Paper"
        confidence = 0.9 if n_extended == 4 else 0.75

    elif n_extended == 2 and idx and mid and not ring and not pinky:
        # Scissors: only index + middle extended
        gesture = "Scissors"
        confidence = 1.0

    elif n_extended == 1 and idx:
        # Pointing — treat as scissors with lower confidence
        gesture = "Scissors"
        confidence = 0.6

    else:
        gesture = None
        confidence = 0.0

    return gesture, extended, confidence


class RPSVision:
    def __init__(self, camera_index=0, show_window=True,
                 stability_frames=10, min_confidence=0.65):
        ensure_model()
        self.show_window      = show_window
        self.stability_frames = stability_frames
        self.min_confidence   = min_confidence
        self.hand_detected    = False

        # Stability buffer
        self.gesture_buffer   = deque(maxlen=stability_frames)
        self.confirmed_gesture = None   # locked-in gesture
        self.counter_gesture   = None   # what robot should play

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.70,
            min_hand_presence_confidence=0.60,
            min_tracking_confidence=0.60,
        )
        self.detector = HandLandmarker.create_from_options(options)
        self.cap = cv2.VideoCapture(camera_index)

    def update(self):
        ret, frame = self.cap.read()
        if not ret:
            return False

        frame  = cv2.flip(frame, 1)
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_img)

        raw_gesture   = None
        confidence    = 0.0
        extended_list = []

        if result.hand_landmarks:
            self.hand_detected = True
            lm = result.hand_landmarks[0]
            raw_gesture, extended_list, confidence = classify_gesture(lm)

            if self.show_window:
                drawing_utils.draw_landmarks(
                    frame, lm,
                    HandLandmarksConnections.HAND_CONNECTIONS,
                    drawing_styles.get_default_hand_landmarks_style(),
                    drawing_styles.get_default_hand_connections_style(),
                )
        else:
            self.hand_detected = False
            self.gesture_buffer.clear()
            self.confirmed_gesture = None
            self.counter_gesture   = None

        # ── Stability check ───────────────────────────────────────────────────
        if raw_gesture and confidence >= self.min_confidence:
            self.gesture_buffer.append(raw_gesture)
        else:
            self.gesture_buffer.append(None)

        # Confirm only if last N frames all agree
        if (len(self.gesture_buffer) == self.stability_frames and
                len(set(self.gesture_buffer)) == 1 and
                self.gesture_buffer[0] is not None):
            self.confirmed_gesture = self.gesture_buffer[0]
            self.counter_gesture   = WINS_AGAINST[self.confirmed_gesture]
        else:
            if not all(g == self.gesture_buffer[-1] for g in self.gesture_buffer):
                self.confirmed_gesture = None
                self.counter_gesture   = None

        # ── Draw HUD ──────────────────────────────────────────────────────────
        if self.show_window:
            h, w = frame.shape[:2]

            # Stability bar
            filled = sum(1 for g in self.gesture_buffer if g == raw_gesture)
            bar_w  = int((filled / self.stability_frames) * 200)
            cv2.rectangle(frame, (10, h-40), (210, h-15), (60,60,60), -1)
            cv2.rectangle(frame, (10, h-40), (10+bar_w, h-15), (0,220,100), -1)
            cv2.putText(frame, "Stability", (10, h-45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)

            # Raw detection
            if raw_gesture:
                label = f"Detecting: {raw_gesture}  ({confidence:.0%})"
                cv2.putText(frame, label, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,200,200), 2)

            # Confirmed + counter
            if self.confirmed_gesture:
                you   = f"YOU:   {self.confirmed_gesture}"
                robot = f"ROBOT: {self.counter_gesture}  (WINS)"
                cv2.putText(frame, you,   (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,100), 2)
                cv2.putText(frame, robot, (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (100,255,100), 2)
            else:
                cv2.putText(frame, "Hold gesture...", (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100,180,255), 2)

            cv2.imshow("RPS — Show your hand", frame)

        return True

    def release(self):
        self.cap.release()
        cv2.destroyAllWindows()
        self.detector.close()


if __name__ == "__main__":
    print("RPS Vision test — press Q to quit.")
    v = RPSVision(show_window=True)
    while True:
        v.update()
        if v.confirmed_gesture:
            print(f"\rYou: {v.confirmed_gesture:8s}  Robot plays: {v.counter_gesture}", end="")
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    v.release()

