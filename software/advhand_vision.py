"""
hand_vision.py  —  Advanced gesture extraction
- Per-joint angle extraction (not averaged)
- Palm-normalised distances for more reliable curl detection
- Per-finger independent flex ratios
- EMA smoothing built in here (per finger, per joint)
- Thumb handled separately with its own angle chain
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

MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand landmark model (~8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")

# ── Landmark indices ──────────────────────────────────────────────────────────
# Each finger: [MCP, PIP, DIP, TIP]
FINGER_LM = {
    "Index":  [5,  6,  7,  8],
    "Middle": [9,  10, 11, 12],
    "Ring":   [13, 14, 15, 16],
    "Pinky":  [17, 18, 19, 20],
    "Thumb":  [2,  3,  4,  4],   # CMC->MCP->IP->TIP (last two for tip direction)
}

# Wrist + MCP ring for palm size normalisation
PALM_BASE = 0   # wrist
PALM_REF  = 9   # middle MCP

# ── Angle calibration per finger (straight_deg, curled_deg) ──────────────────
# Tuned from real MediaPipe observations
FINGER_CALIB = {
    "Index":  (165, 55),
    "Middle": (165, 50),
    "Ring":   (165, 55),
    "Pinky":  (165, 55),
    "Thumb":  (155, 60),
}

# EMA alpha for smoothing (higher = more responsive, less smooth)
EMA_ALPHA = 0.30


def vec(a, b):
    return np.array(b) - np.array(a)

def angle_at(a, b, c):
    """Angle in degrees at joint b, formed by a-b-c."""
    ba = vec(b, a)
    bc = vec(b, c)
    cos_v = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos_v, -1.0, 1.0))))

def lm_xyz(landmarks, idx):
    l = landmarks[idx]
    return (l.x, l.y, l.z)

def finger_flex_ratio(landmarks, ids, calib):
    """
    Computes flex ratio for one finger using weighted joint angles.
    ids = [MCP, PIP, DIP, TIP]
    MCP angle weighted less (it opens more), PIP+DIP weighted more.
    """
    p = [lm_xyz(landmarks, i) for i in ids]

    # Need wrist for MCP angle
    wrist = lm_xyz(landmarks, 0)

    mcp_angle = angle_at(wrist, p[0], p[1])   # wrist-MCP-PIP
    pip_angle = angle_at(p[0],  p[1], p[2])   # MCP-PIP-DIP
    dip_angle = angle_at(p[1],  p[2], p[3])   # PIP-DIP-TIP

    straight, curled = calib
    span = straight - curled

    def norm(a):
        return float(np.clip((a - curled) / span, 0.0, 1.0))

    # Weighted: PIP and DIP matter most for "closed fist" feel
    ratio = 1.0 - (0.25 * norm(mcp_angle) + 0.45 * norm(pip_angle) + 0.30 * norm(dip_angle))
    return float(np.clip(ratio, 0.0, 1.0))

def thumb_flex_ratio(landmarks, calib):
    """
    Thumb uses distance from tip to index MCP as the primary signal,
    normalised by palm size. More reliable than angle for thumb.
    """
    tip      = np.array(lm_xyz(landmarks, 4))
    index_mcp= np.array(lm_xyz(landmarks, 5))
    wrist    = np.array(lm_xyz(landmarks, 0))
    mid_mcp  = np.array(lm_xyz(landmarks, 9))

    palm_size = float(np.linalg.norm(mid_mcp - wrist)) + 1e-6
    dist = float(np.linalg.norm(tip - index_mcp)) / palm_size

    # dist ~0.3 = closed/touching, ~1.2 = fully open
    ratio = 1.0 - float(np.clip((dist - 0.25) / (1.1 - 0.25), 0.0, 1.0))

    # Also blend in joint angle for extra precision
    p2 = lm_xyz(landmarks, 2)
    p3 = lm_xyz(landmarks, 3)
    p4 = lm_xyz(landmarks, 4)
    ang_ratio = 1.0 - float(np.clip(
        (angle_at(p2, p3, p4) - calib[1]) / (calib[0] - calib[1]), 0.0, 1.0))

    return float(np.clip(0.6 * ratio + 0.4 * ang_ratio, 0.0, 1.0))


def compute_flex_ratios(landmarks):
    ratios = {}
    for name, ids in FINGER_LM.items():
        calib = FINGER_CALIB[name]
        if name == "Thumb":
            ratios[name] = thumb_flex_ratio(landmarks, calib)
        else:
            ratios[name] = finger_flex_ratio(landmarks, ids, calib)
    return ratios


class HandVision:
    def __init__(self, camera_index=0, show_window=True):
        ensure_model()
        self.show_window   = show_window
        self.hand_detected = False
        self.smooth_ratios = {name: 0.0 for name in FINGER_LM}

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.65,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )
        self.detector = HandLandmarker.create_from_options(options)
        self.cap = cv2.VideoCapture(camera_index)

    @property
    def latest_ratios(self):
        return self.smooth_ratios

    def update(self):
        ret, frame = self.cap.read()
        if not ret:
            return False

        frame  = cv2.flip(frame, 1)
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_img)

        if result.hand_landmarks:
            self.hand_detected = True
            lm  = result.hand_landmarks[0]
            raw = compute_flex_ratios(lm)

            # EMA smooth
            for name in self.smooth_ratios:
                self.smooth_ratios[name] = (
                    EMA_ALPHA * raw[name] +
                    (1.0 - EMA_ALPHA) * self.smooth_ratios[name]
                )

            if self.show_window:
                drawing_utils.draw_landmarks(
                    frame, lm,
                    HandLandmarksConnections.HAND_CONNECTIONS,
                    drawing_styles.get_default_hand_landmarks_style(),
                    drawing_styles.get_default_hand_connections_style(),
                )
                for i, (name, ratio) in enumerate(self.smooth_ratios.items()):
                    bar = int(ratio * 160)
                    cv2.rectangle(frame, (10, 30 + i*28), (10 + bar, 52 + i*28), (0, 200, 100), -1)
                    cv2.rectangle(frame, (10, 30 + i*28), (170, 52 + i*28), (180,180,180), 1)
                    cv2.putText(frame, f"{name:<7} {ratio:.2f}", (175, 48 + i*28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255,255,255), 1)
        else:
            self.hand_detected = False

        if self.show_window:
            label = "Hand detected" if self.hand_detected else "Show your hand"
            color = (0, 200, 100) if self.hand_detected else (0, 80, 220)
            cv2.putText(frame, label, (10, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imshow("LEAP Hand Mirror", frame)

        return True

    def release(self):
        self.cap.release()
        cv2.destroyAllWindows()
        self.detector.close()


if __name__ == "__main__":
    print("Camera test — press Q to quit.")
    vision = HandVision(camera_index=0, show_window=True)
    while True:
        vision.update()
        print("\r" + "  ".join(f"{k}:{v:.2f}" for k, v in vision.smooth_ratios.items()), end="")
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    vision.release()
