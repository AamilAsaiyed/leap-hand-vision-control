# Webcam perception modules

Two supplied webcam variants are preserved independently; they are not substitutes for the original rock-paper-scissors, counting or hardware-control scripts.

| File | Purpose |
| --- | --- |
| [`hand_vision.py`](hand_vision.py) | Webcam landmarks and finger flex estimates, with standalone camera preview. |
| [`advhand_vision.py`](advhand_vision.py) | Advanced per-finger joint-angle calibration, smoothing and landmark overlay. |

Install the Python dependencies with `python -m pip install -r software/requirements.txt`. Start the basic camera preview with `python software/hand_vision.py` and press Q to quit. The code uses the default webcam and downloads the public MediaPipe Hand Landmarker model if it is missing in the current directory. The model is not bundled. Images are processed in the local camera pipeline. A LEAP Hand motor bridge and full gesture applications are not included in these two modules.