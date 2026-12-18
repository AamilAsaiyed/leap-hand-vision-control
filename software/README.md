# Webcam perception modules

Two supplied webcam variants and the recovered original rock-paper-scissors classifier are preserved separately. These are perception modules, not the LEAP Hand motor bridge.

| File | Purpose |
| --- | --- |
| [`hand_vision.py`](hand_vision.py) | Webcam landmarks and finger flex estimates, with standalone camera preview. |
| [`advhand_vision.py`](advhand_vision.py) | Advanced per-finger joint-angle calibration, smoothing and landmark overlay. |
| [`rps_vision.py`](rps_vision.py) | Original webcam rock-paper-scissors classifier with gesture confirmation and counter-gesture selection; does not drive the robot. |

Install the Python dependencies with `python -m pip install -r software/requirements.txt`. Start the basic camera preview with `python software/hand_vision.py` and press Q to quit. The code uses the default webcam and downloads the public MediaPipe Hand Landmarker model if it is missing in the current directory. The model is not bundled. Images are processed in the local camera pipeline. Run `python software/rps_vision.py` to try standalone rock-paper-scissors classification. For the finger-counting logic inside the original RPS code, see [`classify_gesture()`](rps_vision.py#L76-L113): it sums four non-thumb extension flags to classify gestures. It does not display a general 0–5 finger count. This repo does not supply LEAP motor actuation code.