# LEAP Hand: Vision-Driven Gesture Control

Motor and singularity testing on an IIT Gandhinagar platform; webcam gestures mapped to finger poses.

**Technical study** · OpenCV, dexterous manipulation

## Scope and contribution

IIT Gandhinagar Aurora Rising summer-school work on a provided LEAP Hand. The platform and low-level stack are not original contributions.

## System architecture

```text
Webcam frames → gesture recognition / finger counting → gesture-to-pose mapping → provided LEAP Hand control interface
```

## How it was built and checked

1. Check individual motors, joint ranges and movement direction on the provided platform.
2. Investigate configurations approaching singularity and avoid asserting a full kinematic characterization.
3. Map recognized finger patterns and rock-paper-scissors gestures to target poses; check live camera failure cases.

## Results and limitations

Demonstrated gesture-driven poses on the provided platform. Some counts or configurations were unstable; no validated accuracy or latency metric.

## Contents

| Path | Purpose |
| --- | --- |
| [`docs/architecture.md`](docs/architecture.md) | Engineering details and validation boundary |
| [`media/README.md`](media/README.md) | Project-specific evidence index |
| [`software/`](software/README.md) | Basic and advanced camera-vision modules, dependencies, and run notes |

**Source status:** Two runnable webcam-perception variants and the original standalone rock-paper-scissors vision classifier are included in [`software/`](software/README.md). Its `classify_gesture()` function counts four non-thumb finger extensions internally for the RPS rules; it is not a general-purpose finger-counting demo. This repository does not publish a robot motor bridge.
