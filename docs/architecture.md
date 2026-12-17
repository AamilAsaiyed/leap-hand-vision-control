# Architecture and validation

## Signal flow

```text
Webcam frames → gesture recognition / finger counting → gesture-to-pose mapping → provided LEAP Hand control interface
```

## Implementation notes

- Check individual motors, joint ranges and movement direction on the provided platform.
- Investigate configurations approaching singularity and avoid asserting a full kinematic characterization.
- Map recognized finger patterns and rock-paper-scissors gestures to target poses; check live camera failure cases.

## Evidence and constraints

Demonstrated gesture-driven poses on the provided platform. Some counts or configurations were unstable; no validated accuracy or latency metric.

Exact wiring, firmware revisions and run commands should be documented against the original implementation before labeling the project reproducible. Do not assume values from similar builds.