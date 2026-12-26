# Hand Gesture Web Bridge

A Python computer vision experiment exploring real-time hand landmarks and gesture recognition as a foundation for gesture-controlled browser interfaces.

The current script uses MediaPipe to track one hand from a webcam and OpenCV to draw landmarks, joint indices and the detected gesture. It recognises open palm, fist, thumbs up, pointing and victory gestures using landmark geometry.

## Run locally

Install OpenCV and a MediaPipe version that provides the `solutions.hands` API.

```bash
pip install opencv-python mediapipe
python test_cam.py
```

A working webcam is required. Press Esc to close the preview.

The browser/WebSocket bridge is the project's intended next step; this repository currently contains the camera and gesture prototype.
