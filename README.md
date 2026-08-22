# Face Cam + Hand Tracking with Blur Box

## Overview
OpenCV + MediaPipe application that:
- Tracks hands from webcam feed
- Draws green hand landmarks and connections
- **Pinch-to-toggle** a blurred box overlay around your fingertips
- Box has black outline, blurred interior

## Current Status ⚠️
**Hand tracking is NOT working on this system.** 
- 0/30 frames detected even with minimum thresholds (0.01)
- Issue appears to be system-wide (permissions, OpenGL, or MediaPipe 0.10.21 compatibility)
- See TROUBLESHOOTING below

## Features
- Blur effect inside quadrilateral formed by thumb + index of both hands
- Black outline box
- Toggle box: pinch both hands together to show/hide
- Real-time FPS and tracking stats displayed

## Files
| File | Description |
|------|-------------|
| `facecam_overlay.py` | Main script - pinch to toggle blur box |
| `hand_landmarker.task` | MediaPipe model file (required) |
| `README.md` | This file |

## Troubleshooting

### Issue: "Hands: 0" always (my case)
- **Cause:** MediaPipe Hands model not processing this system's webcam
- **Tried:** Thresholds 0.01 to 0.5, both APIs (Solutions/Tasks), different images - all failed
- **Workaround:** Use keyboard control instead

### Fix: Keyboard Control (working alternative)
Run the script and press:
- **`b`** - Toggle blur box ON/OFF
- **`q`** - Quit

The hand landmarks will still show (green lines), but the box is controlled by keypress instead of pinch.

### Alternative Fixes (if you want to try)
1. **Add user to video group:** `usermod -a -G video $USER` then log out/in
2. **Lower resolution:** `python3 -c "import cv2; cap = cv2.VideoCapture(0, cv2.CAP_PROP_FRAME_WIDTH, 320, cv2.CAP_PROP_FRAME_HEIGHT, 240)"`
3. **Different webcam:** Test with USB webcam if built-in has issues

## Usage (Keyboard Version)
```bash
python3 facecam_overlay.py
# Press 'b' to toggle blur box
# Press 'q' to quit
```

## Development
- MediaPipe version: 0.10.21
- OpenCV: included with contrib
- Model: hand_landmarker.task (must be in same directory)