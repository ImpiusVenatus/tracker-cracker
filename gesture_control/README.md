# Gesture Control – Virtual Mouse & Gestures

Real-time hand gesture control of your PC using a webcam (or IP camera / DroidCam). **Mode-based:** switch by number of raised fingers—Neutral, Mouse, Scroll/Zoom, Media (volume, brightness, play/pause), Presentation (slides), and Air Draw.

---

## What we’ve made

This project is a **virtual mouse and gesture controller** that runs on your computer:

- **Virtual mouse:** The system cursor moves, clicks, scrolls, and drags based only on your hand in front of the camera—no physical mouse needed.
- **Real-time:** The webcam feed is processed continuously; hand landmarks are detected every frame and turned into mouse actions.
- **Single hand:** One hand is tracked at a time. The camera window shows your hand with drawn landmarks and connections so you can see what’s being detected.
- **Gestures:** Cursor movement (index finger), left click (thumb–index pinch), scroll (quick swipe up/down), right click (thumb–middle pinch), and drag (hold pinch then move).

The app uses **OpenCV** for camera capture and display, **MediaPipe Hand Landmarker** (Tasks API) for 21 hand landmarks per frame, and **PyAutoGUI** to move the cursor and perform clicks/scrolls. A small **Hand Landmarker model** file is downloaded once from Google on first run.

---

## How it works

### Pipeline (big picture)

1. **Camera** → OpenCV reads frames from the webcam (or an IP/DroidCam URL). The frame is flipped horizontally (mirror view).
2. **Hand detection** → Each frame is passed to MediaPipe’s Hand Landmarker. It returns up to 21 normalized (0–1) landmarks per hand (wrist, finger joints, fingertips, etc.).
3. **Landmarks → pixels** → Those normalized coordinates are converted to pixel positions in the camera image using the frame size.
4. **Gesture logic** → From the pixel positions we decide:
   - **Cursor:** Use the index fingertip only when it’s the “pointer” (see below), map to screen size, smooth the position, then call PyAutoGUI to move the mouse.
   - **Clicks / scroll / drag** → Based on distances between fingertips (e.g. thumb–index for click) and simple timing/cooldowns.
5. **Mouse actions** → PyAutoGUI performs `moveTo`, `click`, `scroll`, and (for drag) `mouseDown` / `mouseUp` on the system.

### How the cursor follows your finger

- **Which point:** The cursor is driven by the **index fingertip** (landmark index 8). Its position in the image is converted from “normalized” (0–1) to **pixel coordinates in the frame**, then from frame coordinates to **screen coordinates** using your screen size (`pyautogui.size()`), so moving your finger in the camera view moves the cursor across the monitor.
- **“Index as pointer”:** Cursor movement is only applied when the index finger is clearly the pointer: the index fingertip must be **above** (higher in the image than) the tips of the middle, ring, and pinky. That way, when you curl other fingers or make a fist, the cursor doesn’t jump; it only moves when the index is extended and leading.
- **Smoothing:** The raw fingertip position would be jittery. We use a short history of past positions and an exponential moving average so the cursor moves smoothly and doesn’t shake.

So in short: **camera sees index tip → we map that to the screen and smooth it → PyAutoGUI moves the system cursor to that position.**

---

## Camera window: keep it on top

When you perform a click (e.g. pinch), the click is sent to whatever is under the cursor. If that’s another window, that window gets focus and the **camera window can go to the background or minimize**, which is annoying.

**What we did:** The camera window is set to **always on top** by default. It stays above other windows so it doesn’t disappear when you click elsewhere. You can still use the rest of the screen with the virtual mouse; the camera stays visible in the corner or where you place it.

**To turn that off** (e.g. if you prefer the window to behave like a normal window), in `main.py` set:

```python
CAMERA_WINDOW_ALWAYS_ON_TOP = False
```

---

## Requirements

- Python 3.8+
- Webcam or video feed (e.g. DroidCam, IP camera)
- Windows / macOS / Linux

## Setup

1. **Create and activate a virtual environment** (recommended, so nothing installs globally):

   ```bash
   cd gesture_control
   python -m venv venv
   ```

   - **Windows (Command Prompt / PowerShell):** `venv\Scripts\activate`
   - **Windows (Git Bash):** `source venv/Scripts/activate`
   - **macOS/Linux:** `source venv/bin/activate`

   **Important on Windows:** Use the **official Windows Python** (from [python.org](https://www.python.org/downloads/) or Microsoft Store) to create the venv. If you use Git Bash, avoid the MinGW/MSYS Python—it can cause NumPy to crash with "Segmentation fault" (see Troubleshooting below).

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

   **Optional / OS-specific:**
   - **Volume (Windows):** `pycaw` and `comtypes` are in `requirements.txt`; they enable system volume control. On Linux/macOS, volume may not change (media keys via PyAutoGUI can still work in some setups).
   - **Brightness:** `screen-brightness-control` works on Windows and most Linux. Media keys (play/pause, next/prev) are sent via PyAutoGUI and may vary by OS.

3. **Run the app:**

   ```bash
   python main.py
   ```

   On first run, the Hand Landmarker model is downloaded once from Google (saved as `hand_landmarker.task` in the project folder). Press **`q`** in the OpenCV window to quit.

## Using Different Cameras

The script defaults to your default webcam (index `0`). To use another source, edit the camera constant at the top of `main.py`:

| Source        | Example |
|---------------|--------|
| Default webcam | `0` (default) |
| Second webcam  | `1` |
| DroidCam (HTTP) | `"http://192.168.1.100:4747/video"` |
| IP camera (MJPEG) | `"http://192.168.1.50:8080/video"` |

In `main.py`, change:

```python
# Default: built-in webcam
CAMERA_SOURCE = 0

# DroidCam example (uncomment and set your phone's IP):
# CAMERA_SOURCE = "http://192.168.x.x:4747/video"
```

Replace `192.168.x.x` with your phone’s IP (shown in the DroidCam app).

## Modes (quick reference)

Switch by **fingers up** (tip above PIP). Green text: e.g. `MODE: MEDIA`. **0 or 5** = Neutral. **1** = Mouse. **2** (index+middle) = Scroll. **3** = Media. **4** = Presentation. **2** (index+pinky) = Draw. Tune: `MODE_SWITCH_COOLDOWN_SEC`, `VOLUME_DIST_*`, `BRIGHTNESS_DIST_*`.

## Supported Gestures

| Gesture        | How to do it | Tuning (in `main.py`) |
|----------------|--------------|------------------------|
| **Move cursor** | Index finger extended, others relaxed; tip acts as pointer | `SMOOTHING_ALPHA`, “index as pointer” check |
| **Left click**  | Pinch thumb and index finger together | `PINCH_THRESHOLD_PX`, `CLICK_COOLDOWN_SEC` |
| **Scroll**      | Quick swipe up/down with index (or index+middle) | `SCROLL_DELTA_THRESHOLD`, `SCROLL_AMOUNT`, `SCROLL_COOLDOWN_SEC` |
| **Right click** (optional) | Pinch thumb + middle finger | `RIGHT_PINCH_THRESHOLD_PX` |
| **Drag** (optional) | Hold pinch for ~0.4s then move | `DRAG_HOLD_SEC` |

- **Quit:** Press **`q`** in the camera window.

## Tuning Gestures

All important values are defined as constants at the top of `main.py`:

- **Cursor smoothing:** `SMOOTHING_ALPHA` (0–1, lower = smoother, more lag).
- **Pinch thresholds:** `PINCH_THRESHOLD_PX`, `RIGHT_PINCH_THRESHOLD_PX` (pixels between thumb and finger tips).
- **Click/scroll cooldowns:** `CLICK_COOLDOWN_SEC`, `SCROLL_COOLDOWN_SEC` (avoid double triggers).
- **Scroll sensitivity:** `SCROLL_DELTA_THRESHOLD` (pixels to count as swipe), `SCROLL_AMOUNT` (scroll units).
- **Drag:** `DRAG_HOLD_SEC` (how long to hold pinch before drag starts).
- **Mode:** `MODE_SWITCH_COOLDOWN_SEC` (debounce for mode change). **Volume/Brightness:** `VOLUME_DIST_MIN_PX`, `VOLUME_DIST_MAX_PX`, `BRIGHTNESS_DIST_MIN_PX`, `BRIGHTNESS_DIST_MAX_PX` (distance in pixels mapped to 0–100%). **Shortcuts:** `MEDIA_SHORTCUT_COOLDOWN_SEC`, `PRESENTATION_SHORTCUT_COOLDOWN_SEC`.

Adjust these until gestures feel reliable on your camera and distance.

## Troubleshooting

- **Segmentation fault / "Numpy built with MINGW-W64" / crash on startup:** Your virtualenv was created with **MinGW (Git Bash) Python**, which NumPy/MediaPipe do not support—they crash. You must recreate the venv with **official Windows Python**.
  1. Install **Windows Python** from [python.org](https://www.python.org/downloads/) if needed (check "Add Python to PATH").
  2. **Delete the current venv:** remove the `gesture_control\venv` folder (or run the script below).
  3. **From Command Prompt or PowerShell** (not Git Bash), run:
     ```cmd
     cd "D:\My Development Journey\tracker-cracker\gesture_control"
     rmdir /s /q venv
     py -m venv venv
     venv\Scripts\activate
     pip install -r requirements.txt
     python main.py
     ```
     If `py` is not found, use the full path to Windows Python, e.g. `"C:\Users\YourName\AppData\Local\Programs\Python\Python312\python.exe" -m venv venv`.
  4. After that, you can use **Git Bash** again: `source venv/Scripts/activate` then `python main.py`. The venv’s `python` will be the Windows one and the crash will stop.
  **Optional:** Run `fix_venv_windows.cmd` from the project folder: **Command Prompt** — `fix_venv_windows.cmd`; **PowerShell** — `.\fix_venv_windows.cmd` (the `.\` is required). Or double-click the script in File Explorer.
- **No hand detected / laggy:** Ensure good lighting and your hand is clearly visible. Palm facing the camera usually works best.
- **Distance:** Keep hand about **30–60 cm** from the camera for stable landmark detection.
- **Jittery cursor:** Decrease `SMOOTHING_ALPHA` (e.g. `0.2`) or increase the smoothing history size in code.
- **Clicks not registering:** Decrease `PINCH_THRESHOLD_PX` so a lighter pinch counts; increase `CLICK_COOLDOWN_SEC` if you get double-clicks.
- **Scroll too sensitive / not sensitive:** Adjust `SCROLL_DELTA_THRESHOLD` and `SCROLL_AMOUNT`.
- **Camera not opening:** Check that no other app is using the camera. For DroidCam, confirm the URL and that phone and PC are on the same network.
- **Low FPS:** Close other camera apps, reduce resolution in code (e.g. cap `frame` size), or use a faster camera.
- **Volume not changing (Windows):** Install `pycaw` and `comtypes`; run terminal as normal user (not elevated) if needed.
- **Brightness not changing:** `screen-brightness-control` may need permissions on Linux; on some laptops it only works on the primary display.
- **Media keys (play/next/prev) not working:** PyAutoGUI media key support varies by OS and player; try a supported app (e.g. Windows Media Player, Spotify).
- **Mode flickers:** Increase `MODE_SWITCH_COOLDOWN_SEC` in `main.py` (e.g. 0.7).

## Project Structure

```
gesture_control/
├── main.py               # Main script – run this
├── utils.py              # Gesture detection, volume/brightness helpers
├── requirements.txt      # Python dependencies
├── README.md             # This file
├── hand_landmarker.task   # Downloaded on first run (MediaPipe model)
└── venv/                 # Virtual environment (create with python -m venv venv)
```

## License

Use and modify as you like. No warranty.
