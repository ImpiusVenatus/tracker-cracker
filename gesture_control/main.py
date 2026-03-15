"""
Gesture Control – Real-time virtual mouse and gestures via webcam.
Uses MediaPipe Tasks (HandLandmarker) for landmark detection and PyAutoGUI for mouse control.
Supports mode switching by finger count: Neutral, Mouse, Scroll/Zoom, Media, Presentation, Air Draw.
Press 'q' in the camera window to quit.
"""

import os
import sys
import cv2
import pyautogui
import numpy as np
import time
from collections import deque
from urllib.request import urlretrieve

# MediaPipe Tasks API (required for mediapipe 0.10.30+)
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, HandLandmarksConnections
from mediapipe.tasks.python.vision.core import vision_task_running_mode
from mediapipe.tasks.python.vision.core import image as mp_image
from mediapipe.tasks.python.core import base_options
from mediapipe.tasks.python.vision import drawing_utils as mp_draw

# Gesture detection and volume/brightness helpers
from utils import (
    detect_finger_count,
    detect_pinch,
    detect_thumbs_up,
    detect_victory,
    detect_ok_sign,
    detect_thumb_pointing_left,
    detect_thumb_pointing_right,
    detect_index_extended,
    detect_pinky_extended,
    is_air_draw_pose,
    smoothed_value,
    set_volume_percent,
    get_volume_percent,
    set_brightness_percent,
    get_brightness_percent,
)

# -----------------------------------------------------------------------------
# CONFIGURATION – tune these for your camera and preference
# -----------------------------------------------------------------------------

# Camera: 0 = default webcam, 1 = second camera, or URL for IP/DroidCam
CAMERA_SOURCE = 0
# CAMERA_SOURCE = "http://192.168.1.100:4747/video"  # DroidCam example

# MediaPipe Hand Landmarker model (downloaded on first run if missing)
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

# MediaPipe
MAX_NUM_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.7

# Display
WINDOW_TITLE = "Gesture Control – Press Q to quit"
SHOW_FPS = True
# Keep the camera window on top so it doesn’t go to the background when you click elsewhere
CAMERA_WINDOW_ALWAYS_ON_TOP = True

# Cursor smoothing (0 = no smoothing, 1 = no movement; lower alpha = smoother)
SMOOTHING_ALPHA = 0.25
# Alternative: number of past positions to average (0 = use EMA only)
SMOOTHING_HISTORY_LEN = 5

# "Index as pointer" – index tip must be above (smaller y) these tips to move cursor
INDEX_POINTER_ABOVE_TIPS = True  # index tip y < middle/ring/pinky tip y

# Left click – pinch thumb + index
PINCH_THRESHOLD_PX = 35
CLICK_COOLDOWN_SEC = 0.25

# Right click – pinch thumb + middle
RIGHT_PINCH_THRESHOLD_PX = 40
RIGHT_CLICK_COOLDOWN_SEC = 0.3

# Scroll – swipe up/down
SCROLL_DELTA_THRESHOLD = 50
SCROLL_AMOUNT = 120
SCROLL_COOLDOWN_SEC = 0.35
SCROLL_HISTORY_LEN = 8  # frames to detect swipe direction/speed

# Drag – hold pinch then move
DRAG_HOLD_SEC = 0.4
DRAG_COOLDOWN_SEC = 0.2

# Colors (BGR for OpenCV)
COLOR_LANDMARKS = (0, 255, 0)
COLOR_PINCH_ACTIVE = (0, 165, 255)  # orange when pinching
COLOR_CONNECTIONS = (200, 200, 200)

# -----------------------------------------------------------------------------
# Mode constants (toggleable by finger count)
# -----------------------------------------------------------------------------
MODE_NEUTRAL = 0       # 0 or 5 fingers: stop mouse
MODE_MOUSE = 1         # 1 finger: cursor + click + scroll
MODE_SCROLL_ZOOM = 2   # 2 fingers (index+middle): two-finger scroll
MODE_MEDIA = 3         # 3 fingers: volume, brightness, media keys
MODE_PRESENTATION = 4  # 4 fingers: slide controls, laser
MODE_DRAW = 5          # index + pinky up: air drawing
MODE_NAMES = ("NEUTRAL", "MOUSE", "SCROLL/ZOOM", "MEDIA", "PRESENTATION", "DRAW")

# Mode switch debounce (seconds) to avoid flicker
MODE_SWITCH_COOLDOWN_SEC = 0.5
# Shortcut cooldowns (media, presentation)
MEDIA_SHORTCUT_COOLDOWN_SEC = 0.5
PRESENTATION_SHORTCUT_COOLDOWN_SEC = 0.4

# Volume: thumb–index distance (px) → 0% to 100%
VOLUME_DIST_MIN_PX = 20
VOLUME_DIST_MAX_PX = 200
VOLUME_SMOOTH_LEN = 5
# Brightness: thumb–middle distance
BRIGHTNESS_DIST_MIN_PX = 20
BRIGHTNESS_DIST_MAX_PX = 200
BRIGHTNESS_SMOOTH_LEN = 5

# Air draw: trail max points, line thickness
DRAW_TRAIL_MAX_LEN = 256
DRAW_LINE_THICKNESS = 4

# -----------------------------------------------------------------------------
# MediaPipe landmark indices
# -----------------------------------------------------------------------------
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20


def setup_camera(source):
    """
    Create and configure VideoCapture. Supports camera index (int) or URL (str).
    Returns (cap, success). Caller should check success before running loop.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        return cap, False
    # Optional: set resolution for performance (comment out to use default)
    # cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    # cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap, True


def get_screen_size():
    """Return (width, height) of the primary screen for mapping hand coords."""
    return pyautogui.size()


def get_hand_landmarker_model_path():
    """
    Return path to hand_landmarker.task. Download from Google if not present.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "hand_landmarker.task")
    if not os.path.isfile(model_path):
        print("Downloading Hand Landmarker model (one-time)...")
        try:
            urlretrieve(HAND_LANDMARKER_MODEL_URL, model_path)
        except Exception as e:
            print(f"Failed to download model: {e}", file=sys.stderr)
            sys.exit(1)
        print("Download complete.")
    return model_path


def hand_landmarks_to_pixels(landmark_list, frame_width, frame_height):
    """
    Convert MediaPipe Tasks normalized landmark list (0–1) to pixel coordinates.
    landmark_list: list of NormalizedLandmark with .x, .y
    Returns list of (x, y) in pixel space.
    """
    points = []
    for lm in landmark_list:
        x = int(lm.x * frame_width)
        y = int(lm.y * frame_height)
        points.append((x, y))
    return points


def is_index_pointer(points):
    """
    True if index tip is clearly the pointer: index tip above (smaller y than)
    middle, ring, and pinky tips.
    """
    if not points or len(points) <= MIDDLE_TIP:
        return False
    iy = points[INDEX_TIP][1]
    return (
        iy < points[MIDDLE_TIP][1]
        and iy < points[RING_TIP][1]
        and iy < points[PINKY_TIP][1]
    )


def distance_px(a, b):
    """Euclidean distance between (x,y) points in pixels."""
    return np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def smoothed_cursor_position(new_pos, history, alpha, max_len):
    """
    Compute smoothed (x, y) using exponential moving average and optional
    history average. new_pos = (x, y) in screen coords.
    """
    if new_pos is None:
        if history:
            return history[-1]
        return None
    x, y = new_pos
    history.append((x, y))
    if len(history) > max_len:
        history.popleft()
    # Blend: EMA with last value + optional average of history
    if len(history) >= 2:
        prev = history[-2]
        ema_x = alpha * prev[0] + (1 - alpha) * x
        ema_y = alpha * prev[1] + (1 - alpha) * y
        if len(history) >= max_len:
            avg_x = sum(p[0] for p in history) / len(history)
            avg_y = sum(p[1] for p in history) / len(history)
            # Combine EMA with slight average for extra stability
            smooth_x = 0.7 * ema_x + 0.3 * avg_x
            smooth_y = 0.7 * ema_y + 0.3 * avg_y
            return (int(round(smooth_x)), int(round(smooth_y)))
        return (int(round(ema_x)), int(round(ema_y)))
    return (x, y)


def clamp_screen(x, y, w, h):
    """Clamp (x, y) to screen bounds with small margin."""
    margin = 5
    x = max(margin, min(w - margin, x))
    y = max(margin, min(h - margin, y))
    return (x, y)


def process_frame_gestures(
    points,
    frame_width,
    frame_height,
    screen_size,
    cursor_history,
    last_click_time,
    last_right_click_time,
    last_scroll_time,
    scroll_y_history,
    pinch_start_time,
    is_dragging,
    last_drag_up_time,
):
    """
    Process one frame of hand landmarks: cursor move, click, scroll, drag.
    Returns dict with: smooth_cursor, do_left_click, do_right_click, scroll_delta,
    pinch_active, right_pinch_active, drag_active, new_pinch_start_time,
    new_is_dragging, new_last_click_time, new_last_right_click_time,
    new_last_scroll_time, new_scroll_y_history, new_last_drag_up_time.
    """
    sw, sh = screen_size
    result = {
        "smooth_cursor": None,
        "do_left_click": False,
        "do_right_click": False,
        "scroll_delta": 0,
        "pinch_active": False,
        "right_pinch_active": False,
        "drag_active": False,
        "new_pinch_start_time": pinch_start_time,
        "new_is_dragging": is_dragging,
        "new_last_click_time": last_click_time,
        "new_last_right_click_time": last_right_click_time,
        "new_last_scroll_time": last_scroll_time,
        "new_scroll_y_history": scroll_y_history,
        "new_last_drag_up_time": last_drag_up_time,
    }

    if not points or len(points) <= INDEX_TIP:
        result["new_is_dragging"] = False
        return result

    # Pixel positions
    thumb_pt = points[THUMB_TIP]
    index_pt = points[INDEX_TIP]
    middle_pt = points[MIDDLE_TIP] if len(points) > MIDDLE_TIP else index_pt

    # --- Cursor movement: index as pointer, map to screen, smooth ---
    if INDEX_POINTER_ABOVE_TIPS and not is_index_pointer(points):
        pass  # don't update cursor
    else:
        # MediaPipe x,y are 0-1; y increases downward. Map to screen.
        nx = points[INDEX_TIP][0] / max(frame_width, 1)
        ny = points[INDEX_TIP][1] / max(frame_height, 1)
        sx = int(nx * sw)
        sy = int(ny * sh)
        sx, sy = clamp_screen(sx, sy, sw, sh)
        smooth = smoothed_cursor_position(
            (sx, sy), cursor_history, SMOOTHING_ALPHA, SMOOTHING_HISTORY_LEN
        )
        result["smooth_cursor"] = smooth

    # --- Pinches (left = thumb+index, right = thumb+middle) ---
    dist_index = distance_px(thumb_pt, index_pt)
    dist_middle = distance_px(thumb_pt, middle_pt)
    left_pinch = dist_index < PINCH_THRESHOLD_PX
    right_pinch = dist_middle < RIGHT_PINCH_THRESHOLD_PX and not left_pinch

    result["pinch_active"] = left_pinch
    result["right_pinch_active"] = right_pinch

    now = time.perf_counter()

    # --- Left click: pinch + debounce ---
    if left_pinch:
        if pinch_start_time is None:
            result["new_pinch_start_time"] = now
        hold_duration = now - (result["new_pinch_start_time"] or now)
        if hold_duration >= DRAG_HOLD_SEC:
            result["drag_active"] = True
            result["new_is_dragging"] = True
        elif (now - last_click_time) >= CLICK_COOLDOWN_SEC:
            result["do_left_click"] = True
            result["new_last_click_time"] = now
    else:
        result["new_pinch_start_time"] = None
        if is_dragging:
            result["new_last_drag_up_time"] = now
        result["new_is_dragging"] = False

    # --- Right click ---
    if right_pinch and (now - last_right_click_time) >= RIGHT_CLICK_COOLDOWN_SEC:
        result["do_right_click"] = True
        result["new_last_right_click_time"] = now

    # --- Scroll: swipe detection with history ---
    scroll_y_history.append(points[INDEX_TIP][1])
    if len(scroll_y_history) > SCROLL_HISTORY_LEN:
        scroll_y_history.popleft()
    result["new_scroll_y_history"] = scroll_y_history

    if (now - last_scroll_time) < SCROLL_COOLDOWN_SEC:
        return result

    if len(scroll_y_history) >= 3:
        # Delta over recent frames: finger up (dy < 0) -> scroll up (positive)
        dy = scroll_y_history[-1] - scroll_y_history[0]
        if abs(dy) >= SCROLL_DELTA_THRESHOLD:
            result["scroll_delta"] = 1 if dy < 0 else -1
            result["new_last_scroll_time"] = now

    return result


def apply_mouse_actions(
    smooth_cursor,
    do_left_click,
    do_right_click,
    scroll_delta,
    is_dragging,
    was_dragging,
    last_drag_up_time,
):
    """
    Apply PyAutoGUI actions for this frame. Handles move, click, scroll, drag.
    """
    if smooth_cursor is not None:
        pyautogui.moveTo(smooth_cursor[0], smooth_cursor[1], _pause=False)

    if do_left_click:
        pyautogui.click(button="left", _pause=False)
    if do_right_click:
        pyautogui.click(button="right", _pause=False)
    if scroll_delta != 0:
        pyautogui.scroll(scroll_delta * SCROLL_AMOUNT, _pause=False)

    if is_dragging and not was_dragging:
        pyautogui.mouseDown(button="left", _pause=False)
    if was_dragging and not is_dragging:
        pyautogui.mouseUp(button="left", _pause=False)


def run_main_loop():
    """
    Main loop: capture frame, run MediaPipe HandLandmarker (Tasks API), draw landmarks,
    run gesture logic, apply mouse actions. Exit on 'q'.
    """
    cap, ok = setup_camera(CAMERA_SOURCE)
    if not ok:
        print("Error: Could not open camera. Check CAMERA_SOURCE (e.g. 0 or DroidCam URL).")
        return

    model_path = get_hand_landmarker_model_path()
    options = HandLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=model_path),
        running_mode=vision_task_running_mode.VisionTaskRunningMode.VIDEO,
        num_hands=MAX_NUM_HANDS,
        min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    landmarker = HandLandmarker.create_from_options(options)

    # Drawing specs for Tasks API drawing_utils
    landmark_spec = mp_draw.DrawingSpec(color=COLOR_LANDMARKS, thickness=2, circle_radius=2)
    connection_spec = mp_draw.DrawingSpec(color=COLOR_CONNECTIONS, thickness=1)

    screen_size = get_screen_size()
    cursor_history = deque(maxlen=SMOOTHING_HISTORY_LEN + 2)
    last_click_time = 0.0
    last_right_click_time = 0.0
    last_scroll_time = 0.0
    scroll_y_history = deque(maxlen=SCROLL_HISTORY_LEN + 2)
    pinch_start_time = None
    is_dragging = False
    last_drag_up_time = 0.0

    # Mode switching (finger count + debounce)
    current_mode = MODE_NEUTRAL
    last_mode_change_time = 0.0
    # Volume/brightness smoothing
    volume_history = deque(maxlen=VOLUME_SMOOTH_LEN)
    brightness_history = deque(maxlen=BRIGHTNESS_SMOOTH_LEN)
    last_volume_display_time = 0.0
    last_brightness_display_time = 0.0
    # Two-finger scroll (Scroll/Zoom mode)
    two_finger_scroll_y_history = deque(maxlen=SCROLL_HISTORY_LEN)
    # Media & presentation shortcut cooldowns
    media_shortcut_time = 0.0
    presentation_shortcut_time = 0.0
    # Air draw
    draw_trail = []
    draw_color_hue = 0
    was_drawing = False

    fps_start = time.perf_counter()
    fps_frames = 0
    fps_value = 0
    frame_timestamp_ms = 0
    first_frame = True

    print("Gesture Control started. Use the camera window; press 'q' to quit.")
    print("Modes: 0/5 fingers=Neutral, 1=Mouse, 2=Scroll, 3=Media, 4=Presentation, index+pinky=Draw.")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        # Mirror view
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mp_img = mp_image.Image(image_format=mp_image.ImageFormat.SRGB, data=rgb)

        results = landmarker.detect_for_video(mp_img, frame_timestamp_ms)
        frame_timestamp_ms += int(1000 / 30)  # assume ~30 fps for timestamp

        pinch_active = False
        right_pinch_active = False
        hand_processed = False
        now = time.perf_counter()

        if results.hand_landmarks:
            hand_landmarks = results.hand_landmarks[0]
            points = hand_landmarks_to_pixels(hand_landmarks, w, h)

            # Mode from finger count (tip.y < pip.y = finger up) + debounce
            finger_count = detect_finger_count(hand_landmarks)
            if is_air_draw_pose(hand_landmarks):
                raw_mode = MODE_DRAW
            elif finger_count in (0, 5):
                raw_mode = MODE_NEUTRAL
            elif finger_count == 1:
                raw_mode = MODE_MOUSE
            elif finger_count == 2:
                raw_mode = MODE_SCROLL_ZOOM
            elif finger_count == 3:
                raw_mode = MODE_MEDIA
            elif finger_count == 4:
                raw_mode = MODE_PRESENTATION
            else:
                raw_mode = current_mode
            if raw_mode != current_mode and (now - last_mode_change_time) >= MODE_SWITCH_COOLDOWN_SEC:
                current_mode = raw_mode
                last_mode_change_time = now

            # Draw landmarks and connections
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                HandLandmarksConnections.HAND_CONNECTIONS,
                landmark_drawing_spec=landmark_spec,
                connection_drawing_spec=connection_spec,
            )
            if len(points) > INDEX_TIP and distance_px(points[THUMB_TIP], points[INDEX_TIP]) < PINCH_THRESHOLD_PX:
                cv2.line(frame, points[THUMB_TIP], points[INDEX_TIP], COLOR_PINCH_ACTIVE, 3)
                pinch_active = True
            if len(points) > MIDDLE_TIP and distance_px(points[THUMB_TIP], points[MIDDLE_TIP]) < RIGHT_PINCH_THRESHOLD_PX:
                cv2.line(frame, points[THUMB_TIP], points[MIDDLE_TIP], COLOR_PINCH_ACTIVE, 3)
                right_pinch_active = True

            # Branch by mode
            if current_mode == MODE_NEUTRAL:
                pass
            elif current_mode == MODE_MOUSE:
                out = process_frame_gestures(
                    points, w, h, screen_size, cursor_history,
                    last_click_time, last_right_click_time, last_scroll_time, scroll_y_history,
                    pinch_start_time, is_dragging, last_drag_up_time,
                )
                last_click_time = out["new_last_click_time"]
                last_right_click_time = out["new_last_right_click_time"]
                last_scroll_time = out["new_last_scroll_time"]
                scroll_y_history = out["new_scroll_y_history"]
                pinch_start_time = out["new_pinch_start_time"]
                last_drag_up_time = out["new_last_drag_up_time"]
                was_dragging = is_dragging
                is_dragging = out["new_is_dragging"]
                apply_mouse_actions(
                    out["smooth_cursor"], out["do_left_click"], out["do_right_click"],
                    out["scroll_delta"], out["drag_active"], was_dragging, last_drag_up_time,
                )
            elif current_mode == MODE_SCROLL_ZOOM:
                if len(points) > MIDDLE_TIP:
                    avg_y = (points[INDEX_TIP][1] + points[MIDDLE_TIP][1]) / 2
                    two_finger_scroll_y_history.append(avg_y)
                if len(two_finger_scroll_y_history) >= 3 and (now - last_scroll_time) >= SCROLL_COOLDOWN_SEC:
                    dy = two_finger_scroll_y_history[-1] - two_finger_scroll_y_history[0]
                    if abs(dy) >= SCROLL_DELTA_THRESHOLD:
                        scroll_d = 1 if dy < 0 else -1
                        pyautogui.scroll(scroll_d * SCROLL_AMOUNT, _pause=False)
                        last_scroll_time = now
            elif current_mode == MODE_MEDIA:
                if len(points) > INDEX_TIP:
                    d_vol = distance_px(points[THUMB_TIP], points[INDEX_TIP])
                    d_vol_smooth = smoothed_value(d_vol, volume_history, VOLUME_SMOOTH_LEN)
                    vol_pct = (d_vol_smooth - VOLUME_DIST_MIN_PX) / max(1, VOLUME_DIST_MAX_PX - VOLUME_DIST_MIN_PX)
                    vol_pct = max(0, min(1, vol_pct))
                    set_volume_percent(vol_pct)
                    last_volume_display_time = now
                if len(points) > MIDDLE_TIP:
                    d_br = distance_px(points[THUMB_TIP], points[MIDDLE_TIP])
                    d_br_smooth = smoothed_value(d_br, brightness_history, BRIGHTNESS_SMOOTH_LEN)
                    br_pct = (d_br_smooth - BRIGHTNESS_DIST_MIN_PX) / max(1, BRIGHTNESS_DIST_MAX_PX - BRIGHTNESS_DIST_MIN_PX)
                    br_pct = max(0, min(1, br_pct)) * 100
                    set_brightness_percent(br_pct)
                    last_brightness_display_time = now
                if now - media_shortcut_time >= MEDIA_SHORTCUT_COOLDOWN_SEC:
                    if detect_thumbs_up(hand_landmarks):
                        pyautogui.press("playpause", _pause=False)
                        media_shortcut_time = now
                    elif detect_victory(hand_landmarks):
                        pyautogui.press("nexttrack", _pause=False)
                        media_shortcut_time = now
                    elif detect_ok_sign(points, hand_landmarks, PINCH_THRESHOLD_PX):
                        pyautogui.press("prevtrack", _pause=False)
                        media_shortcut_time = now
            elif current_mode == MODE_PRESENTATION:
                if now - presentation_shortcut_time >= PRESENTATION_SHORTCUT_COOLDOWN_SEC:
                    if detect_thumb_pointing_left(points, hand_landmarks):
                        pyautogui.press("left", _pause=False)
                        presentation_shortcut_time = now
                    elif detect_thumb_pointing_right(points, hand_landmarks):
                        pyautogui.press("right", _pause=False)
                        presentation_shortcut_time = now
                if detect_index_extended(hand_landmarks):
                    nx = points[INDEX_TIP][0] / max(w, 1)
                    ny = points[INDEX_TIP][1] / max(h, 1)
                    sx = max(0, min(screen_size[0] - 1, int(nx * screen_size[0])))
                    sy = max(0, min(screen_size[1] - 1, int(ny * screen_size[1])))
                    pyautogui.moveTo(sx, sy, _pause=False)
            elif current_mode == MODE_DRAW:
                if len(points) > INDEX_TIP:
                    pt = (points[INDEX_TIP][0], points[INDEX_TIP][1])
                    if was_drawing:
                        draw_trail.append(pt)
                        if len(draw_trail) > DRAW_TRAIL_MAX_LEN:
                            draw_trail.pop(0)
                    else:
                        draw_trail = [pt]
                        draw_color_hue = (draw_color_hue + 25) % 180
                    was_drawing = True
                else:
                    was_drawing = False
                for i in range(1, len(draw_trail)):
                    color = cv2.cvtColor(
                        np.uint8([[[draw_color_hue, 255, 255]]]), cv2.COLOR_HSV2BGR
                    )[0][0].tolist()
                    cv2.line(frame, draw_trail[i - 1], draw_trail[i], color, DRAW_LINE_THICKNESS)
            else:
                was_drawing = False

            hand_processed = True

        if not hand_processed:
            was_drawing = False

        # Mode overlay (large green text)
        mode_text = f"MODE: {MODE_NAMES[current_mode]}"
        cv2.putText(frame, mode_text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        if current_mode == MODE_MEDIA:
            try:
                v = get_volume_percent()
                if v is not None and (now - last_volume_display_time < 1.5 or now - last_brightness_display_time < 1.5):
                    bar_w = 200
                    cv2.rectangle(frame, (20, 110), (20 + bar_w, 130), (80, 80, 80), -1)
                    cv2.rectangle(frame, (20, 110), (20 + int(bar_w * v), 130), (0, 255, 0), -1)
                    cv2.putText(frame, f"Vol {int(v*100)}%", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                b = get_brightness_percent()
                if b is not None and (now - last_brightness_display_time < 1.5 or now - last_volume_display_time < 1.5):
                    bar_w = 200
                    cv2.rectangle(frame, (20, 145), (20 + bar_w, 165), (80, 80, 80), -1)
                    cv2.rectangle(frame, (20, 145), (20 + int(bar_w * b / 100), 165), (0, 255, 255), -1)
                    cv2.putText(frame, f"Bright {int(b)}%", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            except Exception:
                pass

        # FPS
        if SHOW_FPS:
            fps_frames += 1
            if fps_frames >= 15:
                elapsed = time.perf_counter() - fps_start
                fps_value = fps_frames / elapsed if elapsed > 0 else 0
                fps_frames = 0
                fps_start = time.perf_counter()
            cv2.putText(
                frame,
                f"FPS: {fps_value:.1f}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

        cv2.imshow(WINDOW_TITLE, frame)
        if first_frame and CAMERA_WINDOW_ALWAYS_ON_TOP:
            cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_TOPMOST, 1)
            first_frame = False
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    if is_dragging:
        pyautogui.mouseUp(button="left", _pause=False)
    print("Gesture Control stopped.")


if __name__ == "__main__":
    run_main_loop()
