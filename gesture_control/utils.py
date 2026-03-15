"""
Gesture detection helpers and volume/brightness control for gesture_control.
Uses landmark positions (normalized or pixel) to detect finger count, pinches, and gestures.
"""

import time
import numpy as np
from collections import deque

# -----------------------------------------------------------------------------
# Landmark indices (MediaPipe 21 points)
# -----------------------------------------------------------------------------
WRIST = 0
THUMB_TIP_IDX = 4
INDEX_PIP, INDEX_TIP = 6, 8
MIDDLE_PIP, MIDDLE_TIP = 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20


def _get_y(lm_list, i):
    """Safe get .y from landmark (normalized 0-1)."""
    if not lm_list or len(lm_list) <= i:
        return 0.5
    lm = lm_list[i]
    return getattr(lm, "y", 0.5)


def _get_xy(lm_list, i):
    """Safe get (x, y) from landmark."""
    if not lm_list or len(lm_list) <= i:
        return (0.5, 0.5)
    lm = lm_list[i]
    return (getattr(lm, "x", 0.5), getattr(lm, "y", 0.5))


def detect_finger_count(landmark_list):
    """
    Count how many fingers are "up" using tip.y < pip.y (smaller y = higher in image).
    landmark_list: list of 21 landmarks with .x, .y (normalized).
    Returns int 0-5.
    """
    if not landmark_list or len(landmark_list) < 21:
        return 0
    count = 0
    # Thumb: tip 4, pip 3 (IP)
    if _get_y(landmark_list, 4) < _get_y(landmark_list, 3):
        count += 1
    # Index: 8, 6
    if _get_y(landmark_list, 8) < _get_y(landmark_list, 6):
        count += 1
    # Middle: 12, 10
    if _get_y(landmark_list, 12) < _get_y(landmark_list, 10):
        count += 1
    # Ring: 16, 14
    if _get_y(landmark_list, 16) < _get_y(landmark_list, 14):
        count += 1
    # Pinky: 20, 18
    if _get_y(landmark_list, 20) < _get_y(landmark_list, 18):
        count += 1
    return count


def detect_pinch(points, thumb_tip_idx, finger_tip_idx, threshold_px):
    """True if distance between thumb tip and finger tip < threshold_px. points = list of (x,y)."""
    if not points or len(points) <= max(thumb_tip_idx, finger_tip_idx):
        return False
    a = points[thumb_tip_idx]
    b = points[finger_tip_idx]
    d = np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
    return d < threshold_px


def distance_px(a, b):
    """Euclidean distance between (x,y) tuples."""
    return np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def detect_thumbs_up(landmark_list):
    """Thumb up, others curled: thumb tip y much smaller than other fingertips."""
    if not landmark_list or len(landmark_list) < 21:
        return False
    ty = _get_y(landmark_list, 4)
    # Others (index, middle, ring, pinky tips) should be below thumb
    iy = _get_y(landmark_list, 8)
    my = _get_y(landmark_list, 12)
    ry = _get_y(landmark_list, 16)
    py = _get_y(landmark_list, 20)
    return ty < iy and ty < my and ty < ry and ty < py and (iy - ty) > 0.05


def detect_victory(landmark_list):
    """Index + middle up, others down: index and middle tips above pips, ring/pinky below."""
    if not landmark_list or len(landmark_list) < 21:
        return False
    if _get_y(landmark_list, 8) >= _get_y(landmark_list, 6):
        return False
    if _get_y(landmark_list, 12) >= _get_y(landmark_list, 10):
        return False
    if _get_y(landmark_list, 16) < _get_y(landmark_list, 14):
        return False  # ring down
    if _get_y(landmark_list, 20) < _get_y(landmark_list, 18):
        return False  # pinky down
    return True


def detect_ok_sign(points, landmark_list, pinch_threshold_px=40):
    """Thumb + index touching (pinch), middle/ring/pinky extended or relaxed. Simple: pinch + middle not too close."""
    if not points or len(points) < 13 or not landmark_list:
        return False
    if not detect_pinch(points, 4, 8, pinch_threshold_px):
        return False
    # Middle finger not pinched to thumb (so it's "O" not fist)
    d_mid = distance_px(points[4], points[12]) if len(points) > 12 else 999
    return d_mid > pinch_threshold_px * 1.5


def detect_thumb_pointing_left(points, landmark_list):
    """Thumb tip x significantly less than wrist x (in image coords)."""
    if not points or len(points) < 5 or not landmark_list:
        return False
    tx = points[4][0]
    wx = points[0][0]
    return tx < wx - 30  # tunable margin in px


def detect_thumb_pointing_right(points, landmark_list):
    if not points or len(points) < 5:
        return False
    tx = points[4][0]
    wx = points[0][0]
    return tx > wx + 30


def detect_index_extended(landmark_list):
    """Index tip above pip (finger up)."""
    if not landmark_list or len(landmark_list) < 9:
        return False
    return _get_y(landmark_list, 8) < _get_y(landmark_list, 6)


def detect_pinky_extended(landmark_list):
    if not landmark_list or len(landmark_list) < 21:
        return False
    return _get_y(landmark_list, 20) < _get_y(landmark_list, 18)


def is_air_draw_pose(landmark_list):
    """Index + pinky up, middle and ring down (2 fingers: index and pinky)."""
    if not landmark_list or len(landmark_list) < 21:
        return False
    if detect_finger_count(landmark_list) != 2:
        return False
    if not detect_index_extended(landmark_list) or not detect_pinky_extended(landmark_list):
        return False
    # Middle and ring down
    if _get_y(landmark_list, 12) < _get_y(landmark_list, 10):
        return False
    if _get_y(landmark_list, 16) < _get_y(landmark_list, 14):
        return False
    return True


def smoothed_value(new_val, history, max_len=5):
    """Append new_val to history, return average of last max_len. history is deque."""
    history.append(new_val)
    if len(history) > max_len:
        history.popleft()
    return sum(history) / len(history) if history else new_val


# -----------------------------------------------------------------------------
# Volume control (Windows: pycaw; fallback: pyautogui volume keys)
# -----------------------------------------------------------------------------
_volume_interface = None


def init_volume():
    """Try to init Windows volume via pycaw. Sets global _volume_interface."""
    global _volume_interface
    if _volume_interface is not None:
        return _volume_interface
    try:
        import comtypes
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
        devices = AudioUtilities.GetSpeakers()
        interface = devices.Activate(IAudioEndpointVolume._iid_, comtypes.CLSCTX_ALL, None)
        _volume_interface = interface.QueryInterface(IAudioEndpointVolume)
        return _volume_interface
    except Exception:
        _volume_interface = False
        return False


def set_volume_percent(percent):
    """Set system volume 0.0–1.0. On Windows uses pycaw; else may use pyautogui keys (no exact %)."""
    vol = init_volume()
    if vol is not False and vol is not None:
        vol.SetMasterVolumeLevelScalar(max(0, min(1, percent)), None)
        return True
    return False


def get_volume_percent():
    """Get current volume 0.0–1.0. Returns None if not available."""
    vol = init_volume()
    if vol is not False and vol is not None:
        try:
            return vol.GetMasterVolumeLevelScalar()
        except Exception:
            pass
    return None


# -----------------------------------------------------------------------------
# Brightness control (screen-brightness-control)
# -----------------------------------------------------------------------------
def set_brightness_percent(percent):
    """Set display brightness 0–100. Uses screen_brightness_control."""
    try:
        import screen_brightness_control as sbc
        p = max(0, min(100, int(round(percent))))
        sbc.set_brightness(p)
        return True
    except Exception:
        return False


def get_brightness_percent():
    """Get current brightness 0–100. Returns None if not available."""
    try:
        import screen_brightness_control as sbc
        b = sbc.get_brightness()
        if isinstance(b, list):
            b = b[0] if b else 0
        return b
    except Exception:
        return None
