"""
Real-time Hand-Gesture-Controlled Music Game
- Uses OpenCV for webcam and display
- Uses MediaPipe Hands for hand detection and landmarks
- Maps gestures to sounds (fist, open palm, two fingers, peace, thumbs up)
- Plays sounds via pygame (with numpy-generated fallback tones if samples missing)
- Overlay visual feedback showing which instrument is played and free-play mode
- Toggle free-play mode with 'f', quit with 'q'

Before running, install dependencies:
pip install -r requirements.txt

Place samples in ./sounds with filenames:
- bass.wav (Fist → Bass drum)
- snare.wav (Open palm → Snare drum)
- hihat.wav (Two fingers up → Hi-hat)
- cymbal.wav (Peace sign → Cymbal crash)
- synth.wav (Thumbs up → Synth lead)

If a sample is missing, the script plays a short generated tone as a fallback.
"""

import time
import math
import os

import cv2
import numpy as np
import mediapipe as mp
import pygame
import random

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SOUNDS_DIR = os.path.join(os.path.dirname(__file__), "sounds")
SOUND_FILES = {
    "bass": os.path.join(SOUNDS_DIR, "bass.wav"),       # Fist
    "snare": os.path.join(SOUNDS_DIR, "snare.wav"),     # Open palm
    "hihat": os.path.join(SOUNDS_DIR, "hihat.wav"),     # Two fingers up
    "cymbal": os.path.join(SOUNDS_DIR, "cymbal.wav"),   # Peace sign
    "synth": os.path.join(SOUNDS_DIR, "synth.wav"),     # Thumbs up
}

# Minimum seconds between successive plays of the same instrument (cooldown)
PLAY_COOLDOWN = 0.18

# If distance between index and middle fingertip normalized coords is above this
# threshold we treat it as a spread (peace sign) rather than compact two-fingers.
PEACE_SPREAD_THRESHOLD = 0.08

# Video frame resize width (keeps speed manageable)
FRAME_WIDTH = 960

# ---------------------------------------------------------------------------
# Utility: sound loading with fallback tone generation
# ---------------------------------------------------------------------------

def init_audio(frequency=44100, buffer=1024):
    """Initialize pygame mixer for audio playback."""
    pygame.mixer.pre_init(frequency, -16, 1, buffer)
    pygame.init()


def generate_tone(freq=440, duration=0.25, volume=0.5, sample_rate=44100):
    """Generate a numpy array (int16) for a sine tone used as fallback sound."""
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    wave = np.sin(2 * np.pi * freq * t) * volume
    audio = (wave * (2**15 - 1)).astype(np.int16)

    # pygame mixer may be initialized for stereo. Make array 2D (stereo)
    # if the mixer expects 2 channels. We'll duplicate mono channel.
    try:
        init_info = pygame.mixer.get_init()
        if init_info is not None:
            _, _, channels = init_info
            if channels == 2:
                audio = np.column_stack((audio, audio))
    except Exception:
        # If mixer isn't initialized yet or query fails, just return mono;
        # pygame.sndarray.make_sound will raise if incompatible and we handle it.
        pass

    return audio


def load_sound(path, fallback_freq=440.0):
    """Try loading a sound file, otherwise create a short tone fallback.

    Returns a pygame.mixer.Sound object.
    """
    try:
        if os.path.exists(path):
            return pygame.mixer.Sound(path)
        else:
            # Fallback: create short generated sound
            arr = generate_tone(freq=fallback_freq, duration=0.25)
            # Ensure the generated array has correct dimensions for mixer
            try:
                return pygame.sndarray.make_sound(arr)
            except ValueError:
                # If mixer expects stereo but we have mono, duplicate channel
                if arr.ndim == 1:
                    arr2 = np.column_stack((arr, arr))
                    return pygame.sndarray.make_sound(arr2)
                raise
    except Exception as e:
        print(f"Warning: couldn't load {path}: {e}. Using generated tone.")
        arr = generate_tone(freq=fallback_freq, duration=0.25)
        try:
            return pygame.sndarray.make_sound(arr)
        except ValueError:
            if arr.ndim == 1:
                arr2 = np.column_stack((arr, arr))
                return pygame.sndarray.make_sound(arr2)
            raise


# Instrument configuration: display labels and fallback frequencies (Hz)
INSTRUMENT_CONFIG = {
    "fist": {"label": "Bass Drum", "freq": 80.0},
    "open_palm": {"label": "Snare Drum", "freq": 200.0},
    "two_fingers": {"label": "Hi-hat", "freq": 1200.0},
    "peace": {"label": "Cymbal Crash", "freq": 1000.0},
    "thumbs_up": {"label": "Synth Lead", "freq": 440.0},
}

# Icons folder and expected filenames (png recommended, support alpha)
ICONS_DIR = os.path.join(os.path.dirname(__file__), "icons")
ICON_FILES = {
    "fist": os.path.join(ICONS_DIR, "bass.png"),
    "open_palm": os.path.join(ICONS_DIR, "snare.png"),
    "two_fingers": os.path.join(ICONS_DIR, "hihat.png"),
    "peace": os.path.join(ICONS_DIR, "cymbal.png"),
    "thumbs_up": os.path.join(ICONS_DIR, "synth.png"),
}

# ---------------------------------------------------------------------------
# Gesture detection helpers
# ---------------------------------------------------------------------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def landmark_to_tuple(landmark):
    return (landmark.x, landmark.y, landmark.z)


def fingers_status(landmarks, hand_label="Right"):
    """Return boolean list [thumb, index, middle, ring, pinky] if they are "up".

    landmarks: mediapipe normalized landmarks list
    hand_label: 'Left' or 'Right' - influences thumb logic

    NOTE: Thumb detection can be noisy; we use a blend of heuristics.
    """
    # Tip and pip indices
    tips_ids = [4, 8, 12, 16, 20]
    pip_ids = [3, 6, 10, 14, 18]

    status = [False] * 5

    # For index..pinky: compare tip.y and pip.y (y smaller means finger is up)
    for i in range(1, 5):
        tip_y = landmarks[tips_ids[i]].y
        pip_y = landmarks[pip_ids[i]].y
        status[i] = tip_y < pip_y  # True when finger is extended up

    # Thumb: compare tip.x and ip.x depending on handedness, but also consider y
    # If palm faces camera, thumb pointing out horizontally; but for thumbs-up
    # vertical check helps. We'll treat thumb up if tip.y < ip.y (vertical up) OR
    # tip.x relative to ip.x depending on hand label (horizontal open).
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]

    # vertical up check (thumb pointing upward)
    vertical_up = thumb_tip.y < thumb_ip.y - 0.02

    # horizontal open check depends on left/right hand
    if hand_label == "Right":
        horizontal_open = thumb_tip.x > thumb_ip.x + 0.02
    else:
        horizontal_open = thumb_tip.x < thumb_ip.x - 0.02

    status[0] = vertical_up or horizontal_open

    return status  # [thumb, index, middle, ring, pinky]


def landmarks_distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def detect_gesture(hand_landmarks, hand_label="Right"):
    """Map MediaPipe hand_landmarks to a gesture name.

    Returns one of: 'fist', 'open_palm', 'two_fingers', 'peace', 'thumbs_up', None
    """
    landmarks = hand_landmarks.landmark

    status = fingers_status(landmarks, hand_label)
    thumb, idx, mid, ring, pinky = status
    fingers_up_count = sum(status[1:])  # exclude thumb for counting

    # Calculate distance between index tip and middle tip (normalized)
    idx_tip = landmarks[8]
    mid_tip = landmarks[12]
    dist_idx_mid = landmarks_distance(idx_tip, mid_tip)

    # Fist: all fingers down
    if fingers_up_count == 0 and not thumb:
        return "fist"

    # Open palm: all 4 fingers up (and thumb generally up/out)
    if fingers_up_count == 4 and thumb:
        return "open_palm"

    # Thumbs up: thumb up and other fingers down
    if thumb and fingers_up_count == 0:
        # Extra geometric check: thumb tip is above wrist
        wrist = landmarks[0]
        if landmarks[4].y < wrist.y:
            return "thumbs_up"

    # Two fingers up (index+middle) - differentiate compact vs spread
    if idx and mid and not ring and not pinky:
        if dist_idx_mid > PEACE_SPREAD_THRESHOLD:
            return "peace"
        else:
            return "two_fingers"

    # Pointing: index up only -> 'point' (used for on-screen tapping)
    if idx and not mid and not ring and not pinky:
        return "point"

    # Last fallback: if many fingers up -> open_palm
    if fingers_up_count >= 3:
        return "open_palm"

    return None


def draw_instrument_icon(frame, rect, gesture):
    """Draw a small, simple icon representing the instrument inside rect.

    rect: (x1,y1,x2,y2)
    gesture: gesture key string
    """
    x1, y1, x2, y2 = rect
    w = x2 - x1
    h = y2 - y1
    # icon center near left side of button
    cx = x1 + int(min(40, w * 0.18))
    cy = y1 + h // 2
    # base sizes
    r = int(min(h * 0.32, 18))

    if gesture == "fist":
        # Bass drum: filled circle with a stick
        cv2.circle(frame, (cx, cy), r, (210, 180, 140), -1)  # drum body
        # rim
        cv2.circle(frame, (cx, cy), r, (40, 40, 40), 2)
        # stick
        cv2.line(frame, (cx + r - 2, cy - 6), (cx + r + 14, cy - 18), (30, 30, 30), 3)

    elif gesture == "open_palm":
        # Snare: small rounded rectangle + wires
        box_w = r * 2
        box_h = int(r * 1.1)
        bx1 = cx - box_w // 2
        by1 = cy - box_h // 2
        bx2 = bx1 + box_w
        by2 = by1 + box_h
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (200, 200, 200), -1)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (30, 30, 30), 1)
        # snare wires (lines)
        for i in range(3):
            yy = by1 + 4 + i * (box_h // 4)
            cv2.line(frame, (bx1 + 4, yy), (bx2 - 4, yy), (80, 80, 80), 1)

    elif gesture == "two_fingers":
        # Hi-hat: two stacked small semicircles
        top_r = r
        cv2.ellipse(frame, (cx, cy - 3), (top_r, top_r // 2), 0, 0, 180, (220, 220, 80), -1)
        cv2.ellipse(frame, (cx, cy + 3), (top_r, top_r // 2), 0, 0, 180, (200, 200, 60), -1)
        cv2.line(frame, (cx, cy - top_r), (cx, cy + top_r), (90, 90, 90), 2)

    elif gesture == "peace":
        # Cymbal crash: circle with spark lines
        cv2.circle(frame, (cx, cy), r, (200, 180, 120), -1)
        cv2.circle(frame, (cx, cy), r, (80, 60, 30), 1)
        # spark lines
        for angle in (-30, -10, 10, 30):
            ang = math.radians(angle)
            x2 = int(cx + math.cos(ang) * (r + 10))
            y2 = int(cy + math.sin(ang) * (r + 10))
            cv2.line(frame, (cx, cy), (x2, y2), (255, 230, 120), 1)

    elif gesture == "thumbs_up":
        # Synth/keyboard: small piano keys (3 white, 2 black)
        key_w = max(6, r // 2)
        key_h = max(12, h - 20)
        start_x = cx - (key_w * 2)
        start_y = cy - key_h // 2
        # white keys
        for i in range(3):
            kx1 = start_x + i * key_w
            kx2 = kx1 + key_w - 1
            cv2.rectangle(frame, (kx1, start_y), (kx2, start_y + key_h), (245, 245, 245), -1)
            cv2.rectangle(frame, (kx1, start_y), (kx2, start_y + key_h), (40, 40, 40), 1)
        # black keys
        for i in range(2):
            bx = start_x + int(key_w * (i + 0.7))
            cv2.rectangle(frame, (bx, start_y), (bx + int(key_w * 0.6), start_y + int(key_h * 0.6)), (20, 20, 20), -1)

    else:
        # default small circle
        cv2.circle(frame, (cx, cy), r, (180, 180, 180), -1)


# ---------------------------------------------------------------------------
# Core app
# ---------------------------------------------------------------------------

def main():
    # Initialize audio
    init_audio()

    # Load sounds (use fallback frequencies from INSTRUMENT_CONFIG if samples missing)
    sounds = {}
    for g, cfg in INSTRUMENT_CONFIG.items():
        sound_path = SOUND_FILES.get("bass") if g == "fist" else SOUND_FILES.get(g.replace("_", ""))
        # The SOUND_FILES keys use slightly different names; map explicitly
    # explicit mapping for sound file keys
    sounds = {
        "fist": load_sound(SOUND_FILES["bass"], fallback_freq=INSTRUMENT_CONFIG["fist"]["freq"]),
        "open_palm": load_sound(SOUND_FILES["snare"], fallback_freq=INSTRUMENT_CONFIG["open_palm"]["freq"]),
        "two_fingers": load_sound(SOUND_FILES["hihat"], fallback_freq=INSTRUMENT_CONFIG["two_fingers"]["freq"]),
        "peace": load_sound(SOUND_FILES["cymbal"], fallback_freq=INSTRUMENT_CONFIG["peace"]["freq"]),
        "thumbs_up": load_sound(SOUND_FILES["synth"], fallback_freq=INSTRUMENT_CONFIG["thumbs_up"]["freq"]),
    }

    # Map gesture names to display labels from INSTRUMENT_CONFIG
    gesture_to_instrument = {g: cfg["label"] for g, cfg in INSTRUMENT_CONFIG.items()}

    # Try loading icon images (PNG with alpha) for each instrument; fallback to vector icons
    icons = {}
    for g, path in ICON_FILES.items():
        if os.path.exists(path):
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)  # keep alpha if present
            if img is not None:
                icons[g] = img

    def overlay_icon_center(frame, icon, cx, cy, max_dim):
        """Alpha-blend an RGBA icon centered at (cx,cy) with max dimension max_dim."""
        ih, iw = icon.shape[:2]
        scale = min(max_dim / iw, max_dim / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        icon_resized = cv2.resize(icon, (nw, nh), interpolation=cv2.INTER_AREA)

        px = int(cx - nw // 2)
        py = int(cy - nh // 2)
        # bounds check
        if px < 0 or py < 0 or px + nw > frame.shape[1] or py + nh > frame.shape[0]:
            # skip drawing if out of bounds
            return

        if icon_resized.shape[2] == 4:
            alpha = icon_resized[:, :, 3] / 255.0
            for c in range(3):
                frame[py:py+nh, px:px+nw, c] = (
                    alpha * icon_resized[:, :, c] + (1 - alpha) * frame[py:py+nh, px:px+nw, c]
                ).astype(np.uint8)
        else:
            frame[py:py+nh, px:px+nw] = icon_resized[:, :, :3]

    # Timing state for cooldowns
    last_played = {k: 0.0 for k in sounds.keys()}

    # Free-play mode toggle
    free_play = False

    # Instrument buttons for on-screen clicking / pointing. We compute them when we know frame width.
    instrument_buttons = []  # list of dicts: {gesture, x1,y1,x2,y2}
    window_name = "Gesture Music Game"

    # Open webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:

        last_gesture = None
        last_gesture_time = 0.0

        # Set mouse callback to support clicking on on-screen instruments
        def mouse_callback(event, x, y, flags, param):
            # Left-button click -> check if a button was clicked and play it
            if event == cv2.EVENT_LBUTTONDOWN:
                for btn in instrument_buttons:
                    x1, y1, x2, y2 = btn["rect"]
                    if x1 <= x <= x2 and y1 <= y <= y2:
                        # play this instrument
                        g = btn["gesture"]
                        play_instrument(g)
                        break

        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)

        def play_instrument(gesture_key):
            """Play instrument by gesture key respecting cooldown and free_play."""
            nonlocal last_gesture, last_gesture_time
            now = time.time()
            time_since = now - last_played.get(gesture_key, 0.0)
            effective_cooldown = 0.06 if free_play else PLAY_COOLDOWN
            if time_since >= effective_cooldown:
                try:
                    sounds[gesture_key].play()
                except Exception as e:
                    print(f"Audio play error for {gesture_key}: {e}")
                last_played[gesture_key] = now
                last_gesture = gesture_key
                last_gesture_time = now

        # hovered button (gesture key) when pointing finger is over it
        hovered_button = None

        def overlay_icon(frame, icon, rect):
            """Alpha-blend an RGBA icon into frame inside rect (keeps aspect ratio)."""
            x1, y1, x2, y2 = rect
            bw = x2 - x1
            bh = y2 - y1
            # leave padding on left for icon area
            target_w = min(bw // 4, bw - 12)
            target_h = min(bh - 8, bh)
            # preserve aspect
            ih, iw = icon.shape[:2]
            scale = min(target_w / iw, target_h / ih)
            nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
            icon_resized = cv2.resize(icon, (nw, nh), interpolation=cv2.INTER_AREA)

            # compute position (left padding inside button)
            px = x1 + 8
            py = y1 + (bh - nh) // 2

            # blend
            if icon_resized.shape[2] == 4:
                alpha = icon_resized[:, :, 3] / 255.0
                for c in range(3):
                    frame[py:py+nh, px:px+nw, c] = (
                        alpha * icon_resized[:, :, c] + (1 - alpha) * frame[py:py+nh, px:px+nw, c]
                    ).astype(np.uint8)
            else:
                # no alpha
                frame[py:py+nh, px:px+nw] = icon_resized[:, :, :3]
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: camera frame not available")
                break

            # Flip for mirror view
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Convert to RGB for MediaPipe
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(img_rgb)

            detected_instruments = []

            if result.multi_hand_landmarks:
                for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
                    # Draw landmarks on the frame
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
                        mp_drawing.DrawingSpec(color=(0,128,255), thickness=2)
                    )

                    # handedness.classification[0].label is 'Left' or 'Right'
                    hand_label = handedness.classification[0].label

                    gesture = detect_gesture(hand_landmarks, hand_label)
                    if gesture:
                        # If it's a pointing gesture, we will check against on-screen buttons
                        if gesture == "point":
                            # get index tip coordinates in pixels
                            idx_tip = hand_landmarks.landmark[8]
                            px, py = int(idx_tip.x * w), int(idx_tip.y * h)
                            hovered_button = None
                            # check if fingertip is inside any instrument button
                            for btn in instrument_buttons:
                                x1, y1, x2, y2 = btn["rect"]
                                if x1 <= px <= x2 and y1 <= py <= y2:
                                    # mark hovered and treat as tap
                                    hovered_button = btn["gesture"]
                                    play_instrument(btn["gesture"])
                                    # visual feedback will be drawn below
                                    break
                        else:
                            instrument = gesture_to_instrument.get(gesture, None)
                            if instrument:
                                detected_instruments.append((gesture, instrument, hand_landmarks))

            # Decide which instrument to play (priority: first detected)
            if detected_instruments:
                # Here we use the first detected gesture for play
                gesture, instrument_name, hand_landmarks = detected_instruments[0]
                # delegate to play_instrument (handles cooldown and state)
                play_instrument(gesture)

                # Visual feedback: draw a filled circle at the wrist for quick feedback
                wrist = hand_landmarks.landmark[0]
                cx, cy = int(wrist.x * w), int(wrist.y * h)
                cv2.circle(frame, (cx, cy), 28, (0, 200, 255), -1)

            # Overlay UI: show current instrument briefly after playing
            overlay_text = f"Mode: {'FREE' if free_play else 'SEQUENCED'}  (toggle with 'f')"
            cv2.putText(frame, overlay_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            # If last gesture played recently, display its name
            if last_gesture and time.time() - last_gesture_time < 1.2:
                text = gesture_to_instrument.get(last_gesture, last_gesture)
                cv2.rectangle(frame, (10, 40), (10 + 260, 92), (0,0,0), -1)
                cv2.putText(frame, f"Last: {text}", (18, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

            # Also display tips
            cv2.putText(frame, "Press 'f' to toggle free-play, 'q' to quit", (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

            # Create instrument buttons if not yet created (single centered row of icons)
            if not instrument_buttons:
                gestures = list(gesture_to_instrument.keys())
                num = len(gestures)
                icon_w = 72
                icon_h = 72
                spacing = 24
                total_w = num * icon_w + (num - 1) * spacing
                start_x = max(12, (w - total_w) // 2)
                y_center = h - 80
                for i, g in enumerate(gestures):
                    cx = start_x + i * (icon_w + spacing) + icon_w // 2
                    cy = y_center
                    # rect for click detection: slightly larger than icon
                    rx1 = cx - icon_w // 2 - 6
                    ry1 = cy - icon_h // 2 - 6
                    rx2 = cx + icon_w // 2 + 6
                    ry2 = cy + icon_h // 2 + 6
                    instrument_buttons.append({"gesture": g, "rect": (rx1, ry1, rx2, ry2), "center": (cx, cy), "size": (icon_w, icon_h)})

            # Draw icons in a single centered row (no filled boxes)
            for btn in instrument_buttons:
                x1, y1, x2, y2 = btn["rect"]
                g = btn["gesture"]
                cx, cy = btn["center"]
                iw, ih = btn["size"]

                # hover or last-play highlight: draw a ring
                if hovered_button == g:
                    cv2.circle(frame, (cx, cy), max(iw, ih)//2 + 8, (0, 200, 255), 3)
                if last_gesture == g and time.time() - last_gesture_time < 0.9:
                    cv2.circle(frame, (cx, cy), max(iw, ih)//2 + 2, (0, 220, 0), 4)

                # draw icon if available, centered
                if g in icons:
                    try:
                        overlay_icon_center(frame, icons[g], cx, cy, max(iw, ih))
                    except Exception:
                        draw_instrument_icon(frame, (cx - iw//2, cy - ih//2, cx + iw//2, cy + ih//2), g)
                else:
                    draw_instrument_icon(frame, (cx - iw//2, cy - ih//2, cx + iw//2, cy + ih//2), g)

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('f'):
                free_play = not free_play
                print(f"Free-play mode set to {free_play}")

    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()


if __name__ == '__main__':
    main()
