"""
Air Writer — Smooth Edition with Palm Swipe to Erase
=====================================================
GESTURES:
  Index up + middle down        → Draw
  Lower index finger            → Lift pen (word gap)
  Open palm + swipe LEFT→RIGHT  → Erase (wipe) the canvas

KEYBOARD:
  1-6     → Change pen color
  [ ]     → Decrease / increase brush size
  Ctrl+Z  → Undo
  Ctrl+Y  → Redo
  Q       → Quit
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import urllib.request
import os
import time
from collections import deque

# ── Model download ─────────────────────────────────────────────────────────────
MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading hand landmarker model (~9 MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Done.")

# ── Detector ───────────────────────────────────────────────────────────────────
base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.5,
)
detector = vision.HandLandmarker.create_from_options(options)

# ── Camera ─────────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ── Color palette ──────────────────────────────────────────────────────────────
COLORS = {
    '1': ('Green',  (0,   255, 120)),
    '2': ('White',  (255, 255, 255)),
    '3': ('Cyan',   (0,   220, 255)),
    '4': ('Yellow', (0,   255, 220)),
    '5': ('Orange', (0,   140, 255)),
    '6': ('Pink',   (200,  80, 255)),
    '7': ('Orange', (250,  50, 285)),
}
color_key = '1'
PEN_COLOR = COLORS[color_key][1]
pen_size  = 6

# ── Canvas & undo/redo ─────────────────────────────────────────────────────────
canvas     = None
undo_stack = deque(maxlen=30)
redo_stack = deque(maxlen=30)

# ── Smoothing ──────────────────────────────────────────────────────────────────
SMOOTH_WIN   = 6
point_buffer = deque(maxlen=SMOOTH_WIN)
seg_buffer   = deque(maxlen=3)
stroke_started = False

# ── Palm swipe state ───────────────────────────────────────────────────────────
# We track the wrist (landmark 0) x-position while open palm is held.
# A left→right swipe of MIN_SWIPE_PX pixels triggers the wipe.
MIN_SWIPE_PX      = 180    # pixels the wrist must travel right
palm_swipe_start_x = None  # x when open palm first detected
palm_prev_x        = None  # previous wrist x (to confirm rightward motion)
wipe_triggered     = False

# Wipe animation
wipe_active  = False
wipe_start   = 0.0
WIPE_DURATION = 0.4

# Trail of wrist positions while swiping (for the visual swipe trail)
swipe_trail  = deque(maxlen=30)

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

# ── Helpers ────────────────────────────────────────────────────────────────────
def finger_up(lms, tip, pip):
    return lms[tip].y < lms[pip].y - 0.02

def get_gesture(lms, h, w):
    index_up  = finger_up(lms, 8,  6)
    middle_up = finger_up(lms, 12, 10)
    ring_up   = finger_up(lms, 16, 14)
    pinky_up  = finger_up(lms, 20, 18)
    cx = int(lms[8].x * w)
    cy = int(lms[8].y * h)
    if index_up and middle_up and ring_up and pinky_up:
        return 'palm', cx, cy
    if index_up and not middle_up:
        return 'draw', cx, cy
    return 'pause', cx, cy

def smooth_point(px, py):
    point_buffer.append((px, py))
    xs = [p[0] for p in point_buffer]
    ys = [p[1] for p in point_buffer]
    return int(sum(xs)/len(xs)), int(sum(ys)/len(ys))

def draw_bezier_segment(cnv, p0, p1, p2, color, thickness):
    steps = max(8, int(np.hypot(p2[0]-p0[0], p2[1]-p0[1]) // 3))
    pts   = []
    for i in range(steps + 1):
        t = i / steps
        x = int((1-t)**2*p0[0] + 2*(1-t)*t*p1[0] + t**2*p2[0])
        y = int((1-t)**2*p0[1] + 2*(1-t)*t*p1[1] + t**2*p2[1])
        pts.append((x, y))
    for i in range(len(pts)-1):
        cv2.line(cnv, pts[i], pts[i+1], color, thickness, cv2.LINE_AA)

def push_undo(snap):
    undo_stack.append(snap.copy())
    redo_stack.clear()

def reset_pen():
    global stroke_started
    seg_buffer.clear()
    point_buffer.clear()
    stroke_started = False

def draw_ui(combined, h, w, gesture, status):
    # Top bar
    cv2.rectangle(combined, (0, 0), (w, 50), (10, 10, 10), -1)

    if gesture == 'draw':
        hud_col = PEN_COLOR
    elif gesture == 'palm' or wipe_active:
        hud_col = (0, 210, 180)
    else:
        hud_col = (150, 150, 150)

    cv2.putText(combined, status, (14, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, hud_col, 2, cv2.LINE_AA)

    # Color swatches
    sw, sh, sx0, sy0 = 28, 28, w - 215, 11
    for i, (k, (name, col)) in enumerate(COLORS.items()):
        x = sx0 + i * (sw + 6)
        cv2.rectangle(combined, (x, sy0), (x+sw, sy0+sh), col, -1)
        border = (255,255,255) if k == color_key else (60,60,60)
        cv2.rectangle(combined, (x, sy0), (x+sw, sy0+sh), border, 2)
        txt_col = (0,0,0) if name == 'White' else (220,220,220)
        cv2.putText(combined, k, (x+8, sy0+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, txt_col, 1, cv2.LINE_AA)

    # Brush indicator
    cv2.circle(combined, (20, h-28), pen_size, PEN_COLOR, -1)
    cv2.putText(combined, f"Size:{pen_size}", (20+pen_size+8, h-23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120,120,120), 1, cv2.LINE_AA)

    # Hint bar
    hints = "1-6:color  |  []:size  |  Ctrl+Z:undo  |  Ctrl+Y:redo  |  Palm swipe L→R:wipe  |  Q:quit"
    cv2.putText(combined, hints, (10, h-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (75, 75, 75), 1, cv2.LINE_AA)

    # Swipe progress arrow under top bar
    if gesture == 'palm' and palm_swipe_start_x is not None and not wipe_active:
        wrist_x_now = swipe_trail[-1][0] if swipe_trail else palm_swipe_start_x
        traveled    = max(0, wrist_x_now - palm_swipe_start_x)
        progress    = min(traveled / MIN_SWIPE_PX, 1.0)
        bar_x0, bar_y0 = 14, 54
        bar_w = int((w - 28) * progress)
        # Track background
        cv2.rectangle(combined, (bar_x0, bar_y0), (bar_x0 + w - 28, bar_y0 + 10),
                      (30, 30, 30), -1)
        # Progress fill
        cv2.rectangle(combined, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + 10),
                      (0, 200, 170), -1)
        cv2.putText(combined, "Swipe right to erase →",
                    (bar_x0 + 4, bar_y0 + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 230, 200), 1, cv2.LINE_AA)


print("Air Writer — Palm Swipe Edition")
print("  Index up         → Draw")
print("  Lower finger     → Lift pen (word gap)")
print("  Open palm + swipe right → Wipe canvas")
print("  1-6: color | []: size | Ctrl+Z/Y: undo/redo | Q: quit")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_img)

    gesture = 'none'
    status  = "No hand"

    if result.hand_landmarks:
        lms = result.hand_landmarks[0]
        pts = [(int(l.x * w), int(l.y * h)) for l in lms]

        # Skeleton
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (65, 65, 65), 1, cv2.LINE_AA)
        for (px, py) in pts:
            cv2.circle(frame, (px, py), 3, (100, 100, 100), -1)

        gesture, raw_cx, raw_cy = get_gesture(lms, h, w)
        wrist_x = int(lms[0].x * w)
        wrist_y = int(lms[0].y * h)

        # ── OPEN PALM → track swipe ─────────────────────────────
        if gesture == 'palm':
            reset_pen()
            swipe_trail.append((wrist_x, wrist_y))

            if palm_swipe_start_x is None:
                # First frame of open palm — record start position
                palm_swipe_start_x = wrist_x
                palm_prev_x        = wrist_x
                wipe_triggered     = False

            else:
                traveled = wrist_x - palm_swipe_start_x
                moving_right = wrist_x >= palm_prev_x - 15  # allow tiny jitter

                if traveled >= MIN_SWIPE_PX and moving_right and not wipe_triggered and not wipe_active:
                    # Swipe confirmed — trigger wipe
                    push_undo(canvas)
                    wipe_triggered = True
                    wipe_active    = True
                    wipe_start     = time.time()

                palm_prev_x = wrist_x

            # Draw swipe trail on frame
            if len(swipe_trail) >= 2:
                trail_list = list(swipe_trail)
                for i in range(1, len(trail_list)):
                    alpha = i / len(trail_list)
                    col   = (int(0*alpha), int(200*alpha), int(170*alpha))
                    cv2.line(frame, trail_list[i-1], trail_list[i], col, 4, cv2.LINE_AA)
                # Glow circle at wrist
                cv2.circle(frame, (wrist_x, wrist_y), 18, (0, 210, 180), 2, cv2.LINE_AA)
                cv2.circle(frame, (wrist_x, wrist_y),  5, (0, 210, 180), -1)

            status = "Open palm — swipe right to erase"

        # ── DRAW ───────────────────────────────────────────────
        elif gesture == 'draw':
            # Reset palm tracking
            palm_swipe_start_x = None
            palm_prev_x        = None
            wipe_triggered     = False
            swipe_trail.clear()

            status = "Drawing"
            sx, sy = smooth_point(raw_cx, raw_cy)
            seg_buffer.append((sx, sy))

            if not stroke_started:
                push_undo(canvas)
                stroke_started = True

            if len(seg_buffer) >= 3:
                p0, p1, p2 = seg_buffer[-3], seg_buffer[-2], seg_buffer[-1]
                mid0 = ((p0[0]+p1[0])//2, (p0[1]+p1[1])//2)
                mid1 = ((p1[0]+p2[0])//2, (p1[1]+p2[1])//2)
                draw_bezier_segment(canvas, mid0, p1, mid1, PEN_COLOR, pen_size)
            elif len(seg_buffer) == 2:
                cv2.line(canvas, seg_buffer[-2], seg_buffer[-1],
                         PEN_COLOR, pen_size, cv2.LINE_AA)

            cv2.circle(frame, (sx, sy), pen_size + 6, PEN_COLOR, 2, cv2.LINE_AA)
            cv2.circle(frame, (sx, sy), 3, PEN_COLOR, -1)

        # ── PAUSE / WORD GAP ───────────────────────────────────
        else:
            palm_swipe_start_x = None
            palm_prev_x        = None
            wipe_triggered     = False
            swipe_trail.clear()
            reset_pen()
            status = "Pen lifted"

    else:
        palm_swipe_start_x = None
        palm_prev_x        = None
        wipe_triggered     = False
        swipe_trail.clear()
        reset_pen()

    # ── WIPE ANIMATION ──────────────────────────────────────────
    if wipe_active:
        elapsed  = time.time() - wipe_start
        progress = min(elapsed / WIPE_DURATION, 1.0)
        sweep_x  = int(w * progress)
        canvas[:, :sweep_x] = 0
        bar_x = min(sweep_x, w - 6)
        # Animated cyan sweep bar
        cv2.rectangle(frame, (bar_x - 6, 0), (bar_x + 6, h), (0, 200, 170), -1)
        cv2.rectangle(frame, (bar_x - 14, 0), (bar_x + 14, h), (0, 160, 140), 1)
        status = "Wiping..."
        if progress >= 1.0:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            wipe_active    = False
            wipe_triggered = False

    # ── COMPOSE ─────────────────────────────────────────────────
    combined = cv2.addWeighted(frame, 0.55, canvas, 1.0, 0)
    draw_ui(combined, h, w, gesture, status)
    cv2.imshow("Air Writer", combined)

    # ── KEYS ────────────────────────────────────────────────────
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif chr(key) in COLORS if key < 128 else False:
        color_key = chr(key)
        PEN_COLOR = COLORS[color_key][1]
        print(f"Color → {COLORS[color_key][0]}")
    elif key == ord(']'):
        pen_size = min(pen_size + 1, 20)
    elif key == ord('['):
        pen_size = max(pen_size - 1, 2)
    elif key == 26:   # Ctrl+Z
        if undo_stack:
            redo_stack.append(canvas.copy())
            canvas = undo_stack.pop()
            print("Undo")
    elif key == 25:   # Ctrl+Y
        if redo_stack:
            undo_stack.append(canvas.copy())
            canvas = redo_stack.pop()
            print("Redo")

cap.release()
cv2.destroyAllWindows()
detector.close()
print("Bye!")
