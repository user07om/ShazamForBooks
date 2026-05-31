"""
📚 SHAZAM FOR BOOKS — Live Book Scanner
========================================
Hold a book up to the webcam.
YOLOv8n detects the book object specifically (COCO class 73).
Once locked on steadily, EasyOCR reads the cropped cover region,
queries Google Books API, and renders results in a live side panel.

Controls:
  Q  — Quit
"""

import cv2
import numpy as np
import easyocr
import requests
import textwrap
import threading
import time
import os
from dotenv import load_dotenv
from ultralytics import YOLO

load_dotenv()

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CAMERA_INDEX         = 0
FRAME_WIDTH          = 720
FRAME_HEIGHT         = 480
SIDE_PANEL_W         = 380

# YOLO — COCO class index for "book" is 73
YOLO_BOOK_CLASS      = 73
YOLO_CONF_THRESHOLD  = 0.35          # minimum detection confidence (0–1)

# Stability: how many consecutive frames a book must be detected before scan fires
STABLE_FRAMES_NEEDED = 5             # fire immediately on fifth confident detection
RECT_STABILITY_TOL   = 60            # px — allowed jitter between frames

# After result, auto-reset live feed (panel info stays until next result)
AUTO_RESET_SECONDS   = 10

GOOGLE_BOOKS_URL = os.getenv("GOOGLE_BOOKS_URL", "https://www.googleapis.com/books/v1/volumes")
GOOGLE_API_KEY   = os.getenv("GOOGLE_API_KEY", "")

if not GOOGLE_API_KEY:
    print("[WARNING] GOOGLE_API_KEY not set in .env — using public quota (may rate-limit).\n")

# ─── Colours (BGR) ───
COL_BG_PANEL = (18, 18, 28)
COL_ACCENT   = (0, 215, 255)
COL_TITLE    = (255, 255, 255)
COL_SUBTITLE = (180, 180, 200)
COL_BODY     = (140, 145, 160)
COL_SCANNING = (60, 180, 255)
COL_ERROR    = (80, 80, 220)
COL_SUCCESS  = (80, 200, 120)
COL_OVERLAY  = (10, 10, 18)
COL_DETECT   = (0, 255, 140)    # green  — book seen, building stability
COL_LOCK     = (0, 215, 255)    # amber  — locked, scanning imminent

FONT      = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX


# ─────────────────────────────────────────────
# YOLO MODEL  (lazy-loaded once)
# ─────────────────────────────────────────────
_yolo_model = None

def get_yolo():
    global _yolo_model
    if _yolo_model is None:
        print("[INFO] Loading YOLOv8n model (downloads ~6 MB on first run)…")
        _yolo_model = YOLO("yolov8n.pt")   # auto-downloads to ~/.cache/ultralytics
        print("[INFO] YOLO ready.")
    return _yolo_model


def detect_book_yolo(frame: np.ndarray):
    """
    Run YOLOv8n on the frame. Return the highest-confidence book bounding
    box as (x, y, w, h) — or None if no book detected above threshold.
    """
    model   = get_yolo()
    results = model(frame, verbose=False, conf=YOLO_CONF_THRESHOLD,
                    classes=[YOLO_BOOK_CLASS])[0]

    best_box  = None
    best_conf = 0.0

    for box in results.boxes:
        cls  = int(box.cls[0])
        conf = float(box.conf[0])
        if cls == YOLO_BOOK_CLASS and conf > best_conf:
            best_conf = conf
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            best_box = (x1, y1, x2 - x1, y2 - y1)   # → (x, y, w, h)

    return best_box, best_conf


# ─────────────────────────────────────────────
# STATE
# ─────────────────────────────────────────────
class AppState:
    def __init__(self):
        self.status        = "idle"
        self.status_msg    = "Hold a book up to the camera"
        self.book_title    = ""
        self.book_authors  = ""
        self.book_desc     = ""
        self.ocr_boxes     = []
        self.book_rect     = None
        self.scan_frame    = None
        self.frozen        = False
        self.result_time   = None
        self.stable_count  = 0
        self.last_rect     = None
        self.last_conf     = 0.0
        self.lock          = threading.Lock()

state = AppState()


def reset_state():
    """Unfreeze and go back to live detection — but KEEP the last book result on the panel."""
    with state.lock:
        state.status       = "idle"
        state.status_msg   = "Hold a book up to the camera"
        # intentionally NOT clearing book_title / book_authors / book_desc
        # — they stay visible on the panel until the next scan overwrites them
        state.ocr_boxes    = []
        state.book_rect    = None
        state.scan_frame   = None
        state.frozen       = False
        state.result_time  = None
        state.stable_count = 0
        state.last_rect    = None
        state.last_conf    = 0.0


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def wrap_text(text: str, max_chars: int) -> list:
    return textwrap.wrap(text, width=max_chars) if text else []


def rects_are_stable(r1, r2, tol=RECT_STABILITY_TOL) -> bool:
    if r1 is None or r2 is None:
        return False
    return all(abs(a - b) < tol for a, b in zip(r1, r2))


# ─────────────────────────────────────────────
# DRAWING
# ─────────────────────────────────────────────
def draw_book_box(frame, rect, stable_count, conf, color):
    """Animated bounding box with confidence badge + lock progress bar."""
    x, y, w, h = rect
    x2, y2     = x + w, y + h
    progress   = min(stable_count / STABLE_FRAMES_NEEDED, 1.0)

    # Subtle tinted fill
    ov = frame.copy()
    cv2.rectangle(ov, (x, y), (x2, y2), color, -1)
    cv2.addWeighted(ov, 0.08, frame, 0.92, 0, frame)

    # Outline
    cv2.rectangle(frame, (x, y), (x2, y2), color, 2)

    # Corner marks — grow longer as stability builds
    L = int(14 + 26 * progress)
    T = 3
    for px, py, dx, dy in [(x,y,1,1),(x2,y,-1,1),(x,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame, (px, py), (px + dx*L, py), color, T)
        cv2.line(frame, (px, py), (px, py + dy*L), color, T)

    # Progress bar just below the box
    bar_y = min(y2 + 7, frame.shape[0] - 2)
    cv2.line(frame, (x, bar_y), (x2, bar_y), (50, 50, 70), 3)
    cv2.line(frame, (x, bar_y), (x + int(w * progress), bar_y), color, 3)

    # Confidence badge top-left of box
    badge = f"book  {conf:.0%}"
    bw, bh = cv2.getTextSize(badge, FONT, 0.40, 1)[0]
    by = max(y - 6, bh + 4)
    cv2.rectangle(frame, (x, by - bh - 4), (x + bw + 10, by + 2), color, -1)
    cv2.putText(frame, badge, (x + 5, by - 2), FONT, 0.40, (10,10,18), 1, cv2.LINE_AA)

    # Lock label
    if stable_count < STABLE_FRAMES_NEEDED:
        label = f"Locking {int(progress*100)}%"
    else:
        label = "Scanning..."
    cv2.putText(frame, label, (x2 + 6, y + 18), FONT, 0.46, color, 1, cv2.LINE_AA)


def draw_ocr_boxes(frame, boxes):
    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), COL_LOCK, 1)
        L = 8
        for px, py, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
            cv2.line(frame, (px,py), (px+dx*L,py), COL_ACCENT, 2)
            cv2.line(frame, (px,py), (px,py+dy*L), COL_ACCENT, 2)


def draw_instructions_overlay(frame):
    h, w  = frame.shape[:2]
    bar_h = 32
    y0    = h - bar_h
    ov    = frame.copy()
    cv2.rectangle(ov, (0, y0), (w, h), (10,10,18), -1)
    cv2.addWeighted(ov, 0.72, frame, 0.28, 0, frame)
    cv2.line(frame, (0, y0), (w, y0), COL_ACCENT, 1)

    # Q badge
    cv2.rectangle(frame, (14, y0+7), (32, y0+26), COL_ACCENT, -1)
    cv2.putText(frame, "Q", (18, y0+21), FONT, 0.38, (10,10,18), 1, cv2.LINE_AA)
    cv2.putText(frame, "Quit", (38, y0+21), FONT, 0.40, COL_SUBTITLE, 1, cv2.LINE_AA)

    hint   = "Point camera at a book — auto-scans when steady"
    hint_w = cv2.getTextSize(hint, FONT, 0.37, 1)[0][0]
    cv2.putText(frame, hint, (w - hint_w - 12, y0+21), FONT, 0.37, COL_BODY, 1, cv2.LINE_AA)


def draw_panel(panel_img):
    panel_img[:] = COL_BG_PANEL
    w, pad = SIDE_PANEL_W, 20

    with state.lock:
        status  = state.status
        title   = state.book_title
        authors = state.book_authors
        desc    = state.book_desc

    # ── Header ──
    cv2.rectangle(panel_img, (0, 0), (w, 50), (28, 28, 44), -1)
    cv2.putText(panel_img, "Shazam for Books", (pad, 33),
                FONT_BOLD, 0.52, COL_ACCENT, 1, cv2.LINE_AA)
    cv2.line(panel_img, (0, 50), (w, 50), COL_ACCENT, 1)

    y = 72

    # ── Detection status line ──
    if status == "scanning":
        dot_col, dot_label = COL_SCANNING, "Scanning..."
    elif status == "detecting":
        dot_col, dot_label = COL_DETECT,   "Book detected"
    elif status == "found":
        dot_col, dot_label = COL_SUCCESS,  "Book identified"
    elif status == "error":
        dot_col, dot_label = COL_ERROR,    "Not found"
    else:
        dot_col, dot_label = (60, 60, 80), "No book detected"

    cv2.circle(panel_img, (pad + 6, y - 4), 5, dot_col, -1)
    cv2.putText(panel_img, dot_label, (pad + 18, y),
                FONT, 0.45, dot_col, 1, cv2.LINE_AA)
    y += 24

    cv2.line(panel_img, (pad, y), (w - pad, y), (45, 45, 65), 1)
    y += 20

    # ── If no result yet, nothing more to show ──
    if not title:
        return

    # ── TITLE ──
    cv2.putText(panel_img, "TITLE", (pad, y), FONT, 0.36, COL_ACCENT, 1, cv2.LINE_AA)
    y += 18
    for line in wrap_text(title, 26):
        cv2.putText(panel_img, line, (pad, y), FONT_BOLD, 0.54, COL_TITLE, 1, cv2.LINE_AA)
        y += 26
    y += 8

    # ── AUTHOR ──
    cv2.putText(panel_img, "AUTHOR", (pad, y), FONT, 0.36, COL_ACCENT, 1, cv2.LINE_AA)
    y += 18
    for line in wrap_text(authors or "Unknown", 32):
        cv2.putText(panel_img, line, (pad, y), FONT, 0.44, COL_SUBTITLE, 1, cv2.LINE_AA)
        y += 20
    y += 10

    cv2.line(panel_img, (pad, y), (w - pad, y), (45, 45, 65), 1)
    y += 14

    # ── DESCRIPTION ──
    cv2.putText(panel_img, "DESCRIPTION", (pad, y), FONT, 0.36, COL_ACCENT, 1, cv2.LINE_AA)
    y += 18
    max_y = panel_img.shape[0] - 16
    for line in wrap_text(desc or "No description available.", 36):
        if y + 16 > max_y:
            cv2.putText(panel_img, "...", (pad, y), FONT, 0.38, COL_BODY, 1, cv2.LINE_AA)
            break
        cv2.putText(panel_img, line, (pad, y), FONT, 0.38, COL_BODY, 1, cv2.LINE_AA)
        y += 16


# ─────────────────────────────────────────────
# OCR + API  (background thread)
# ─────────────────────────────────────────────
_ocr_reader = None

def get_ocr():
    global _ocr_reader
    if _ocr_reader is None:
        print("[INFO] Loading EasyOCR model (first run ~30 s)…")
        _ocr_reader = easyocr.Reader(["en"], gpu=False)
        print("[INFO] EasyOCR ready.")
    return _ocr_reader


def query_google_books(query: str):
    if not query.strip():
        return None
    try:
        params = {"q": query, "maxResults": 1, "printType": "books"}
        if GOOGLE_API_KEY:
            params["key"] = GOOGLE_API_KEY
        resp = requests.get(GOOGLE_BOOKS_URL, params=params, timeout=8)
        resp.raise_for_status()
        items = resp.json().get("items", [])
        if not items:
            return None
        info = items[0].get("volumeInfo", {})
        return {
            "title":   info.get("title", "Unknown Title"),
            "authors": ", ".join(info.get("authors", ["Unknown Author"])),
            "desc":    info.get("description", "No description available."),
        }
    except requests.exceptions.ConnectionError:
        return {"error": "No internet connection."}
    except requests.exceptions.Timeout:
        return {"error": "Google Books API timed out."}
    except Exception as e:
        return {"error": f"API error: {str(e)[:60]}"}


def scan_worker(cropped: np.ndarray, rect_offset: tuple):
    """
    Background thread: OCR on cropped book region → Google Books → update state.
    rect_offset = (x1, y1) so we can map word boxes back to full-frame coords.
    """
    try:
        ocr     = get_ocr()
        results = ocr.readtext(cropped)

        if not results:
            with state.lock:
                state.status      = "error"
                state.status_msg  = "No text found. Try better lighting."
                state.frozen      = True
                state.result_time = time.time()
            return

        rx, ry    = rect_offset
        boxes, raw_texts = [], []

        for (bbox, text, conf) in results:
            if conf < 0.25:
                continue
            pts = np.array(bbox, dtype=int)
            boxes.append((pts[:,0].min()+rx, pts[:,1].min()+ry,
                          pts[:,0].max()+rx, pts[:,1].max()+ry))
            raw_texts.append(text)

        if not raw_texts:
            with state.lock:
                state.status      = "error"
                state.status_msg  = "OCR confidence too low. Better lighting helps."
                state.frozen      = True
                state.result_time = time.time()
            return

        query = " ".join(sorted(raw_texts, key=len, reverse=True)[:3])
        print(f"[OCR] Query: '{query}'")

        with state.lock:
            state.status_msg = "Searching Google Books..."
            state.ocr_boxes  = boxes

        result = query_google_books(query)

        with state.lock:
            state.frozen      = True
            state.result_time = time.time()
            if result is None:
                state.status     = "error"
                state.status_msg = "No match. Try holding the cover closer."
            elif "error" in result:
                state.status     = "error"
                state.status_msg = result["error"]
            else:
                state.status       = "found"
                state.status_msg   = "Book identified!"
                state.book_title   = result["title"]
                state.book_authors = result["authors"]
                state.book_desc    = result["desc"][:600]
                print(f"[FOUND] {result['title']} — {result['authors']}")

    except Exception as e:
        with state.lock:
            state.status      = "error"
            state.status_msg  = f"Error: {str(e)[:80]}"
            state.frozen      = True
            state.result_time = time.time()
        print(f"[ERROR] {e}")


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
def main():
    # Warm up YOLO on the main thread so the first frame isn't slow
    print("[INFO] Warming up YOLO...")
    get_yolo()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {CAMERA_INDEX}. Try CAMERA_INDEX = 1.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    total_w    = FRAME_WIDTH + SIDE_PANEL_W
    total_h    = FRAME_HEIGHT
    panel      = np.zeros((total_h, SIDE_PANEL_W, 3), dtype=np.uint8)
    scan_thread = None

    print("\n📚  Shazam for Books — running.")
    print("    Point the camera at a book cover. Auto-scans when steady.")
    print("    Q = quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame.")
            break

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

        with state.lock:
            current_status = state.status
            frozen         = state.frozen
            result_time    = state.result_time
            boxes          = list(state.ocr_boxes)

        # ── Auto-reset after display period ──
        if frozen and result_time and (time.time() - result_time) > AUTO_RESET_SECONDS:
            reset_state()
            continue

        # ── Build display frame ──
        if frozen and state.scan_frame is not None:
            display_frame = state.scan_frame.copy()

            if current_status == "scanning":
                ov = display_frame.copy()
                cv2.rectangle(ov, (0,0), (FRAME_WIDTH, FRAME_HEIGHT), COL_OVERLAY, -1)
                cv2.addWeighted(ov, 0.35, display_frame, 0.65, 0, display_frame)
                pulse = int(abs(np.sin(time.time() * 3)) * 200) + 55
                cv2.putText(display_frame, "SCANNING...",
                            (FRAME_WIDTH//2 - 85, FRAME_HEIGHT//2),
                            FONT_BOLD, 1.0, (pulse, pulse, 255), 2, cv2.LINE_AA)
            else:
                if boxes:
                    draw_ocr_boxes(display_frame, boxes)
                # Countdown bar at top
                if result_time:
                    remaining = max(0.0, 1.0 - (time.time()-result_time)/AUTO_RESET_SECONDS)
                    cv2.rectangle(display_frame, (0,0), (FRAME_WIDTH, 4), (40,40,40), -1)
                    bar_col = COL_SUCCESS if current_status == "found" else COL_ERROR
                    cv2.rectangle(display_frame, (0,0), (int(FRAME_WIDTH*remaining), 4), bar_col, -1)

        else:
            display_frame = frame.copy()

            # ── YOLO book detection on live frames ──
            if current_status not in ("scanning",):
                rect, conf = detect_book_yolo(frame)

                if rect is not None:
                    if rects_are_stable(rect, state.last_rect):
                        state.stable_count += 1
                    else:
                        state.stable_count = 1   # reset but keep at 1 (new detection)

                    state.last_rect = rect
                    state.last_conf = conf

                    box_color = COL_LOCK if state.stable_count >= STABLE_FRAMES_NEEDED else COL_DETECT
                    draw_book_box(display_frame, rect, state.stable_count, conf, box_color)

                    with state.lock:
                        state.book_rect = rect
                        state.last_conf = conf
                        if state.stable_count < STABLE_FRAMES_NEEDED:
                            state.status     = "detecting"
                            state.status_msg = f"Book detected! Hold steady... {int(min(state.stable_count/STABLE_FRAMES_NEEDED,1)*100)}%"
                        else:
                            state.status     = "detecting"
                            state.status_msg = "Locked! Starting scan..."

                    # ── AUTO-TRIGGER ──
                    if state.stable_count >= STABLE_FRAMES_NEEDED and \
                       (scan_thread is None or not scan_thread.is_alive()):

                        x, y, w, h = rect
                        x1 = max(0, x);            y1 = max(0, y)
                        x2 = min(FRAME_WIDTH, x+w); y2 = min(FRAME_HEIGHT, y+h)
                        cropped = frame[y1:y2, x1:x2].copy()

                        state.scan_frame = frame.copy()
                        with state.lock:
                            state.status       = "scanning"
                            state.status_msg   = "Running OCR..."
                            state.ocr_boxes    = []
                            # keep book_title/authors/desc visible until new result arrives
                            state.frozen       = True
                            state.stable_count = 0

                        scan_thread = threading.Thread(
                            target=scan_worker,
                            args=(cropped, (x1, y1)),
                            daemon=True
                        )
                        scan_thread.start()

                else:
                    state.stable_count = 0
                    state.last_rect    = None
                    state.last_conf    = 0.0
                    with state.lock:
                        if current_status == "detecting":
                            state.status     = "idle"
                            state.status_msg = "Hold a book up to the camera"

        draw_instructions_overlay(display_frame)
        draw_panel(panel)

        canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)
        canvas[:, :FRAME_WIDTH] = display_frame
        canvas[:, FRAME_WIDTH:] = panel
        cv2.line(canvas, (FRAME_WIDTH, 0), (FRAME_WIDTH, total_h), COL_ACCENT, 1)

        cv2.imshow("Shazam for Books", canvas)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Closed. Goodbye! 📚")


if __name__ == "__main__":
    main()