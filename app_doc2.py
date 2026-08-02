import os
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

# ── NOTE: eventlet removed — use threading mode for reliable WS on Windows ──
import io
import csv
import re
import time
import queue
import sqlite3
import threading
import numpy as np
import cv2
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from flask import Flask, render_template, request, Response, jsonify, send_file
from werkzeug.utils import secure_filename
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from flask_socketio import SocketIO
from paddleocr import PaddleOCR

# ─────────────────────────────────────────────────────────────────────────────
# PaddleOCR — one reader shared across all threads
# ─────────────────────────────────────────────────────────────────────────────
_ocr_reader = None
_ocr_lock = threading.Lock()

def get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        with _ocr_lock:
            if _ocr_reader is None:
                _ocr_reader = PaddleOCR(
                    use_angle_cls=True,
                    lang='en',
                )
    return _ocr_reader

def ocr_read(img):
    """Run PaddleOCR. Returns [(text, conf), ...] sorted by conf desc."""
    try:
        results = get_ocr_reader().ocr(img, cls=True)
        parsed = []
        if results and results[0]:
            for line in results[0]:
                text = re.sub(r'[^A-Z0-9]', '', line[1][0].upper())
                conf = float(line[1][1])
                if conf > 0.4 and len(text) >= 4:
                    parsed.append((text, conf))
        return sorted(parsed, key=lambda x: -x[1])
    except Exception as e:
        print(f"[OCR ERROR] {e}")
        return []

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
VOTE_THRESHOLD     = 3
PLATE_COOLDOWN     = 120   # seconds — ignore same plate within this window
DB_PATH            = "helmetdetect.db"
MIN_PLATE_CHARS    = 4
MIN_TRACK_LIFE     = 15    # frames before committing a violation
PROCESS_EVERY_N    = 4
INFER_SIZE         = 640
OCR_EVERY_N_FRAMES = 5

# ─────────────────────────────────────────────────────────────────────────────
# DATABASE — SQLite
# ─────────────────────────────────────────────────────────────────────────────
@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=5, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def init_db():
    with get_db() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS vehicles (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                plate        TEXT    NOT NULL UNIQUE,
                owner        TEXT    NOT NULL DEFAULT 'Unknown',
                phone        TEXT,
                email        TEXT,
                address      TEXT,
                vehicle_type TEXT,
                created_at   TEXT    NOT NULL DEFAULT (datetime('now','localtime'))
            );
            CREATE TABLE IF NOT EXISTS violations (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   TEXT    NOT NULL DEFAULT (datetime('now','localtime')),
                plate       TEXT    NOT NULL,
                owner       TEXT    NOT NULL DEFAULT 'Unknown',
                violation   TEXT    NOT NULL DEFAULT 'No Helmet',
                fine_amount INTEGER NOT NULL DEFAULT 1000,
                location    TEXT,
                video_file  TEXT,
                notified    INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS fines (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                violation_id INTEGER REFERENCES violations(id),
                plate        TEXT    NOT NULL,
                location     TEXT,
                amount       INTEGER NOT NULL DEFAULT 1000,
                issued_at    TEXT    NOT NULL DEFAULT (datetime('now','localtime')),
                paid         INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_veh_plate  ON vehicles(plate);
            CREATE INDEX IF NOT EXISTS idx_viol_plate ON violations(plate);
            CREATE INDEX IF NOT EXISTS idx_fine_plate ON fines(plate);
        """)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(vehicles)").fetchall()}
        if "email" not in cols:
            conn.execute("ALTER TABLE vehicles ADD COLUMN email TEXT")
    print(f"[DB] SQLite ready -> {os.path.abspath(DB_PATH)}")

init_db()

# ─────────────────────────────────────────────────────────────────────────────
# FLASK + SOCKETIO  ── threading mode (works on Windows without eventlet) ──
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ─────────────────────────────────────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────────────────────────────────────
helmet_model  = None
plate_model   = None
vehicle_model = None
_model_lock   = threading.Lock()

sr           = None
SR_AVAILABLE = None
_sr_lock     = threading.Lock()

def get_models():
    global helmet_model, plate_model, vehicle_model
    if helmet_model is None or plate_model is None or vehicle_model is None:
        with _model_lock:
            if helmet_model is None:
                helmet_model = YOLO("best.pt")
            if plate_model is None:
                plate_model = YOLO("plate.pt")
            if vehicle_model is None:
                vehicle_model = YOLO("yolov8n.pt")
    return helmet_model, plate_model, vehicle_model

def create_tracker():
    return DeepSort(
        max_age=30, n_init=2, nms_max_overlap=1.0,
        max_cosine_distance=0.3, nn_budget=None,
        override_track_class=None,
    )

def get_super_resolver():
    global sr, SR_AVAILABLE
    if SR_AVAILABLE is None:
        with _sr_lock:
            if SR_AVAILABLE is None:
                try:
                    sr = cv2.dnn_superres.DnnSuperResImpl_create()
                    sr.readModel("models/EDSR_x2.pb")
                    sr.setModel("edsr", 2)
                    SR_AVAILABLE = True
                except Exception:
                    sr = None
                    SR_AVAILABLE = False
    return sr if SR_AVAILABLE else None

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL STATE
# ─────────────────────────────────────────────────────────────────────────────
violations         = []
plate_last_seen    = {}
track_plate_cache  = {}
plate_history      = {}
plate_frame_buffer = {}
frame_queues: dict = {}
_proc_status: dict = {}

# ── RAW OCR BUFFER — stores best raw OCR text per track regardless of whether
#    it passes the strict valid_plate() regex. This means instead of showing
#    "UNKNOWN" in the feed we show whatever the OCR actually read (e.g. TN09BC2366).
track_raw_ocr: dict = {}

# Global plate deduplication memory
_global_plate_cooldown: dict = {}
_global_plate_lock = threading.Lock()

def is_plate_on_cooldown(plate: str) -> bool:
    with _global_plate_lock:
        last = _global_plate_cooldown.get(plate)
        if last is None:
            return False
        return (time.time() - last) < PLATE_COOLDOWN

def mark_plate_logged(plate: str):
    with _global_plate_lock:
        _global_plate_cooldown[plate] = time.time()

# ─────────────────────────────────────────────────────────────────────────────
# DB HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def get_owner_details(plate: str) -> dict:
    plate = plate.replace(" ", "").upper()
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM vehicles WHERE plate=?", (plate,)
        ).fetchone()
    return dict(row) if row else {"owner": "Unknown", "phone": None, "address": None, "email": None}

def log_violation_db(plate, owner, violation, fine_amount, video_file="") -> int:
    with get_db() as conn:
        cur = conn.execute(
            "INSERT INTO violations (plate,owner,violation,fine_amount,video_file) "
            "VALUES (?,?,?,?,?)",
            (plate, owner, violation, fine_amount, video_file),
        )
        return cur.lastrowid

def log_fine_db(violation_id, plate, location, amount):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO fines (violation_id,plate,location,amount) VALUES (?,?,?,?)",
            (violation_id, plate, location, amount),
        )

def plate_in_db_recently(plate: str, seconds: int = PLATE_COOLDOWN) -> bool:
    """Skip UNKNOWN plates for DB dedup — they are always unique incidents."""
    if not plate or plate == "UNKNOWN":
        return False
    with get_db() as conn:
        row = conn.execute(
            "SELECT id FROM violations "
            "WHERE plate=? AND timestamp >= datetime('now','localtime',? || ' seconds') "
            "LIMIT 1",
            (plate, f"-{seconds}"),
        ).fetchone()
    return row is not None

# ─────────────────────────────────────────────────────────────────────────────
# PLATE UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def super_resolve(img):
    resolver = get_super_resolver()
    if resolver is not None:
        try:
            return resolver.upsample(img)
        except Exception:
            pass
    return img

def stabilize_plate(track_id, plate):
    if plate is None:
        return None
    plate_history.setdefault(track_id, []).append(plate)
    if len(plate_history[track_id]) > 8:
        plate_history[track_id].pop(0)
    counts = {}
    for p in plate_history[track_id]:
        counts[p] = counts.get(p, 0) + 1
    best      = max(counts, key=counts.get)
    threshold = max(3, int(len(plate_history[track_id]) * 0.6))
    return best if counts[best] >= threshold else None

def digit_to_alpha(c):
    return {"0": "O", "1": "I", "5": "S", "8": "B", "4": "A"}.get(c, c)

def alpha_to_digit(c):
    return {"O": "0", "I": "1", "S": "5", "B": "8", "A": "4"}.get(c, c)

def correct_plate_ocr(plate):
    if not plate:
        return None
    plate   = plate.replace(" ", "").upper()
    pattern = ["alpha", "alpha", "digit", "digit", "alpha", "alpha",
               "digit", "digit", "digit", "digit"]
    chars   = list(plate)
    for i in range(min(len(chars), len(pattern))):
        if pattern[i] == "alpha" and chars[i].isdigit():
            chars[i] = digit_to_alpha(chars[i])
        elif pattern[i] == "digit" and chars[i].isalpha():
            chars[i] = alpha_to_digit(chars[i])
    return "".join(chars)

def valid_plate(text):
    """
    Validate Indian number plate format.
    Accepts classic (TN07AB1234) and BH-series (22BH1234AB).
    Returns normalised plate string or None.
    """
    if not text:
        return None
    text = text.replace(" ", "").upper()
    if len(text) < 8 or len(text) > 10:
        return None
    classic   = re.fullmatch(r"^[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}$", text)
    bh_series = re.fullmatch(r"^\d{2}BH\d{4}[A-Z]{2}$", text)
    if not classic and not bh_series:
        return None
    if any(x in text for x in ["IIII", "0000", "AAAA", "1111", "ZZZZ"]):
        return None
    return text

def reconstruct_plate(votes):
    if not votes:
        return None
    max_len = max(len(v[0]) for v in votes)
    result  = ""
    for i in range(max_len):
        score_map = {}
        for plate, conf in votes:
            if len(plate) > i:
                c = plate[i]
                score_map[c] = score_map.get(c, 0) + conf
        if score_map:
            result += max(score_map, key=score_map.get)
    return result

# ─────────────────────────────────────────────────────────────────────────────
# IMAGE PROCESSING
# ─────────────────────────────────────────────────────────────────────────────
def sharpness_score(img):
    if img is None or img.size == 0:
        return 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def store_best_plate_frame(track_id, roi):
    if roi is None or roi.size == 0:
        return
    score = sharpness_score(roi)
    if track_id not in plate_frame_buffer or score > plate_frame_buffer[track_id][1]:
        plate_frame_buffer[track_id] = (roi.copy(), score)

def preprocess_for_ocr(roi, sharpen=True):
    if roi is None or roi.size == 0:
        return None
    h, w  = roi.shape[:2]
    scale = max(4, int(200 / max(w, 1)))
    roi   = cv2.resize(roi, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)
    if roi.shape[1] < 200:
        roi = super_resolve(roi)
    if sharpen:
        blur = cv2.GaussianBlur(roi, (0, 0), 3)
        roi  = cv2.addWeighted(roi, 1.8, blur, -0.8, 0)
    if len(roi.shape) == 3:
        lab     = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        cl      = cv2.createCLAHE(3.0, (8, 8)).apply(l)
        roi     = cv2.cvtColor(cv2.merge([cl, a, b]), cv2.COLOR_LAB2BGR)
    else:
        roi = cv2.createCLAHE(3.0, (8, 8)).apply(roi)
        roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
    return roi

def preprocess_variants(roi, full=False):
    if roi is None or roi.size == 0:
        return
    v1 = preprocess_for_ocr(roi, sharpen=True)
    if v1 is not None:
        yield v1
    if not full:
        return
    h, w  = roi.shape[:2]
    scale = max(4, int(200 / max(w, 1)))
    up    = cv2.resize(roi, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)
    gray  = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    gray  = cv2.createCLAHE(3.0, (8, 8)).apply(gray)
    blur  = cv2.GaussianBlur(gray, (0, 0), 3)
    gray  = cv2.addWeighted(gray, 1.8, blur, -0.8, 0)
    yield cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

def read_plate_from_roi(roi, full=False):
    if roi is None or roi.size == 0:
        return None, 0
    if roi.shape[0] < 6 or roi.shape[1] < 12:
        return None, 0

    all_hits = []
    for img in preprocess_variants(roi, full=full):
        hits = ocr_read(img)
        if not hits:
            continue
        t, c = hits[0]
        if len(t) >= MIN_PLATE_CHARS:
            all_hits.append((t, c))
        if len(hits) > 1:
            joined = "".join(h[0] for h in hits).upper().replace(" ", "")
            jconf  = sum(h[1] for h in hits) / len(hits)
            if len(joined) >= MIN_PLATE_CHARS:
                all_hits.append((joined, jconf))

    if not all_hits:
        return None, 0

    best_text, best_conf = max(all_hits, key=lambda x: len(x[0]) * 0.5 + x[1] * 0.5)
    best_text = correct_plate_ocr(best_text.replace(" ", "").upper())
    if not best_text or best_conf < 0.2:
        return None, 0
    return best_text, best_conf

def detect_plate_in_region(frame_region, full=False):
    if frame_region is None or frame_region.size == 0:
        return None

    try:
        results = plate_model.predict(frame_region, conf=0.35, verbose=False)
        boxes   = results[0].boxes if results and results[0].boxes else None
    except Exception:
        boxes = None

    candidates = []

    if boxes is not None and len(boxes) > 0:
        rh, rw = frame_region.shape[:2]
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            pad_x = max(4, int((x2 - x1) * 0.35))
            pad_y = max(4, int((y2 - y1) * 0.35))
            roi   = frame_region[
                max(0, y1 - pad_y): min(rh, y2 + pad_y),
                max(0, x1 - pad_x): min(rw, x2 + pad_x),
            ]
            text, conf = read_plate_from_roi(roi, full=full)
            if text and valid_plate(text):
                candidates.append((text, conf, sharpness_score(roi)))

    if not candidates:
        text, conf = read_plate_from_roi(frame_region, full=full)
        if text and valid_plate(text):
            candidates.append((text, conf, 0))

    if not candidates:
        return None

    best = max(candidates, key=lambda x: x[1] * 0.7 + x[2] * 0.3)
    return best[0], best[1]

def send_email_internal(to_email, plate, location, timestamp, amount):
    import smtplib
    from email.mime.text import MIMEText
    from email.mime.multipart import MIMEMultipart

    sender   = os.environ.get("HD_EMAIL_SENDER", "")
    password = os.environ.get("HD_EMAIL_PASSWORD", "")

    if not sender or not password or not to_email:
        print("[EMAIL] Skipped — config missing")
        return

    try:
        print(f"[EMAIL] Sending → {to_email}")

        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"Helmet Violation Challan — Vehicle {plate}"
        msg["From"]    = sender
        msg["To"]      = to_email

        body = (
            f"Dear Vehicle Owner,\n\n"
            f"A helmet violation challan of Rs.{amount}/- has been issued against vehicle {plate} "
            f"at {location} on {timestamp}.\n\n"
            f"Please pay within 30 days.\n\n"
            f"— HelmetDetect AI System"
        )

        msg.attach(MIMEText(body, "plain"))

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(sender, password)
            smtp.sendmail(sender, to_email, msg.as_string())

        print(f"[EMAIL] SUCCESS → {to_email}")

    except Exception as e:
        print(f"[EMAIL ERROR] {e}")

# ─────────────────────────────────────────────────────────────────────────────
# CORE PROCESSING — background thread
# ─────────────────────────────────────────────────────────────────────────────
def process_video_thread(path, fname):
    global violations
    helmet_model, _, vehicle_model = get_models()
    tracker = create_tracker()

    old_q = frame_queues.pop(fname, None)
    if old_q:
        try: old_q.put_nowait(None)
        except Exception: pass

    q = queue.Queue(maxsize=128)
    frame_queues[fname] = q

    violations = []

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        socketio.emit("stream_error", {"message": f"Cannot open {fname}"})
        _proc_status[fname] = {"status": "done", "frame": 0, "total": 0, "violations": 0, "session_start": ""}
        q.put(None)
        return

    original_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    session_start_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    socketio.emit("session_start", {"ts": session_start_str})
    _proc_status[fname] = {
        "status":        "running",
        "frame":         0,
        "total":         total_frames,
        "violations":    0,
        "session_start": session_start_str,
    }

    frame_count        = 0
    fps_timer          = time.time()
    current_fps        = 0.0
    track_votes        = {}
    track_logged       = set()
    rider_plate_buffer = {}
    highlight_frames   = 0
    highlight_text     = ""
    track_ocr_counter  = {}
    cached_bikes       = []
    last_annotated_buf = None

    scale_x     = INFER_SIZE / original_w
    scale_y     = INFER_SIZE / original_h
    infer_scale = min(scale_x, scale_y)
    infer_w     = int(original_w * infer_scale)
    infer_h     = int(original_h * infer_scale)

    # Reset all per-video state
    plate_history.clear()
    plate_frame_buffer.clear()
    track_raw_ocr.clear()   # ← reset raw OCR buffer on each new video

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        if frame_count % 10 == 0:
            elapsed     = time.time() - fps_timer
            current_fps = 10.0 / elapsed if elapsed > 0 else 0.0
            fps_timer   = time.time()
            if fname in _proc_status:
                _proc_status[fname]["frame"]      = frame_count
                _proc_status[fname]["violations"] = len(violations)

        if frame_count % PROCESS_EVERY_N != 0:
            if last_annotated_buf:
                try: q.put_nowait(last_annotated_buf)
                except queue.Full: pass
            continue

        if infer_scale < 0.99:
            small         = cv2.resize(frame, (infer_w, infer_h), interpolation=cv2.INTER_LINEAR)
            coord_scale_x = original_w / infer_w
            coord_scale_y = original_h / infer_h
        else:
            small         = frame
            coord_scale_x = coord_scale_y = 1.0

        if frame_count % (PROCESS_EVERY_N * 3) == 0 or not cached_bikes:
            vehicle_results = vehicle_model(small, conf=0.35, verbose=False)[0]
            cached_bikes = []
            if vehicle_results.boxes is not None:
                for box in vehicle_results.boxes:
                    cls_name = vehicle_model.names[int(box.cls[0])].lower()
                    if any(x in cls_name for x in ["motor", "bike", "cycle"]):
                        x1s, y1s, x2s, y2s = map(int, box.xyxy[0])
                        cached_bikes.append((
                            int(x1s * coord_scale_x), int(y1s * coord_scale_y),
                            int(x2s * coord_scale_x), int(y2s * coord_scale_y),
                        ))
        bikes = cached_bikes

        h_results  = helmet_model(small, conf=0.5, verbose=False)[0]
        detections = []
        if h_results.boxes is not None:
            for box in h_results.boxes:
                x1s, y1s, x2s, y2s = map(int, box.xyxy[0])
                x1 = int(x1s * coord_scale_x); y1 = int(y1s * coord_scale_y)
                x2 = int(x2s * coord_scale_x); y2 = int(y2s * coord_scale_y)
                detections.append(([x1, y1, x2 - x1, y2 - y1], float(box.conf[0]), int(box.cls[0])))

        tracks = tracker.update_tracks(detections, frame=frame)

        best_conf          = 0.0
        display_plate_last = None
        violation_overlays = []

        for track in tracks:
            if not track.is_confirmed():
                continue

            tid   = track.track_id
            l, t, r, b = map(int, track.to_ltrb())
            label = helmet_model.names[int(track.det_class)].lower()

            if not ("without" in label or "no" in label):
                continue

            # ── Plate search region ───────────────────────────────────────
            search_region = None
            cx = (l + r) // 2

            for bx1, by1, bx2, by2 in bikes:
                if bx1 <= cx <= bx2 and by1 <= (t + b) // 2 <= by2:
                    bike_roi = frame[by1:by2, bx1:bx2]
                    if bike_roi is not None and bike_roi.size > 0:
                        search_region = bike_roi[int(bike_roi.shape[0] * 0.4):, :]
                    break

            if search_region is None:
                pad_h = int((b - t) * 0.6)
                pad_w = int((r - l) * 0.5)
                fy1, fy2 = b, min(original_h, b + pad_h * 2)
                fx1, fx2 = max(0, l - pad_w), min(original_w, r + pad_w)
                search_region = frame[fy1:fy2, fx1:fx2]

            if search_region is None or search_region.size == 0:
                continue

            store_best_plate_frame(tid, search_region)

            last_ocr = track_ocr_counter.get(tid, -OCR_EVERY_N_FRAMES)
            run_ocr  = (frame_count - last_ocr) >= OCR_EVERY_N_FRAMES

            # ── Direct plate detection with wider overlap check ───────────
            plate_direct = None
            try:
                plate_results = plate_model(frame, conf=0.25, verbose=False)[0]

                if plate_results.boxes is not None:
                    for pbox in plate_results.boxes:
                        px1, py1, px2, py2 = map(int, pbox.xyxy[0])

                        # 🔥 REMOVE overlap restriction completely
                        plate_crop = frame[py1:py2, px1:px2]

                        if plate_crop is None or plate_crop.size == 0:
                            continue

                        # 🔥 upscale small plates (important)
                        if plate_crop.shape[1] < 200:
                            plate_crop = cv2.resize(
                                plate_crop, None,
                                fx=2.5, fy=2.5,
                                interpolation=cv2.INTER_CUBIC
                            )

                         # 🔥 improve contrast (helps OCR a LOT)
                        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
                        gray = cv2.equalizeHist(gray)
                        plate_crop = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

                        # 🔥 DEBUG (optional but recommended)
                        if False:  # set True only for debugging
                            cv2.imwrite(f"debug_plate_{tid}.jpg", plate_crop)
                        texts = ocr_read(plate_crop)

                        if texts:
                            plate_direct = texts[0]  # (text, conf)

                            # 🔥 store raw OCR (important fallback)
                            raw_text = texts[0][0]
                            if len(raw_text) >= 3:
                                track_raw_ocr[tid] = raw_text

                            break

            except Exception as e:
                print(f"[PLATE OCR ERROR] {e}")

            # ── UPDATED run_ocr block — saves raw text before validation ──
            if run_ocr:
                track_ocr_counter[tid] = frame_count
                plate_data = None

                if plate_direct:
                    raw_text, raw_conf = plate_direct
                    # Save raw OCR text regardless of format validity
                    if raw_text and len(raw_text) >= 4:
                        track_raw_ocr[tid] = raw_text
                    plate_data = plate_direct
                elif tid not in track_plate_cache or run_ocr:
                    plate_data = detect_plate_in_region(search_region, full=False)
                    if plate_data:
                        track_plate_cache[tid] = plate_data
                    else:
                        plate_data = track_plate_cache.get(tid)

                if plate_data:
                    plate_text, conf = plate_data
                    if conf > best_conf:
                        best_conf = conf
                    rider_plate_buffer[tid] = plate_text
                    # Also save raw text from region detection
                    if plate_text and len(plate_text) >= 4:
                        track_raw_ocr[tid] = plate_text
                    track_votes.setdefault(tid, []).append((plate_text, conf))
                    if len(track_votes[tid]) > 10:
                        track_votes[tid].pop(0)

            votes       = track_votes.get(tid, [])
            if plate_direct:
                final_plate = plate_direct[0]
            else:
                candidate   = reconstruct_plate(votes) if len(votes) >= VOTE_THRESHOLD else rider_plate_buffer.get(tid)
                final_plate = stabilize_plate(tid, candidate)

            validated_display = valid_plate(final_plate or candidate or "")

            # ── UPDATED display logic — show raw OCR instead of SCANNING ──
            # Priority: validated plate > raw OCR text > "SCANNING..."
            raw_fallback  = track_raw_ocr.get(tid, "")
            display_guess = (
                plate_direct[0] if plate_direct
                else validated_display if validated_display
                else raw_fallback if raw_fallback
                else "SCANNING..."
            )

            if validated_display:
                display_plate_last = validated_display
            elif raw_fallback:
                display_plate_last = raw_fallback

            # ── COMMITMENT LOGIC ──────────────────────────────────────────
            if tid not in track_logged and track.hits >= MIN_TRACK_LIFE:
                best_roi, _ = plate_frame_buffer.get(tid, (None, 0))

                # 🔥 FORCE use latest direct OCR if available
                if plate_direct:
                    validated = valid_plate(plate_direct[0])
                else:
                    validated = None
                if best_roi is not None:
                    final_best_data = detect_plate_in_region(best_roi, full=True)
                    if final_best_data:
                        validated = valid_plate(final_best_data[0])

                # Fallback 1: candidate from vote buffer
                if not validated:
                    cand = rider_plate_buffer.get(tid)
                    if cand:
                        validated = valid_plate(cand)

                # ── UPDATED Fallback 2: use raw OCR text before UNKNOWN ───
                # If we have any OCR reading at all, use it — it's more useful
                # than "UNKNOWN" for the operator and avoids false dedup hits.
                # STRICT: only allow VALID plates
                if not validated:
                    print(f"[SKIPPED] Invalid plate — not logging (track {tid})")
                    continue  # 🔥 THIS IS CRITICAL

                plate_to_log = validated

                # Dedup: UNKNOWN is never deduped — each is a new incident
                if is_plate_on_cooldown(plate_to_log) or plate_in_db_recently(plate_to_log):
                    print(f"[DEDUP] Skipped {plate_to_log} — on cooldown")
                else:
                    mark_plate_logged(plate_to_log)
                    track_logged.add(tid)

                    owner_info = get_owner_details(plate_to_log)
                    owner_name = owner_info.get("owner", "Unknown")

                    db_id      = log_violation_db(plate_to_log, owner_name, "No Helmet", 1000, fname)
                    log_fine_db(db_id, plate_to_log, "", 1000)
                    event_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    viol = {
                        "id":          db_id,
                        "timestamp":   event_time,
                        "time":        event_time,
                        "plate":       plate_to_log,
                        "owner":       owner_name,
                        "phone":       owner_info.get("phone"),
                        "email":       owner_info.get("email"),
                        "violation":   "No Helmet",
                        "amt":         1000,
                        "fine_amount": 1000,
                        "location":    "",
                        "video_file":  fname,
                    }
                    violations.append(viol)
                    socketio.emit("violation", viol)
                    if owner_info.get("email"):
                        threading.Thread(
                            target=send_email_internal,
                            args=(
                                owner_info.get("email"),
                                plate_to_log,
                                "vellore",
                                event_time,
                                1000
                            ),
                            daemon=True
                        ).start()
                    else:
                        print("[EMAIL] Skipped — no email in DB")

                    highlight_frames = 20
                    highlight_text   = f"PLATE: {plate_to_log}"
                    print(f"[VIOLATION] Logged {plate_to_log} (track {tid}, hits {track.hits})")

            violation_overlays.append({
                "x1":    l,    "y1": t, "x2": r, "y2": b,
                "plate": display_guess,
                "label": "NO HELMET",
            })

        # Memory cleanup — include track_raw_ocr
        active_ids = {t.track_id for t in tracks}
        for lost_id in list(plate_frame_buffer.keys()):
            if lost_id not in active_ids:
                plate_frame_buffer.pop(lost_id, None)
                track_plate_cache.pop(lost_id, None)
                track_votes.pop(lost_id, None)
                track_ocr_counter.pop(lost_id, None)
                track_raw_ocr.pop(lost_id, None)   # ← clean up raw OCR buffer

        socketio.emit("detection", {
            "frame":    frame_count,
            "fps":      round(current_fps, 1),
            "conf":     round(best_conf, 3),
            "plate":    display_plate_last or "",
            "progress": round((frame_count / total_frames) * 100, 1),
            "overlays": violation_overlays,
            "frame_w":  original_w,
            "frame_h":  original_h,
        })

        annotated = h_results.plot()
        if highlight_frames > 0:
            cv2.putText(annotated, "VIOLATION DETECTED", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            cv2.putText(annotated, highlight_text, (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            highlight_frames -= 1

        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 72])
        last_annotated_buf = buf.tobytes()
        try:
            q.put_nowait(last_annotated_buf)
        except queue.Full:
            pass

    cap.release()
    q.put(None)
    _proc_status[fname] = {
        "status":        "done",
        "frame":         frame_count,
        "total":         total_frames,
        "violations":    len(violations),
        "session_start": _proc_status.get(fname, {}).get("session_start", ""),
    }
    socketio.emit("stream_done", {"total": frame_count, "violations": len(violations)})
    print(f"[DONE] {fname} — {frame_count} frames — {len(violations)} violations")

# ─────────────────────────────────────────────────────────────────────────────
# MJPEG GENERATOR
# ─────────────────────────────────────────────────────────────────────────────
def mjpeg_generator(fname):
    for _ in range(20):
        if fname in frame_queues:
            break
        time.sleep(0.1)
    q = frame_queues.get(fname)
    if q is None:
        return
    while True:
        try:
            item = q.get(timeout=30)
        except queue.Empty:
            break
        if item is None:
            break
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + item + b"\r\n")
    frame_queues.pop(fname, None)

# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("video")
        if file and file.filename:
            fname = secure_filename(file.filename)
            path  = os.path.join(app.config["UPLOAD_FOLDER"], fname)
            file.save(path)
            threading.Thread(
                target=process_video_thread, args=(path, fname), daemon=True
            ).start()
            return jsonify({"status": "ok", "filename": fname})
        return jsonify({"status": "error", "message": "No file received"}), 400
    return render_template("index3.html")


@app.route("/video_feed/<path:filename>")
def video_feed(filename):
    return Response(
        mjpeg_generator(filename),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/impose_fine", methods=["POST"])
def impose_fine():
    data     = request.json or {}
    plate    = data.get("plate", "")
    location = data.get("location", "")
    amount   = int(data.get("amount", 1000))
    vid      = data.get("violation_id")
    log_fine_db(
        violation_id=int(vid) if vid and str(vid).isdigit() else None,
        plate=plate,
        location=location,
        amount=amount,
    )
    if vid and str(vid).isdigit():
        with get_db() as conn:
            conn.execute("UPDATE violations SET notified=1 WHERE id=?", (int(vid),))
    return jsonify({"status": "ok", "message": f"Fine of INR {amount} issued to {plate}."})


@app.route("/download_report")
def download_report():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id,timestamp,plate,owner,violation,fine_amount,"
            "location,video_file,notified FROM violations ORDER BY id DESC"
        ).fetchall()
    buf = io.StringIO()
    w   = csv.writer(buf)
    w.writerow(["ID", "Timestamp", "Plate", "Owner", "Violation",
                "Fine (INR)", "Location", "Video File", "Notified"])
    for r in rows:
        w.writerow(list(r))
    buf.seek(0)
    return send_file(
        io.BytesIO(buf.getvalue().encode()),
        mimetype="text/csv",
        as_attachment=True,
        download_name="violations_report.csv",
    )


@app.route("/download_fines")
def download_fines():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id,violation_id,plate,location,amount,issued_at,paid "
            "FROM fines ORDER BY id DESC"
        ).fetchall()
    buf = io.StringIO()
    w   = csv.writer(buf)
    w.writerow(["ID", "ViolationID", "Plate", "Location", "Amount (INR)", "Issued At", "Paid"])
    for r in rows:
        w.writerow(list(r))
    buf.seek(0)
    return send_file(
        io.BytesIO(buf.getvalue().encode()),
        mimetype="text/csv",
        as_attachment=True,
        download_name="fines_report.csv",
    )


@app.route("/api/violations")
def api_violations():
    since = request.args.get("since", "").strip()
    plate = request.args.get("plate", "").strip().upper()
    with get_db() as conn:
        if plate:
            rows = conn.execute(
                "SELECT * FROM violations WHERE plate=? ORDER BY id DESC", (plate,)
            ).fetchall()
        elif since:
            rows = conn.execute(
                "SELECT * FROM violations WHERE timestamp >= ? ORDER BY id DESC LIMIT 500",
                (since,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM violations ORDER BY id DESC LIMIT 500"
            ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/vehicles", methods=["GET", "POST", "DELETE"])
def api_vehicles():
    if request.method == "GET":
        plate = request.args.get("plate", "").strip().upper()
        with get_db() as conn:
            if plate:
                row = conn.execute(
                    "SELECT * FROM vehicles WHERE plate=?", (plate,)
                ).fetchone()
                return jsonify(dict(row) if row else {})
            rows = conn.execute("SELECT * FROM vehicles ORDER BY plate").fetchall()
        return jsonify([dict(r) for r in rows])

    if request.method == "POST":
        d     = request.json or {}
        plate = d.get("plate", "").replace(" ", "").upper()
        if not plate:
            return jsonify({"error": "plate is required"}), 400
        with get_db() as conn:
            conn.execute(
                """INSERT INTO vehicles (plate,owner,phone,email,address,vehicle_type)
                   VALUES (?,?,?,?,?,?)
                   ON CONFLICT(plate) DO UPDATE SET
                     owner=excluded.owner, phone=excluded.phone,
                     email=excluded.email,
                     address=excluded.address, vehicle_type=excluded.vehicle_type""",
                (plate, d.get("owner", "Unknown"), d.get("phone"), d.get("email"),
                 d.get("address"), d.get("vehicle_type")),
            )
        return jsonify({"status": "ok", "plate": plate})

    if request.method == "DELETE":
        plate = request.args.get("plate", "").strip().upper()
        with get_db() as conn:
            conn.execute("DELETE FROM vehicles WHERE plate=?", (plate,))
        return jsonify({"status": "ok"})


@app.route("/api/fines")
def api_fines():
    plate  = request.args.get("plate", "").strip().upper()
    paid   = request.args.get("paid")
    query  = "SELECT * FROM fines WHERE 1=1"
    params: list = []
    if plate:
        query += " AND plate=?"; params.append(plate)
    if paid is not None:
        query += " AND paid=?"; params.append(int(paid))
    query += " ORDER BY id DESC LIMIT 500"
    with get_db() as conn:
        rows = conn.execute(query, params).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/stats")
def api_stats():
    with get_db() as conn:
        total_v  = conn.execute("SELECT COUNT(*) FROM violations").fetchone()[0]
        total_f  = conn.execute("SELECT COALESCE(SUM(amount),0) FROM fines").fetchone()[0]
        pending  = conn.execute("SELECT COUNT(*) FROM fines WHERE paid=0").fetchone()[0]
        total_vh = conn.execute("SELECT COUNT(*) FROM vehicles").fetchone()[0]
    return jsonify({
        "total_violations":    total_v,
        "total_fines_inr":     total_f,
        "pending_fines":       pending,
        "registered_vehicles": total_vh,
    })


@app.route("/api/processing_status/<path:filename>")
def api_processing_status(filename):
    status = _proc_status.get(filename)
    if status is None:
        return jsonify({"status": "pending", "frame": 0, "total": 0,
                        "violations": 0, "session_start": ""}), 200
    return jsonify(status), 200


@app.route("/api/clear_cooldowns", methods=["POST"])
def api_clear_cooldowns():
    with _global_plate_lock:
        _global_plate_cooldown.clear()
    return jsonify({"status": "ok", "message": "Plate cooldowns cleared."})


@app.route("/api/send_email", methods=["POST"])
def api_send_email():
    import smtplib
    from email.mime.text import MIMEText
    from email.mime.multipart import MIMEMultipart

    data      = request.json or {}
    to_email  = data.get("email", "").strip()
    plate     = data.get("plate", "Unknown")
    location  = data.get("location", "")
    timestamp = data.get("timestamp", "")
    amount    = data.get("amount", 1000)

    if not to_email:
        return jsonify({"status": "error", "message": "No email address provided"}), 400

    if "@" not in to_email:
        return jsonify({"status": "error", "message": "Invalid email"}), 400

    sender   = os.environ.get("HD_EMAIL_SENDER", "")
    password = os.environ.get("HD_EMAIL_PASSWORD", "")

    if not sender or not password:
        return jsonify({
            "status": "error",
            "message": "Email not configured"
        }), 503

    try:
        print(f"[EMAIL] Sending to {to_email} | Plate: {plate}")

        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"Helmet Violation Challan — Vehicle {plate}"
        msg["From"]    = sender
        msg["To"]      = to_email

        body = (
            f"Dear Vehicle Owner,\n\n"
            f"A helmet violation challan of Rs.{amount}/- has been issued against vehicle {plate} "
            f"at {location} on {timestamp}.\n\n"
            f"Please pay within 30 days at your nearest traffic station or via parivahan.gov.in.\n\n"
            f"Wearing a helmet is mandatory and saves lives.\n\n"
            f"— HelmetDetect AI System"
        )

        msg.attach(MIMEText(body, "plain"))

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(sender, password)
            smtp.sendmail(sender, to_email, msg.as_string())

        print(f"[EMAIL] SUCCESS → {to_email}")
        return jsonify({"status": "ok", "email": to_email})

    except Exception as e:
        print(f"[EMAIL ERROR] {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == "__main__":
    # threading mode — no eventlet needed, WebSocket works reliably on Windows
    socketio.run(app, host="0.0.0.0", port=5000, debug=False,
                 allow_unsafe_werkzeug=True)