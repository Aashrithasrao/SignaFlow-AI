import sys
import os
import json
import time
from collections import deque, Counter
from pathlib import Path

# Force UTF-8 encoding on Windows console to prevent charmap UnicodeEncodeErrors
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Fix Windows OpenCV MSMF backend stride / hardware transformation bugs with attached USB cameras
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"
os.environ["PYTHONIOENCODING"] = "utf-8"

import cv2
import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.camera_landmarks import CameraLandmarkExtractor
from src.preprocess_landmarks import normalize_sequence
from src.scale_invariant_geometry import apply_scale_invariant_corroboration

RUNTIME_DIR = PROJECT_ROOT / "runtime"
RESULT_PATH = RUNTIME_DIR / "sign_result.json"

# ============================================================
# 10 SCENARIO MODEL CONFIGURATIONS
# ============================================================

MODELS_CONFIG = {
    "1": {
        "name": "Greeting & Social Check-in",
        "sentence": "HELLO FINE HAPPY",
        "target_words": ["HELLO", "FINE", "HAPPY"],
        "model_path": PROJECT_ROOT / "models" / "sign_model_sentence_1.keras",
        "classes_path": PROJECT_ROOT / "models" / "classes_sentence_1.npy",
        "threshold": 0.40,
        "hints": [
            "HELLO: Wave open hand by ear/temple",
            "FINE:  Open-5 hand, thumb on chest",
            "HAPPY: Open hand patting chest up",
        ],
        "full_translation": "Hello! I am doing fine and feeling happy.",
        "partial_translations": {
            ("HELLO",): "Hello!",
            ("HELLO", "FINE"): "Hello, I am doing fine.",
            ("FINE", "HAPPY"): "I am fine and happy.",
            ("HAPPY",): "Feeling happy.",
        },
    },
    "2": {
        "name": "Dining & Thirst (Everyday Needs)",
        "sentence": "HUNGRY DRINK YES",
        "target_words": ["HUNGRY", "DRINK", "YES"],
        "model_path": PROJECT_ROOT / "models" / "sign_model_sentence_2.keras",
        "classes_path": PROJECT_ROOT / "models" / "classes_sentence_2.npy",
        "threshold": 0.40,
        "hints": [
            "HUNGRY: C-hand sliding down chest/torso",
            "DRINK:  C-hand tilted up to mouth like cup",
            "YES:    S-fist nodding up and down",
        ],
        "full_translation": "I am hungry and need a drink, yes.",
        "partial_translations": {
            ("HUNGRY",): "I am hungry.",
            ("DRINK",): "I need a drink.",
            ("YES",): "Yes.",
            ("HUNGRY", "DRINK"): "Hungry and thirsty.",
            ("DRINK", "YES"): "A drink, yes please.",
        },
    },
    "3": {
        "name": "Departure & Going Home",
        "sentence": "YES GO HOME",
        "target_words": ["YES", "GO", "HOME"],
        "model_path": PROJECT_ROOT / "models" / "sign_model_sentence_3.keras",
        "classes_path": PROJECT_ROOT / "models" / "classes_sentence_3.npy",
        "threshold": 0.40,
        "hints": [
            "YES:  S-fist nodding up and down",
            "GO:   Two index fingers pointing out",
            "HOME: Flat-O tapping mouth then ear",
        ],
        "full_translation": "Yes, let us go home.",
        "partial_translations": {
            ("YES",): "Yes.",
            ("YES", "GO"): "Yes, let's go.",
            ("GO", "HOME"): "Going home.",
            ("HOME",): "Home.",
        },
    },
    "4": {
        "name": "Making Plans & Inquiring",
        "sentence": "TOMORROW GO WHERE",
        "target_words": ["TOMORROW", "GO", "WHERE"],
        "model_path": PROJECT_ROOT / "models" / "sign_model_sentence_4.keras",
        "classes_path": PROJECT_ROOT / "models" / "classes_sentence_4.npy",
        "threshold": 0.40,
        "hints": [
            "TOMORROW: Thumb forward along cheek",
            "GO:       Index fingers pointing out",
            "WHERE:    Open palms shaking side-to-side",
        ],
        "full_translation": "Where are we going tomorrow?",
        "partial_translations": {
            ("TOMORROW", "GO"): "Going tomorrow.",
            ("GO", "WHERE"): "Where to go?",
            ("TOMORROW", "WHERE"): "Where tomorrow?",
            ("TOMORROW",): "Tomorrow.",
        },
    },
    "5": {
        "name": "Classroom & Study",
        "sentence": "OPEN BOOK READ",
        "target_words": ["OPEN", "BOOK", "READ"],
        "model_path": PROJECT_ROOT / "models" / "sign_model_sentence_5.keras",
        "classes_path": PROJECT_ROOT / "models" / "classes_sentence_5.npy",
        "threshold": 0.40,
        "hints": [
            "OPEN: Palms open outward apart",
            "BOOK: Flat hands opening together",
            "READ: V-fingers scanning flat palm",
        ],
        "full_translation": "Open the book and start reading.",
        "partial_translations": {
            ("OPEN", "BOOK"): "Open the book.",
            ("BOOK", "READ"): "Read the book.",
            ("READ",): "Reading.",
        },
    },
    "6": {
        "name": "Social Communication",
        "sentence": "LISTEN LOOK TALK",
        "target_words": ["LISTEN", "LOOK", "TALK"],
        "model_path": PROJECT_ROOT / "models" / "sign_model_sentence_6.keras",
        "classes_path": PROJECT_ROOT / "models" / "classes_sentence_6.npy",
        "threshold": 0.40,
        "hints": [
            "LISTEN: Cupped hand behind ear",
            "LOOK:   V-sign pointing forward",
            "TALK:   Index tapping chin/lips",
        ],
        "full_translation": "Please listen, look here, and let us talk.",
        "partial_translations": {
            ("LISTEN", "LOOK"): "Listen and look.",
            ("LOOK", "TALK"): "Look and let us talk.",
            ("TALK",): "Let's talk.",
        },
    },
    "7": {
        "name": "Health & Staying Safe",
        "sentence": "BETTER STAY HOME",
        "target_words": ["BETTER", "STAY", "HOME"],
        "model_path": PROJECT_ROOT / "models" / "sign_model_sentence_7.keras",
        "classes_path": PROJECT_ROOT / "models" / "classes_sentence_7.npy",
        "threshold": 0.40,
        "hints": [
            "BETTER: Flat hand brushing up off chin to thumb",
            "STAY:   Two Y-hands pressing down",
            "HOME:   Flat-O tapping mouth then ear",
        ],
        "full_translation": "It is better to stay home.",
        "partial_translations": {
            ("BETTER",): "It is better.",
            ("STAY",): "Stay.",
            ("HOME",): "Home.",
            ("BETTER", "STAY"): "Better to stay.",
            ("STAY", "HOME"): "Stay home.",
        },
    },
    "8": {
        "name": "Agreement & Opinion",
        "sentence": "YES HAVE SAME",
        "target_words": ["YES", "HAVE", "SAME"],
        "model_path": PROJECT_ROOT / "models" / "sign_model_sentence_8.keras",
        "classes_path": PROJECT_ROOT / "models" / "classes_sentence_8.npy",
        "threshold": 0.40,
        "hints": [
            "YES:  S-fist nodding up and down",
            "HAVE: Fingertips touching chest",
            "SAME: Y-hand sliding side-to-side",
        ],
        "full_translation": "Yes, I agree, we have the same thing.",
        "partial_translations": {
            ("YES",): "Yes.",
            ("YES", "HAVE"): "Yes, I have it.",
            ("HAVE", "SAME"): "We have the same.",
        },
    },
    "9": {
        "name": "Morning Routine & Wellbeing",
        "sentence": "WAKE MORNING HAPPY",
        "target_words": ["WAKE", "MORNING", "HAPPY"],
        "model_path": PROJECT_ROOT / "models" / "sign_model_sentence_9.keras",
        "classes_path": PROJECT_ROOT / "models" / "classes_sentence_9.npy",
        "threshold": 0.40,
        "hints": [
            "WAKE:    Index & thumb opening by eyes",
            "MORNING: Forearm rising up like the sunrise",
            "HAPPY:   Open hands patting up on chest",
        ],
        "full_translation": "Good morning, wake up happy!",
        "partial_translations": {
            ("WAKE",): "Wake up.",
            ("MORNING",): "Good morning.",
            ("HAPPY",): "Feeling happy.",
            ("WAKE", "MORNING"): "Good morning, wake up.",
            ("MORNING", "HAPPY"): "Good morning, be happy.",
        },
    },
    "0": {
        "name": "Inquiry & Observation",
        "sentence": "WHERE SEE GIRL",
        "target_words": ["WHERE", "SEE", "GIRL"],
        "model_path": PROJECT_ROOT / "models" / "sign_model_sentence_10.keras",
        "classes_path": PROJECT_ROOT / "models" / "classes_sentence_10.npy",
        "threshold": 0.40,
        "hints": [
            "WHERE: Open palms shaking side-to-side",
            "SEE:   V-fingers pointing forward",
            "GIRL:  Thumb stroking along jawline",
        ],
        "full_translation": "Where did you see that girl?",
        "partial_translations": {
            ("WHERE", "SEE"): "Where did you see?",
            ("SEE", "GIRL"): "I see the girl.",
            ("WHERE", "GIRL"): "Where is the girl?",
        },
    },
}

SEQUENCE_LENGTH = 32
FEATURES = 225

COOLDOWN_FRAMES = 16
PREDICTION_INTERVAL = 2
IDLE_TIMEOUT = 180.0


# ============================================================
# HELPERS
# ============================================================

def ensure_runtime_dir():
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)


def write_result(sentence, status, current_sign="", confidence=0.0, translation=""):
    ensure_runtime_dir()
    data = {
        "sentence": sentence,
        "translation": translation,
        "status": status,
        "current_sign": current_sign,
        "confidence": float(confidence),
        "timestamp": time.time(),
    }
    temp_path = RESULT_PATH.with_suffix(".tmp")
    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        temp_path.replace(RESULT_PATH)
    except Exception:
        pass


def resolve_translation(mode_cfg, sentence):
    """Translates recognized ASL gloss sequence into full natural English meaning."""
    if not sentence:
        return ""
    words = tuple(w.upper() for w in sentence)
    target_set = set(mode_cfg.get("target_words", []))
    current_set = set(words)

    # 1. Full sentence match
    if target_set and target_set.issubset(current_set):
        return mode_cfg.get("full_translation", "")

    # 2. Check predefined partial translations
    for pattern, text in mode_cfg.get("partial_translations", {}).items():
        if set(pattern).issubset(current_set):
            return text

    # 3. Fallback
    return " ".join(sentence).capitalize() + "."


def speak_sentence(text):
    if not text:
        return
    try:
        if sys.platform == "darwin":
            os.system(f'say "{text}" &')
        elif sys.platform.startswith("win"):
            clean_text = text.replace('"', '').replace("'", "")
            ps_script = f'Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak("{clean_text}");'
            import subprocess
            subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script])
        else:
            import subprocess
            subprocess.Popen(["espeak", text])
    except Exception:
        pass


def load_model_mode(mode_key):
    cfg = MODELS_CONFIG.get(mode_key, MODELS_CONFIG["1"])
    model_path = cfg["model_path"]
    classes_path = cfg["classes_path"]

    if not model_path.exists():
        print(f"Warning: {model_path.name} not found. Please train models first!")

    print(f"\n[MODEL SWITCH]: Loading Scenario [{mode_key}] - {cfg['name']} ({model_path.name})...")
    model = tf.keras.models.load_model(str(model_path))
    classes = np.load(classes_path, allow_pickle=True)
    classes = [str(c) for c in classes]
    return model, classes, cfg


def safe_read_frame(cap, max_attempts=12, delay=0.06):
    """Safely reads a frame with warm-up retries to allow USB webcams to power on."""
    if cap is None:
        return False, None
    for attempt in range(max_attempts):
        try:
            ret, frame = cap.read()
            if ret and frame is not None and getattr(frame, "size", 0) > 0:
                return True, frame
        except (cv2.error, Exception):
            pass
        time.sleep(delay)
    return False, None


def open_camera(preferred_index=None):
    if preferred_index is not None:
        indices = [preferred_index] + [i for i in [1, 0, 2, 3] if i != preferred_index]
    elif "CAMERA_INDEX" in os.environ:
        try:
            env_idx = int(os.environ["CAMERA_INDEX"])
            indices = [env_idx] + [i for i in [1, 0, 2, 3] if i != env_idx]
        except Exception:
            indices = [1, 0, 2, 3] if sys.platform.startswith("win") else [0, 1, 2, 3]
    else:
        # On Windows laptops with an attached camera, index 1 is external USB, index 0 is native/IR
        indices = [1, 0, 2, 3] if sys.platform.startswith("win") else [0, 1, 2, 3]

    backend_candidates = (
        [("DirectShow", cv2.CAP_DSHOW), ("Default", None), ("MSMF", cv2.CAP_MSMF)]
        if sys.platform.startswith("win")
        else [("Default", None)]
    )

    print("\nScanning available cameras (auto-detecting attached/native webcams)...", flush=True)
    for index in indices:
        for b_name, b_flag in backend_candidates:
            cap = None
            try:
                print(f"  -> Probing Camera Index {index} via {b_name}...", flush=True)
                cap = cv2.VideoCapture(index, b_flag) if b_flag is not None else cv2.VideoCapture(index)
                if not cap.isOpened():
                    if cap:
                        cap.release()
                    continue

                # Warm-up / clear initial hardware buffer
                for _ in range(3):
                    try:
                        cap.grab()
                    except Exception:
                        pass

                # 1. Test reading with warm-up retries
                ok, test_frame = safe_read_frame(cap, max_attempts=12, delay=0.06)
                if not ok:
                    print(f"    (no frame received from Index {index} via {b_name})", flush=True)
                    cap.release()
                    continue

                # 2. Try requesting MJPG on Windows for USB bandwidth efficiency
                if sys.platform.startswith("win"):
                    try:
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                    except Exception:
                        pass

                actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
                actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
                cam_desc = "Attached/External USB" if index > 0 else "Native/Camera 0"
                print(f"[OK] Camera connected successfully: Index {index} [{cam_desc}] via {b_name} ({actual_w}x{actual_h})", flush=True)
                return cap

            except Exception as e:
                print(f"    (probe error on Index {index}: {e})", flush=True)
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

    return None


# ============================================================
# DRAW HUD (PRESERVED CAMERA INTERFACE)
# No model name at top | Clickable Stop button | Real English meaning
# ============================================================

def draw_hud(frame, current_sign, confidence, top3, sentence, fps, buffer_len, latency_ms, mode_cfg, hands_present, english_translation):
    h, w = frame.shape[:2]

    # Semi-transparent overlay panels
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 115), (16, 18, 26), -1)
    cv2.rectangle(overlay, (0, h - 110), (w, h), (16, 18, 26), -1)
    cv2.rectangle(overlay, (w - 260, 125), (w - 10, 275), (22, 26, 36), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    # 1. Header (Clean Title without model name)
    cv2.putText(
        frame,
        "SIGNAFLOW AI - LIVE SIGN INTERPRETATION",
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 230, 255),
        2,
        cv2.LINE_AA,
    )

    # Clickable Stop Recognition Button on Top Right (x: w - 240 to w - 15, y: 15 to 55)
    cv2.rectangle(frame, (w - 240, 15), (w - 15, 55), (35, 35, 210), -1)
    cv2.rectangle(frame, (w - 240, 15), (w - 15, 55), (90, 90, 255), 1)
    cv2.putText(
        frame,
        "[STOP RECOGNITION]",
        (w - 228, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # 2. Performance Stats & Hands Status
    hands_str = "HANDS: DETECTED" if hands_present else "HANDS: NONE (IDLE)"
    hands_color = (0, 255, 120) if hands_present else (120, 120, 120)
    perf_text = f"FPS: {fps:.1f}  |  LATENCY: {latency_ms:.1f}ms  |  BUF: {buffer_len}/{SEQUENCE_LENGTH}  |  "
    cv2.putText(
        frame,
        perf_text,
        (20, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (180, 190, 200),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        hands_str,
        (380, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        hands_color,
        2,
        cv2.LINE_AA,
    )

    # 3. Active Detected Sign
    if not hands_present:
        sign_text = "STATE: IDLE (Raise hand to sign)"
        sign_color = (130, 130, 130)
    elif current_sign and confidence >= mode_cfg["threshold"]:
        sign_color = (0, 255, 120) if confidence >= 0.70 else (0, 220, 255)
        sign_text = f"ACTIVE SIGN: {current_sign.upper()} ({confidence * 100:.1f}%)"
    else:
        sign_color = (180, 180, 180)
        sign_text = "STATE: LISTENING..."

    cv2.putText(
        frame,
        sign_text,
        (20, 98),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        sign_color,
        2,
        cv2.LINE_AA,
    )

    # 4. Top-3 Predictions (Right Panel)
    cv2.putText(
        frame,
        "TOP PREDICTIONS",
        (w - 250, 148),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 200, 100),
        1,
        cv2.LINE_AA,
    )
    for i, (name, prob) in enumerate(top3):
        color = (0, 255, 120) if i == 0 and prob >= mode_cfg["threshold"] and hands_present else (200, 200, 200)
        cv2.putText(
            frame,
            f"{i+1}. {name[:12]:<12} {prob*100:4.1f}%",
            (w - 250, 178 + i * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            1,
            cv2.LINE_AA,
        )

    # 6. Composed Words and English Meaning (Bottom Panel)
    cv2.putText(
        frame,
        "RECOGNIZED WORDS:",
        (20, h - 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (150, 200, 255),
        1,
        cv2.LINE_AA,
    )
    sentence_str = " ".join(sentence) if sentence else "(Perform sign gestures...)"
    sentence_color = (0, 255, 220) if sentence else (130, 130, 130)
    cv2.putText(
        frame,
        sentence_str[:55],
        (200, h - 71),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        sentence_color,
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        "ENGLISH MEANING:",
        (20, h - 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (100, 210, 255),
        1,
        cv2.LINE_AA,
    )
    trans_str = f'"{english_translation}"' if english_translation else "(Awaiting signs...)"
    trans_color = (255, 255, 255) if english_translation else (130, 130, 130)
    cv2.putText(
        frame,
        trans_str[:60],
        (200, h - 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        trans_color,
        2,
        cv2.LINE_AA,
    )

    # 7. Navigation Controls (Bottom Right)
    cv2.putText(
        frame,
        "[1-9, 0] Presets  |  [C] Clear  |  [S] Speak  |  Click [Stop] / [Q]",
        (w - 530, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (160, 170, 185),
        1,
        cv2.LINE_AA,
    )


# ============================================================
# MAIN LIVE CAMERA WORKFLOW
# ============================================================

def main():
    print("=" * 70)
    print("SIGNAFLOW AI - LIVE SIGN RECOGNITION (10 HIGH-PRECISION MODELS)")
    print("=" * 70)

    # Initial scenario (supports CLI argument or defaults to 1)
    current_mode_key = "1"
    if len(sys.argv) > 1 and sys.argv[1] in MODELS_CONFIG:
        current_mode_key = sys.argv[1]

    # Camera index (supports --camera <index> or CAMERA_INDEX env var)
    cam_index = None
    for i, arg in enumerate(sys.argv):
        if arg == "--camera" and i + 1 < len(sys.argv):
            try:
                cam_index = int(sys.argv[i + 1])
            except ValueError:
                pass

    model, classes, mode_cfg = load_model_mode(current_mode_key)

    print("\nInitializing MediaPipe Holistic Landmarker...")
    extractor = CameraLandmarkExtractor()

    cap = open_camera(preferred_index=cam_index)
    if cap is None:
        write_result("", "ERROR", "", 0.0)
        raise RuntimeError("Could not open any webcam. Please check camera connections and permissions.")

    WINDOW_NAME = "SignaFlow AI - Live Sign Recognition"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)
    try:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
        if sys.platform == "darwin":
            os.system(f'osascript -e \'tell application "System Events" to set frontmost of first process whose unix id is {os.getpid()} to true\' 2>/dev/null &')
    except Exception:
        pass

    # Stop flag and mouse callback for on-screen stop button
    stop_requested = [False]

    def on_mouse_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            w_cur = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280
            # Matches button rectangle: (w - 240, 15) to (w - 15, 55)
            if (w_cur - 240) <= x <= (w_cur - 15) and 15 <= y <= 55:
                print("\n[BUTTON CLICKED]: Stop Recognition button clicked on camera.")
                stop_requested[0] = True

    cv2.setMouseCallback(WINDOW_NAME, on_mouse_click)

    sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)
    recent_predictions = deque(maxlen=4)
    sentence = []
    last_committed_sign = None
    cooldown = 0

    frame_count = 0
    fps = 0.0
    latency_ms = 0.0
    fps_timer = time.time()
    fps_frame_counter = 0

    current_sign = ""
    current_conf = 0.0
    top3 = []

    last_confident_time = time.time()
    status = "RUNNING"

    write_result(
        sentence="",
        status="RUNNING",
        current_sign="",
        confidence=0.0,
        translation="",
    )

    print("\n" + "=" * 70)
    print("LIVE RECOGNITION RUNNING")
    print(f"Active Scenario [{current_mode_key}]: {mode_cfg['name']}")
    print(f"Target sentence: {mode_cfg['sentence']}")
    print("=" * 70 + "\n")

    failed_read_count = 0
    try:
        while True:
            # Check mouse stop click
            if stop_requested[0]:
                status = "STOPPED"
                break

            try:
                ok, frame = cap.read()
            except (cv2.error, Exception) as read_err:
                failed_read_count += 1
                if failed_read_count > 30:
                    status = "ERROR"
                    print(f"\n[CAMERA STREAM ERROR]: {read_err}")
                    break
                time.sleep(0.03)
                continue

            if not ok or frame is None or getattr(frame, "size", 0) == 0:
                failed_read_count += 1
                if failed_read_count > 30:
                    status = "ERROR"
                    break
                time.sleep(0.03)
                continue
            failed_read_count = 0

            frame_count += 1
            fps_frame_counter += 1
            frame = cv2.flip(frame, 1)

            # 1. Extract landmarks
            features, result = extractor.extract(frame)
            sequence_buffer.append(features)

            hands_present = bool(result.left_hand_landmarks or result.right_hand_landmarks)
            try:
                extractor.draw(frame, result)
            except Exception:
                pass

            # 2. Run inference
            if len(sequence_buffer) == SEQUENCE_LENGTH and (frame_count % PREDICTION_INTERVAL == 0):
                if hands_present:
                    seq_array = np.asarray(sequence_buffer, dtype=np.float32)
                    seq_norm = normalize_sequence(seq_array)
                    input_tensor = np.expand_dims(seq_norm, axis=0)

                    t0 = time.time()
                    raw_probs = model(input_tensor, training=False).numpy()[0]
                    latency_ms = (time.time() - t0) * 1000

                    # Use pure calibrated model probabilities directly
                    probs = raw_probs

                    top_indices = np.argsort(probs)[::-1][:min(3, len(classes))]
                    top3 = [(classes[idx], float(probs[idx])) for idx in top_indices]

                    top_idx = top_indices[0]
                    current_conf = float(probs[top_idx])
                    current_sign = classes[top_idx]

                    if current_conf >= mode_cfg["threshold"]:
                        recent_predictions.append(current_sign)
                        last_confident_time = time.time()
                    else:
                        recent_predictions.append(None)

                    if cooldown > 0:
                        cooldown -= 1
                    else:
                        valid = [p for p in recent_predictions if p is not None]
                        if len(valid) >= 2:
                            candidate, count = Counter(valid).most_common(1)[0]
                            if count >= 2:
                                if candidate != last_committed_sign:
                                    sentence.append(candidate.upper())
                                    last_committed_sign = candidate
                                    cooldown = COOLDOWN_FRAMES
                                    eng = resolve_translation(mode_cfg, sentence)
                                    print(f"[COMMITTED]: {candidate.upper()} ({current_conf * 100:.1f}%) -> {eng}")
                                    speak_sentence(candidate)
                else:
                    current_sign = ""
                    current_conf = 0.0
                    recent_predictions.clear()
                    latency_ms = 0.0

            # Calculate FPS
            elapsed = time.time() - fps_timer
            if elapsed >= 0.5:
                fps = fps_frame_counter / elapsed
                fps_frame_counter = 0
                fps_timer = time.time()

            # Auto-stop after IDLE_TIMEOUT seconds
            if time.time() - last_confident_time >= IDLE_TIMEOUT:
                status = "AUTO_STOPPED"
                break

            current_translation = resolve_translation(mode_cfg, sentence)

            # Sync with Streamlit UI
            write_result(
                sentence=" ".join(sentence),
                status="RUNNING",
                current_sign=current_sign,
                confidence=current_conf,
                translation=current_translation,
            )

            # Draw HUD
            draw_hud(
                frame,
                current_sign,
                current_conf,
                top3,
                sentence,
                fps,
                len(sequence_buffer),
                latency_ms,
                mode_cfg,
                hands_present,
                current_translation,
            )

            cv2.imshow(WINDOW_NAME, frame)

            # Keyboard controls
            key = cv2.waitKey(1) & 0xFF
            if key in [ord("q"), ord("Q"), 27]:
                print("\nExiting live recognition...")
                status = "STOPPED"
                break
            elif key in [ord("c"), ord("C")]:
                sentence.clear()
                last_committed_sign = None
                print("[SENTENCE CLEARED]")
            elif key in [ord("s"), ord("S")]:
                spoken = current_translation if current_translation else " ".join(sentence)
                print(f"[SPEAKING]: {spoken}")
                speak_sentence(spoken)
            else:
                char_key = chr(key) if 0 <= key <= 127 else ""
                target_mode = None
                if char_key in [str(i) for i in range(1, 10)]:
                    target_mode = char_key
                elif char_key == "0":
                    target_mode = "0"

                if target_mode and target_mode in MODELS_CONFIG:
                    if target_mode != current_mode_key:
                        current_mode_key = target_mode
                        model, classes, mode_cfg = load_model_mode(current_mode_key)
                        sequence_buffer.clear()
                        recent_predictions.clear()
                        sentence.clear()
                        last_committed_sign = None
                        top3 = []
                        print(f"\nSwitched to Scenario [{current_mode_key}]: {mode_cfg['name']}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        try:
            extractor.landmarker.close()
        except Exception:
            pass

        write_result(
            sentence=" ".join(sentence),
            status="STOPPED",
            current_sign="",
            confidence=0.0,
            translation=resolve_translation(mode_cfg, sentence),
        )
        print("Exiting live recognition.")
        print("Live recognition ended.")


if __name__ == "__main__":
    main()
