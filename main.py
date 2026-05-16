"""
main_robot.py  —  Personal Assistant Robot  (Unified Entry Point)
==================================================================

This version fixes three problems from the previous build:

  1. CAMERA CONFLICT
     The dashboard owns /dev/video0 in its own capture thread. The old code
     also called cv2.VideoCapture(0) inside approach_person() and _retreat(),
     which either failed outright on Linux or returned corrupt frames — the
     face detector would then produce detections with empty keypoints, and
     the first access blew up with "index out of range".
     -> Fixed by SHARING the dashboard's frame (dashboard.get_latest_frame())
        instead of opening a second camera handle, plus hard bounds checks
        on det.keypoints and det.bounding_box.

  2. ASSISTANT LOGIC SWAP
     run_assistant_cycle() from ft.py has been removed. The serve state now
     runs the full Realtime-API session from Realtime (1).py — websocket to
     OpenAI, server-side VAD, local ChromaDB function-calling, Vosk "stop"
     keyword interruption, and buffered playback.

  3. LOGGING EVERYWHERE
     Every subsystem logs through a single logger (console + rotating file
     log at /tmp/robot.log). Every I/O call, every thread body, every API
     call is wrapped in try/except so one failure never kills the main loop.

State machine
-------------
  BOOT   -> load ChromaDB, start dashboard, open serial
  IDLE   -> wait for wake word (Porcupine)
  LOCATE -> get direction from ReSpeaker array, rotate
  APPROACH -> drive forward until face <= STOP_DISTANCE_CM
  SERVE  -> run Realtime session (until user says "stop" or ws closes)
  RETREAT -> back off to RETREAT_DISTANCE, return to IDLE
"""

import os
import sys
import time
import json
import base64
import asyncio
import logging
import threading
import traceback
import glob
import atexit
import subprocess
import shutil
import re
from logging.handlers import RotatingFileHandler

import numpy as np
# ══════════════════════════════════════════════════════════════════════════════
#  LOGGING  —  set up first so every other import can log
# ══════════════════════════════════════════════════════════════════════════════

LOG_FILE = "/tmp/robot.log"

def _setup_logger():
    logger = logging.getLogger("robot")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    fmt = logging.Formatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # Rotating file handler (5 files of 2 MB each)
    try:
        fh = RotatingFileHandler(LOG_FILE, maxBytes=2_000_000, backupCount=5)
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except Exception as e:
        print(f"[Boot] Could not attach file handler ({e}); console only.")

    return logger

log = _setup_logger()

# Silence Flask/Werkzeug dashboard HTTP access logs such as:
# 192.168.x.x - - [date] "GET /snapshot..." 200 -
# Keep robot logs readable while leaving robot logger at DEBUG.
try:
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    logging.getLogger("werkzeug").disabled = True
except Exception:
    pass

log.info("=" * 70)
log.info("BOOT  —  Personal Assistant Robot starting")
log.info("=" * 70)

def _log_exc(tag, exc):
    """Log an exception with its traceback."""
    log.error("[%s] %s: %s", tag, type(exc).__name__, exc)
    log.debug("[%s] traceback:\n%s", tag, traceback.format_exc())

# ══════════════════════════════════════════════════════════════════════════════
#  THIRD-PARTY / LOCAL IMPORTS  (each guarded)
# ══════════════════════════════════════════════════════════════════════════════

try:
    import serial
    log.debug("pyserial imported")
except Exception as e:
    _log_exc("Import/pyserial", e)
    serial = None

try:
    import cv2
    log.debug("cv2 imported")
except Exception as e:
    _log_exc("Import/cv2", e)
    cv2 = None

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    log.debug("mediapipe imported")
except Exception as e:
    _log_exc("Import/mediapipe", e)
    mp = None
    mp_python = None
    mp_vision = None

try:
    import config
    log.debug("config imported")
except Exception as e:
    _log_exc("Import/config", e)
    log.critical("config.py is required — aborting.")
    sys.exit(1)

try:
    import dashboard
except Exception:
    dashboard = None

try:
    from robot_ears_dynamic import get_direction_once
    log.debug("robot_ears_dynamic imported")
except Exception as e:
    _log_exc("Import/robot_ears_dynamic", e)
    def get_direction_once(timeout_seconds=3):
        log.warning("robot_ears_dynamic stub used (import failed)")
        return None

# Realtime deps (chromadb, websockets, pyaudio, vosk, PyPDF2, pandas)
try:
    import chromadb
    log.debug("chromadb imported")
except Exception as e:
    _log_exc("Import/chromadb", e)
    chromadb = None

try:
    import PyPDF2
    log.debug("PyPDF2 imported")
except Exception as e:
    _log_exc("Import/PyPDF2", e)
    PyPDF2 = None

try:
    import pandas as pd
    log.debug("pandas imported")
except Exception as e:
    _log_exc("Import/pandas", e)
    pd = None

try:
    import websockets
    log.debug("websockets imported")
except Exception as e:
    _log_exc("Import/websockets", e)
    websockets = None

try:
    import pyaudio
    log.debug("pyaudio imported")
except Exception as e:
    _log_exc("Import/pyaudio", e)
    pyaudio = None

try:
    import vosk
    log.debug("vosk imported")
except Exception as e:
    _log_exc("Import/vosk", e)
    vosk = None

# ══════════════════════════════════════════════════════════════════════════════
#  SAFE DASHBOARD HELPERS  (dashboard may be None or missing methods)
# ══════════════════════════════════════════════════════════════════════════════

# Camera selection is dynamic. We still prefer the dashboard frame so the
# original logic stays the same, but if the dashboard was started with a stale
# camera index, this module can discover and use a working camera automatically.
_camera_lock = threading.Lock()
_fallback_camera = None
_fallback_camera_source = None

def _valid_frame(frame):
    try:
        return frame is not None and hasattr(frame, "shape") and frame.size > 0
    except Exception:
        return False

def _candidate_camera_sources(max_index=10):
    """Return likely camera sources without assuming a stable /dev/video index."""
    sources = []

    # Optional override, useful on Raspberry Pi/Linux:
    #   export ROBOT_CAMERA=/dev/video2
    # or:
    #   export ROBOT_CAMERA=2
    env_source = os.environ.get("ROBOT_CAMERA")
    if env_source:
        sources.append(int(env_source) if env_source.isdigit() else env_source)

    cfg_source = getattr(config, "CAMERA_SOURCE", None)
    if cfg_source is not None:
        sources.append(cfg_source)

    # Device paths handle gaps better than assuming index 0.
    sources.extend(sorted(glob.glob("/dev/video*")))

    # Numeric indexes are kept as a fallback for OpenCV/platform compatibility.
    sources.extend(range(max_index))

    seen = set()
    unique = []
    for src in sources:
        key = str(src)
        if key not in seen:
            unique.append(src)
            seen.add(key)
    return unique

def _open_dynamic_camera():
    """Find and open the first camera that returns a real frame."""
    if cv2 is None:
        return None, None

    for src in _candidate_camera_sources():
        cap = None
        try:
            log.info("Camera probe: trying %r", src)
            cap = cv2.VideoCapture(src)
            if not cap or not cap.isOpened():
                if cap:
                    cap.release()
                continue

            for _ in range(5):
                ok, frame = cap.read()
                if ok and _valid_frame(frame):
                    log.info("Camera probe: selected %r", src)
                    return cap, src
                time.sleep(0.05)

            cap.release()
        except Exception as e:
            _log_exc("Camera/probe", e)
            try:
                if cap:
                    cap.release()
            except Exception:
                pass

    log.error("Camera probe: no working camera found")
    return None, None

def _release_fallback_camera():
    global _fallback_camera, _fallback_camera_source
    with _camera_lock:
        try:
            if _fallback_camera is not None:
                _fallback_camera.release()
                log.info("Camera: released fallback source %r", _fallback_camera_source)
        except Exception as e:
            _log_exc("Camera/release", e)
        finally:
            _fallback_camera = None
            _fallback_camera_source = None

atexit.register(_release_fallback_camera)

def dash_status(msg):
    try:
        if dashboard and hasattr(dashboard, "update_status"):
            dashboard.update_status(msg)
    except Exception:
        pass

def dash_battery(msg):
    try:
        if dashboard and hasattr(dashboard, "update_battery"):
            dashboard.update_battery(msg)
    except Exception:
        pass

def dash_telemetry(msg, level="info"):
    try:
        if dashboard and hasattr(dashboard, "update_telemetry"):
            dashboard.update_telemetry(msg, level)
    except Exception:
        pass

def _operator_serving_enabled(default=True):
    """True while the dashboard Serving toggle is ON."""
    try:
        if dashboard and hasattr(dashboard, "is_serving_enabled"):
            return dashboard.is_serving_enabled()
        return default
    except Exception:
        return default

def dash_start():
    try:
        if dashboard and hasattr(dashboard, "start_dashboard"):
            dashboard.start_dashboard()
    except Exception as e:
        _log_exc("Dashboard/start", e)

def _dashboard_frame():
    """Return a frame from dashboard if available; otherwise None."""
    try:
        if not dashboard:
            return None

        if hasattr(dashboard, "get_latest_frame"):
            frame = dashboard.get_latest_frame()
            return frame if _valid_frame(frame) else None

        jpeg = getattr(dashboard, "_latest_jpeg", None)
        if jpeg is None or cv2 is None:
            return None
        arr = np.frombuffer(jpeg, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame if _valid_frame(frame) else None
    except Exception as e:
        _log_exc("Dashboard/frame", e)
        return None

def _fallback_frame():
    """Return a frame from a dynamically discovered camera source."""
    global _fallback_camera, _fallback_camera_source

    if cv2 is None:
        return None

    with _camera_lock:
        if _fallback_camera is None or not _fallback_camera.isOpened():
            _fallback_camera, _fallback_camera_source = _open_dynamic_camera()
            if _fallback_camera is None:
                return None

        try:
            ok, frame = _fallback_camera.read()
            if ok and _valid_frame(frame):
                return frame

            log.warning("Camera: source %r stopped returning frames; rediscovering",
                        _fallback_camera_source)
            try:
                _fallback_camera.release()
            except Exception:
                pass
            _fallback_camera = None
            _fallback_camera_source = None
        except Exception as e:
            _log_exc("Camera/read", e)
            try:
                if _fallback_camera:
                    _fallback_camera.release()
            except Exception:
                pass
            _fallback_camera = None
            _fallback_camera_source = None

    return None

def dash_get_frame():
    """
    Return the latest BGR frame.

    Priority:
      1. dashboard shared frame, preserving the original no-second-camera logic;
      2. dynamic fallback camera discovery if dashboard has no valid frame.
    """
    frame = _dashboard_frame()
    if _valid_frame(frame):
        return frame
    return _fallback_frame()

# ══════════════════════════════════════════════════════════════════════════════
#  TUNING
# ══════════════════════════════════════════════════════════════════════════════

# Wake word
WW_INPUT_DEVICE    = getattr(config, "WW_INPUT_DEVICE", "seeed")  # int index, str substring, or None/default; "auto" also works
WW_DEBUG_AUDIO_RMS = 5       # print RMS every N frames; 0 = off

# Approach / retreat
STOP_DISTANCE_CM  = 70.0
APPROACH_INTERVAL = 0.15
RETREAT_DISTANCE  = 120.0
MODEL_FILE        = "detector.tflite"
REAL_FACE_WIDTH   = 14.0
KNOWN_DISTANCE    = 60.0
KNOWN_PXL_WIDTH   = 180.0
FOCAL_LENGTH      = (KNOWN_PXL_WIDTH * KNOWN_DISTANCE) / REAL_FACE_WIDTH

# Knowledge base
PDF_FILE_NAME   = "Safety_HandBook_KAIISE-1.pdf"
EXCEL_FILE_NAME = "Lab_Students.xlsx"

# Realtime / audio
RT_FORMAT   = pyaudio.paInt16 if pyaudio else None
RT_CHANNELS = 1
# ReSpeaker/seeed mic works reliably at 16 kHz in this robot.
# Open the physical mic at 16 kHz, then resample to 24 kHz before sending
# PCM16 to the Realtime API. Assistant audio remains 24 kHz for playback.
RT_MIC_RATE = 16000
RT_API_RATE = 24000
RT_INPUT_RATE = RT_MIC_RATE
RT_OUTPUT_RATE = int(getattr(config, "RT_OUTPUT_RATE", 48000))
RT_CHUNK = 1024

# Speaker playback tuning. Safe defaults live here so SERVE cannot crash if
# config.py is missing the optional audio settings.
RT_USE_APLAY_OUTPUT = bool(getattr(config, "RT_USE_APLAY_OUTPUT", True))
RT_APLAY_DEVICE = getattr(config, "RT_APLAY_DEVICE", "default")
RT_APLAY_BUFFER_US = int(getattr(config, "RT_APLAY_BUFFER_US", 700000))
RT_APLAY_PERIOD_US = int(getattr(config, "RT_APLAY_PERIOD_US", 100000))
RT_OUTPUT_FRAMES_PER_BUFFER = int(getattr(config, "RT_OUTPUT_FRAMES_PER_BUFFER", 16384))
MIN_PLAYBACK_CHUNKS = int(getattr(config, "MIN_PLAYBACK_CHUNKS", 32))
MIN_BUFFER_SIZE = RT_CHUNK * MIN_PLAYBACK_CHUNKS
PLAYBACK_DRAIN_CHECK_S = float(getattr(config, "PLAYBACK_DRAIN_CHECK_S", 0.08))

def _resample_pcm16_mono(data, src_rate, dst_rate):
    """Fast lightweight mono PCM16 resampler for Realtime mic upload."""
    if src_rate == dst_rate:
        return data
    try:
        samples = np.frombuffer(data, dtype=np.int16)
        if samples.size == 0:
            return data
        new_len = int(round(samples.size * float(dst_rate) / float(src_rate)))
        if new_len <= 0:
            return data
        x_old = np.arange(samples.size, dtype=np.float32)
        x_new = np.linspace(0, samples.size - 1, new_len, dtype=np.float32)
        resampled = np.interp(x_new, x_old, samples.astype(np.float32))
        return np.clip(resampled, -32768, 32767).astype(np.int16).tobytes()
    except Exception:
        return data


# During SERVE, avoid dashboard/logging work inside hot audio loops.
RT_LOW_LATENCY_SERVE = bool(getattr(config, "RT_LOW_LATENCY_SERVE", True))
RT_FAST_USE_DEVICE_SELECTION = bool(getattr(config, "RT_FAST_USE_DEVICE_SELECTION", True))

VAD_THRESHOLD        = 0.6
PREFIX_PADDING_MS    = 300
SILENCE_DURATION_MS  = 800

WS_OPEN_TIMEOUT = 30
WS_MAX_RETRIES  = 5
WS_RETRY_DELAY  = 3

# Cap serve-state duration so the robot always returns to idle.
SERVE_TIMEOUT_S = 180
# End SERVE if the user is silent for this long after the Realtime session starts.
SERVE_IDLE_TIMEOUT_S = 15
# Optional: set these in config.py if PyAudio chooses the wrong devices.
# Example: RT_INPUT_DEVICE = "seeed"; RT_OUTPUT_DEVICE = "default"
RT_INPUT_DEVICE = getattr(config, "RT_INPUT_DEVICE", "seeed")
RT_OUTPUT_DEVICE = getattr(config, "RT_OUTPUT_DEVICE", None)
# Reset the 15s SERVE idle timer from local microphone energy too.
# This protects you when OpenAI server VAD does not emit speech_started because
# the mic level is low/noisy or the selected input device is wrong.
RT_USER_RMS_THRESHOLD = float(getattr(config, "RT_USER_RMS_THRESHOLD", 250.0))
RT_USER_RMS_LOG_EVERY_S = float(getattr(config, "RT_USER_RMS_LOG_EVERY_S", 0.5))
RT_SHOW_RMS_ON_DASHBOARD = bool(getattr(config, "RT_SHOW_RMS_ON_DASHBOARD", False))
RT_SERVE_MIC_DEBUG_S = float(getattr(config, "RT_SERVE_MIC_DEBUG_S", 8.0))
RT_SERVE_MIC_LOG_EVERY_S = float(getattr(config, "RT_SERVE_MIC_LOG_EVERY_S", 1.0))


# Realtime audio device selection. Use config.py to override when needed:
#   RT_INPUT_DEVICE = "seeed"     # substring, integer index, "default", or "auto"
#   RT_OUTPUT_DEVICE = "default"  # substring, integer index, "default", or "auto"
def _rt_device_matches(info, terms):
    name = str(info.get("name", "")).lower()
    return any(term in name for term in terms)

def _select_pyaudio_device(p, kind, preferred=None):
    """
    Return a PyAudio device index for Realtime input/output, or None for default.
    kind: "input" or "output".
    preferred can be int index, substring, "default", "auto", or None.
    """
    is_input = kind == "input"
    ch_key = "maxInputChannels" if is_input else "maxOutputChannels"

    devices = []
    try:
        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            channels = int(info.get(ch_key, 0) or 0)
            devices.append((i, info, channels))
            log.info("Realtime audio dev [%d] %r in=%d out=%d rate=%s",
                     i, info.get("name"), int(info.get("maxInputChannels", 0) or 0),
                     int(info.get("maxOutputChannels", 0) or 0), info.get("defaultSampleRate"))
    except Exception as e:
        _log_exc("Realtime/list_audio_devices", e)

    def valid(idx):
        for i, info, channels in devices:
            if i == idx:
                return channels > 0, info, channels
        return False, None, 0

    if preferred not in (None, "", "auto", "default"):
        if isinstance(preferred, int):
            ok, info, channels = valid(preferred)
            if ok:
                log.info("Realtime %s using configured index [%d] %r", kind, preferred, info.get("name"))
                return preferred
            log.warning("Configured RT_%s_DEVICE index %r is invalid or has no %s channels", kind.upper(), preferred, kind)
        else:
            needle = str(preferred).lower()
            for i, info, channels in devices:
                if channels > 0 and needle in str(info.get("name", "")).lower():
                    log.info("Realtime %s matched configured name %r -> [%d] %r", kind, preferred, i, info.get("name"))
                    return i
            log.warning("Configured RT_%s_DEVICE name %r did not match a valid %s device", kind.upper(), preferred, kind)

    if preferred == "default":
        log.info("Realtime %s using PyAudio default device", kind)
        return None

    # Auto preferences tuned for this robot: ReSpeaker/AC108 for mic, default/headphones/pulse for speaker.
    if is_input:
        preferred_terms = ["seeed", "4mic", "ac108", "respeaker"]
        fallback_terms = ["default", "pulse"]
    else:
        preferred_terms = ["default", "pulse", "headphones", "bcm2835", "speaker", "hdmi"]
        fallback_terms = ["sysdefault", "dmix"]

    for terms in (preferred_terms, fallback_terms):
        for i, info, channels in devices:
            if channels > 0 and _rt_device_matches(info, terms):
                log.info("Realtime %s auto-selected [%d] %r", kind, i, info.get("name"))
                return i

    for i, info, channels in devices:
        if channels > 0:
            log.info("Realtime %s fallback-selected [%d] %r", kind, i, info.get("name"))
            return i

    log.warning("Realtime %s no valid device found; trying PyAudio default", kind)
    return None

# ══════════════════════════════════════════════════════════════════════════════
#  CHROMADB PRE-LOAD
# ══════════════════════════════════════════════════════════════════════════════

collection = None

def _init_chromadb():
    global collection
    if chromadb is None:
        log.warning("chromadb missing — knowledge base disabled")
        return
    try:
        log.info("Initializing ChromaDB...")
        client = chromadb.Client()
        collection = client.create_collection(name="lab_rules")
        log.info("ChromaDB collection 'lab_rules' ready")
    except Exception as e:
        _log_exc("ChromaDB/init", e)
        collection = None

def _load_pdf(path):
    if collection is None or PyPDF2 is None:
        log.warning("Skipping PDF load (no collection / PyPDF2)")
        return
    if not os.path.exists(path):
        log.warning("PDF '%s' not found — skipping", path)
        return
    try:
        log.info("Loading PDF: %s", path)
        reader = PyPDF2.PdfReader(path)
        docs, ids, n = [], [], 0
        for page in reader.pages:
            try:
                text = page.extract_text() or ""
            except Exception as e:
                _log_exc("PDF/extract_page", e)
                continue
            clean = text.replace("\n", " ")
            for chunk in [clean[i:i+500] for i in range(0, len(clean), 500)]:
                if len(chunk.strip()) > 20:
                    docs.append(chunk.strip())
                    ids.append(f"pdf_chunk_{n}")
                    n += 1
        if docs:
            collection.add(documents=docs, ids=ids)
            log.info("PDF loaded -> %d chunks", len(docs))
        else:
            log.warning("PDF produced zero chunks")
    except Exception as e:
        _log_exc("PDF/load", e)

def _load_excel(path):
    if collection is None or pd is None:
        log.warning("Skipping Excel load (no collection / pandas)")
        return
    if not os.path.exists(path):
        log.warning("Excel '%s' not found — skipping", path)
        return
    try:
        log.info("Loading Excel: %s", path)
        df = pd.read_excel(path)
        docs, ids = [], []
        for idx, row in df.iterrows():
            try:
                row_text = ", ".join(
                    f"{col}: {val}" for col, val in row.items() if pd.notna(val)
                )
                if row_text.strip():
                    docs.append(row_text)
                    ids.append(f"excel_row_{idx}")
            except Exception as e:
                _log_exc("Excel/row", e)
        if docs:
            collection.add(documents=docs, ids=ids)
            log.info("Excel loaded -> %d rows", len(docs))
    except Exception as e:
        _log_exc("Excel/load", e)

# ══════════════════════════════════════════════════════════════════════════════
#  SERIAL / ARDUINO
# ══════════════════════════════════════════════════════════════════════════════

ser = None

def _init_serial():
    global ser
    if serial is None:
        log.warning("pyserial not available — running in sim mode")
        ser = None
        return
    try:
        log.info("Opening serial %s @ %d baud", config.SERIAL_PORT, config.SERIAL_BAUD)
        ser = serial.Serial(config.SERIAL_PORT, config.SERIAL_BAUD, timeout=1)
        time.sleep(2)
        log.info("Serial connected on %s", config.SERIAL_PORT)
    except Exception as e:
        _log_exc("Serial/open", e)
        ser = None

def _send(cmd):
    try:
        if ser and ser.is_open:
            ser.write(cmd.encode())
            log.info("[Arduino] -> %r", cmd)
        else:
            log.info("[Arduino SIM] -> %r", cmd)
    except Exception as e:
        _log_exc("Serial/write", e)

def send_angle(angle):
    try:
        angle = int(angle) % 360
        # Uppercase R/L tells the Arduino to rotate by an angle. Lowercase
        # r/l are continuous manual turns that require a later stop command.
        _send(f"R{angle}q" if angle <= 180 else f"L{360 - angle}q")
    except Exception as e:
        _log_exc("Motors/send_angle", e)

def manual_control(command):
    """Called by dashboard buttons for direct operator movement."""
    try:
        command = str(command).strip().lower()
        log.info("[Manual] command=%s", command)
        if command == "forward":
            move_forward()
            dash_status("Manual: forward")
        elif command == "backward":
            move_backward()
            dash_status("Manual: backward")
        elif command == "left":
            _send("l15q")
            dash_status("Manual: left")
        elif command == "right":
            _send("r15q")
            dash_status("Manual: right")
        elif command == "stop":
            stop_motors()
            dash_status("Manual: stopped")
        else:
            log.warning("[Manual] ignored unknown command: %r", command)
    except Exception as e:
        _log_exc("Manual/control", e)
        try:
            stop_motors()
        except Exception:
            pass

# Motor wiring is reversed — swap the commands at this layer so the rest of
# the code keeps reading naturally ("move_forward" really does go forward).
def move_forward():  _send("bq")
def move_backward(): _send("fq")
def stop_motors():   _send("sq")

_BATTERY_PERCENT_RE = re.compile(r"^\s*(?:battery(?:\s+level)?|batt|charge)?\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)\s*%\s*$", re.I)
_BATTERY_LABELED_RE = re.compile(r"\b(?:battery(?:\s+level)?|batt|charge)\b\D*([0-9]+(?:\.[0-9]+)?)\s*%?", re.I)

def _extract_battery_percent(line):
    """Return a normalized battery string like '72%' or None for other serial lines."""
    text = str(line or "").strip()
    m = _BATTERY_PERCENT_RE.match(text) or _BATTERY_LABELED_RE.search(text)
    if not m:
        return None
    try:
        value = max(0.0, min(100.0, float(m.group(1))))
        if value.is_integer():
            return f"{int(value)}%"
        return f"{value:.1f}%"
    except Exception:
        return None

def _serial_level(line):
    text = str(line or "").lower()
    if any(word in text for word in ("error", "failed", "fail", "warning", "obstacle", "stopping")):
        return "warn"
    if any(word in text for word in ("ready", "initialized", "complete", "found", "connected")):
        return "ok"
    return "info"

def _battery_thread():
    log.debug("Serial telemetry thread started")
    while True:
        try:
            if ser and ser.is_open and ser.in_waiting > 0:
                try:
                    line = ser.readline().decode(errors="ignore").strip()
                except Exception as e:
                    _log_exc("Serial/decode", e)
                    line = ""
                if line:
                    log.info("[Arduino] %s", line)
                    dash_telemetry(line, _serial_level(line))
                    battery = _extract_battery_percent(line)
                    if battery is not None:
                        dash_battery(battery)
        except Exception as e:
            _log_exc("Serial/read", e)
        time.sleep(0.2)

# ══════════════════════════════════════════════════════════════════════════════
#  WAKE WORD  (inlined Porcupine + mic diagnostics)
# ══════════════════════════════════════════════════════════════════════════════

def _find_input_device(devices):
    try:
        import sounddevice as sd
    except Exception as e:
        _log_exc("WakeWord/sounddevice_import", e)
        return None

    def _in_channels(dev):
        try:
            return int(dev.get("max_input_channels", 0) or 0)
        except Exception:
            return 0

    def _auto_pick_input():
        """Pick a real input device even if ALSA indexes changed after reboot."""
        preferred_names = ("seeed", "ac108", "4mic", "respeaker", "voicecard", "usb camera", "pulse", "default")
        for needle in preferred_names:
            for i, d in enumerate(devices):
                name = str(d.get("name", ""))
                if needle in name.lower() and _in_channels(d) > 0:
                    log.info("WakeWord auto-selected input [%d] %r via %r  in=%d",
                             i, name, needle, _in_channels(d))
                    return i

        for i, d in enumerate(devices):
            if _in_channels(d) > 0:
                log.info("WakeWord auto-selected first input [%d] %r  in=%d",
                         i, d.get("name", ""), _in_channels(d))
                return i

        log.error("WakeWord could not find any input-capable audio device")
        return None

    setting = WW_INPUT_DEVICE
    try:
        if setting is None or (isinstance(setting, str) and setting.lower() in ("", "auto", "default")):
            try:
                default_idx = sd.default.device[1]
                d = sd.query_devices(default_idx)
                log.info("WakeWord default device: [%s] %r  in=%d",
                         default_idx, d["name"], d["max_input_channels"])
                if _in_channels(d) > 0:
                    return None
                log.warning("Default device has NO input channels; auto-selecting another mic")
            except Exception as e:
                _log_exc("WakeWord/query_default", e)
            return _auto_pick_input()

        if isinstance(setting, int):
            d = sd.query_devices(setting)
            log.info("WakeWord forced device [%d] %r  in=%d",
                     setting, d["name"], d["max_input_channels"])
            if _in_channels(d) > 0:
                return setting
            log.warning("Forced device [%d] has NO input channels; auto-selecting another mic", setting)
            return _auto_pick_input()

        if isinstance(setting, str):
            for i, d in enumerate(devices):
                name = str(d.get("name", ""))
                if setting.lower() in name.lower() and _in_channels(d) > 0:
                    log.info("WakeWord matched device [%d] %r via %r", i, name, setting)
                    return i
            log.warning("No input device matching %r with input channels; auto-selecting", setting)
            return _auto_pick_input()
    except Exception as e:
        _log_exc("WakeWord/find_device", e)
        return _auto_pick_input()
    return _auto_pick_input()

def _print_all_devices(devices):
    try:
        log.info("-" * 58)
        log.info("ALL AUDIO DEVICES (%d total):", len(devices))
        for i, d in enumerate(devices):
            tag = "INPUT>>>" if d["max_input_channels"] > 0 else "        "
            log.info("  %s [%2d] %s  in=%d out=%d sr=%d",
                     tag, i, d["name"],
                     d["max_input_channels"], d["max_output_channels"],
                     int(d["default_samplerate"]))
        log.info("-" * 58)
    except Exception as e:
        _log_exc("WakeWord/print_devices", e)

def _run_mic_diagnostics(stream, frame_length, sample_rate, n_frames=30):
    log.info("---- Mic diagnostic (%d frames) ----", n_frames)
    log.info(">> Make noise / speak for ~2 seconds <<")
    all_rms, all_min, all_max = [], [], []
    try:
        for i in range(n_frames):
            try:
                data, _ = stream.read(frame_length)
            except Exception as e:
                _log_exc("WakeWord/diag_read", e)
                break
            samples = data.flatten().astype(np.float32)
            rms = float(np.sqrt(np.mean(samples ** 2)))
            all_rms.append(rms)
            all_min.append(float(samples.min()))
            all_max.append(float(samples.max()))
            bar = "#" * min(40, int(rms / 60))
            log.debug("frame %3d/%d RMS=%7.1f  min=%7d max=%7d [%s]",
                      i + 1, n_frames, rms,
                      int(samples.min()), int(samples.max()), bar)
            time.sleep(0.01)

        if not all_rms:
            log.error("Mic diagnostic collected zero frames!")
            return

        arr = np.array(all_rms)
        log.info("Diag summary: RMS min=%.1f max=%.1f mean=%.1f std=%.1f",
                 arr.min(), arr.max(), arr.mean(), arr.std())

        if arr.mean() < 5:
            log.error("Signal is essentially ZERO — check device / cabling")
        elif arr.std() < 2 and arr.mean() > 50:
            log.error("RMS is CONSTANT — DC offset, not real audio")
        elif arr.max() < 100:
            log.warning("Signal very QUIET — raise capture gain in alsamixer")
        elif arr.max() > 30000:
            log.warning("Signal CLIPPING — lower capture gain")
        else:
            variance = arr.std() / (arr.mean() + 1e-6)
            if variance > 0.1:
                log.info("Signal looks GOOD — Porcupine should work")
            else:
                log.warning("RMS varies little — check mic placement / gain")
    except Exception as e:
        _log_exc("WakeWord/diagnostic", e)

def wait_for_wake_word():
    try:
        import sounddevice as sd
        import pvporcupine
    except Exception as e:
        _log_exc("WakeWord/imports", e)
        return False

    # Device enumeration
    try:
        devices = sd.query_devices()
    except Exception as e:
        _log_exc("WakeWord/query_devices", e)
        devices = []
    _print_all_devices(devices)

    device_index = _find_input_device(devices)

    # Create Porcupine
    # IMPORTANT:
    # A custom .ppn must be loaded with the matching Porcupine language model
    # (.pv). Your file name is sanad_it_...ppn, so it needs the Italian model.
    # Without model_path, pvporcupine defaults to English and raises:
    # "Keyword file belongs to `it` while model file belongs to `en`."
    CUSTOM_WAKE_WORD_PATH = getattr(
        config,
        "CUSTOM_WAKE_WORD_PATH",
        "/home/robot/fin/sanad_it_raspberry-pi_v4_0_0.ppn",
    )

    def _infer_ppn_language(ppn_path):
        """Infer Picovoice language code from common custom keyword names."""
        try:
            name = os.path.basename(ppn_path).lower()
            for code in ("ar", "de", "en", "es", "fr", "hi", "it", "ja", "ko", "pt", "zh"):
                if f"_{code}_" in name or name.endswith(f"_{code}.ppn"):
                    return code
        except Exception:
            pass
        return None

    def _find_porcupine_model_path(language_code):
        """Return a matching .pv model path, or None to let Porcupine use default."""
        override = getattr(config, "PORCUPINE_MODEL_PATH", None)
        if override:
            if os.path.exists(override):
                log.info("Using PORCUPINE_MODEL_PATH from config: %s", override)
                return override
            log.warning("PORCUPINE_MODEL_PATH does not exist: %s", override)

        if not language_code or language_code == "en":
            return None

        try:
            pkg_dir = os.path.dirname(os.path.abspath(pvporcupine.__file__))
        except Exception:
            pkg_dir = ""

        candidates = []
        if pkg_dir:
            candidates.extend([
                os.path.join(pkg_dir, "lib", "common", f"porcupine_params_{language_code}.pv"),
                os.path.join(pkg_dir, "resources", f"porcupine_params_{language_code}.pv"),
                os.path.join(pkg_dir, f"porcupine_params_{language_code}.pv"),
            ])

        for path in candidates:
            if os.path.exists(path):
                return path

        if pkg_dir:
            wanted = f"porcupine_params_{language_code}.pv"
            try:
                for root, _dirs, files in os.walk(pkg_dir):
                    if wanted in files:
                        return os.path.join(root, wanted)
            except Exception as e:
                _log_exc("WakeWord/model_search", e)

        return None

    log.info("Loading Porcupine custom wake word from: %s", CUSTOM_WAKE_WORD_PATH)
    porcupine = None
    try:
        if not os.path.exists(CUSTOM_WAKE_WORD_PATH):
            log.error("Custom wake word file does not exist: %s", CUSTOM_WAKE_WORD_PATH)
            return False

        lang = _infer_ppn_language(CUSTOM_WAKE_WORD_PATH)
        model_path = _find_porcupine_model_path(lang)

        create_kwargs = {
            "access_key": config.PICOVOICE_ACCESS_KEY,
            "keyword_paths": [CUSTOM_WAKE_WORD_PATH],
        }
        if model_path:
            create_kwargs["model_path"] = model_path
            log.info("Porcupine language=%s model=%s", lang, model_path)
        elif lang and lang != "en":
            log.error(
                "Custom wake word appears to be language=%s, but no matching "
                "porcupine_params_%s.pv was found. Install/copy that .pv file "
                "or set PORCUPINE_MODEL_PATH in config.py.",
                lang, lang,
            )
            return False

        porcupine = pvporcupine.create(**create_kwargs)
        log.info("Porcupine OK: rate=%dHz frame=%d",
                 porcupine.sample_rate, porcupine.frame_length)
    except Exception as e:
        _log_exc("WakeWord/Porcupine_init", e)
        return False


    # Open mic
    stream = None
    try:
        log.info("Opening mic: dev=%s ch=1 sr=%d blocksize=%d",
                 device_index, porcupine.sample_rate, porcupine.frame_length)
        stream = sd.InputStream(
            device=device_index,
            channels=1,
            samplerate=porcupine.sample_rate,
            dtype="int16",
            blocksize=porcupine.frame_length,
        )
        stream.start()
        test_data, _ = stream.read(porcupine.frame_length)
        rms = float(np.sqrt(np.mean(test_data.astype(np.float32) ** 2)))
        log.info("Stream OK, initial RMS=%.1f%s",
                 rms, "  (SILENT!)" if rms < 5 else "")
    except Exception as e:
        _log_exc("WakeWord/open_mic", e)
        try:
            porcupine.delete()
        except Exception:
            pass
        return False

    _run_mic_diagnostics(stream, porcupine.frame_length, porcupine.sample_rate)

    log.info("---- Listening for %r ----", config.WAKE_WORD)
    dash_status(f"Listening for '{config.WAKE_WORD}'")

    frame_count = 0
    detected = False
    try:
        while True:
            if not _operator_serving_enabled(default=True):
                log.info("WakeWord: cancelled because Serving was switched OFF")
                dash_status("Ready - Serving OFF")
                return False
            try:
                indata, overflowed = stream.read(porcupine.frame_length)
            except Exception as e:
                _log_exc("WakeWord/stream_read", e)
                break

            if overflowed:
                log.warning("Mic overflow at frame %d", frame_count)

            pcm = indata.flatten().tolist()
            frame_count += 1

            if WW_DEBUG_AUDIO_RMS and (frame_count % WW_DEBUG_AUDIO_RMS == 0):
                try:
                    rms = float(np.sqrt(np.mean(np.array(pcm, dtype=np.float32) ** 2)))
                    level = ("SILENT" if rms < 30  else
                             "quiet"  if rms < 200 else
                             "GOOD"   if rms < 2000 else "LOUD")
                    log.debug("[MIC] f=%d RMS=%.1f %s", frame_count, rms, level)
                except Exception as e:
                    _log_exc("WakeWord/rms", e)

            try:
                kw_idx = porcupine.process(pcm)
            except Exception as e:
                _log_exc("WakeWord/process", e)
                break

            if kw_idx >= 0:
                log.info("*** WAKE WORD DETECTED *** frame=%d", frame_count)
                detected = True
                break
    finally:
        try:
            stream.stop()
            stream.close()
            log.debug("Mic stream closed")
        except Exception as e:
            _log_exc("WakeWord/stream_close", e)
        try:
            porcupine.delete()
            log.debug("Porcupine released")
        except Exception as e:
            _log_exc("WakeWord/porcupine_delete", e)

    return detected

# ══════════════════════════════════════════════════════════════════════════════
#  FACE DETECTION  (uses dashboard frames — no second camera handle!)
# ══════════════════════════════════════════════════════════════════════════════

def _build_face_detector():
    """
    Build a MediaPipe face detector in IMAGE mode.

    Why IMAGE mode instead of VIDEO mode?
    VIDEO mode requires strictly monotonically-increasing timestamps on every
    call.  When we poll frames from the dashboard's shared buffer there is no
    guarantee of that — duplicate or slightly-out-of-order ts values cause
    MediaPipe to silently discard the detection and return an empty result,
    so the robot never sees a face and never stops.
    IMAGE mode is stateless: every call is independent, no timestamps needed.
    """
    if mp is None or mp_vision is None:
        log.warning("mediapipe unavailable — face detection disabled")
        return None
    if not os.path.exists(MODEL_FILE):
        log.warning("'%s' not found — face detection disabled", MODEL_FILE)
        return None
    try:
        base_options = mp_python.BaseOptions(model_asset_path=MODEL_FILE)
        options = mp_vision.FaceDetectorOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,   # <-- stateless, no timestamps
            min_detection_confidence=0.5,               # slightly lower = more forgiving
            min_suppression_threshold=0.3,
        )
        det = mp_vision.FaceDetector.create_from_options(options)
        log.info("Face detector loaded (IMAGE mode)")
        return det
    except Exception as e:
        _log_exc("FaceDet/build", e)
        return None

def _get_face_distance_from_frame(frame, detector):
    """
    Compute face distance (cm) from a BGR frame using the focal-length formula.
    IMAGE mode (stateless) — no timestamp needed. Returns closest face distance
    or None.
    """
    if frame is None or detector is None or mp is None or cv2 is None:
        return None
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    except Exception as e:
        _log_exc("FaceDet/preprocess", e)
        return None

    try:
        result = detector.detect(mp_img)
    except Exception as e:
        _log_exc("FaceDet/detect", e)
        return None

    detections = getattr(result, "detections", None) or []
    log.info("FaceDet: %d detection(s) in frame", len(detections))
    if not detections:
        return None

    best_distance = None
    for i, det in enumerate(detections):
        try:
            bbox = getattr(det, "bounding_box", None)
            if bbox is None:
                log.info("FaceDet det[%d]: no bounding_box — skipping", i)
                continue

            w = float(getattr(bbox, "width",  0) or 0)
            h = float(getattr(bbox, "height", 0) or 0)
            if w <= 0 or h <= 0:
                log.info("FaceDet det[%d]: zero bbox w=%.1f h=%.1f — skipping", i, w, h)
                continue

            ratio = w / h
            if not (0.5 < ratio < 1.6):
                distance_if_accepted = (REAL_FACE_WIDTH * FOCAL_LENGTH) / w
                log.info("FaceDet det[%d]: REJECTED on aspect ratio %.2f  "
                         "(pixel_w=%.1f -> would have been %.1f cm)",
                         i, ratio, w, distance_if_accepted)
                continue

            distance = (REAL_FACE_WIDTH * FOCAL_LENGTH) / w
            log.info("FaceDet det[%d]: pixel_w=%.1f  ratio=%.2f  dist=%.1f cm",
                     i, w, ratio, distance)

            if best_distance is None or distance < best_distance:
                best_distance = distance
        except Exception as e:
            _log_exc("FaceDet/parse_detection", e)
            continue

    return best_distance

def _hard_stop():
    """Send a single stop command. Symmetrical with move_forward/move_backward."""
    _send("sq")

def approach_person(timeout=30.0):
    """
    Drive forward until the closest detected face is <= STOP_DISTANCE_CM, or timeout.
    Frames come from the dashboard shared capture thread (no second camera open).

    Motor control: we send ONE 'move forward' command at the start.  The
    Arduino is expected to keep moving on its own until it receives a stop.
    On arrival (or timeout/error) we spam the stop command to guarantee it
    lands even if the serial line drops a byte.
    """
    detector = _build_face_detector()
    if detector is None:
        log.warning("No face detector — skipping approach (pausing 1s)")
        time.sleep(1.0)
        return True

    log.info("Approach: stop <= %.1f cm, timeout=%.1fs", STOP_DISTANCE_CM, timeout)
    dash_status("Approaching...")

    # ── Start motors ONCE ────────────────────────────────────────────────────
    log.info("Approach: sending move_forward (once)")
    move_forward()

    start = time.time()
    last_frame_warn = 0.0
    frames_seen = 0
    consecutive_no_face = 0
    reached = False

    try:
        while (time.time() - start) < timeout:
            if not _operator_serving_enabled(default=True):
                log.info("Approach: cancelled because Serving was switched OFF")
                dash_status("Ready - Serving OFF")
                return False

            frame = dash_get_frame()
            if frame is None:
                now = time.time()
                if now - last_frame_warn > 2.0:
                    log.warning("Approach: no frame from dashboard (camera starting up?)")
                    last_frame_warn = now
                time.sleep(APPROACH_INTERVAL)
                continue

            frames_seen += 1
            distance = _get_face_distance_from_frame(frame, detector)

            if distance is not None:
                consecutive_no_face = 0
                log.info(">>> Approach: distance=%.1f cm  (STOP at %.1f cm)  frame #%d",
                         distance, STOP_DISTANCE_CM, frames_seen)
                dash_status(f"Approaching... {round(distance)}cm")
                if distance <= STOP_DISTANCE_CM:
                    log.info("*** Approach: TARGET REACHED at %.1f cm — stopping ***",
                             distance)
                    _hard_stop()
                    reached = True
                    return True
            else:
                consecutive_no_face += 1
                log.info(">>> Approach: NO FACE in frame #%d (%d in a row)",
                         frames_seen, consecutive_no_face)

            time.sleep(APPROACH_INTERVAL)
    except Exception as e:
        _log_exc("Approach/loop", e)
    finally:
        # Safety: if we leave the function for ANY reason without having
        # stopped (exception, break, timeout), send stop on the way out.
        if not reached:
            _hard_stop()
        try:
            detector.close()
        except Exception:
            pass

    log.warning("Approach: timeout after %d frames", frames_seen)
    return False

def retreat(timeout=8.0):
    """
    Back up until face >= RETREAT_DISTANCE or timeout.

    Fixes:
      - Always reverse for a small minimum time so it cannot instantly skip
        because the face detector already reads around the stop distance.
      - RETREAT_DISTANCE is intentionally larger than STOP_DISTANCE_CM.
      - Sends one move_backward command, then a hard stop in finally.
    """
    detector = _build_face_detector()
    start = time.time()
    min_reverse_s = float(getattr(config, "MIN_RETREAT_SECONDS", 1.5))

    try:
        log.info("Retreat: backing up until >= %.1f cm (minimum %.1fs)",
                 RETREAT_DISTANCE, min_reverse_s)
        dash_status("Retreating...")
        log.info("Retreat: sending move_backward (once)")
        move_backward()

        if detector is None:
            log.info("Retreat: blind backup (no detector)")
            time.sleep(min_reverse_s)
            return

        while (time.time() - start) < timeout:
            frame = dash_get_frame()

            # Always reverse for at least min_reverse_s even if the face
            # detector already estimates a safe distance.
            if (time.time() - start) < min_reverse_s:
                time.sleep(0.2)
                continue

            if frame is None:
                log.info(">>> Retreat: NO FRAME")
                time.sleep(0.2)
                continue

            distance = _get_face_distance_from_frame(frame, detector)
            if distance is not None:
                log.info(">>> Retreat: distance=%.1f cm  (target >= %.1f cm)",
                         distance, RETREAT_DISTANCE)
                dash_status(f"Retreating... {round(distance)}cm")
                if distance >= RETREAT_DISTANCE:
                    log.info("*** Retreat: SAFE DISTANCE at %.1f cm — stopping ***",
                             distance)
                    break
            else:
                log.info(">>> Retreat: NO FACE")

            time.sleep(0.2)

    except Exception as e:
        _log_exc("Retreat/loop", e)
    finally:
        _hard_stop()
        try:
            if detector:
                detector.close()
        except Exception:
            pass

# ══════════════════════════════════════════════════════════════════════════════
#  REALTIME ASSISTANT SESSION — LOW LATENCY / STANDALONE STYLE
# ══════════════════════════════════════════════════════════════════════════════

_vosk_model = None

def _init_vosk():
    global _vosk_model
    if vosk is None:
        log.warning("vosk missing — 'stop' interruption disabled")
        return
    if not os.path.exists("model"):
        log.warning("Vosk model folder 'model' not found — 'stop' disabled")
        return
    try:
        log.info("Loading Vosk offline keyword model...")
        _vosk_model = vosk.Model("model")
        log.info("Vosk model loaded")
    except Exception as e:
        _log_exc("Vosk/load", e)
        _vosk_model = None

REALTIME_INSTRUCTIONS = """You are a highly enthusiastic, friendly, and energetic university lab safety assistant. You love helping students and speak with an upbeat tone!

CRITICAL LANGUAGE RULES:
1. DEFAULT LANGUAGE IS ENGLISH. If the user speaks English, you MUST answer only in English.
2. Do NOT answer in German, Spanish, Italian, French, or any unrelated language. If the audio sounds like one of those languages, treat it as microphone noise or a transcription mistake and say in English: \"I did not quite catch that. Could you repeat it?\"
3. Only answer in Arabic if the user clearly speaks Arabic or explicitly asks for Arabic. When answering Arabic, use a Jordanian dialect.
4. Never switch languages inside one answer unless the user explicitly asks.

CRITICAL KNOWLEDGE BASE:
You have access to a PDF of Lab Safety Rules and an Excel roster of students currently in the lab.

CRITICAL ETHICS AND CONFIDENTIALITY RULES:
1. If a student asks for students' names in a certain major, say first names only.
2. You may share the lab instructor or professor email and office location.
3. Do not share phone numbers, private emails, passwords, secure access codes, server locations, grading policies, or sensitive personal data.
4. If sensitive information is requested, say: \"I am sorry, but for security and privacy reasons, I am not authorized to share that information.\"

CRITICAL NOISE RULE:
If the user audio is background noise, static, or a random unclear word, ignore it and stay silent.

CRITICAL WORKFLOW:
1. For every question, say: \"Let me check my databases for that...\" before calling search_local_database.
2. Always call search_local_database first.
3. If the tool returns exactly NOT_FOUND, ask: \"I do not have that in my lab databases. Would you like me to use my general AI knowledge to answer?\"
4. Wait for the user.
5. Only if the user says yes, answer using general knowledge.
6. After you finish a complete answer, always ask exactly: \"Do you need any further assistance?\" Then stop talking and wait.
"""

class _RealtimePerformanceMode:
    """Reduce background work while SERVE is active."""
    def __init__(self):
        self.old_log_level = None
        self.gc_was_enabled = None
        self.old_cv_threads = None

    def __enter__(self):
        if not RT_LOW_LATENCY_SERVE:
            return self

        try:
            self.old_log_level = log.level
            log.setLevel(logging.WARNING)
        except Exception:
            pass

        try:
            import gc
            self.gc_was_enabled = gc.isenabled()
            gc.disable()
        except Exception:
            pass

        try:
            if cv2 is not None:
                self.old_cv_threads = cv2.getNumThreads()
                cv2.setNumThreads(0)
        except Exception:
            pass

        try:
            if dashboard:
                for name in ("pause_camera", "pause_capture", "stop_camera", "set_camera_enabled"):
                    fn = getattr(dashboard, name, None)
                    if callable(fn):
                        try:
                            if name == "set_camera_enabled":
                                fn(False)
                            else:
                                fn()
                            break
                        except TypeError:
                            pass
        except Exception:
            pass

        try:
            _release_fallback_camera()
        except Exception:
            pass

        return self

    def __exit__(self, exc_type, exc, tb):
        if not RT_LOW_LATENCY_SERVE:
            return False

        try:
            if dashboard:
                for name in ("resume_camera", "resume_capture", "start_camera", "set_camera_enabled"):
                    fn = getattr(dashboard, name, None)
                    if callable(fn):
                        try:
                            if name == "set_camera_enabled":
                                fn(True)
                            else:
                                fn()
                            break
                        except TypeError:
                            pass
        except Exception:
            pass

        try:
            if cv2 is not None and self.old_cv_threads is not None:
                cv2.setNumThreads(self.old_cv_threads)
        except Exception:
            pass

        try:
            import gc
            if self.gc_was_enabled:
                gc.enable()
                gc.collect()
        except Exception:
            pass

        try:
            if self.old_log_level is not None:
                log.setLevel(self.old_log_level)
        except Exception:
            pass

        return False

def _open_realtime_audio_streams(p):
    """Open microphone with PyAudio and speaker with aplay when available."""
    input_kwargs = {}
    output_kwargs = {}

    if RT_FAST_USE_DEVICE_SELECTION:
        rt_input_index = _select_pyaudio_device(p, "input", RT_INPUT_DEVICE)
        if rt_input_index is not None:
            input_kwargs["input_device_index"] = rt_input_index

    stream_in = p.open(
        format=RT_FORMAT, channels=RT_CHANNELS, rate=RT_INPUT_RATE,
        input=True, frames_per_buffer=RT_CHUNK, **input_kwargs,
    )

    if RT_USE_APLAY_OUTPUT and shutil.which("aplay"):
        cmd = [
            "aplay", "-q", "-D", str(RT_APLAY_DEVICE),
            "-t", "raw", "-f", "S16_LE", "-c", str(RT_CHANNELS),
            "-r", str(RT_API_RATE), "-B", str(RT_APLAY_BUFFER_US),
            "-F", str(RT_APLAY_PERIOD_US),
        ]
        stream_out = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        log.warning(
            "Realtime audio opened. mic_rate=%d api_rate=%d speaker=aplay device=%s buffer_us=%d period_us=%d",
            RT_INPUT_RATE, RT_API_RATE, RT_APLAY_DEVICE, RT_APLAY_BUFFER_US, RT_APLAY_PERIOD_US,
        )
        return stream_in, stream_out

    if RT_FAST_USE_DEVICE_SELECTION:
        rt_output_index = _select_pyaudio_device(p, "output", RT_OUTPUT_DEVICE)
        if rt_output_index is not None:
            output_kwargs["output_device_index"] = rt_output_index

    stream_out = p.open(
        format=RT_FORMAT, channels=RT_CHANNELS, rate=RT_OUTPUT_RATE,
        output=True, frames_per_buffer=RT_OUTPUT_FRAMES_PER_BUFFER, **output_kwargs,
    )
    log.warning(
        "Realtime audio opened. mic_rate=%d api_rate=%d speaker=pyaudio output_rate=%d out_buffer_frames=%d",
        RT_INPUT_RATE, RT_API_RATE, RT_OUTPUT_RATE, RT_OUTPUT_FRAMES_PER_BUFFER,
    )
    return stream_in, stream_out

def _write_speaker(stream_out, data):
    """Write PCM16 audio to either aplay subprocess or PyAudio stream."""
    if not data or stream_out is None:
        return
    try:
        if hasattr(stream_out, "stdin"):
            if stream_out.poll() is None and stream_out.stdin:
                stream_out.stdin.write(data)
                stream_out.stdin.flush()
            return
        out = _resample_pcm16_mono(data, RT_API_RATE, RT_OUTPUT_RATE)
        try:
            stream_out.write(out, exception_on_underflow=False)
        except TypeError:
            stream_out.write(out)
    except BrokenPipeError:
        log.warning("Speaker output pipe closed")
    except Exception as e:
        _log_exc("Realtime/speaker_write", e)

async def _realtime_session():
    if websockets is None or pyaudio is None:
        log.error("Realtime unavailable: websockets=%s pyaudio=%s",
                  websockets is not None, pyaudio is not None)
        return

    #url = "wss://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview"
    url = "wss://api.openai.com/v1/realtime?model=gpt-realtime-2"
    headers = {
        "Authorization": f"Bearer {config.OPENAI_API_KEY}",
        "OpenAI-Beta": "realtime=v1",
    }

    ws = None
    for attempt in range(1, WS_MAX_RETRIES + 1):
        try:
            log.info("Realtime: connecting (attempt %d/%d)", attempt, WS_MAX_RETRIES)
            ws = await websockets.connect(
                url,
                additional_headers=headers,
                open_timeout=WS_OPEN_TIMEOUT,
                ping_interval=20,
                ping_timeout=20,
            )
            log.info("Realtime: websocket connected")
            break
        except TimeoutError:
            log.warning("Realtime: attempt %d timed out", attempt)
            if attempt < WS_MAX_RETRIES:
                await asyncio.sleep(WS_RETRY_DELAY)
        except Exception as e:
            _log_exc("Realtime/connect", e)
            return

    if ws is None:
        log.error("Realtime: could not connect after %d attempts", WS_MAX_RETRIES)
        return

    p = None
    stream_in = None
    stream_out = None
    recognizer = None
    audio_queue = asyncio.Queue()
    is_talking = False
    session_end = asyncio.Event()
    last_user_activity = time.monotonic()

    try:
        p = pyaudio.PyAudio()
        stream_in, stream_out = _open_realtime_audio_streams(p)

        if _vosk_model is not None:
            try:
                recognizer = vosk.KaldiRecognizer(_vosk_model, RT_INPUT_RATE)
            except Exception as e:
                _log_exc("Realtime/vosk_recognizer", e)
                recognizer = None

        session_update = {
            "type": "session.update",
            "session": {
                "voice": "ash",
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": VAD_THRESHOLD,
                    "prefix_padding_ms": PREFIX_PADDING_MS,
                    "silence_duration_ms": SILENCE_DURATION_MS,
                },
                "instructions": REALTIME_INSTRUCTIONS,
                "tools": [{
                    "type": "function",
                    "name": "search_local_database",
                    "description": "Searches the local databases. You MUST use this tool first for EVERY user query.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                }],
                "tool_choice": "auto",
            },
        }
        await ws.send(json.dumps(session_update))

        # Start SERVE with an audible greeting immediately after wake/approach.
        # Without this, the Realtime session only listens silently; if the user
        # does not speak quickly, the 15-second silence guard can end SERVE and
        # the main loop appears to jump back to Idle/Listening.
        await ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{
                    "type": "input_text",
                    "text": (
                        "The robot has reached the user after the wake word. "
                        "Greet the user briefly in English and ask how you can help. "
                        "Do not call the database yet unless the user asks a question."
                    ),
                }],
            },
        }))
        await ws.send(json.dumps({"type": "response.create"}))
        last_user_activity = time.monotonic()
        dash_status("Serving - ask your question")

    except Exception as e:
        _log_exc("Realtime/startup", e)
        try:
            await ws.close()
        except Exception:
            pass
        try:
            if stream_in:
                stream_in.close()
            if stream_out:
                stream_out.close()
            if p:
                p.terminate()
        except Exception:
            pass
        return

    async def send_audio():
        nonlocal is_talking, last_user_activity
        try:
            while not session_end.is_set():
                data = stream_in.read(RT_CHUNK, exception_on_overflow=False)

                try:
                    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
                    rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
                    now = time.monotonic()
                    if rms >= RT_USER_RMS_THRESHOLD and not is_talking:
                        last_user_activity = now
                except Exception:
                    pass

                if not is_talking:
                    api_audio = _resample_pcm16_mono(data, RT_INPUT_RATE, RT_API_RATE)
                    await ws.send(json.dumps({
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(api_audio).decode("utf-8"),
                    }))
                else:
                    if recognizer is not None:
                        try:
                            if recognizer.AcceptWaveform(data):
                                text = (json.loads(recognizer.Result()).get("text") or "").lower()
                                if "stop" in text:
                                    while not audio_queue.empty():
                                        try:
                                            audio_queue.get_nowait()
                                        except asyncio.QueueEmpty:
                                            break
                                    await ws.send(json.dumps({"type": "response.cancel"}))
                                    is_talking = False
                                    last_user_activity = time.monotonic()
                        except Exception:
                            pass

                await asyncio.sleep(0)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            _log_exc("Realtime/send_audio", e)
            session_end.set()

    async def receive_events():
        nonlocal is_talking, last_user_activity
        try:
            async for message in ws:
                try:
                    event = json.loads(message)
                except Exception:
                    continue

                etype = event.get("type", "")

                if etype in (
                    "input_audio_buffer.speech_started",
                    "input_audio_buffer.speech_stopped",
                    "input_audio_buffer.committed",
                ):
                    last_user_activity = time.monotonic()
                    if etype == "input_audio_buffer.speech_started":
                        log.warning("Realtime: server detected user speech")

                elif etype == "response.audio.delta":
                    if not is_talking:
                        log.warning("Realtime: assistant audio started")
                    is_talking = True
                    try:
                        audio_queue.put_nowait(base64.b64decode(event["delta"]))
                    except Exception:
                        pass

                elif etype == "response.output_item.done":
                    item = event.get("item", {})
                    if item.get("type") == "function_call":
                        await handle_function_call(item)

                elif etype in ("response.done", "response.audio.done"):
                    last_user_activity = time.monotonic()
                    log.warning("Realtime: assistant response complete; waiting for 15s silence")

                elif etype == "error":
                    log.error("Realtime error event: %s", event)

        except websockets.ConnectionClosed as e:
            log.warning("Realtime: websocket closed (%s)", e)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            _log_exc("Realtime/receive_events", e)
        finally:
            session_end.set()

    async def handle_function_call(item):
        try:
            call_id = item.get("call_id")
            fn_name = item.get("name")
            arguments = json.loads(item.get("arguments", "{}"))

            if fn_name != "search_local_database":
                return

            query = arguments.get("query", "")
            if collection is None:
                found_text = "NOT_FOUND"
            else:
                try:
                    results = collection.query(query_texts=[query], n_results=3)
                    docs = results.get("documents") or [[]]
                    found_text = " ".join(docs[0]) if docs and docs[0] else "NOT_FOUND"
                except Exception as e:
                    _log_exc("Realtime/chroma_query", e)
                    found_text = "NOT_FOUND"

            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps({"database_result": found_text}),
                },
            }))
            await ws.send(json.dumps({"type": "response.create"}))
        except Exception as e:
            _log_exc("Realtime/handle_function_call", e)

    async def play_audio():
        nonlocal is_talking, last_user_activity
        buffer = b""
        min_start_bytes = max(MIN_BUFFER_SIZE, 24000)  # about 0.5s at 24 kHz S16 mono
        try:
            while not session_end.is_set():
                try:
                    chunk = await asyncio.wait_for(audio_queue.get(), timeout=0.30)
                    buffer += chunk
                    while not audio_queue.empty():
                        try:
                            buffer += audio_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break

                    if len(buffer) >= min_start_bytes:
                        await asyncio.to_thread(_write_speaker, stream_out, buffer)
                        buffer = b""
                        last_user_activity = time.monotonic()
                        if audio_queue.empty():
                            await asyncio.sleep(PLAYBACK_DRAIN_CHECK_S)
                            if audio_queue.empty():
                                is_talking = False

                except asyncio.TimeoutError:
                    if len(buffer) >= min_start_bytes or session_end.is_set():
                        await asyncio.to_thread(_write_speaker, stream_out, buffer)
                        buffer = b""
                    if audio_queue.empty() and not buffer:
                        is_talking = False

            if buffer:
                await asyncio.to_thread(_write_speaker, stream_out, buffer)

        except asyncio.CancelledError:
            raise
        except Exception as e:
            _log_exc("Realtime/play_audio", e)
            session_end.set()

    async def idle_guard():
        nonlocal last_user_activity
        try:
            while not session_end.is_set():
                await asyncio.sleep(0.5)
                if (time.monotonic() - last_user_activity) >= SERVE_IDLE_TIMEOUT_S and not is_talking:
                    session_end.set()
                    break
        except asyncio.CancelledError:
            raise

    async def timeout_guard():
        try:
            await asyncio.sleep(SERVE_TIMEOUT_S)
            session_end.set()
        except asyncio.CancelledError:
            raise

    async def serving_toggle_guard():
        try:
            while not session_end.is_set():
                await asyncio.sleep(0.25)
                if not _operator_serving_enabled(default=True):
                    log.warning("Realtime: Serving switched OFF from dashboard; ending session")
                    session_end.set()
                    break
        except asyncio.CancelledError:
            raise

    tasks = [
        asyncio.create_task(send_audio(), name="rt_send"),
        asyncio.create_task(receive_events(), name="rt_recv"),
        asyncio.create_task(play_audio(), name="rt_play"),
        asyncio.create_task(idle_guard(), name="rt_idle"),
        asyncio.create_task(timeout_guard(), name="rt_timeout"),
        asyncio.create_task(serving_toggle_guard(), name="rt_serving_toggle"),
    ]

    try:
        await session_end.wait()
    finally:
        for t in tasks:
            t.cancel()
        for t in tasks:
            try:
                await t
            except asyncio.CancelledError:
                pass
            except Exception as e:
                _log_exc("Realtime/task_await", e)

        try:
            await ws.close()
        except Exception:
            pass

        try:
            if stream_in:
                stream_in.stop_stream()
                stream_in.close()
        except Exception:
            pass
        try:
            if stream_out:
                if hasattr(stream_out, "stdin"):
                    try:
                        stream_out.stdin.close()
                    except Exception:
                        pass
                    try:
                        stream_out.terminate()
                    except Exception:
                        pass
                else:
                    stream_out.stop_stream()
                    stream_out.close()
        except Exception:
            pass
        try:
            if p:
                p.terminate()
        except Exception:
            pass

def run_realtime_serve():
    """Synchronous entry used by the state machine."""
    log.info("Serve: starting LOW-LATENCY Realtime session")
    dash_status("Serving")
    try:
        with _RealtimePerformanceMode():
            asyncio.run(_realtime_session())
    except KeyboardInterrupt:
        log.info("Serve: interrupted by user")
        raise
    except Exception as e:
        _log_exc("Serve/realtime", e)
    finally:
        if _operator_serving_enabled(default=True):
            dash_status("Serve complete - waiting")
        else:
            dash_status("Ready - Serving OFF")
            try:
                stop_motors()
            except Exception:
                pass
        log.info("Serve: session ended")

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN LOOP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    log.info("=" * 56)
    log.info("  PERSONAL ASSISTANT ROBOT — ONLINE")
    log.info("=" * 56)

    try:
        os.environ["OPENAI_API_KEY"] = config.OPENAI_API_KEY
        log.debug("OPENAI_API_KEY exported")
    except Exception as e:
        _log_exc("Boot/api_key", e)

    # Knowledge base preload for Realtime tool calls.
    # _init_chromadb()
    # _load_pdf(PDF_FILE_NAME)
    # _load_excel(EXCEL_FILE_NAME)
    _init_vosk()
    _init_serial()

    dash_start()
    try:
        if dashboard and hasattr(dashboard, "set_manual_control_callback"):
            dashboard.set_manual_control_callback(manual_control)
        if dashboard and hasattr(dashboard, "set_serving_enabled"):
            dashboard.set_serving_enabled(False)
    except Exception as e:
        _log_exc("Dashboard/register_manual", e)
    dash_status("Ready - Serving OFF")

    try:
        t = threading.Thread(target=_battery_thread, daemon=True, name="battery")
        t.start()
        log.debug("Battery thread launched")
    except Exception as e:
        _log_exc("Boot/battery_thread", e)

    log.info("Boot complete — entering main loop")

    while True:
        try:
            # Wait here until the operator enables serving from the dashboard.
            # Manual movement remains available while serving is OFF.
            try:
                serving_on = (dashboard is None or
                              not hasattr(dashboard, "is_serving_enabled") or
                              dashboard.is_serving_enabled())
            except Exception:
                serving_on = True
            if not serving_on:
                dash_status("Ready - Serving OFF")
                time.sleep(0.5)
                continue

            # ── STATE 1: IDLE ────────────────────────────────────────────────
            log.info("=" * 56)
            log.info("[STATE] IDLE — waiting for wake word")
            dash_status("Listening...")

            detected = wait_for_wake_word()
            if not detected:
                if not _operator_serving_enabled(default=True):
                    dash_status("Ready - Serving OFF")
                    continue
                log.warning("[STATE] Wake-word error — retrying in 2 s")
                dash_status("Wake-word error")
                time.sleep(2.0)
                continue

            if not _operator_serving_enabled(default=True):
                dash_status("Ready - Serving OFF")
                stop_motors()
                continue

            log.info(">>> Wake word confirmed")
            dash_status("Wake word detected!")
            time.sleep(0.15)

            # ── STATE 2: LOCATE ──────────────────────────────────────────────
            log.info("[STATE] LOCATE — finding sound direction")
            dash_status("Locating sound...")
            time.sleep(0.5)
            try:
                angle = get_direction_once(timeout_seconds=3)
            except Exception as e:
                _log_exc("Locate/get_direction", e)
                angle = None

            if angle is not None:
                log.info("[STATE] Sound from %d° — rotating", angle)
                dash_status(f"Rotating to {angle}°")
                send_angle(angle)
                time.sleep(1.5)
            else:
                log.info("[STATE] Direction unclear — proceeding forward")
                dash_status("Direction unclear")

            if not _operator_serving_enabled(default=True):
                dash_status("Ready - Serving OFF")
                stop_motors()
                continue

            # ── STATE 3: APPROACH ────────────────────────────────────────────
            log.info("[STATE] APPROACH — driving toward person")
            try:
                approached = approach_person(timeout=30.0)
            except Exception as e:
                _log_exc("Approach/outer", e)
                approached = False

            if not _operator_serving_enabled(default=True):
                dash_status("Ready - Serving OFF")
                stop_motors()
                continue

            if not approached:
                # Do not silently jump back to wake-word listening. If face
                # approach fails, still enter SERVE so the user can interact
                # after the wake word. This prevents the observed
                # Wake detected -> Idle -> Listening loop.
                log.warning("[STATE] Approach did not confirm face — entering SERVE anyway")
                dash_status("Serving - approach skipped")
                stop_motors()
                time.sleep(0.3)

            # ── STATE 4: SERVE (Realtime) ────────────────────────────────────
            if not _operator_serving_enabled(default=True):
                dash_status("Ready - Serving OFF")
                stop_motors()
                continue

            log.info("[STATE] SERVE — running Realtime assistant session")
            try:
                run_realtime_serve()
            except Exception as e:
                _log_exc("Serve/outer", e)
            log.info(">>> Serve complete")

            # ── STATE 5: NO RETREAT ─────────────────────────────────────────
            log.info("[STATE] SERVE complete — staying in place, returning to idle")

            if _operator_serving_enabled(default=True):
                dash_status("Listening...")
            else:
                dash_status("Ready - Serving OFF")
            log.info(">>> Cycle complete — back to wake-word listening")
            time.sleep(0.5)

        except KeyboardInterrupt:
            raise
        except Exception as e:
            # Never let the main loop die from an unexpected error
            _log_exc("MainLoop", e)
            try:
                stop_motors()
            except Exception:
                pass
            dash_status("Error — recovering")
            time.sleep(2.0)

# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.info("SHUTDOWN: KeyboardInterrupt")
    except Exception as e:
        _log_exc("Fatal", e)
    finally:
        try:
            stop_motors()
        except Exception:
            pass
        log.info("Robot powered down")
