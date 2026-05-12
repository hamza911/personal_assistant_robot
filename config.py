# config.py
RT_USE_APLAY_OUTPUT = True
RT_APLAY_DEVICE = "default"
RT_APLAY_BUFFER_US = 700000
RT_APLAY_PERIOD_US = 100000

RT_OUTPUT_DEVICE = "plughw"
MIN_PLAYBACK_CHUNKS = 32
RT_OUTPUT_FRAMES_PER_BUFFER = 16384
PLAYBACK_DRAIN_CHECK_S = 0.08

WW_INPUT_DEVICE = "seeed"
RT_INPUT_DEVICE = "seeed"
RT_OUTPUT_DEVICE = "default"

RT_USER_RMS_THRESHOLD = 350.0

# This is your working key from the previous file
OPENAI_API_KEY = "your key"

PICOVOICE_ACCESS_KEY = "your key"
PORCUPINE_MODEL_PATH = "/home/robot/fin/porcupine_params_it.pv" #edit to your path

SERIAL_PORT = "/dev/ttyACM0"   # edit to your path arduino dev
SERIAL_BAUD = 9600

WAKE_WORD = "sanad"

SAMPLE_RATE = 16000
RECORD_SECONDS = 5
AUDIO_FILE = "input.wav"
