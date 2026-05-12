"""
ft.py  —  Assistant cycle for Personal Assistant Robot
=======================================================
Fixes vs original
------------------
1. pygame REMOVED entirely — it conflicts with sounddevice/ALSA on Pi.
   TTS playback now uses sounddevice (same lib as mic recording) so there
   is only ONE audio library managing the ALSA device throughout.

2. Audio device is never held open between calls. wake_word4.py closes its
   InputStream before returning True, then ft.py opens the mic/speaker
   only when it actually needs them, and closes immediately after.

3. MP3 is decoded to raw PCM via pydub before playback so sounddevice can
   play it without needing pygame or any extra audio server.

4. All blocking calls are wrapped in try/finally to guarantee cleanup even
   if an exception occurs mid-cycle.

Dependencies
------------
   pip install sounddevice scipy pydub openai
   sudo apt-get install ffmpeg          # pydub needs this to decode mp3
"""

import sounddevice as sd
from scipy.io.wavfile import write as wav_write
import numpy as np
import os, time
import config
from API_Connect import API_Connect

# ── Config ────────────────────────────────────────────────────────────────────
RECORD_SECONDS = 5
SAMPLE_RATE    = 44100
WAV_FILE       = "/tmp/recording.wav"
TTS_FILE       = "/tmp/robot_reply.mp3"

# ── Brain (OpenAI) ────────────────────────────────────────────────────────────
os.environ["OPENAI_API_KEY"] = config.OPENAI_API_KEY
brain = API_Connect()

# ── Audio helpers ─────────────────────────────────────────────────────────────

def _decode_mp3_to_pcm(path):
    """
    Decode an MP3 file to a numpy float32 array using pydub + ffmpeg.
    Returns (samples_float32, sample_rate).
    Falls back to None if pydub is unavailable.
    """
    try:
        from pydub import AudioSegment
        seg = AudioSegment.from_mp3(path)
        seg = seg.set_channels(1)                 # mono
        sr  = seg.frame_rate
        samples = np.array(seg.get_array_of_samples(), dtype=np.int16)
        samples_f32 = samples.astype(np.float32) / 32768.0
        return samples_f32, sr
    except Exception as e:
        print(f"[Audio] pydub decode failed: {e}")
        return None, None


def speak(text):
    """Generate TTS via OpenAI and play through speaker using sounddevice."""
    print(f"[Robot] {text}")
    try:
        # 1. Generate TTS file
        response = brain.client.audio.speech.create(
            model="tts-1",
            voice="onyx",
            input=text
        )
        if os.path.exists(TTS_FILE):
            os.remove(TTS_FILE)
        response.stream_to_file(TTS_FILE)

        # 2. Decode MP3 → PCM
        samples, sr = _decode_mp3_to_pcm(TTS_FILE)
        if samples is None:
            print("[Audio] Cannot play TTS — pydub/ffmpeg not available.")
            print("[Hint]  sudo apt-get install ffmpeg && pip install pydub")
            return

        # 3. Play via sounddevice (blocking until done)
        sd.play(samples, samplerate=sr)
        sd.wait()

    except Exception as e:
        print(f"[TTS Error] {e}")
    finally:
        # Always clean up the temp file
        try:
            if os.path.exists(TTS_FILE):
                os.remove(TTS_FILE)
        except Exception:
            pass


def record_audio():
    """Record RECORD_SECONDS of audio from the microphone."""
    print(f"[Mic] Recording {RECORD_SECONDS}s…")
    try:
        audio = sd.rec(
            int(RECORD_SECONDS * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype='int16'
        )
        sd.wait()                              # blocks until done
        wav_write(WAV_FILE, SAMPLE_RATE, audio)
        return WAV_FILE
    except Exception as e:
        print(f"[Mic Error] {e}")
        return None


# ── Main cycle ────────────────────────────────────────────────────────────────

def run_assistant_cycle():
    """
    One full turn: acknowledge → record → transcribe → reply.
    Called from main_robot.py after wake word is detected.
    wake_word4.py MUST have fully closed its InputStream before this runs
    (it does — it returns True only after the 'with sd.InputStream' block exits).
    """

    # Acknowledge
    speak("Yes?")

    # Record user command
    wav = record_audio()
    if not wav or not os.path.exists(wav):
        speak("Sorry, I could not hear you.")
        return

    # Transcribe
    try:
        with open(wav, "rb") as f:
            transcription = brain.client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                prompt="The user speaks only English or Arabic.",
                temperature=0
            )
        user_text = transcription.text.strip()
        print(f"[Heard] {user_text}")
    except Exception as e:
        print(f"[Transcription Error] {e}")
        speak("I had trouble understanding that.")
        return
    finally:
        # Clean up WAV after transcription
        try:
            os.remove(wav)
        except Exception:
            pass

    if not user_text:
        speak("I did not catch that. Please try again.")
        return

    # Get AI reply and speak it
    try:
        reply = brain.send_chat(user_text)
        speak(reply)
    except Exception as e:
        print(f"[AI Error] {e}")
        speak("I had trouble processing that.")
