import pyaudio
import numpy as np
import time
import os
import sys

# --- CONFIG ---
RESPEAKER_RATE = 16000
RESPEAKER_CHANNELS = 4
RESPEAKER_WIDTH = 2
CHUNK = 4096 

# Fixed threshold for fast reaction (skip calibration)
FIXED_THRESHOLD = 500  # Adjust if robot is deaf or too sensitive

actual_angles = np.array([0, 45, 90, 135, 180, 225, 270, 315])
printed_angles = np.array([6, 41, 80, 110, 168, 235, 284, 320])
m, b = np.polyfit(printed_angles, actual_angles, 1)

def calibrate_angle_linear(printed_angle):
    return m * printed_angle + b

def ignore_stderr():
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        old_stderr = os.dup(2)
        sys.stderr.flush()
        os.dup2(devnull, 2)
        os.close(devnull)
        return old_stderr
    except Exception:
        return None

def gcc_phat(sig, refsig, fs=1, max_tau=None, interp=16):
    n = sig.shape[0] + refsig.shape[0]
    n = 1 << (n - 1).bit_length()
    sig_fft = np.fft.rfft(sig, n=n)
    refsig_fft = np.fft.rfft(refsig, n=n)
    R = sig_fft * np.conj(refsig_fft)
    cc = np.fft.irfft(R / np.abs(R), n=(interp * n))
    max_shift = int(interp * n / 2)
    if max_tau:
        max_shift = np.minimum(int(interp * fs * max_tau), max_shift)
    cc = np.concatenate((cc[-max_shift:], cc[:max_shift+1]))
    shift = np.argmax(np.abs(cc)) - max_shift
    return shift / float(interp * fs)

def get_direction_once(timeout_seconds=3):
    """
    Listens for 'timeout_seconds'. If a loud sound is heard, returns the angle.
    """
    original_stderr = ignore_stderr()
    p = pyaudio.PyAudio()
    
    device_index = None
    for i in range(p.get_device_count()):
        dev = p.get_device_info_by_index(i)
        if "seeed" in dev['name'].lower():
            device_index = i
            break
            
    if original_stderr is not None:
        os.dup2(original_stderr, 2)
        os.close(original_stderr)

    if device_index is None:
        print("ReSpeaker not found")
        return None

    stream = p.open(
        rate=RESPEAKER_RATE,
        format=p.get_format_from_width(RESPEAKER_WIDTH),
        channels=RESPEAKER_CHANNELS,
        input=True,
        input_device_index=device_index,
        frames_per_buffer=CHUNK
    )

    start_time = time.time()
    detected_angle = None
    
    # Listen for the specified duration
    while (time.time() - start_time) < timeout_seconds:
        try:
            data = stream.read(CHUNK, exception_on_overflow=False)
            data_np = np.frombuffer(data, dtype=np.int16).reshape(-1, 4).astype(np.float64)
            current_rms = np.sqrt(np.mean(data_np**2))

            if current_rms > FIXED_THRESHOLD:
                # Sound detected! Calculate angle
                tau_x = gcc_phat(data_np[:, 0], data_np[:, 2], fs=RESPEAKER_RATE)
                tau_y = gcc_phat(data_np[:, 1], data_np[:, 3], fs=RESPEAKER_RATE)
                angle_rad = np.arctan2(tau_y, tau_x) 
                angle_deg = angle_rad * 180 / np.pi
                if angle_deg < 0: angle_deg += 360
                
                detected_angle = int(calibrate_angle_linear(angle_deg))
                break # Found it! Stop listening
        except:
            pass

    stream.stop_stream()
    stream.close()
    p.terminate()
    
    return detected_angle
