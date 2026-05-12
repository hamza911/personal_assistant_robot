import pvporcupine
import sounddevice as sd
import numpy as np
from config import WAKE_WORD, PICOVOICE_ACCESS_KEY

def wait_for_wake_once():
    """
    Listens for the wake word. Returns True immediately when heard.
    """
    porcupine = None
    stream = None
    
    try:
        porcupine = pvporcupine.create(
            access_key=PICOVOICE_ACCESS_KEY,
            keywords=[WAKE_WORD]
        )

        with sd.InputStream(
            channels=1,
            samplerate=porcupine.sample_rate,
            dtype='int16',
            blocksize=porcupine.frame_length
        ) as stream:
            
            print(f"Waiting for '{WAKE_WORD}'...")
            
            while True:
                indata, overflowed = stream.read(porcupine.frame_length)
                pcm = indata.flatten().tolist()
                keyword_index = porcupine.process(pcm)
                
                if keyword_index >= 0:
                    return True # EXIT function and go back to main

    except Exception as e:
        print(f"Wake Word Error: {e}")
        return False
        
    finally:
        # Cleanup is crucial to free the microphone for the next script
        if porcupine: porcupine.delete()
