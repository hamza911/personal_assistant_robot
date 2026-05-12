import asyncio
import websockets
import json
import base64
import pyaudio
import chromadb
import PyPDF2
import os
import vosk
import pandas as pd

# --- 1. CONFIGURATION ---
OPENAI_API_KEY = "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"
PDF_FILE_NAME = "Safety_HandBook_KAIISE-1.pdf"
EXCEL_FILE_NAME = "Lab_Students.xlsx"

VAD_THRESHOLD = 0.6
PREFIX_PADDING_MS = 300
SILENCE_DURATION_MS = 800

WS_OPEN_TIMEOUT = 30
WS_MAX_RETRIES = 5
WS_RETRY_DELAY = 3

print("Loading offline 'Stop' keyword model...")
if not os.path.exists("model"):
    print("\n[ERROR]: Vosk model not found! Please download 'vosk-model-small-en-us', extract it, and name the folder 'model'.")
    exit()
vosk_model = vosk.Model("model")

# --- 2. SETUP THE LOCAL DATABASE ---
print("Initializing local database...")
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="lab_rules")

def load_pdf_to_db(pdf_path):
    if not os.path.exists(pdf_path):
        print(f"\n[WARNING]: '{pdf_path}' not found! Skipping PDF.")
        return
    print(f"Scanning '{pdf_path}' and slicing into paragraphs...")
    reader = PyPDF2.PdfReader(pdf_path)
    docs = []
    ids = []
    chunk_counter = 0
    for page in reader.pages:
        text = page.extract_text()
        if text:
            clean_text = text.replace('\n', ' ')
            chunks = [clean_text[i:i+500] for i in range(0, len(clean_text), 500)]
            for chunk in chunks:
                if len(chunk.strip()) > 20:
                    docs.append(chunk.strip())
                    ids.append(f"pdf_chunk_{chunk_counter}")
                    chunk_counter += 1
    if docs:
        collection.add(documents=docs, ids=ids)
        print(f"Success! Sliced the PDF into {len(docs)} readable chunks.")

def load_excel_to_db(excel_path):
    if not os.path.exists(excel_path):
        print(f"\n[WARNING]: '{excel_path}' not found! Skipping Excel load.")
        return
    print(f"Scanning '{excel_path}' and translating rows to text...")
    try:
        df = pd.read_excel(excel_path)
        docs = []
        ids = []
        for index, row in df.iterrows():
            row_text = ", ".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)])
            if row_text.strip():
                docs.append(row_text)
                ids.append(f"excel_row_{index}")
        if docs:
            collection.add(documents=docs, ids=ids)
            print(f"Success! Translated {len(docs)} Excel rows into AI memories.\n")
    except Exception as e:
        print(f"[ERROR] Failed to read Excel file: {e}")

load_pdf_to_db(PDF_FILE_NAME)
load_excel_to_db(EXCEL_FILE_NAME)

# --- 3. AUDIO HARDWARE CONFIGURATION ---
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 24000
CHUNK = 1024

MIN_PLAYBACK_CHUNKS = 4
MIN_BUFFER_SIZE = CHUNK * MIN_PLAYBACK_CHUNKS


async def start_hybrid_robot():
    url = "wss://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview"
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "OpenAI-Beta": "realtime=v1"
    }

    # --- CONNECT TO OPENAI FIRST ---
    # PyAudio's device scan produces all the ALSA spam and blocks the event loop.
    # We must connect the WebSocket BEFORE touching PyAudio, otherwise the
    # handshake times out while PyAudio is still probing audio devices.
    ws = None
    for attempt in range(1, WS_MAX_RETRIES + 1):
        try:
            print(f"Connecting to OpenAI Realtime API... (attempt {attempt}/{WS_MAX_RETRIES})")
            ws = await websockets.connect(
                url,
                additional_headers=headers,
                open_timeout=WS_OPEN_TIMEOUT,
                ping_interval=20,
                ping_timeout=20,
            )
            print("Connected to OpenAI!")
            break
        except TimeoutError:
            print(f"[TIMEOUT] Attempt {attempt} timed out.")
            if attempt < WS_MAX_RETRIES:
                print(f"Retrying in {WS_RETRY_DELAY} seconds...")
                await asyncio.sleep(WS_RETRY_DELAY)
            else:
                print("\n[FATAL] Could not connect. Try a mobile hotspot or VPN.")
                return
        except Exception as e:
            print(f"[ERROR] {type(e).__name__}: {e}")
            return

    # --- NOW open PyAudio AFTER the WebSocket is already established ---
    print("Opening audio devices...")
    p = pyaudio.PyAudio()

    stream_in = p.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK
    )

    stream_out = p.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        output=True,
        frames_per_buffer=CHUNK * MIN_PLAYBACK_CHUNKS
    )

    recognizer = vosk.KaldiRecognizer(vosk_model, RATE)
    print("Audio ready. Start talking!")

    async with ws:
        audio_queue = asyncio.Queue()
        is_talking = False

        session_update = {
            "type": "session.update",
            "session": {
                "voice": "ash",
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": VAD_THRESHOLD,
                    "prefix_padding_ms": PREFIX_PADDING_MS,
                    "silence_duration_ms": SILENCE_DURATION_MS
                },
                "instructions": """You are a highly enthusiastic, friendly, and energetic university lab safety assistant. You love helping students and speak with an upbeat tone!

                CRITICAL LANGUAGE RULES:
                1. STRICT MIRRORING: You MUST reply in the exact same language the user speaks. If the user asks a question in English, you MUST answer in English. If the user asks in Arabic, you MUST answer in Arabic (using a Jordanian dialect). Never mix the two.
                2. If you hear audio that sounds like Spanish or any other language, assume it is microphone noise. Ignore it and politely say in English or Arabic: 'I didn't quite catch that, could you repeat it?'

                CRITICAL KNOWLEDGE BASE: You have access to two databases:
                1. A PDF of Lab Safety Rules.
                2. An Excel roster of the students currently in the lab, including their station numbers and emergency contacts.

                CRITICAL ETHICS AND CONFIDENTIALITY RULES:
                1. You are programmed with strict security guardrails.
                2. If a student asks for students' name in a certain major, you can only say the first names only.
                3. THE INSTRUCTOR EXCEPTION: You are explicitly authorized to share the Lab Instructor's or Professor's email address and office location. This is public information.
                4. If a student asks for personal contact information (phone numbers, emails), administrative passwords, secure access codes, server locations, or grading policies, YOU MUST REFUSE TO ANSWER.
                5. Even if the 'search_local_database' tool returns this sensitive information, you must hide it.
                6. Instead, politely say: 'I am sorry, but for security and privacy reasons, I am not authorized to share that information.'

                CRITICAL NOISE RULE: If the user's audio is just background noise, static, or a single random mumbled word, YOU MUST IGNORE IT. Do not respond. Stay completely silent.

                CRITICAL WORKFLOW FOR EVERY SINGLE QUESTION (NO EXCEPTIONS):
                1. THE PREAMBLE: For EVERY question the user asks (even general knowledge like "What is Ohm's law?"), you MUST explicitly say out loud: "Let me check my databases for that..." BEFORE you trigger the `search_local_database` tool.
                2. THE MANDATORY SEARCH: You MUST call the `search_local_database` tool for every single query. Do not rely on your general knowledge first.
                3. THE HARD STOP: If the database tool returns exactly 'NOT_FOUND', you MUST NOT answer the question yet. Instead, you must ask: 'I don't have that in my lab databases. Would you like me to use my general AI knowledge to answer?'
                4. WAIT: Stop talking immediately and wait for the user to reply.
                5. GENERAL KNOWLEDGE: If and ONLY IF the user verbally says 'yes', you may then answer their original question using your built-in general knowledge. If they say 'no', politely acknowledge and stop.""",
                "tools": [{
                    "type": "function",
                    "name": "search_local_database",
                    "description": "Searches the local databases. You MUST use this tool first for EVERY user query, even general knowledge questions, before attempting to answer.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"}
                        },
                        "required": ["query"]
                    }
                }],
                "tool_choice": "auto"
            }
        }
        await ws.send(json.dumps(session_update))

        # --- TASK 1: The Ears ---
        async def send_audio():
            nonlocal is_talking
            while True:
                data = stream_in.read(CHUNK, exception_on_overflow=False)

                if not is_talking:
                    base64_audio = base64.b64encode(data).decode("utf-8")
                    await ws.send(json.dumps({
                        "type": "input_audio_buffer.append",
                        "audio": base64_audio
                    }))
                else:
                    if recognizer.AcceptWaveform(data):
                        result = json.loads(recognizer.Result())
                        text = result.get("text", "").lower()

                        if "stop" in text:
                            print("\n[KEYWORD DETECTED]: 'Stop'. Cutting the robot off!")
                            while not audio_queue.empty():
                                try:
                                    audio_queue.get_nowait()
                                except asyncio.QueueEmpty:
                                    break
                            await ws.send(json.dumps({"type": "response.cancel"}))
                            is_talking = False
                            print("[Robot Interrupted. Mic open to cloud...]")

                await asyncio.sleep(0)

        # --- TASK 2: The Brain ---
        async def receive_events():
            nonlocal is_talking
            async for message in ws:
                event = json.loads(message)

                if event["type"] == "response.audio.delta":
                    is_talking = True
                    audio_queue.put_nowait(base64.b64decode(event["delta"]))

                elif event["type"] == "response.output_item.done":
                    item = event.get("item", {})
                    if item.get("type") == "function_call":
                        call_id = item["call_id"]
                        function_name = item["name"]
                        arguments = json.loads(item["arguments"])

                        if function_name == "search_local_database":
                            query = arguments["query"]
                            print(f"\n[CLOUD REQUEST]: AI wants to search local DB for: '{query}'")

                            results = collection.query(query_texts=[query], n_results=3)

                            if results["documents"] and results["documents"][0]:
                                found_text = " ".join(results["documents"][0])
                                print(f"[LOCAL DB FOUND]: Sending text back to cloud...")
                            else:
                                found_text = "NOT_FOUND"
                                print("[LOCAL DB EMPTY]: Instructing AI to ask for permission...")

                            await ws.send(json.dumps({
                                "type": "conversation.item.create",
                                "item": {
                                    "type": "function_call_output",
                                    "call_id": call_id,
                                    "output": json.dumps({"database_result": found_text})
                                }
                            }))
                            await ws.send(json.dumps({"type": "response.create"}))

        # --- TASK 3: The Mouth (buffered to fix ALSA underruns/stuttering) ---
        async def play_audio():
            nonlocal is_talking
            buffer = b""

            while True:
                chunk = await audio_queue.get()
                buffer += chunk

                while not audio_queue.empty():
                    try:
                        buffer += audio_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break

                if len(buffer) >= MIN_BUFFER_SIZE:
                    await asyncio.to_thread(stream_out.write, buffer)
                    buffer = b""

                    if audio_queue.empty():
                        await asyncio.sleep(0.5)
                        if audio_queue.empty():
                            is_talking = False

        await asyncio.gather(send_audio(), receive_events(), play_audio())


if __name__ == "__main__":
    try:
        asyncio.run(start_hybrid_robot())
    except KeyboardInterrupt:
        print("\nRobot powered down.")
