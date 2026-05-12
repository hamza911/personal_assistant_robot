# Autonomous Personal Assistant Robot (PAR)

An autonomous, voice-activated mobile robot assistant built with a dual-controller architecture (Raspberry Pi 4 & Arduino UNO). This project integrates edge-based perception, visual servoing, and a low-latency conversational AI pipeline utilizing the OpenAI Realtime API and local RAG.

## 🚀 Key Features

* **Always-On Edge Wake Word:** Utilizes Picovoice Porcupine to run a lightweight, offline wake-word ("Sanad") detection engine, ensuring absolute audio privacy during standby.
* **Acoustic Spatial Localization:** Uses a ReSpeaker 4-Mic Array and the GCC-PHAT mathematical model to calculate the exact spatial Angle of Arrival (AoA) of the user's voice.
* **Visual Servoing & Distance Estimation:** Leverages MediaPipe Face Detection to dynamically calculate focal distance, allowing the robot to approach the user and safely halt at a 70 cm conversational threshold.
* **Ultra-Low Latency Conversational AI:** Bypasses traditional STT/TTS cascading pipelines by maintaining a full-duplex WebSocket connection via the OpenAI Realtime API for sub-second vocal responses.
* **Local RAG (ChromaDB):** Embeds institutional documents (Safety Handbooks, Rosters) locally on the edge device. The AI queries this vector database via function calling to provide context-accurate answers without leaking proprietary data to public clouds.
* **Offline Voice Interruption:** Runs a local Vosk KaldiRecognizer in parallel to detect the keyword "stop," instantly halting motor actuation or AI speech generation without requiring a cloud round-trip.
* **Live Telemetry Dashboard:** Features a multi-threaded Flask web interface to monitor state machine transitions, battery levels, and a live MJPEG camera feed seamlessly.

## 🛠️ Hardware Architecture

* **High-Level Cognition:** Raspberry Pi 4 Model B (Ubuntu 22.04)
* **Low-Level Kinematics:** Arduino UNO
* **Audio I/O:** Seeed ReSpeaker 4-Mic Array
* **Vision:** 640x480 USB Web Camera
* **Actuation:** Differential Drive DC Motors with L298N Motor Driver
* **Safety:** HC-SR04 Ultrasonic Sensors & MPU6050 IMU

## 💻 Software Setup & Installation

### 1. Prerequisites
Ensure your Raspberry Pi is running Ubuntu/Debian and has the necessary ALSA audio drivers compiled for the ReSpeaker Array. You will also need Python 3.10+.

### 2. Clone the Repository
```bash
git clone [https://github.com/yourusername/personal_assistant_robot.git](https://github.com/yourusername/personal_assistant_robot.git)
cd personal_assistant_robot
