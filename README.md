# JARVIS — THDC-IHET AI Voice Assistant

**JARVIS** is a desktop AI voice assistant built for **THDC Institute of Hydropower Engineering and Technology (THDC-IHET)**, Tehri. It combines a Python voice-processing backend with a real-time, voice-reactive **WebGL2** holographic HUD.

## Key Features
- **Hands-Free Wake Word & Follow-Up Mode:** Listens continuously for wake words (`Jarvis`, `Hello`, `Robot`, `PAAR`) and supports a 15-second conversational follow-up window.
- **Institutional Knowledge Base:** Answers queries about THDC-IHET departments, HODs, ECE faculty cabins, labs, and classrooms using a structured local knowledge file (`master_data.txt`).
- **Gemini AI Integration with Failover:** Uses the `google-genai` SDK with automatic multi-API-key rotation and model fallback support.
- **Dual Text-to-Speech (Online + Offline):** Uses Microsoft Edge Neural TTS (`en-GB-RyanNeural`) with audio caching and seamless fallback to offline `pyttsx3`.
- **Voice-Reactive WebGL2 HUD:** Custom GLSL shaders render a 3D plasma energy orb with particle sparks and multi-pass bloom that pulses in real time with microphone audio via the Web Audio API.

## Tech Stack
- **Backend:** Python, `google-genai`, `SpeechRecognition`, `PyAudio`, `edge-tts`, `pyttsx3`, `pygame`, `numpy`, `python-dotenv`
- **Frontend & Desktop Bridge:** `Eel`, HTML5, CSS, WebGL2 (GLSL Shaders), Web Audio API

## Setup & Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt eel
