import threading
import speech_recognition as sr
import asyncio
import edge_tts
import pyttsx3
import pygame
import os
import time
import re
import numpy as np
import eel
from dotenv import load_dotenv
from groq import Groq

REFUSE_TO_SAY = ""

script_dir = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(script_dir, ".env"), override=True)

TTS_VOICE = os.getenv("JARVIS_TTS_VOICE", "en-GB-RyanNeural")
TTS_RATE = os.getenv("JARVIS_TTS_RATE", "-5%")
TTS_PITCH = os.getenv("JARVIS_TTS_PITCH", "-2Hz")
MIC_DEVICE_INDEX = os.getenv("JARVIS_MIC_DEVICE_INDEX")

GROQ_MODEL = os.getenv("JARVIS_GROQ_MODEL", "llama-3.1-8b-instant").strip() or "llama-3.1-8b-instant"
DEFAULT_FALLBACK_MODELS = [
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
]
_raw_fallbacks = os.getenv("JARVIS_GROQ_FALLBACK_MODELS")
if _raw_fallbacks is not None:
    _fallback_models = [m.strip() for m in _raw_fallbacks.split(",") if m.strip()]
else:
    _fallback_models = list(DEFAULT_FALLBACK_MODELS)

GROQ_MODELS = []
for _model_name in [GROQ_MODEL, *_fallback_models]:
    if _model_name and _model_name not in GROQ_MODELS:
        GROQ_MODELS.append(_model_name)

# =====================================================================
# 1. GROQ API KEY CONFIGURATION
# =====================================================================
API_KEYS = [os.getenv(f"GROQ_API_KEY_{index}") for index in range(1, 11)]
single_key = os.getenv("GROQ_API_KEY")
if single_key and single_key not in API_KEYS:
    API_KEYS.insert(0, single_key)

CONFIGURED_KEYS = [key.strip() for key in API_KEYS if key and key.strip()]
ACTIVE_KEYS = [key for key in CONFIGURED_KEYS if key.startswith("gsk_")]

API_KEY_SETUP_MESSAGE = (
    "Groq is not configured. Add a valid Groq API key to the .env file "
    "beside JARVIS.py as GROQ_API_KEY=gsk_your_key."
)
if CONFIGURED_KEYS and not ACTIVE_KEYS:
    print("Groq keys are invalid. " + API_KEY_SETUP_MESSAGE)
elif not ACTIVE_KEYS:
    print(API_KEY_SETUP_MESSAGE)

current_key_index = 0
current_model_index = 0
client = None
chat_history = []

master_data_path = os.path.join(script_dir, "master_data.txt")
if os.path.exists(master_data_path):
    with open(master_data_path, "r", encoding="utf-8") as file:
        college_knowledge = file.read()
else:
    college_knowledge = "General AI assistant for college queries."

bot_rules = f"""
You are JARVIS, a warm, polite, helpful AI assistant for THDC IHET college.
Use a calm, measured, polished tone suited to an advanced onboard assistant.

If asked about your founders, answer:
"My founders and bosses are Grandmaster Prem, Abhit, Arun, and Rishabh."

For college questions, use this institutional data:
{college_knowledge}

For other questions, use your general knowledge.
Always answer strictly in English, regardless of whether the user speaks or types in Hindi or Hinglish.
Even if the user asks in Hindi or Hinglish, write your entire response in natural, clear English only.
Never output Devanagari or Hindi script. Keep replies clear, concise, and direct.
Do not add information that was not requested. Avoid stiff language and repetitive phrasing.
"""


def _refresh_available_models():
    """Auto-discover active chat models from the Groq account."""
    global GROQ_MODELS
    if client is None:
        return
    try:
        available = [
            m.id for m in client.models.list().data
            if getattr(m, "id", None)
            and not any(bad in m.id.lower() for bad in ("whisper", "guard", "tts", "orpheus", "safeguard"))
        ]
        for m_id in available:
            if m_id not in GROQ_MODELS:
                GROQ_MODELS.append(m_id)
        if available and GROQ_MODELS[0] not in available:
            for preferred in ("llama-3.1-8b-instant", "openai/gpt-oss-120b", "meta-llama/llama-4-scout-17b-16e-instruct"):
                if preferred in available:
                    GROQ_MODELS.remove(preferred)
                    GROQ_MODELS.insert(0, preferred)
                    break
            else:
                first_valid = available[0]
                GROQ_MODELS.remove(first_valid)
                GROQ_MODELS.insert(0, first_valid)
    except Exception as e:
        print(f"Could not fetch Groq model list: {e}")


def init_groq_client(discover_models=False):
    global current_key_index, current_model_index, client
    if not ACTIVE_KEYS:
        raise RuntimeError("No Groq API key is available.")
    current_key_index %= len(ACTIVE_KEYS)
    client = Groq(api_key=ACTIVE_KEYS[current_key_index])
    if discover_models:
        _refresh_available_models()
    current_model_index %= len(GROQ_MODELS)
    print(f"Using Groq API key index: {current_key_index} with model {GROQ_MODELS[current_model_index]}")


if ACTIVE_KEYS:
    try:
        init_groq_client(discover_models=True)
    except Exception as error:
        print(f"Initial Groq setup error: {error}")


# =====================================================================
# 2. SPEECH FUNCTIONS
# =====================================================================
def text_for_speech(text):
    if not REFUSE_TO_SAY.strip():
        return text
    pattern = re.compile(rf"(?<!\w){re.escape(REFUSE_TO_SAY.strip())}(?!\w)", flags=re.IGNORECASE)
    cleaned = pattern.sub("", text)
    cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


_audio_lock = threading.Lock()
_tts_audio_cache = {}
_edge_tts_retry_after = 0.0
EDGE_TTS_COOLDOWN_SECONDS = 300.0


def _speak_local(spoken_text):
    with _audio_lock:
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            for voice in engine.getProperty("voices"):
                description = f"{voice.name} {voice.id}".lower()
                if any(word in description for word in ("male", "david", "mark", "george", "daniel", "ryan")):
                    engine.setProperty("voice", voice.id)
                    break
            engine.say(spoken_text)
            engine.runAndWait()
        except Exception as error:
            print(f"Fallback speech failed: {error}")


def speak_text(text):
    global _edge_tts_retry_after
    spoken_text = text_for_speech(text)
    if not spoken_text:
        return

    cached_bytes = _tts_audio_cache.get(spoken_text)
    if cached_bytes is None and time.monotonic() < _edge_tts_retry_after:
        _speak_local(spoken_text)
        return

    audio_file = os.path.join(script_dir, "response.mp3")
    success = False

    with _audio_lock:
        try:
            if cached_bytes is not None:
                with open(audio_file, "wb") as f:
                    f.write(cached_bytes)
            else:
                async def run_tts():
                    voice = edge_tts.Communicate(
                        spoken_text,
                        voice=TTS_VOICE,
                        rate=TTS_RATE,
                        pitch=TTS_PITCH,
                        volume="+0%"
                    )
                    await voice.save(audio_file)

                asyncio.run(run_tts())
                if len(spoken_text) <= 120:
                    if len(_tts_audio_cache) >= 32:
                        _tts_audio_cache.clear()
                    with open(audio_file, "rb") as f:
                        _tts_audio_cache[spoken_text] = f.read()

            pygame.mixer.init()
            pygame.mixer.music.load(audio_file)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(25)
            pygame.mixer.music.unload()
            pygame.mixer.quit()
            success = True
        except Exception as error:
            _edge_tts_retry_after = time.monotonic() + EDGE_TTS_COOLDOWN_SECONDS
            print(f"Edge TTS playback failed (using local voice for 5m): {error}")
            try:
                pygame.mixer.quit()
            except Exception:
                pass
        finally:
            if os.path.exists(audio_file):
                try:
                    os.remove(audio_file)
                except OSError:
                    pass

    if not success:
        _speak_local(spoken_text)


def play_sound_effect(effect_type, duration=0.2):
    with _audio_lock:
        try:
            sample_rate = 44100
            if effect_type == "wake":
                notes = [(523.25, 0.13), (659.25, 0.13), (880.0, 0.24)]
                pieces = []
                for frequency, note_duration in notes:
                    count = int(sample_rate * note_duration)
                    t = np.arange(count, dtype=np.float32) / sample_rate
                    attack = np.minimum(1.0, t / 0.012)
                    decay = np.exp(-5.0 * t / note_duration)
                    envelope = attack * decay
                    bell = (
                        np.sin(2 * np.pi * frequency * t)
                        + 0.24 * np.sin(2 * np.pi * frequency * 2 * t)
                        + 0.08 * np.sin(2 * np.pi * frequency * 3 * t)
                    )
                    pieces.append((bell * envelope).astype(np.float32))
                    pieces.append(np.zeros(int(sample_rate * 0.025), dtype=np.float32))
                mono_wave = np.concatenate(pieces)
                peak = max(float(np.max(np.abs(mono_wave))), 1e-6)
                mono_wave = mono_wave * (0.18 / peak)
            else:
                frequency = 680 if effect_type == "start" else 440 if effect_type == "stop" else 560
                count = int(sample_rate * duration)
                t = np.arange(count, dtype=np.float32) / sample_rate
                attack = np.minimum(1.0, t / 0.01)
                release = np.minimum(1.0, (duration - t) / 0.035)
                envelope = np.clip(attack * release, 0.0, 1.0)
                mono_wave = np.sin(2 * np.pi * frequency * t) * envelope * 0.10

            stereo_wave = np.column_stack((mono_wave, mono_wave))
            audio = (stereo_wave * 32767).astype(np.int16)
            pygame.mixer.init(frequency=sample_rate, size=-16, channels=2)
            sound = pygame.sndarray.make_sound(audio)
            channel = sound.play()
            if channel:
                clock = pygame.time.Clock()
                while channel.get_busy():
                    clock.tick(30)
        except Exception as error:
            print(f"Sound effect playback failed: {error}")
        finally:
            try:
                pygame.mixer.quit()
            except Exception:
                pass


# =====================================================================
# 3. EEL BRIDGE & VOICE LOOP
# =====================================================================
eel.init(script_dir)

is_listening = False
is_processing = False


def ui_chat(sender, message):
    eel.appendChat(sender, message)()


def ui_status(status=None, hearing=None):
    eel.setStatus(status, hearing)()


def _is_model_level_error(error):
    message = str(error).lower()
    return any(
        token in message
        for token in ("503", "unavailable", "overloaded", "404", "not_found", "model_not_found", "decommissioned")
    )


def _next_candidate_pair(current_model, current_key, tried_pairs, prefer_model_switch):
    num_models = len(GROQ_MODELS)
    num_keys = len(ACTIVE_KEYS)
    if prefer_model_switch:
        candidates = [
            ((current_model + m_off) % num_models, (current_key + k_off) % num_keys)
            for k_off in range(num_keys)
            for m_off in range(num_models)
        ]
    else:
        candidates = [
            ((current_model + m_off) % num_models, (current_key + k_off) % num_keys)
            for m_off in range(num_models)
            for k_off in range(num_keys)
        ]
    for pair in candidates:
        if pair not in tried_pairs:
            return pair
    return None


def process_query_threaded(query, follow_up_mode=False):
    global current_key_index, current_model_index, client, chat_history, is_processing

    if not ACTIVE_KEYS or client is None:
        ui_status("Groq key required", None)
        ui_chat("System", API_KEY_SETUP_MESSAGE)
        return

    is_processing = True
    ui_status("Thinking...", None)
    threading.Thread(target=play_sound_effect, args=("processing",), daemon=True).start()

    ai_reply = (
        "I couldn't get a response from Groq. Check the API key, "
        "internet connection, and model name, then try again."
    )

    tried_pairs = set()
    transient_retries = 0
    max_single_pair_retries = 2 if (len(GROQ_MODELS) == 1 and len(ACTIVE_KEYS) == 1) else 0

    messages_payload = [{"role": "system", "content": bot_rules}]
    messages_payload.extend(chat_history[-10:])
    messages_payload.append({"role": "user", "content": query})

    while True:
        model_name = GROQ_MODELS[current_model_index]
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=messages_payload,
                max_tokens=250,
                temperature=0.6,
            )
            ai_reply = (completion.choices[0].message.content or "").strip() or "No reply received."
            chat_history.append({"role": "user", "content": query})
            chat_history.append({"role": "assistant", "content": ai_reply})
            if len(chat_history) > 20:
                chat_history = chat_history[-20:]
            break
        except Exception as error:
            print(f"Groq API key index {current_key_index} with model {model_name} failed: {error}")
            tried_pairs.add((current_model_index, current_key_index))
            is_model_error = _is_model_level_error(error)

            next_pair = _next_candidate_pair(
                current_model_index,
                current_key_index,
                tried_pairs,
                prefer_model_switch=is_model_error,
            )

            if next_pair is None:
                if is_model_error and transient_retries < max_single_pair_retries:
                    transient_retries += 1
                    time.sleep(1.5 * transient_retries)
                    continue
                break

            next_model, next_key = next_pair
            switched_model = next_model != current_model_index
            current_model_index = next_model
            current_key_index = next_key

            try:
                init_groq_client(discover_models=False)
            except Exception as init_error:
                print(f"Groq client initialization failed: {init_error}")
                break

            if not switched_model:
                time.sleep(0.25)

    ui_chat("JARVIS", ai_reply)
    speak_text(ai_reply)

    is_processing = False
    if is_listening:
        if follow_up_mode:
            ui_status("Listening for follow-up...", "Mic: ON")
            play_sound_effect("start", duration=0.14)
        else:
            ui_status("Listening for wake word...", "Mic: ON")
            play_sound_effect("wake")
    else:
        ui_status("Ready", "Mic: OFF")


@eel.expose
def py_send_text(query):
    query = (query or "").strip()
    if query and not is_processing:
        threading.Thread(target=process_query_threaded, args=(query,), daemon=True).start()


@eel.expose
def py_toggle_mic():
    global is_listening
    if not is_listening:
        is_listening = True
        eel.setMicButtonLabel(True)()
        ui_status("Listening for wake word...", "Mic: ON")
        ui_chat("System", "Mic is ON. Say 'Jarvis' or 'Hello'...")
        play_sound_effect("wake")
        threading.Thread(target=listen_continuous, daemon=True).start()
    else:
        is_listening = False
        eel.setMicButtonLabel(False)()
        ui_status("Ready", "Mic: OFF")
        ui_chat("System", "Mic is OFF.")


WAKE_WORDS = ("jarvis", "hello", "robot", "paar")
SLEEP_COMMANDS = {"sleep", "go to sleep", "bye", "goodbye", "stop listening"}
FOLLOW_UP_SECONDS = float(os.getenv("JARVIS_FOLLOW_UP_SECONDS", "15"))


def _recognize_audio(recognizer, audio):
    try:
        return recognizer.recognize_google(audio, language="en-IN")
    except sr.UnknownValueError:
        return recognizer.recognize_google(audio, language="en-US")


def _extract_wake_and_command(text):
    wake_pattern = "|".join(re.escape(word) for word in WAKE_WORDS)
    pattern = re.compile(rf"\b(?:{wake_pattern})\b", flags=re.IGNORECASE)
    match = pattern.search(text)
    if not match:
        return False, ""
    remainder = text[match.end():].lstrip(" ,.:;!?-")
    return True, remainder.strip()


def listen_continuous():
    global is_listening, is_processing
    try:
        recognizer = sr.Recognizer()
        recognizer.energy_threshold = 2500
        recognizer.pause_threshold = 0.6
        mic_errors = []
        source = None

        if MIC_DEVICE_INDEX:
            device_indexes = [int(MIC_DEVICE_INDEX)]
        else:
            device_indexes = [None]
            device_indexes.extend(range(len(sr.Microphone.list_microphone_names())))

        for device_index in device_indexes:
            try:
                candidate = sr.Microphone(device_index=device_index)
                candidate.__enter__()
                source = candidate
                break
            except Exception as error:
                mic_errors.append(str(error))

        if source is None:
            raise RuntimeError(
                "No usable microphone found. " + ("; ".join(mic_errors[-3:]) if mic_errors else "")
            )

        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        follow_up_until = 0.0

        while is_listening:
            if is_processing:
                time.sleep(0.25)
                continue

            in_follow_up = time.monotonic() < follow_up_until

            try:
                if in_follow_up:
                    audio_cmd = recognizer.listen(source, timeout=2, phrase_time_limit=15)
                    command = _recognize_audio(recognizer, audio_cmd).strip()
                    ui_status(None, f"Heard: {command}")

                    if command.lower() in SLEEP_COMMANDS:
                        follow_up_until = 0.0
                        ui_status("Listening for wake word...", "Mic: ON")
                        play_sound_effect("stop", duration=0.16)
                        continue

                    _, inline_cmd = _extract_wake_and_command(command)
                    if len(inline_cmd) >= 3:
                        command = inline_cmd

                    if command:
                        ui_chat("You", command)
                        process_query_threaded(command, follow_up_mode=(FOLLOW_UP_SECONDS > 0))
                        follow_up_until = (
                            time.monotonic() + FOLLOW_UP_SECONDS
                            if FOLLOW_UP_SECONDS > 0
                            else 0.0
                        )
                    continue

                audio = recognizer.listen(source, timeout=2, phrase_time_limit=6)
                heard_text = _recognize_audio(recognizer, audio).strip()
                ui_status(None, f"Heard: {heard_text}")

                woke, inline_command = _extract_wake_and_command(heard_text)
                if woke:
                    if is_processing:
                        continue

                    if len(inline_command) >= 3:
                        command = inline_command
                    else:
                        ui_status("Recording command...", f"Heard: {heard_text}")
                        play_sound_effect("wake")
                        speak_text("Yes. I am listening.")

                        audio_cmd = recognizer.listen(source, timeout=5, phrase_time_limit=15)
                        command = _recognize_audio(recognizer, audio_cmd).strip()

                    if command:
                        ui_chat("You", command)
                        process_query_threaded(command, follow_up_mode=(FOLLOW_UP_SECONDS > 0))
                        follow_up_until = (
                            time.monotonic() + FOLLOW_UP_SECONDS
                            if FOLLOW_UP_SECONDS > 0
                            else 0.0
                        )

            except sr.WaitTimeoutError:
                if in_follow_up and time.monotonic() >= follow_up_until:
                    follow_up_until = 0.0
                    ui_status("Listening for wake word...", "Mic: ON")
                continue
            except sr.UnknownValueError:
                if in_follow_up and time.monotonic() >= follow_up_until:
                    follow_up_until = 0.0
                    ui_status("Listening for wake word...", "Mic: ON")
                continue
            except Exception as error:
                print(f"Speech recognition error: {error}")

    except Exception as error:
        print(f"Microphone error: {error}")
        is_listening = False
        eel.setMicButtonLabel(False)()
        ui_status("Mic Failed", "Mic: OFF")
        ui_chat("System", f"Microphone error: {error}")


if __name__ == "__main__":
    eel.start("hi.html", size=(1000, 720))