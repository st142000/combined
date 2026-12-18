import os
import io
import sys
from elevenlabs.client import ElevenLabs
from dotenv import load_dotenv
from pydub import AudioSegment

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 1. Load Environment Variables
load_dotenv()
API_KEY = os.getenv("API_KEY") 
OUTPUT_FOLDER = "sound_effects"

if not API_KEY:
    raise ValueError("❌ API Key not found! Check your .env file.")

# 2. Initialize Client
client = ElevenLabs(api_key=API_KEY)

def generate_custom_sfx(text_prompt, custom_filename, duration_seconds=None):
    """
    Generates SFX and saves immediately as a high-quality WAV with a custom filename.
    """
    print(f"🔊 Generating: '{text_prompt}' -> {custom_filename}.wav")

    try:
        result = client.text_to_sound_effects.convert(
            text=text_prompt,
            duration_seconds=duration_seconds, 
            prompt_influence=0.8
        )

        audio_bytes = b""
        for chunk in result:
            audio_bytes += chunk

        audio_segment = AudioSegment.from_file(io.BytesIO(audio_bytes), format="mp3")

        if not os.path.exists(OUTPUT_FOLDER):
            os.makedirs(OUTPUT_FOLDER)
            
        filename = os.path.join(OUTPUT_FOLDER, f"{custom_filename}.wav")

        audio_segment.export(filename, format="wav")
                
        print(f"✅ Generated & Saved: {filename}")
        return filename

    except Exception as e:
        print(f"❌ Error: {e}")
        return None

if __name__ == "__main__":
    prompts = [
        ("cheerful retro game positive chime, 8-bit level up sound", "sfx_game_happy_chime", 1.5),
        ("sad descending retro game over sound, 8-bit trombone", "sfx_game_sad_trombone", 2.0),
        ("angry negative buzzer alert, retro arcade error", "sfx_game_angry_buzzer", 1.0),
        ("fast 8 bit ticking score counter sound, continuous tick", "sfx_game_graph_tick", 5.0),
        ("vintage rpg text typing blip sound loop", "sfx_game_dialogue_blip", 2.0),
    ]

    for text, filename, duration in prompts:
        generate_custom_sfx(text, filename, duration_seconds=duration)
