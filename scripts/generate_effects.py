import os
import io
from elevenlabs.client import ElevenLabs
from dotenv import load_dotenv
from pydub import AudioSegment

# 1. Load Environment Variables
load_dotenv()
API_KEY = os.getenv("API_KEY") 
OUTPUT_FOLDER = "sound_effects"

if not API_KEY:
    raise ValueError("❌ API Key not found! Check your .env file.")

# 2. Initialize Client
client = ElevenLabs(api_key=API_KEY)

def generate_wav_sfx(text_prompt, duration_seconds=None):
    """
    Generates SFX and saves immediately as a high-quality WAV.
    """
    print(f"🔊 Generating: '{text_prompt}'...")

    try:
        # 3. Request Generation (API sends MP3 bytes)
        # Note: We don't set duration to save credits (default uses ~100 credits)
        # Or set duration_seconds if you want specific timing.
        result = client.text_to_sound_effects.convert(
            text=text_prompt,
            duration_seconds=duration_seconds, 
            prompt_influence=0.8
        )

        # 4. Collect the byte stream
        audio_bytes = b""
        for chunk in result:
            audio_bytes += chunk

        # 5. Decode MP3 bytes to Linear PCM (WAV)
        # This creates a true uncompressed WAV file structure
        audio_segment = AudioSegment.from_file(io.BytesIO(audio_bytes), format="mp3")

        # 6. Save as .wav
        if not os.path.exists(OUTPUT_FOLDER):
            os.makedirs(OUTPUT_FOLDER)
            
        clean_name = text_prompt.replace(" ", "_").replace(".", "")[:30]
        filename = os.path.join(OUTPUT_FOLDER, f"{clean_name}.wav")

        # Export with WAV headers
        audio_segment.export(filename, format="wav")
                
        print(f"✅ Generated & Saved: {filename}")
        return filename

    except Exception as e:
        print(f"❌ Error: {e}")
        return None

# --- EXECUTION ---
if __name__ == "__main__":
    prompts = [
        ("amazed surprised face reaction gasp wow", 1.5),
    ]

    for text, duration in prompts:
        generate_wav_sfx(text, duration_seconds=duration)

    