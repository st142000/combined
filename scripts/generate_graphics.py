import os
from google import genai
from google.genai import types

# --- CONFIGURATION ---
PROJECT_ID = "project-3298dbcf-2e68-40db-bb5" 
LOCATION = "us-central1"
OUTPUT_FOLDER = "graphics"

# 📝 INPUT: Dictionary format -> "Filename": "Full Description"
# You can now describe materials, lighting on the object, and specific details.
ASSET_DESCRIPTIONS = {
    "glowing_cloud": "A stylized, abstract glowing white and blue cloud with green binary code ones and zeros hovering in the air around it, digital tech aesthetic.",
    "sand_pile": "A gritty, realistic pile of ordinary beach sand.",
    "world_map": "A simple 2D stylized global world map, flat lay.",
    "glowing_island": "A stylized, highly visible glowing green island shape.",
    "red_arrow": "A massive, thick, vibrant red arrow pointing downwards."
}

# 🔒 BACKGROUND ENFORCEMENT
# This string is appended to EVERY prompt to force the clean background.
BACKGROUND_SUFFIX = (
    "The object is isolated on a strict solid plain white background. "
    "Clean sharp edges, no cast shadows, no background noise, no gradients. "
    "Professional game asset sprite, vector style flat lighting."
)

def generate_assets():
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)
    
    print(f"🔌 Connecting to Vertex AI (Project: {PROJECT_ID})...")
    client = genai.Client(
        vertexai=True, 
        project=PROJECT_ID, 
        location=LOCATION
    )
    
    print(f"🎨 STARTING ASSET GENERATION ({len(ASSET_DESCRIPTIONS)} items)...")

    for filename, user_description in ASSET_DESCRIPTIONS.items():
        print(f"   Generating: '{filename}'...")
        
        # --- THE PROMPT CONSTRUCTION ---
        # 1. We take your FULL description.
        # 2. We append the strict background rules.
        final_prompt = f"{user_description} {BACKGROUND_SUFFIX}"
        
        try:
            response = client.models.generate_images(
                model="imagen-3.0-generate-001", 
                prompt=final_prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=1,
                    aspect_ratio="1:1",
                    person_generation="allow_all" 
                )
            )

            if response.generated_images:
                img_data = response.generated_images[0]
                save_path = os.path.join(OUTPUT_FOLDER, f"{filename}.png")
                
                with open(save_path, "wb") as f:
                    f.write(img_data.image.image_bytes) 
                    
                print(f"✅ Saved: {save_path}")
            else:
                print(f"❌ Failed to generate {filename}")

        except Exception as e:
            print(f"❌ Error generating {filename}: {e}")
            
    print("\n✨ All Assets Generated.")

if __name__ == "__main__":
    generate_assets()
    