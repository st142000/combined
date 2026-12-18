import os
from google import genai
from google.genai import types

# --- CONFIGURATION ---
PROJECT_ID = "project-3298dbcf-2e68-40db-bb5" 
LOCATION = "us-central1"
OUTPUT_FOLDER = "images"


# This automatically applies the art style to your simple descriptions.
STYLE_PREFIX = (
    "A highly detailed 2D animation background scene, in the style of high-end studio 2D animated movies and premium 2D video games. "
    "Rich, vibrant cartoon aesthetics with intricate environmental details, beautiful lighting, and deep atmospheric perspective. "
    "Designed as an empty environment plate ready for character animation overlays. "
    "Clean line art with vivid, painterly colors. "
    "Absolutely no text, no words, and no typography. "
)

# --- YOUR SCENE DESCRIPTIONS ---
# Just type what is happening in the scene. The script handles the art style.
SCENES = {
    "bg_financial_district_skyscraper": "A towering, modern skyscraper in a bustling financial district during golden hour. The building features sleek glass panels reflecting the warm sunlight, with lush green terrace gardens breaking up the architecture. Surrounding streets are clean and stylized, bathed in long dramatic shadows. A glowing, abstract upward arrow motif is subtly built into the architecture of the main tower.",
}

def generate_images():
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)
    
    print(f"🔌 Connecting to Vertex AI (Project: {PROJECT_ID}, Location: {LOCATION})...")
    client = genai.Client(
        vertexai=True, 
        project=PROJECT_ID, 
        location=LOCATION
    )
    
    print("🎨 STARTING IMAGEN GENERATION...")

    for name, description in SCENES.items():
        print(f"   Generating: {name}...")
        
        # Combine the style wrapper with your simple description
        final_prompt = f"{STYLE_PREFIX} The scene shows: {description}"
        
        try:
            # Call Imagen Model
            response = client.models.generate_images(
                model="imagen-3.0-generate-001", 
                prompt=final_prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=1,
                    aspect_ratio="16:9", # Changed to 16:9 for YouTube videos
                    person_generation="allow_all" 
                )
            )

            # Save Image
            if response.generated_images:
                img_data = response.generated_images[0]
                save_path = os.path.join(OUTPUT_FOLDER, f"{name}.png")
                
                with open(save_path, "wb") as f:
                    f.write(img_data.image.image_bytes) 
                    
                print(f"   ✅ Saved: {save_path}")
            else:
                print(f"   ❌ Failed to generate {name}")

        except Exception as e:
            print(f"   ❌ Error: {e}")
            
    print("\n✨ Generation Complete.")

if __name__ == "__main__":
    generate_images()