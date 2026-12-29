
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

load_dotenv(Path(__file__).resolve().parent / ".env")

api_key = os.getenv("LLM_API_KEY", "").strip()

if not api_key:
    print("ERROR: API key not found in .env")
    raise SystemExit

client = genai.Client(api_key=api_key)

print("\nAVAILABLE GEMINI GENERATION MODELS\n")

try:
    found = False

    for model in client.models.list():
        actions = model.supported_actions or []

        if "generateContent" in actions:
            found = True
            print("Model:", model.name)
            print("Supported actions:", actions)
            print("-" * 45)

    if not found:
        print("No generateContent models returned.")

except Exception as e:
    print("API ERROR:", type(e).__name__, str(e))
