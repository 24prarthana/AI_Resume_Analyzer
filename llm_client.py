
import os
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

API_KEY = os.getenv("LLM_API_KEY", "").strip()
PRIMARY_MODEL = os.getenv(
    "LLM_MODEL", "gemini-3.5-flash-lite"
).strip()

# Try other models if the primary model is temporarily unavailable
FALLBACK_MODELS = [
    PRIMARY_MODEL,
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash"
]

_last_error = None
_last_model = None


def get_last_error():
    return _last_error


def get_last_model():
    return _last_model


def generate_json(prompt):
    global _last_error, _last_model

    _last_error = None
    _last_model = None

    if not API_KEY:
        _last_error = "Gemini API key missing from .env"
        return None

    try:
        client = genai.Client(api_key=API_KEY)

        # Remove duplicate model names
        models = list(dict.fromkeys(FALLBACK_MODELS))

        for model in models:

            for attempt in range(2):

                try:
                    response = client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=(
                                "You are an expert AI resume analyst. "
                                "Analyze resumes accurately. "
                                "Never invent skills or experience. "
                                "Return valid JSON only."
                            ),
                            temperature=0.2,
                            response_mime_type="application/json"
                        )
                    )

                    content = response.text

                    if not content:
                        raise ValueError(
                            "Gemini returned an empty response."
                        )

                    result = json.loads(content)

                    if not isinstance(result, dict):
                        raise ValueError(
                            "Expected a JSON object."
                        )

                    _last_model = model
                    return result

                except Exception as error:

                    error_message = str(error)
                    _last_error = (
                        f"{type(error).__name__}: {error_message}"
                    )

                    # Retry temporary server errors
                    temporary = any(
                        code in error_message
                        for code in ["503", "429", "500", "502"]
                    )

                    if temporary and attempt == 0:
                        time.sleep(2)
                        continue

                    # Do not retry authentication or permission errors
                    if any(
                        code in error_message
                        for code in ["400", "401", "403"]
                    ):
                        return None

                    # Try the next model
                    break

        return None

    except Exception as error:
        _last_error = (
            f"{type(error).__name__}: {error}"
        )
        return None
