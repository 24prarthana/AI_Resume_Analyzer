
"""
CareerGPT - Gemini LLM Client
Supports:
- Local .env configuration
- Streamlit Cloud Secrets
- Gemini text generation
- JSON generation
- Resume analysis
"""

import os
import json
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google import genai


# ==================================================
# 1. LOAD ENVIRONMENT CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"

# Do not overwrite existing environment variables
load_dotenv(dotenv_path=ENV_FILE, override=False)


def read_config(name, default=""):
    """Read configuration from Streamlit Secrets or environment."""

    try:
        value = st.secrets.get(name)
        if value:
            return str(value).strip()
    except Exception:
        pass

    return os.getenv(name, default).strip()


API_KEY = (
    read_config("GEMINI_API_KEY")
    or read_config("LLM_API_KEY")
)

MODEL_NAME = read_config(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
).replace("models/", "").strip()


# ==================================================
# 2. CLIENT INITIALIZATION
# ==================================================

_client = None
_LAST_ERROR = None


def get_client():
    """Initialize and return Gemini API client."""

    global _client

    if not API_KEY:
        raise RuntimeError(
            "Gemini API key missing. Add GEMINI_API_KEY "
            "to your .env file or Streamlit Cloud Secrets."
        )

    if _client is None:
        _client = genai.Client(api_key=API_KEY)

    return _client


def is_configured():
    """Check whether an API key is configured."""
    return bool(API_KEY)


def get_last_error():
    """Return the most recent API error."""
    return _LAST_ERROR


def get_last_model():
    """Return the configured Gemini model."""
    return MODEL_NAME


# ==================================================
# 3. ERROR HANDLING
# ==================================================

def _record_error(error):
    global _LAST_ERROR
    _LAST_ERROR = str(error)


# ==================================================
# 4. TEXT GENERATION
# ==================================================

def generate_text(prompt, temperature=0.3):
    """
    Generate a normal text response using Gemini.
    Returns a string.
    """

    global _LAST_ERROR

    try:
        if not prompt or not str(prompt).strip():
            raise ValueError("Prompt cannot be empty.")

        client = get_client()

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=str(prompt),
            config={
                "temperature": temperature
            }
        )

        result = getattr(response, "text", None)

        if not result:
            raise RuntimeError(
                "Gemini returned an empty response."
            )

        _LAST_ERROR = None
        return result.strip()

    except Exception as error:
        _record_error(error)
        raise


# ==================================================
# 5. JSON GENERATION
# ==================================================

def _extract_json(text):
    """Extract and parse JSON from Gemini response."""

    if not text:
        raise ValueError("Gemini returned an empty JSON response.")

    cleaned = text.strip()

    # Remove Markdown code fences
    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE
    )

    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Attempt to locate a JSON object
    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start != -1 and end > start:
        return json.loads(cleaned[start:end + 1])

    # Attempt to locate a JSON array
    start = cleaned.find("[")
    end = cleaned.rfind("]")

    if start != -1 and end > start:
        return json.loads(cleaned[start:end + 1])

    raise ValueError(
        "Gemini response did not contain valid JSON."
    )


def generate_json(prompt, temperature=0.2):
    """
    Generate structured JSON using Gemini.

    Returns:
        Python dictionary or list.
    """

    global _LAST_ERROR

    try:
        if not prompt or not str(prompt).strip():
            raise ValueError("Prompt cannot be empty.")

        client = get_client()

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=(
                str(prompt)
                + "\n\nReturn only valid JSON. "
                "Do not include Markdown code fences."
            ),
            config={
                "temperature": temperature,
                "response_mime_type": "application/json"
            }
        )

        result = getattr(response, "text", None)

        parsed_result = _extract_json(result)

        _LAST_ERROR = None
        return parsed_result

    except Exception as error:
        _record_error(error)
        raise


# ==================================================
# 6. RESUME ANALYSIS
# ==================================================

def analyze_resume(resume_text, job_description=""):
    """Analyze a resume and return Gemini-generated text."""

    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is empty.")

    if job_description and job_description.strip():

        prompt = f"""
You are an expert AI resume analyst.

Analyze the candidate's resume against the job description.

RESUME:
{resume_text}

JOB DESCRIPTION:
{job_description}

Provide:
1. Estimated job match score out of 100
2. Resume quality score out of 100
3. Professional summary
4. Matching skills
5. Missing skills
6. Experience analysis
7. Project analysis
8. ATS keyword recommendations
9. Resume improvement suggestions
10. Interview questions

Be specific and evidence-based.
Do not invent qualifications or experience.
Scores are estimates, not hiring decisions.
"""

    else:

        prompt = f"""
You are an expert AI resume analyst.

Analyze the following resume.

RESUME:
{resume_text}

Provide:
1. Professional summary
2. Core technical skills
3. Key strengths
4. Potential skill gaps
5. Experience analysis
6. Project evaluation
7. Suitable job roles
8. Resume quality score out of 100
9. ATS recommendations
10. Interview questions

Be specific and honest.
Do not invent candidate qualifications.
"""

    return generate_text(prompt)


# ==================================================
# 7. JOB MATCH ANALYSIS
# ==================================================

def match_resume_to_job(resume_text, job_description):
    """Compare a resume with a job description."""

    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is empty.")

    if not job_description or not job_description.strip():
        raise ValueError("Job description is empty.")

    prompt = f"""
Compare the resume with the job description.

RESUME:
{resume_text}

JOB DESCRIPTION:
{job_description}

Provide:
1. Overall match score
2. Matching skills
3. Missing skills
4. Relevant experience
5. Project relevance
6. ATS keyword gaps
7. Improvement recommendations
8. Likely interview questions

Do not invent skills or experience.
Return only evidence-based findings.
"""

    return generate_text(prompt)


# ==================================================
# 8. CONNECTION TEST
# ==================================================

def test_connection():
    """Test the Gemini API connection."""

    try:
        response = generate_text(
            "Reply with exactly: Gemini connection successful.",
            temperature=0
        )

        return {
            "success": True,
            "model": MODEL_NAME,
            "message": response
        }

    except Exception as error:

        return {
            "success": False,
            "model": MODEL_NAME,
            "error": str(error)
        }
