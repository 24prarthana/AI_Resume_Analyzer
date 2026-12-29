
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai


# --------------------------------------------------
# ENVIRONMENT CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"

# Load environment variables from the project folder
load_dotenv(dotenv_path=ENV_FILE, override=True)

# Support either environment variable name
API_KEY = (
    os.getenv("GEMINI_API_KEY")
    or os.getenv("LLM_API_KEY")
    or ""
).strip()

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
).strip()

# Remove models/ prefix if supplied
MODEL_NAME = MODEL_NAME.replace("models/", "")


# --------------------------------------------------
# CLIENT INITIALIZATION
# --------------------------------------------------

_client = None


def get_client():
    """Create and return the Gemini client."""

    global _client

    if not API_KEY:
        raise RuntimeError(
            "Gemini API key missing. Add GEMINI_API_KEY "
            "or LLM_API_KEY to your .env file."
        )

    if _client is None:
        _client = genai.Client(api_key=API_KEY)

    return _client


def is_configured():
    """Check whether the Gemini API key is configured."""
    return bool(API_KEY)


def get_model_name():
    """Return the configured Gemini model."""
    return MODEL_NAME


# --------------------------------------------------
# GENERAL TEXT GENERATION
# --------------------------------------------------

def generate_text(prompt, temperature=0.3):
    """
    Send a prompt to Gemini and return generated text.

    Args:
        prompt: Input prompt.
        temperature: Generation temperature.

    Returns:
        Generated text as a string.
    """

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

    return result.strip()


# --------------------------------------------------
# RESUME ANALYSIS
# --------------------------------------------------

def analyze_resume(resume_text, job_description=""):
    """
    Analyze a resume using Gemini.

    Args:
        resume_text: Extracted resume text.
        job_description: Optional job description.

    Returns:
        Gemini-generated analysis as a string.
    """

    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is empty.")

    if job_description and job_description.strip():

        prompt = f"""
You are an expert AI resume analyst and career advisor.

Analyze the following resume against the job description.

RESUME:
{resume_text}

JOB DESCRIPTION:
{job_description}

Provide the analysis in these sections:

1. Estimated Job Match Score (0-100)
2. Estimated Resume Quality Score (0-100)
3. Professional Resume Summary
4. Matching Skills and Technologies
5. Missing or Weak Skills
6. Relevant Experience Analysis
7. Project Strengths
8. ATS Optimization Recommendations
9. Specific Resume Improvement Suggestions
10. Interview Questions Based on the Resume

Be specific, evidence-based, and honest.
Do not invent qualifications or experience.
Explain that match scores are estimates, not hiring decisions.
"""

    else:

        prompt = f"""
You are an expert AI resume analyst and career advisor.

Analyze the following resume.

RESUME:
{resume_text}

Provide the analysis in these sections:

1. Professional Resume Summary
2. Core Technical Skills
3. Key Strengths
4. Potential Skill Gaps
5. Experience and Project Evaluation
6. ATS Optimization Recommendations
7. Suitable Job Roles
8. Resume Quality Score (0-100)
9. Recommended Improvements
10. Interview Questions Based on the Resume

Be specific, evidence-based, and honest.
Do not invent qualifications or experience.
"""

    return generate_text(prompt, temperature=0.3)


# --------------------------------------------------
# JOB MATCH ANALYSIS
# --------------------------------------------------

def match_resume_to_job(resume_text, job_description):
    """Generate a focused resume-to-job comparison."""

    if not resume_text.strip():
        raise ValueError("Resume text is empty.")

    if not job_description.strip():
        raise ValueError("Job description is empty.")

    prompt = f"""
Compare this candidate's resume with the job description.

RESUME:
{resume_text}

JOB DESCRIPTION:
{job_description}

Return:

1. Overall match percentage
2. Matching technical skills
3. Missing technical skills
4. Relevant experience
5. Project relevance
6. ATS keyword gaps
7. Five actionable improvements
8. Five likely interview questions

Only use information supported by the resume.
Do not fabricate experience or skills.
"""

    return generate_text(prompt, temperature=0.2)


# --------------------------------------------------
# CONNECTION TEST
# --------------------------------------------------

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


# --------------------------------------------------
# BACKWARD COMPATIBILITY FOR APP.PY
# --------------------------------------------------

import json
import re

_LAST_ERROR = None


def get_last_error():
    """Return the most recent LLM error."""
    return _LAST_ERROR


def get_last_model():
    """Return the currently configured model."""
    return MODEL_NAME


def generate_json(prompt, temperature=0.2):
    """
    Generate a structured JSON response from Gemini.
    Compatible with the existing app.py imports.
    """

    global _LAST_ERROR

    try:
        client = get_client()

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={
                "temperature": temperature,
                "response_mime_type": "application/json"
            }
        )

        result = getattr(response, "text", None)

        if not result:
            raise RuntimeError("Gemini returned an empty response.")

        result = result.strip()

        # Remove Markdown JSON fences if present
        result = re.sub(r"^```json\s*", "", result)
        result = re.sub(r"^```\s*", "", result)
        result = re.sub(r"\s*```$", "", result)

        parsed = json.loads(result)

        _LAST_ERROR = None
        return parsed

    except Exception as error:
        _LAST_ERROR = str(error)
        raise

