
import json
import re
from datetime import datetime

import streamlit as st
from pypdf import PdfReader
from docx import Document
from llm_client import generate_json, get_last_error, get_last_model


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CareerGPT | Resume Intelligence",
    page_icon="🎯",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 25px;
        border-radius: 15px;
        background: linear-gradient(120deg, #252b45, #30204d);
        margin-bottom: 20px;
    }

    .hero h1 {
        color: white;
        font-size: 38px;
        margin-bottom: 5px;
    }

    .hero p {
        color: #d1d5e8;
        font-size: 16px;
    }

    .section-title {
        font-size: 22px;
        font-weight: 700;
        margin-top: 25px;
        margin-bottom: 12px;
    }

    .result-card {
        background: #1c2230;
        border: 1px solid #343d52;
        padding: 18px;
        border-radius: 12px;
        margin-bottom: 12px;
    }

    .small-muted {
        color: #aab2c5;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🎯 CareerGPT</h1>
    <p>
        AI-powered Resume Intelligence and Career Recommendation Platform
    </p>
</div>
""", unsafe_allow_html=True)

st.info(
    "Career guidance only. AI-generated scores and recommendations "
    "are estimates, not hiring decisions."
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def extract_text(upload):
    """Extract text from PDF or DOCX resume."""

    if upload.name.lower().endswith(".pdf"):
        reader = PdfReader(upload)

        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    elif upload.name.lower().endswith(".docx"):
        doc = Document(upload)

        return "\n".join(
            paragraph.text
            for paragraph in doc.paragraphs
        )

    return ""


def safe_list(value):
    """Ensure AI output is displayed as a list."""

    if isinstance(value, list):
        return value

    if isinstance(value, str):
        return [value] if value.strip() else []

    return []


def display_list(title, items):
    """Display a clean bullet list."""

    st.markdown(f"**{title}**")

    items = safe_list(items)

    if items:
        for item in items:
            st.markdown(f"- {item}")
    else:
        st.caption("No information identified.")


def display_card(title, content):
    """Display a result in a styled card."""

    st.markdown(
        f"""
        <div class="result-card">
            <strong>{title}</strong>
            <p>{content}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def clamp_score(value):
    """Keep score within 0–100."""

    try:
        return max(0, min(100, int(float(value))))
    except (ValueError, TypeError):
        return 0


# --------------------------------------------------
# FALLBACK ANALYSIS
# --------------------------------------------------

def fallback_analysis(resume, jd=""):
    """Local keyword analysis when Gemini is unavailable."""

    def tokens(text):
        return set(
            re.findall(
                r"[a-zA-Z][a-zA-Z+#.-]{1,}",
                text.lower()
            )
        )

    resume_tokens = tokens(resume)
    jd_tokens = tokens(jd)

    overlap = sorted(resume_tokens & jd_tokens)
    missing = sorted(jd_tokens - resume_tokens)

    score = (
        round(100 * len(overlap) / max(1, len(jd_tokens)))
        if jd.strip()
        else None
    )

    return {
        "match_score": score,
        "resume_quality_score": None,
        "matching_skills_or_terms": overlap[:30],
        "potential_gaps": missing[:30],
        "technical_skills": [],
        "soft_skills": [],
        "education": [],
        "experience_summary": [],
        "projects_analysis": [],
        "suitable_job_roles": [],
        "resume_summary": (
            "Local keyword-based analysis. "
            "Gemini was unavailable."
        ),
        "recommendations": [
            "Highlight relevant technical skills.",
            "Add measurable project outcomes.",
            "Use clear and concise experience descriptions."
        ],
        "interview_topics": []
    }


# --------------------------------------------------
# GEMINI ANALYSIS PROMPT
# --------------------------------------------------

def build_prompt(resume, jd):

    if jd.strip():
        task = """
        Compare the resume against the supplied job description.
        Identify matching skills, missing requirements and
        relevant experience. Calculate a heuristic match score.
        """
    else:
        task = """
        Analyze the resume independently.
        Do not calculate a job matching score.
        Recommend suitable entry-level career roles based
        only on the candidate's demonstrated qualifications.
        """

    return f"""
You are an expert AI resume analyst and career advisor.

Analyze the following resume carefully.

{task}

IMPORTANT RULES:
1. Never invent experience, skills or qualifications.
2. Do not assume a skill is mastered just because it appears once.
3. Clearly identify missing information.
4. Give practical recommendations.
5. Do not make hiring decisions.
6. Return valid JSON only.

Return a JSON object with exactly these keys:

{{
    "match_score": null,
    "resume_quality_score": 75,
    "matching_skills_or_terms": [],
    "potential_gaps": [],
    "technical_skills": [],
    "soft_skills": [],
    "education": [],
    "experience_summary": [],
    "projects_analysis": [],
    "suitable_job_roles": [],
    "resume_summary": "",
    "recommendations": [],
    "interview_topics": []
}}

Scoring instructions:
- resume_quality_score: estimate from 0 to 100 based on
  clarity, completeness, structure and evidence.
- match_score: estimate from 0 to 100 only when a job
  description is supplied. Otherwise return null.
- Do not present either score as an objective hiring probability.

RESUME:
{resume[:14000]}

JOB DESCRIPTION:
{jd[:10000] if jd.strip() else "Not provided. Perform resume-only analysis."}
"""


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.title("⚙️ Configuration")

    st.markdown("### AI Engine")

    st.success("Gemini AI integration configured")

    st.caption(
        "CareerGPT uses the Gemini model configured in your .env file."
    )

    st.divider()

    st.markdown("### Supported formats")

    st.write("📄 PDF")
    st.write("📝 DOCX")
    st.write("📋 TXT job description")

    st.divider()

    st.caption("CareerGPT | Resume Intelligence")


# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.markdown(
    '<div class="section-title">📄 Upload Your Resume</div>',
    unsafe_allow_html=True
)

resume_file = st.file_uploader(
    "Upload your resume (PDF or DOCX)",
    type=["pdf", "docx"],
    key="resume_upload"
)

st.markdown(
    '<div class="section-title">💼 Job Description (Optional)</div>',
    unsafe_allow_html=True
)

jd_mode = st.radio(
    "Choose how to provide the job description",
    [
        "No job description (Resume Only)",
        "Paste job description",
        "Upload JD text file"
    ],
    horizontal=False
)

jd_text = ""

if jd_mode == "Paste job description":

    jd_text = st.text_area(
        "Paste the complete job description",
        height=220,
        placeholder="Paste the job description here..."
    )

elif jd_mode == "Upload JD text file":

    jd_file = st.file_uploader(
        "Upload job description TXT",
        type=["txt"],
        key="jd_upload"
    )

    if jd_file:
        jd_text = jd_file.getvalue().decode(
            "utf-8",
            errors="ignore"
        )


# --------------------------------------------------
# ANALYZE BUTTON
# --------------------------------------------------

st.divider()

analyze = st.button(
    "🚀 Analyze Resume",
    type="primary",
    use_container_width=True
)


if analyze:

    if not resume_file:

        st.error("Please upload your resume first.")

    elif (
        jd_mode == "Paste job description"
        and not jd_text.strip()
    ):

        st.error("Please paste a job description or select Resume Only.")

    else:

        with st.spinner("Extracting resume information..."):

            resume_text = extract_text(resume_file)

        if len(resume_text.strip()) < 30:

            st.error(
                "Could not extract enough text. "
                "Please upload a text-based PDF or DOCX."
            )

        else:

            with st.spinner(
                "Gemini is analyzing your resume. Please wait..."
            ):

                prompt = build_prompt(resume_text, jd_text)

                result = generate_json(prompt)

            if result:

                st.session_state["analysis"] = result
                st.session_state["analysis_mode"] = jd_mode
                st.session_state["ai_used"] = True
                st.session_state["resume_name"] = resume_file.name
                st.session_state["resume_text"] = resume_text

                st.success(
                    "Gemini successfully completed your resume analysis!"
                )

            else:

                error = get_last_error()

                st.error(
                    f"Gemini API error: {error or 'Unknown error'}"
                )

                result = fallback_analysis(
                    resume_text,
                    jd_text
                )

                st.session_state["analysis"] = result
                st.session_state["analysis_mode"] = jd_mode
                st.session_state["ai_used"] = False
                st.session_state["resume_name"] = resume_file.name
                st.session_state["resume_text"] = resume_text

                st.warning(
                    "Showing local keyword-based analysis instead."
                )


# --------------------------------------------------
# ANALYSIS RESULTS
# --------------------------------------------------

if "analysis" in st.session_state:

    a = st.session_state["analysis"]

    st.divider()

    st.markdown(
        '<div class="section-title">📊 Analysis Results</div>',
        unsafe_allow_html=True
    )

    if st.session_state.get("ai_used"):

        st.success("Analysis generated using Gemini AI.")

    else:

        st.warning("Local keyword-based analysis is being displayed.")

    match_score = a.get("match_score")

    if match_score is not None:

        st.metric(
            "Estimated Job Match Score",
            f"{clamp_score(match_score)}%"
        )

    else:

        st.info(
            "Resume-only analysis: no job matching score calculated."
        )

    quality_score = a.get("resume_quality_score")

    if quality_score is not None:

        st.metric(
            "Estimated Resume Quality Score",
            f"{clamp_score(quality_score)}/100"
        )

    # ----------------------------------------------
    # MAIN RESULTS
    # ----------------------------------------------

    left, right = st.columns(2)

    with left:

        display_list(
            "🧠 Technical Skills",
            a.get("technical_skills", [])
        )

        display_list(
            "🤝 Soft Skills",
            a.get("soft_skills", [])
        )

        display_list(
            "✅ Matching Skills / Terms",
            a.get("matching_skills_or_terms", [])
        )

        display_list(
            "⚠️ Potential Gaps",
            a.get("potential_gaps", [])
        )

    with right:

        st.markdown("### 📝 Resume Summary")

        st.write(
            a.get(
                "resume_summary",
                "No summary generated."
            )
        )

        display_list(
            "🎓 Education",
            a.get("education", [])
        )

        display_list(
            "💼 Experience Summary",
            a.get("experience_summary", [])
        )

    # ----------------------------------------------
    # PROJECT ANALYSIS
    # ----------------------------------------------

    st.markdown("### 🚀 Project Analysis")

    display_list(
        "Projects",
        a.get("projects_analysis", [])
    )

    # ----------------------------------------------
    # CAREER RECOMMENDATIONS
    # ----------------------------------------------

    st.markdown("### 🎯 Suitable Job Roles")

    display_list(
        "Recommended Career Roles",
        a.get("suitable_job_roles", [])
    )

    # ----------------------------------------------
    # RECOMMENDATIONS
    # ----------------------------------------------

    st.markdown("### 💡 Improvement Recommendations")

    display_list(
        "Personalized Recommendations",
        a.get("recommendations", [])
    )

    # ----------------------------------------------
    # INTERVIEW PREPARATION
    # ----------------------------------------------

    st.markdown("### 🎤 Interview Preparation")

    display_list(
        "Suggested Interview Topics",
        a.get("interview_topics", [])
    )

    # ----------------------------------------------
    # DOWNLOAD REPORT
    # ----------------------------------------------

    st.divider()

    st.markdown("### 📥 Download Your Analysis")

    report = {
        "project": "CareerGPT",
        "generated_at": datetime.now().isoformat(),
        "resume_file": st.session_state.get("resume_name"),
        "analysis_engine": (
            "Google Gemini"
            if st.session_state.get("ai_used")
            else "Local Keyword Analysis"
        ),
        "analysis_mode": st.session_state.get("analysis_mode"),
        "results": a
    }

    json_report = json.dumps(
        report,
        indent=4,
        ensure_ascii=False
    )

    st.download_button(
        label="⬇️ Download Analysis Report (JSON)",
        data=json_report,
        file_name="CareerGPT_Analysis_Report.json",
        mime="application/json",
        use_container_width=True
    )

    st.caption(
        "AI-generated analysis is advisory and should be reviewed "
        "before making career decisions."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#8992a5;">
        CareerGPT | AI-Powered Resume Intelligence<br>
        Built with Python, Streamlit and Google Gemini
    </div>
    """,
    unsafe_allow_html=True
)
