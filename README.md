# 🎯 CareerGPT – LLM-Powered Resume Intelligence

CareerGPT is an AI-powered resume analysis and job-matching application built using Python, Streamlit and Google's Gemini API.

It analyzes resumes, identifies relevant skills, detects potential skill gaps and generates personalized career recommendations using Large Language Models (LLMs).

## ✨ Features

- **Resume Parsing:** Extracts text from PDF and DOCX resumes.
- **LLM-Powered Analysis:** Uses Google Gemini for intelligent resume evaluation.
- **Job Matching:** Compares resumes against job descriptions.
- **Skill Gap Detection:** Identifies matching skills and missing qualifications.
- **Resume Quality Evaluation:** Provides an estimated resume quality score.
- **Interview Preparation:** Suggests relevant interview topics.
- **Fallback Analysis:** Uses local keyword matching when the LLM is unavailable.
- **JSON Export:** Downloads analysis results.

## 🛠️ Tech Stack

- Python
- Streamlit
- Google Gemini API
- Large Language Models (LLMs)
- Prompt Engineering
- PyPDF
- python-docx
- JSON

## 🏗️ Architecture

1. User uploads a resume.
2. The application extracts resume text.
3. The user provides an optional job description.
4. Gemini analyzes the resume and job requirements.
5. The application generates structured JSON results.
6. Results are displayed with recommendations and downloadable reports.

## 🚀 Run Locally

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd CareerGPT
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
LLM_API_KEY=your_gemini_api_key
LLM_MODEL=gemini-3.5-flash-lite
```

Start the application:

```bash
streamlit run app.py
```

## 🔐 Security

- API credentials are stored in environment variables.
- The `.env` file must never be committed to GitHub.
- Resume documents should be handled with appropriate privacy precautions.

## 📊 Project Highlights

- Integrated a real LLM API into a working application.
- Implemented structured JSON generation.
- Developed a fallback analysis mechanism.
- Built an interactive resume intelligence interface.

## ⚠️ Disclaimer

CareerGPT provides heuristic career guidance and estimated matching scores. It does not guarantee ATS compatibility, interview selection or employment.

## 👩‍💻 Author

**Prarthana Gopinath A**

GitHub: https://github.com/24prarthana

LinkedIn: https://linkedin.com/in/prarthana-gopinath
