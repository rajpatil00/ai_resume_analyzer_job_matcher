
# TalentLens — AI Resume Analyzer & Job Matcher

A Streamlit resume analysis app that extracts text from PDF resumes, compares resume text with a job description, identifies matching/missing skills, checks common resume sections, and exports a text report.

## Features
- PDF resume upload and text extraction
- TF-IDF cosine similarity score
- Skills found in both resume and job description
- Missing/relevant skills checklist
- Resume section presence checklist
- Downloadable analysis report
- Custom responsive-style Streamlit interface

## Run locally
```bash
python -m venv venv
# Windows PowerShell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Use Render as a Python Web Service:
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT`

## Important
The current version uses local text processing and TF-IDF similarity. It does not call an LLM, does not guarantee ATS scoring, and does not predict hiring outcomes. Skill detection is based on a built-in keyword list and can miss synonyms or skills not listed.


# ai_resume_analyzer_job_matcher

