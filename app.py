import re
from io import BytesIO
import streamlit as st
import fitz
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="TalentLens | Resume AI", page_icon="✦", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background: radial-gradient(circle at 8% 0%, #e8edff 0, transparent 30%), linear-gradient(135deg,#f7f8fc 0%,#f1f4fb 100%);}
.block-container {max-width:1200px;padding-top:2rem;padding-bottom:3rem;}
.hero {background:linear-gradient(115deg,#101b3c,#273d78 65%,#5369b8);padding:32px 36px;border-radius:24px;color:white;box-shadow:0 18px 45px rgba(35,53,105,.18);margin-bottom:24px;}
.hero h1 {font-family:Manrope,sans-serif;font-size:2.25rem;line-height:1.15;margin:0 0 8px 0;color:white;}
.hero p {color:#dce5ff;margin:0;font-size:1rem;}
.eyebrow {text-transform:uppercase;letter-spacing:2px;font-size:.72rem;font-weight:800;color:#aebfff;margin-bottom:12px;}
.panel {background:rgba(255,255,255,.88);border:1px solid #e5e9f4;border-radius:18px;padding:22px;box-shadow:0 8px 24px rgba(35,49,86,.055);}
.metric {background:white;border:1px solid #e6eaf3;border-radius:16px;padding:18px 20px;box-shadow:0 5px 18px rgba(35,49,86,.04);}
.metric-label {font-size:.78rem;color:#77819b;font-weight:700;text-transform:uppercase;letter-spacing:.7px;}
.metric-value {font-family:Manrope,sans-serif;font-size:1.8rem;font-weight:800;color:#18264d;margin-top:5px;}
.section-title {font-family:Manrope,sans-serif;color:#17254b;font-size:1.2rem;font-weight:800;margin:4px 0 12px;}
.muted {color:#74809a;font-size:.9rem;}
.chip {display:inline-block;background:#edf1ff;color:#344d9b;border:1px solid #dce4ff;border-radius:30px;padding:6px 11px;margin:4px 5px 4px 0;font-size:.82rem;font-weight:700;}
.good {background:#e9f8f0;color:#167348;border-color:#d1efdf;}
.warn {background:#fff4e5;color:#99600b;border-color:#ffe6bf;}
div.stButton>button {border-radius:12px;border:0;background:linear-gradient(110deg,#334fbd,#6478d8);color:white;font-weight:800;padding:.7rem 1.2rem;box-shadow:0 7px 18px rgba(68,91,190,.2);}
div.stButton>button:hover {background:linear-gradient(110deg,#263f9e,#5368c8);color:white;}
[data-testid="stFileUploader"] {background:#f8f9ff;border:1px dashed #b8c5ef;border-radius:14px;padding:12px;}
.stTextArea textarea {border-radius:12px;}
hr {border-color:#e8ebf3;}
</style>
""", unsafe_allow_html=True)

SKILLS = [
    "python","sql","excel","power bi","tableau","machine learning","deep learning",
    "data analysis","data visualization","pandas","numpy","scikit-learn","tensorflow",
    "pytorch","nlp","computer vision","statistics","communication","leadership",
    "project management","aws","azure","git","github","streamlit","flask","django",
    "java","c++","javascript","html","css","react","mysql","postgresql","mongodb",
    " etl","data cleaning","data preprocessing","generative ai","llm","prompt engineering"
]

def extract_pdf(uploaded_file):
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    return "\n".join(page.get_text() for page in doc)

def clean_text(text):
    text = re.sub(r"\s+", " ", text or "")
    return text.strip()

def find_skills(text):
    low = clean_text(text).lower()
    found = []
    for skill in SKILLS:
        s = skill.strip()
        if s and re.search(r"(?<![a-z0-9+#])" + re.escape(s) + r"(?![a-z0-9+#])", low):
            found.append(s)
    return sorted(set(found))

def match_score(resume, jd):
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2))
    matrix = vec.fit_transform([resume, jd])
    return round(float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0]) * 100)

def section_presence(text):
    low = text.lower()
    sections = {
        "Contact details": any(x in low for x in ["email", "phone", "linkedin"]),
        "Education": "education" in low or "university" in low or "college" in low,
        "Experience": any(x in low for x in ["experience", "internship", "employment"]),
        "Projects": "project" in low,
        "Skills": "skills" in low or "technical skills" in low,
        "Certifications": "certification" in low or "certificate" in low,
    }
    return sections

def chip_list(items, cls=""):
    if not items:
        return '<span class="muted">No clear matches detected.</span>'
    return "".join(f'<span class="chip {cls}">{s.title()}</span>' for s in items)

st.markdown("""
<div class="hero">
  <div class="eyebrow">✦ SMART CAREER TOOLKIT</div>
  <h1>TalentLens</h1>
  <p>Understand your resume. Discover your skill gaps. Move closer to your next opportunity.</p>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1, 1.15], gap="large")
with left:
    st.markdown('<div class="section-title">01 · Upload your resume</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Choose a PDF resume", type=["pdf"], help="For best results, use a text-based PDF.")
    st.markdown('<div class="muted">Your resume is processed in this app session for analysis.</div>', unsafe_allow_html=True)
    if uploaded:
        st.success(f"Ready to analyze: {uploaded.name}")
with right:
    st.markdown('<div class="section-title">02 · Add the target job</div>', unsafe_allow_html=True)
    jd = st.text_area("Paste the job description", height=190, placeholder="Paste the job responsibilities, required skills, qualifications and experience...")

analyze = st.button("✦ Analyze resume & match job", use_container_width=True, disabled=not (uploaded and jd.strip()))

if analyze:
    try:
        resume_text = clean_text(extract_pdf(uploaded))
        jd_text = clean_text(jd)
        if len(resume_text) < 40:
            st.error("We couldn't extract enough text. Please upload a text-based PDF rather than a scanned image.")
            st.stop()
        score = match_score(resume_text, jd_text)
        resume_skills = find_skills(resume_text)
        jd_skills = find_skills(jd_text)
        matched = sorted(set(resume_skills) & set(jd_skills))
        missing = sorted(set(jd_skills) - set(resume_skills))
        sections = section_presence(resume_text)

        st.markdown("---")
        st.markdown('<div class="section-title">Your match overview</div>', unsafe_allow_html=True)
        a,b,c,d = st.columns(4)
        with a: st.markdown(f'<div class="metric"><div class="metric-label">Overall text match</div><div class="metric-value">{score}%</div></div>', unsafe_allow_html=True)
        with b: st.markdown(f'<div class="metric"><div class="metric-label">Matched skills</div><div class="metric-value">{len(matched)}</div></div>', unsafe_allow_html=True)
        with c: st.markdown(f'<div class="metric"><div class="metric-label">Skill gaps</div><div class="metric-value">{len(missing)}</div></div>', unsafe_allow_html=True)
        with d: st.markdown(f'<div class="metric"><div class="metric-label">Resume sections</div><div class="metric-value">{sum(sections.values())}/6</div></div>', unsafe_allow_html=True)

        st.progress(score / 100, text=f"Text similarity score: {score}% · TF-IDF cosine similarity")
        st.caption("This is a keyword/text similarity estimate, not an employer ATS score or a hiring prediction.")

        col1,col2 = st.columns(2, gap="large")
        with col1:
            st.markdown('<div class="panel"><div class="section-title">✓ Skills found in both</div>'+chip_list(matched,"good")+'</div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="panel"><div class="section-title">＋ Skills to strengthen</div>'+chip_list(missing,"warn")+'</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col3,col4 = st.columns([1,1], gap="large")
        with col3:
            st.markdown('<div class="panel"><div class="section-title">Resume section checklist</div></div>', unsafe_allow_html=True)
            section_df = pd.DataFrame([{"Section": k, "Detected": "Present" if v else "Not detected"} for k,v in sections.items()])
            st.dataframe(section_df, hide_index=True, use_container_width=True)
        with col4:
            st.markdown('<div class="panel"><div class="section-title">Recommended next steps</div><div class="muted">Use these suggestions to tailor your resume truthfully.</div></div>', unsafe_allow_html=True)
            suggestions = []
            if missing: suggestions.append("Add evidence for relevant missing skills only if you genuinely have that experience.")
            if not sections["Projects"]: suggestions.append("Add a Projects section with outcomes, tools and your contribution.")
            if not sections["Experience"]: suggestions.append("Make your internship, work or practical experience easy to find.")
            if not sections["Contact details"]: suggestions.append("Make your email and phone number easy to find.")
            suggestions.append("Mirror important job-description terms where they accurately describe your work.")
            for s in suggestions: st.markdown(f"- {s}")

        report = f"""TALENTLENS - RESUME MATCH REPORT

Match score: {score}%
Matched skills: {', '.join(matched) if matched else 'None detected'}
Skills to strengthen: {', '.join(missing) if missing else 'None detected'}

Resume sections:
""" + "\n".join(f"- {k}: {'Present' if v else 'Not detected'}" for k,v in sections.items()) + """

Note: The match score is a TF-IDF text similarity estimate. It is not an employer ATS score or a hiring prediction.
"""
        st.download_button("⬇ Download analysis report", report, file_name="talentlens_resume_report.txt", mime="text/plain")
    except Exception as e:
        st.error(f"Analysis failed: {e}")

st.markdown("---")
st.markdown('<div style="text-align:center;color:#8791a8;font-size:.8rem">TALENTLENS · Resume insights made clear · Built with Python & Streamlit</div>', unsafe_allow_html=True)
