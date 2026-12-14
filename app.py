import os
import io

import streamlit as st
from groq import Groq
from pypdf import PdfReader
from docx import Document

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Resume Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS (dark, gradient, glassy cards)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

    .stApp {
        background: radial-gradient(circle at 15% 10%, #1b1450 0%, #0b0d1f 45%, #05060f 100%);
        color: #e8eaf6;
    }

    /* Hero */
    .hero {
        padding: 2.2rem 2rem;
        border-radius: 24px;
        background: linear-gradient(135deg, rgba(124,58,237,.35), rgba(6,182,212,.25));
        border: 1px solid rgba(255,255,255,.12);
        backdrop-filter: blur(14px);
        box-shadow: 0 10px 40px rgba(124,58,237,.25);
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .hero h1 {
        font-size: 2.8rem; font-weight: 700; margin: 0;
        background: linear-gradient(90deg, #a78bfa, #22d3ee, #f472b6);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero p { color: #c7d2fe; font-size: 1.05rem; margin: .5rem 0 0 0; }

    /* Cards */
    .card {
        padding: 1.2rem 1.4rem;
        border-radius: 18px;
        background: rgba(255,255,255,.05);
        border: 1px solid rgba(255,255,255,.1);
        margin-bottom: 1rem;
    }
    .card h3 { margin-top: 0; color: #a5b4fc; font-weight: 600; }

    /* Buttons */
    .stButton > button, .stDownloadButton > button {
        width: 100%;
        border: none;
        border-radius: 14px;
        padding: .75rem 1rem;
        font-weight: 600;
        color: white;
        background: linear-gradient(90deg, #7c3aed, #06b6d4);
        box-shadow: 0 6px 20px rgba(124,58,237,.35);
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 28px rgba(6,182,212,.45);
        color: white;
    }

    /* Inputs */
    .stTextArea textarea, .stTextInput input {
        background: rgba(255,255,255,.06) !important;
        color: #e8eaf6 !important;
        border-radius: 12px !important;
        border: 1px solid rgba(255,255,255,.15) !important;
    }

    section[data-testid="stSidebar"] {
        background: rgba(10,12,30,.85);
        border-right: 1px solid rgba(255,255,255,.08);
    }

    .footer { text-align: center; color: #8b93c9; font-size: .85rem; margin-top: 2rem; }
    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
MODELS = {
    "Llama 3.3 70B (best quality)": "llama-3.3-70b-versatile",
    "Llama 3.1 8B (fastest)": "llama-3.1-8b-instant",
}

TASKS = {
    "✨ Improve My Resume": (
        "You are an expert resume writer. Rewrite and improve the resume below. "
        "Use strong action verbs, quantify achievements where the resume gives numbers, "
        "keep it concise and ATS-friendly, and never invent facts. "
        "Return: 1) a short list of key problems found, 2) the full improved resume in clean Markdown."
    ),
    "📊 ATS Score & Feedback": (
        "You are an Applicant Tracking System expert. Evaluate the resume"
        " (against the job description if one is given). Return: "
        "1) an ATS score out of 100 with a one-line justification, "
        "2) strengths, 3) weaknesses, 4) missing keywords, 5) formatting issues, "
        "6) a prioritized list of fixes."
    ),
    "🎯 Tailor to Job Description": (
        "You are a career coach. Tailor the resume to the job description provided. "
        "Reorder and reword content to match the role, add relevant keywords naturally, "
        "and never invent experience. Return the full tailored resume in Markdown, "
        "followed by a short list of what you changed."
    ),
    "✉️ Cover Letter": (
        "You are a professional cover letter writer. Write a compelling, personalized "
        "one-page cover letter based on the resume (and the job description if given). "
        "Keep a confident, genuine tone and avoid clichés."
    ),
    "🎤 Interview Prep": (
        "You are an interview coach. Based on the resume (and job description if given), "
        "generate 10 likely interview questions (mix of behavioral, technical and "
        "role-specific) and, for each, a short tip or sample answer outline "
        "grounded in the candidate's actual experience."
    ),
}


def get_api_key() -> str:
    """Look for the key in Streamlit secrets, then env vars, then the sidebar."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "")


def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    data = uploaded_file.read()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    if name.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs).strip()
    return data.decode("utf-8", errors="ignore").strip()


def stream_groq(client: Groq, model: str, system_prompt: str, user_prompt: str, temperature: float):
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=4096,
        stream=True,
    )
    for chunk in stream:
        piece = chunk.choices[0].delta.content
        if piece:
            yield piece


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    api_key = get_api_key()
    if api_key:
        st.success("Groq API key loaded", icon="🔑")
    else:
        api_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Get a free key at console.groq.com. On Streamlit Cloud, store it in Secrets instead.",
        )

    model_label = st.selectbox("Model", list(MODELS.keys()))
    temperature = st.slider("Creativity", 0.0, 1.0, 0.4, 0.05)

    st.markdown("---")
    st.markdown("### 💡 Tips")
    st.caption(
        "• Upload a PDF, DOCX or TXT resume, or paste the text.\n\n"
        "• Add a job description for better ATS feedback and tailoring.\n\n"
        "• Always double-check AI output before sending it to employers."
    )

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>📄 AI Resume Assistant</h1>
        <p>Polish your resume, beat the ATS, and land more interviews, powered by Groq ⚡</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
left, right = st.columns(2, gap="large")

with left:
    st.markdown('<div class="card"><h3>1️⃣ Your Resume</h3></div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload resume", type=["pdf", "docx", "txt"], label_visibility="collapsed")

    resume_text = ""
    if uploaded is not None:
        try:
            resume_text = extract_text(uploaded)
            st.success(f"Loaded **{uploaded.name}** ({len(resume_text):,} characters)")
        except Exception as e:
            st.error(f"Could not read file: {e}")

    resume_text = st.text_area(
        "Or paste your resume text",
        value=resume_text,
        height=320,
        placeholder="Paste your resume here...",
    )

with right:
    st.markdown('<div class="card"><h3>2️⃣ Job Description (optional)</h3></div>', unsafe_allow_html=True)
    job_desc = st.text_area(
        "Job description",
        height=395,
        placeholder="Paste the job posting here for tailored results...",
        label_visibility="collapsed",
    )

st.markdown('<div class="card"><h3>3️⃣ What do you want to do?</h3></div>', unsafe_allow_html=True)
task = st.radio("Task", list(TASKS.keys()), horizontal=True, label_visibility="collapsed")

go = st.button("🚀 Generate")

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if go:
    if not api_key:
        st.error("Please add your Groq API key in the sidebar.")
    elif len(resume_text.strip()) < 50:
        st.warning("Please upload or paste a resume (at least a few lines).")
    elif task in ("🎯 Tailor to Job Description",) and not job_desc.strip():
        st.warning("Tailoring needs a job description. Paste one on the right.")
    else:
        user_prompt = f"RESUME:\n{resume_text.strip()}\n"
        if job_desc.strip():
            user_prompt += f"\nJOB DESCRIPTION:\n{job_desc.strip()}\n"

        try:
            client = Groq(api_key=api_key)
            st.markdown("## 🎉 Result")
            with st.container(border=True):
                result = st.write_stream(
                    stream_groq(client, MODELS[model_label], TASKS[task], user_prompt, temperature)
                )
            st.session_state["result"] = result
        except Exception as e:
            st.error(f"Groq API error: {e}")

if st.session_state.get("result"):
    st.download_button(
        "⬇️ Download result (.md)",
        data=st.session_state["result"],
        file_name="resume_assistant_output.md",
        mime="text/markdown",
    )

st.markdown(
    '<div class="footer">Built with Streamlit + Groq • Your resume is only sent to Groq to generate results</div>',
    unsafe_allow_html=True,
)
