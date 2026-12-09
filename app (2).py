import json
import os
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="GPGC Timergara — Gemini AI Assistant",
    page_icon="🎓",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
TXT_DATASET_PATH = BASE_DIR / "gpgc_timergara_dataset.txt"

DEFAULT_COLLEGE_INFO = {
    "College Name": "Government Post Graduate College Timergara (GPGC Timergara)",
    "City / Tehsil": "Timergara",
    "District": "District Lower Dir",
    "Province": "Khyber Pakhtunkhwa (KP), Pakistan",
    "KP HED College ID": "51",
    "Phone": "0945-821530",
    "Official Email": "principal_gpgctmg@yahoo.com",
    "Admissions Portal": "admission.hed.gkp.pk (College ID 51)",
}

DEFAULT_PROGRAMS = [
    {"Program": "Arts/Humanities", "Level": "Intermediate", "Stream": "Arts & Humanities", "Duration": "2 Years"},
    {"Program": "Pre-Medical", "Level": "Intermediate", "Stream": "Natural Sciences", "Duration": "2 Years"},
    {"Program": "Pre-Engineering", "Level": "Intermediate", "Stream": "Engineering / Math", "Duration": "2 Years"},
    {"Program": "Computer Sciences", "Level": "Intermediate", "Stream": "Computing & IT", "Duration": "2 Years"},
    {"Program": "Associate Degree of Computer Science", "Level": "Associate Degree", "Stream": "Computing & IT", "Duration": "2 Years"},
    {"Program": "BS Botany", "Level": "BS (4-Year)", "Stream": "Natural Sciences", "Duration": "4 Years"},
    {"Program": "BS Chemistry", "Level": "BS (4-Year)", "Stream": "Natural Sciences", "Duration": "4 Years"},
    {"Program": "BS Computer Science", "Level": "BS (4-Year)", "Stream": "Computing & IT", "Duration": "4 Years"},
    {"Program": "BS Economics", "Level": "BS (4-Year)", "Stream": "Social Sciences", "Duration": "4 Years"},
    {"Program": "BS English", "Level": "BS (4-Year)", "Stream": "Arts & Humanities", "Duration": "4 Years"},
    {"Program": "BS Health & Physical Education / Sports Science & Physical Education", "Level": "BS (4-Year)", "Stream": "Health & Sports Sciences", "Duration": "4 Years"},
    {"Program": "BS History", "Level": "BS (4-Year)", "Stream": "Arts & Humanities", "Duration": "4 Years"},
    {"Program": "BS Islamic Studies", "Level": "BS (4-Year)", "Stream": "Islamic & Religious Studies", "Duration": "4 Years"},
    {"Program": "BS Mathematics", "Level": "BS (4-Year)", "Stream": "Mathematical Sciences", "Duration": "4 Years"},
    {"Program": "BS Pakistan Studies", "Level": "BS (4-Year)", "Stream": "Social Sciences", "Duration": "4 Years"},
    {"Program": "BS Pashto", "Level": "BS (4-Year)", "Stream": "Languages & Literature", "Duration": "4 Years"},
    {"Program": "BS Physics", "Level": "BS (4-Year)", "Stream": "Natural Sciences", "Duration": "4 Years"},
    {"Program": "BS Political Science", "Level": "BS (4-Year)", "Stream": "Social Sciences", "Duration": "4 Years"},
    {"Program": "BS Sociology", "Level": "BS (4-Year)", "Stream": "Social Sciences", "Duration": "4 Years"},
    {"Program": "BS Urdu", "Level": "BS (4-Year)", "Stream": "Languages & Literature", "Duration": "4 Years"},
    {"Program": "BS Zoology", "Level": "BS (4-Year)", "Stream": "Natural Sciences", "Duration": "4 Years"},
]

DEFAULT_DEPARTMENTS = [
    {"Department": "Department of Arabic", "Faculty Group": "Languages & Humanities"},
    {"Department": "Department of Archeology", "Faculty Group": "Social Sciences & Heritage"},
    {"Department": "Department of Botany", "Faculty Group": "Biological & Natural Sciences"},
    {"Department": "Department of Chemistry", "Faculty Group": "Chemical & Physical Sciences"},
    {"Department": "Department of Computer Science", "Faculty Group": "Computing & Information Sciences"},
    {"Department": "Department of Economics", "Faculty Group": "Social Sciences"},
    {"Department": "Department of English", "Faculty Group": "Languages & Humanities"},
    {"Department": "Department of Geography", "Faculty Group": "Earth & Social Sciences"},
    {"Department": "Department of History", "Faculty Group": "Arts & Humanities"},
    {"Department": "Department of HPE", "Faculty Group": "Health & Physical Education"},
    {"Department": "Department of Islamic Studies", "Faculty Group": "Islamic & Religious Studies"},
    {"Department": "Department of Law", "Faculty Group": "Legal & Social Studies"},
    {"Department": "Department of Mathematics", "Faculty Group": "Mathematical Sciences"},
    {"Department": "Department of Pakistan Studies", "Faculty Group": "Social Sciences"},
    {"Department": "Department of Pashto", "Faculty Group": "Languages & Literature"},
    {"Department": "Department of Physics", "Faculty Group": "Physical Sciences"},
]


def get_backend_api_key() -> str:
    """Read Gemini API key strictly from backend secrets or environment variables."""
    try:
        if "GEMINI_API_KEY" in st.secrets and str(st.secrets["GEMINI_API_KEY"]).strip():
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


@st.cache_data(show_spinner=False)
def read_txt_knowledge(txt_path_str: str) -> str:
    """Read knowledge directly from gpgc_timergara_dataset.txt in the same folder."""
    path = Path(txt_path_str)
    if path.exists() and path.is_file():
        return path.read_text(encoding="utf-8")
    return ""


def build_knowledge_context(raw_txt: str) -> str:
    if raw_txt.strip():
        return (
            "You are a helpful, accurate assistant for Government Post Graduate College Timergara "
            "(GPGC Timergara), District Lower Dir, Khyber Pakhtunkhwa, Pakistan. "
            "Answer strictly using the knowledge from the text file below. "
            "If information is missing from the text file, state clearly that it is not listed in the file.\n\n"
            f"KNOWLEDGE BASE (gpgc_timergara_dataset.txt):\n{raw_txt}"
        )
    fallback_blob = {
        "college_profile": DEFAULT_COLLEGE_INFO,
        "programs": DEFAULT_PROGRAMS,
        "departments": DEFAULT_DEPARTMENTS,
    }
    return (
        "You are a helpful, accurate assistant for Government Post Graduate College Timergara "
        "(GPGC Timergara). Answer strictly using the data below.\n\n"
        f"KNOWLEDGE BASE:\n{json.dumps(fallback_blob, indent=2)}"
    )


def _normalize_model_id(name: str) -> str:
    return name.removeprefix("models/").strip()


@st.cache_data(ttl=3600, show_spinner=False)
def discover_gemini_models(api_key: str) -> list[str]:
    """Dynamically discover available Gemini models that support content generation."""
    preferred_fallbacks = [
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
    ]
    if not api_key:
        return preferred_fallbacks

    discovered: list[str] = []

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        for m in client.models.list():
            m_id = _normalize_model_id(getattr(m, "name", "") or "")
            if not m_id.startswith("gemini"):
                continue
            supported = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            supported_str = [str(a).lower() for a in supported]
            if not supported_str or any(k in a for a in supported_str for k in ("generate", "content")):
                if m_id not in discovered:
                    discovered.append(m_id)
    except Exception:
        pass

    if not discovered:
        try:
            import google.generativeai as genai_legacy

            genai_legacy.configure(api_key=api_key)
            for m in genai_legacy.list_models():
                m_id = _normalize_model_id(getattr(m, "name", "") or "")
                methods = [str(x).lower() for x in (getattr(m, "supported_generation_methods", None) or [])]
                if m_id.startswith("gemini") and ("generatecontent" in methods or not methods):
                    if m_id not in discovered:
                        discovered.append(m_id)
        except Exception:
            pass

    # Order preferred models first, followed by any other discovered Gemini models
    ordered = [m for m in preferred_fallbacks if m in discovered] + [
        m for m in discovered if m not in preferred_fallbacks
    ]
    return ordered if ordered else preferred_fallbacks


def ask_gemini_auto_model(api_key: str, knowledge_context: str, user_question: str) -> tuple[str, str]:
    """Try available Gemini models automatically until one succeeds."""
    if not api_key:
        return (
            "⚠️ Backend API key (`GEMINI_API_KEY`) is not configured. Add `GEMINI_API_KEY` to "
            "`.streamlit/secrets.toml` (or Streamlit Cloud Secrets) or environment variables.",
            "none",
        )

    prompt = f"{knowledge_context}\n\nUSER QUESTION: {user_question}"
    candidate_models = discover_gemini_models(api_key)
    errors: list[str] = []

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        for model_id in candidate_models:
            try:
                response = client.models.generate_content(model=model_id, contents=prompt)
                text = getattr(response, "text", None)
                if text and text.strip():
                    return text.strip(), model_id
            except Exception as exc:
                errors.append(f"{model_id}: {exc}")
    except ImportError:
        errors.append("google-genai not installed")

    try:
        import google.generativeai as genai_legacy

        genai_legacy.configure(api_key=api_key)
        for model_id in candidate_models:
            try:
                model = genai_legacy.GenerativeModel(model_id)
                response = model.generate_content(prompt)
                text = getattr(response, "text", None)
                if text and text.strip():
                    return text.strip(), model_id
            except Exception as exc:
                errors.append(f"legacy/{model_id}: {exc}")
    except ImportError:
        errors.append("google-generativeai not installed")

    return "❌ Could not get a response from available Gemini models: " + " | ".join(errors[-3:]), "auto-failed"


# ---------------------------------------------------------------------------
# App UI (No API key input, no model selector, no dataset file uploader)
# ---------------------------------------------------------------------------
api_key = get_backend_api_key()
raw_txt = read_txt_knowledge(str(TXT_DATASET_PATH))
knowledge_context = build_knowledge_context(raw_txt)

st.title("🎓 GPGC Timergara — Gemini AI Assistant")
st.caption("Backend Secrets Auth • Automatic Gemini Model Routing • Knowledge Loaded from `gpgc_timergara_dataset.txt`")

if not raw_txt.strip():
    st.warning(
        f"`gpgc_timergara_dataset.txt` was not found at `{TXT_DATASET_PATH}`. "
        "Place `gpgc_timergara_dataset.txt` in the same folder as `app.py`."
    )

programs_df = pd.DataFrame(DEFAULT_PROGRAMS)
departments_df = pd.DataFrame(DEFAULT_DEPARTMENTS)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Programs", len(programs_df))
m2.metric("BS (4-Year)", int((programs_df["Level"] == "BS (4-Year)").sum()))
m3.metric("Intermediate", int((programs_df["Level"] == "Intermediate").sum()))
m4.metric("Departments", len(departments_df))

st.divider()

tab_chat, tab_kb, tab_tables = st.tabs(["💬 Ask Gemini", "📄 Knowledge File (.txt)", "📊 Programs & Departments"])

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("model_used"):
                st.caption(f"Answered via: `{msg['model_used']}`")

    prompt_text = st.chat_input("Ask anything about GPGC Timergara programs, departments, or contact info...")
    if prompt_text:
        st.session_state.messages.append({"role": "user", "content": prompt_text})
        with st.chat_message("user"):
            st.markdown(prompt_text)

        with st.chat_message("assistant"):
            with st.spinner("Thinking with Gemini..."):
                answer, model_used = ask_gemini_auto_model(api_key, knowledge_context, prompt_text)
            st.markdown(answer)
            st.caption(f"Answered via: `{model_used}`")
            st.session_state.messages.append({"role": "assistant", "content": answer, "model_used": model_used})

with tab_kb:
    st.subheader("Knowledge Source (`gpgc_timergara_dataset.txt`)")
    st.text_area("Loaded Text Knowledge", value=raw_txt, height=400, disabled=True)

with tab_tables:
    st.subheader("Academic Programs")
    st.dataframe(programs_df, use_container_width=True, hide_index=True)
    st.subheader("Departments")
    st.dataframe(departments_df, use_container_width=True, hide_index=True)
