import json
import os
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="GPGC Timergara — Gemini AI & Dataset Hub",
    page_icon="🎓",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TXT_PATH = BASE_DIR / "gpgc_timergara_dataset.txt"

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


def load_txt_dataset(txt_path: Path) -> str:
    if txt_path.exists():
        return txt_path.read_text(encoding="utf-8")
    return ""


def load_tables(uploaded_file):
    programs_df = pd.DataFrame(DEFAULT_PROGRAMS)
    departments_df = pd.DataFrame(DEFAULT_DEPARTMENTS)

    if uploaded_file is not None:
        try:
            name = uploaded_file.name.lower()
            if name.endswith(".csv"):
                df = pd.read_csv(uploaded_file)
                if not df.empty:
                    programs_df = df
            elif name.endswith(".xlsx"):
                xls = pd.ExcelFile(uploaded_file)
                if "Programs" in xls.sheet_names:
                    p_raw = pd.read_excel(xls, sheet_name="Programs", skiprows=4).dropna(how="all")
                    if "Program Title" in p_raw.columns:
                        p_clean = p_raw[p_raw["Program Title"].astype(str).str.lower() != "total listed programs"]
                        if not p_clean.empty:
                            programs_df = p_clean.rename(
                                columns={
                                    "Program Title": "Program",
                                    "Study Level": "Level",
                                    "Stream / Category": "Stream",
                                    "Typical Duration": "Duration",
                                }
                            )[["Program", "Level", "Stream", "Duration"]].dropna(how="all")
                if "Departments" in xls.sheet_names:
                    d_raw = pd.read_excel(xls, sheet_name="Departments", skiprows=4).dropna(how="all")
                    if "Department Name" in d_raw.columns:
                        d_clean = d_raw[d_raw["Department Name"].astype(str).str.lower() != "total departments"]
                        if not d_clean.empty:
                            departments_df = d_clean.rename(
                                columns={"Department Name": "Department"}
                            )[["Department", "Faculty Group"]].dropna(how="all")
        except Exception as exc:
            st.sidebar.warning(f"Could not parse uploaded file ({exc}); using built-in GPGC data.")

    return programs_df.reset_index(drop=True), departments_df.reset_index(drop=True)


def build_context(raw_txt: str, programs_df: pd.DataFrame, departments_df: pd.DataFrame) -> str:
    if raw_txt.strip():
        return (
            "You are an academic assistant for Government Post Graduate College Timergara (GPGC Timergara), "
            "District Lower Dir, Khyber Pakhtunkhwa, Pakistan. Answer questions accurately using ONLY the "
            "dataset below. If something is not listed, state that clearly.\n\n"
            f"DATASET FILE (gpgc_timergara_dataset.txt):\n{raw_txt}"
        )
    return (
        "You are an academic assistant for Government Post Graduate College Timergara (GPGC Timergara). "
        "Answer questions accurately using ONLY the data below.\n\n"
        f"COLLEGE PROFILE:\n{json.dumps(DEFAULT_COLLEGE_INFO, indent=2)}\n\n"
        f"PROGRAMS:\n{programs_df.to_json(orient='records', indent=2)}\n\n"
        f"DEPARTMENTS:\n{departments_df.to_json(orient='records', indent=2)}"
    )


def ask_gemini(api_key: str, model_name: str, context: str, question: str) -> str:
    if not api_key or not api_key.strip():
        return (
            "⚠️ **No Gemini API Key found.** Add `GEMINI_API_KEY` in Streamlit Secrets / environment "
            "variables, or paste it in the sidebar to ask Gemini live."
        )

    prompt = f"{context}\n\nUSER QUESTION: {question}"

    try:
        from google import genai

        client = genai.Client(api_key=api_key.strip())
        response = client.models.generate_content(model=model_name, contents=prompt)
        return response.text or "No response returned."
    except ImportError:
        pass
    except Exception as exc:
        return f"❌ Gemini API error: {exc}"

    try:
        import google.generativeai as genai_legacy

        genai_legacy.configure(api_key=api_key.strip())
        model = genai_legacy.GenerativeModel(model_name)
        response = model.generate_content(prompt)
        return response.text or "No response returned."
    except ImportError:
        return "❌ Missing Gemini SDK. Add `google-genai` to `requirements.txt`."
    except Exception as exc:
        return f"❌ Gemini API error: {exc}"


st.sidebar.title("⚙️ Gemini & Folder Setup")

env_key = os.getenv("GEMINI_API_KEY", "")
if not env_key and "GEMINI_API_KEY" in st.secrets:
    env_key = str(st.secrets["GEMINI_API_KEY"])

api_key = st.sidebar.text_input("Gemini API Key", value=env_key, type="password")
model_name = st.sidebar.selectbox("Gemini Model", ["gemini-2.5-flash", "gemini-2.5-pro"], index=0)
uploaded_file = st.sidebar.file_uploader("Upload Custom .txt, .xlsx, or .csv", type=["txt", "xlsx", "csv"])

raw_txt = load_txt_dataset(DEFAULT_TXT_PATH)
if uploaded_file is not None and uploaded_file.name.lower().endswith(".txt"):
    raw_txt = uploaded_file.getvalue().decode("utf-8", errors="replace")

programs_df, departments_df = load_tables(uploaded_file)
context_text = build_context(raw_txt, programs_df, departments_df)

st.title("🎓 GPGC Timergara — Gemini Web App")
st.caption("Same-folder `app.py` + `gpgc_timergara_dataset.txt` ready for GitHub & Streamlit Cloud")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Programs", len(programs_df))
c2.metric("BS (4-Year) Programs", int((programs_df["Level"] == "BS (4-Year)").sum()))
c3.metric("Intermediate Programs", int((programs_df["Level"] == "Intermediate").sum()))
c4.metric("Departments", len(departments_df))

st.divider()

tab_ai, tab_txt, tab_tables = st.tabs(["🤖 Ask Gemini", "📄 Dataset (.txt)", "📊 Programs & Departments"])

with tab_ai:
    st.subheader("Ask Gemini Using `gpgc_timergara_dataset.txt`")
    sample_q = st.selectbox(
        "Sample Questions",
        [
            "List all BS (4-Year) programs offered at GPGC Timergara.",
            "Which departments exist at GPGC Timergara?",
            "What are the contact details and admissions portal for GPGC Timergara?",
        ],
    )
    q_input = st.text_area("Enter your question", value=sample_q, height=85)
    if st.button("✨ Ask Gemini", type="primary"):
        if q_input.strip():
            with st.spinner("Generating answer with Gemini..."):
                reply = ask_gemini(api_key, model_name, context_text, q_input.strip())
            st.markdown(reply)

with tab_txt:
    st.subheader("Raw Dataset File (`gpgc_timergara_dataset.txt`)")
    st.text_area("Dataset Content", value=raw_txt, height=420)

with tab_tables:
    st.subheader("Programs")
    st.dataframe(programs_df, use_container_width=True, hide_index=True)
    st.subheader("Departments")
    st.dataframe(departments_df, use_container_width=True, hide_index=True)
