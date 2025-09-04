import streamlit as st
import pandas as pd
from pathlib import Path

from src.text_utils import read_text_from_upload, load_skills
from src.matcher import match_resume_to_jd

st.set_page_config(page_title="Resume ↔ JD Matcher", page_icon="🧠", layout="centered")
st.title("🧠 Resume ↔ Job Description Matcher")
st.caption("Upload one or many resumes (PDF/DOCX/TXT), paste or upload a JD, and get match scores + skill gaps.")

# ---- Sidebar settings ----
with st.sidebar:
    st.header("Settings")
    method = st.radio("Similarity", ["TF-IDF (fast)", "Embeddings (semantic)"], index=0)
    method_key = "tfidf" if method.startswith("TF-IDF") else "emb"
    skills_path = st.text_input("Skills JSON path", value="skills/base_skills.json")
    st.caption("Edit this file to add domain skills + aliases.")
    st.divider()
    st.write("Tips:")
    st.write("- Use Embeddings for better meaning match")
    st.write("- Update skills for your domain")

# ---- Inputs ----
st.subheader("Job Description (JD)")
jd_col1, jd_col2 = st.columns(2)
with jd_col1:
    jd_text_area = st.text_area("Paste JD text", height=160)
with jd_col2:
    jd_file = st.file_uploader("...or upload JD file", type=["txt","pdf","docx"], key="jd_upl")

jd_text = ""
if jd_file is not None:
    jd_text = read_text_from_upload(jd_file)
else:
    jd_text = jd_text_area

st.subheader("Resumes")
resumes = st.file_uploader("Upload one or more resumes", type=["txt","pdf","docx"], accept_multiple_files=True)

# ---- Run ----
if st.button("⚡ Compute Matches", use_container_width=True):
    if not jd_text.strip():
        st.warning("Please provide the JD (paste text or upload a file).")
    elif not resumes:
        st.warning("Please upload at least one resume.")
    else:
        skills, aliases = load_skills(skills_path if Path(skills_path).exists() else None)
        rows = []
        details = {}

        for upl in resumes:
            try:
                resume_text = read_text_from_upload(upl)
                result = match_resume_to_jd(resume_text, jd_text, skills, aliases, method=method_key)
                rows.append({
                    "resume_file": upl.name,
                    "similarity_pct": result["similarity_pct"],
                    "method": result["method"],
                    "overlap_skills": ", ".join(result["overlap_skills"]),
                    "gap_skills": ", ".join(result["gap_skills"]),
                    "resume_only_skills": ", ".join(result["resume_only_skills"])
                })
                details[upl.name] = result
            except Exception as e:
                rows.append({
                    "resume_file": upl.name,
                    "similarity_pct": 0,
                    "method": method_key,
                    "overlap_skills": "",
                    "gap_skills": f"ERROR: {e}",
                    "resume_only_skills": ""
                })

        df = pd.DataFrame(rows).sort_values(by="similarity_pct", ascending=False, ignore_index=True)
        st.success(f"Matched {len(df)} resume(s). Top result: {df.iloc[0]['resume_file']} ({df.iloc[0]['similarity_pct']}%).")
        st.dataframe(df, use_container_width=True)

        # CSV download
        st.download_button(
            "⬇️ Download results (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="resume_jd_matches.csv",
            mime="text/csv",
            use_container_width=True
        )

        # Expanders with per-resume details
        st.subheader("Details")
        for name in df["resume_file"]:
            r = details.get(name)
            if not r:
                continue
            with st.expander(f"🔎 {name} — {r['similarity_pct']}% ({r['method']})"):
                st.write("**JD-required skills detected:**", ", ".join(r["jd_required_skills"]) or "—")
                st.write("**Overlap skills:**", ", ".join(r["overlap_skills"]) or "—")
                st.write("**Gap skills:**", ", ".join(r["gap_skills"]) or "—")
                st.write("**Resume-only skills:**", ", ".join(r["resume_only_skills"]) or "—")
