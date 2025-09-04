import re
import json
from io import BytesIO
from typing import Dict, List, Tuple, Optional

def clean_text(t: str) -> str:
    t = t.lower()
    t = re.sub(r"\s+", " ", t).strip()
    return t

def load_skills(skills_json_path: Optional[str]) -> Tuple[List[str], Dict[str, str]]:
    if not skills_json_path:
        return [], {}
    with open(skills_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    skills = [s.lower() for s in data.get("skills", [])]
    aliases = {k.lower(): v.lower() for k, v in data.get("aliases", {}).items()}
    # ensure alias targets are in skills
    for v in aliases.values():
        if v not in skills:
            skills.append(v)
    return skills, aliases

def canonicalize(text: str, aliases: Dict[str, str]) -> str:
    t = " " + clean_text(text) + " "
    for alias in sorted(aliases.keys(), key=len, reverse=True):
        canon = aliases[alias]
        t = t.replace(f" {alias} ", f" {canon} ")
    return t.strip()

def extract_skills(text: str, skills: List[str], aliases: Dict[str, str]) -> Tuple[List[str], List[str]]:
    if not skills:
        return [], []
    t = " " + canonicalize(text, aliases) + " "
    found = []
    for s in skills:
        pat = r"(?<!\w)" + re.escape(s) + r"(?!\w)"
        if re.search(pat, t):
            found.append(s)
    missing = [s for s in skills if s not in found]
    return sorted(set(found)), sorted(set(missing))

# ---------- file ingestion (TXT/PDF/DOCX + Streamlit uploaders) ----------

def read_text_from_path(path: str) -> str:
    import pathlib
    p = pathlib.Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    ext = p.suffix.lower()
    if ext == ".txt":
        return p.read_text(encoding="utf-8", errors="ignore")
    if ext == ".pdf":
        from PyPDF2 import PdfReader
        reader = PdfReader(str(p))
        return "\n".join([(pg.extract_text() or "") for pg in reader.pages])
    if ext == ".docx":
        import docx
        d = docx.Document(str(p))
        return "\n".join([para.text for para in d.paragraphs])
    return p.read_text(encoding="utf-8", errors="ignore")

def read_text_from_upload(uploaded_file) -> str:
    """uploaded_file is a Streamlit UploadedFile; detect extension by name."""
    name = uploaded_file.name.lower()
    if name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")
    if name.endswith(".pdf"):
        from PyPDF2 import PdfReader
        reader = PdfReader(uploaded_file)
        return "\n".join([(pg.extract_text() or "") for pg in reader.pages])
    if name.endswith(".docx"):
        import docx
        data = uploaded_file.read()
        file_like = BytesIO(data)
        d = docx.Document(file_like)
        return "\n".join([para.text for para in d.paragraphs])
    # fallback: try bytes->str
    try:
        return uploaded_file.read().decode("utf-8", errors="ignore")
    except Exception:
        return ""
