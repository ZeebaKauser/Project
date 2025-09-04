from typing import List, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from .text_utils import clean_text, extract_skills

def _score_to_pct(sim: float) -> int:
    return round(max(0.0, min(1.0, float(sim))) * 100)

def tfidf_cosine(a: str, b: str) -> float:
    vec = TfidfVectorizer(ngram_range=(1,2), stop_words="english", min_df=1)
    X = vec.fit_transform([clean_text(a), clean_text(b)])
    return float(cosine_similarity(X[0], X[1])[0][0])

# lazy embedding path; falls back to tfidf if model not available
def emb_cosine(a: str, b: str) -> float:
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        E = model.encode([a, b], normalize_embeddings=True)
        return float(np.dot(E[0], E[1]))
    except Exception:
        return tfidf_cosine(a, b)

def match_resume_to_jd(
    resume_text: str,
    jd_text: str,
    skills: List[str],
    aliases: Dict[str, str],
    method: str = "tfidf"
) -> Dict[str, Any]:
    if method not in {"tfidf","emb"}:
        method = "tfidf"
    sim = emb_cosine(resume_text, jd_text) if method == "emb" else tfidf_cosine(resume_text, jd_text)

    resume_found, _ = extract_skills(resume_text, skills, aliases)
    jd_found, _ = extract_skills(jd_text, skills, aliases)
    jd_required = jd_found

    overlap = sorted(set(resume_found) & set(jd_required))
    gaps = sorted(set(jd_required) - set(resume_found))
    resume_only = sorted(set(resume_found) - set(jd_required))

    return {
        "similarity_pct": _score_to_pct(sim),
        "method": method,
        "overlap_skills": overlap,
        "gap_skills": gaps,
        "resume_only_skills": resume_only,
        "jd_required_skills": sorted(set(jd_required))
    }
