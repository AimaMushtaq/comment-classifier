import streamlit as st
import joblib, re

st.set_page_config(page_title="Comment Classifier", page_icon="💬", layout="centered")

# ---------- Styling ----------
st.markdown("""
<style>
/* Colourful gradient background */
.stApp {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 35%, #f093fb 70%, #4facfe 100%);
    background-attachment: fixed;
}
header[data-testid="stHeader"] { background: transparent; }

/* Translucent glass card */
.block-container {
    background: rgba(255, 255, 255, 0.18);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.35);
    border-radius: 24px;
    padding: 2.5rem 2.5rem 2rem 2.5rem !important;
    margin-top: 2rem;
    max-width: 720px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
}

/* Text */
h1, h2, h3, p, label, .stMarkdown { color: #ffffff !important; }
.title { text-align: center; font-size: 2.4rem; font-weight: 800; color: white; margin-bottom: 0; }
.subtitle { text-align: center; color: #f1f1f1; margin-bottom: 1.5rem; }

/* Text box */
.stTextArea textarea {
    background: rgba(255, 255, 255, 0.85) !important;
    color: #222 !important;
    border-radius: 14px !important;
    border: none !important;
    font-size: 1.05rem;
}

/* Button */
.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #ff6a88, #ff99ac);
    color: white;
    border: none;
    border-radius: 14px;
    padding: 0.7rem;
    font-size: 1.1rem;
    font-weight: 700;
    transition: transform 0.15s ease;
}
.stButton > button:hover { transform: scale(1.03); color: white; }

/* Result boxes */
.result {
    text-align: center;
    border-radius: 18px;
    padding: 1.2rem;
    margin-top: 1.2rem;
    font-size: 1.6rem;
    font-weight: 800;
    color: white;
    border: 1px solid rgba(255,255,255,0.5);
}
.positive { background: rgba(46, 204, 113, 0.55); }
.negative { background: rgba(231, 76, 60, 0.55); }
.neutral  { background: rgba(149, 165, 166, 0.55); }

.footer { text-align: center; color: #eee; font-size: 0.85rem; margin-top: 2rem; }
</style>
""", unsafe_allow_html=True)

# ---------- Model ----------
@st.cache_resource
def load():
    return joblib.load("model.pkl"), joblib.load("tfidf.pkl")

model, tfidf = load()

def clean(t):
    t = str(t).lower()
    t = re.sub(r"http\S+|www\S+", "", t)
    t = re.sub(r"@\w+", "", t)
    t = re.sub(r"[^a-z\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()

# ---------- Page ----------
st.markdown('<p class="title">💬 Social Media Comment Classifier</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Find out if a comment is Positive, Negative or Neutral</p>', unsafe_allow_html=True)

comment = st.text_area("Enter a comment", height=130, placeholder="e.g. The service was amazing, thank you!")

if st.button("🔍 Analyze Comment"):
    if comment.strip():
        vec = tfidf.transform([clean(comment)])
        pred = model.predict(vec)[0]
        icons = {"positive": "😊", "negative": "😠", "neutral": "😐"}
        st.markdown(
            f'<div class="result {pred}">{icons.get(pred, "")} {pred.upper()}</div>',
            unsafe_allow_html=True,
        )
        if hasattr(model, "predict_proba"):
            conf = model.predict_proba(vec).max() * 100
            st.markdown(f"<p style='text-align:center;margin-top:0.6rem;'>Confidence: <b>{conf:.1f}%</b></p>",
                        unsafe_allow_html=True)
    else:
        st.warning("Please enter a comment first.")

st.markdown('<p class="footer">Built with Machine Learning (TF-IDF + scikit-learn) • AIC354</p>',
            unsafe_allow_html=True)
