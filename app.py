import streamlit as st
import joblib, re, base64, os

st.set_page_config(page_title="Comment Classifier", page_icon="💬", layout="centered")

# ---------- Background image ----------
# Change to "bg1", "bg2", "bg3" or "bg4" to switch the background
BG_NAME = "bg2"

def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def bg_css(name):
    d, m = f"{name}_desktop.jpg", f"{name}_mobile.jpg"
    if not (os.path.exists(d) and os.path.exists(m)):
        return ".stApp { background: linear-gradient(135deg,#667eea,#764ba2,#f093fb,#4facfe); }"
    return f"""
    .stApp {{
        background-image: url("data:image/jpeg;base64,{b64(d)}");
        background-size: cover; background-position: center;
        background-repeat: no-repeat; background-attachment: fixed;
    }}
    @media (max-width: 800px), (orientation: portrait) {{
        .stApp {{ background-image: url("data:image/jpeg;base64,{b64(m)}"); }}
    }}"""

st.markdown(f"""
<style>
{bg_css(BG_NAME)}
header[data-testid="stHeader"] {{ background: transparent; }}

/* Translucent glass card over the background */
.block-container {{
    background: rgba(20, 15, 45, 0.45);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.3);
    border-radius: 26px;
    padding: 2.5rem 2.5rem 2rem 2.5rem !important;
    margin-top: 3rem;
    max-width: 700px;
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.45);
}}

h1, h2, h3, p, label, .stMarkdown {{ color: #ffffff !important; }}
.title {{ text-align:center; font-size:2.3rem; font-weight:800; color:white; margin-bottom:0; }}
.subtitle {{ text-align:center; color:#e8e8f5; margin-bottom:1.5rem; }}

.stTextArea textarea {{
    background: rgba(255, 255, 255, 0.88) !important;
    color: #222 !important;
    border-radius: 14px !important;
    border: none !important;
    font-size: 1.05rem;
}}

.stButton > button {{
    width: 100%;
    background: linear-gradient(90deg, #ff4e8a, #a855f7);
    color: white; border: none; border-radius: 14px;
    padding: 0.7rem; font-size: 1.1rem; font-weight: 700;
    transition: transform 0.15s ease;
}}
.stButton > button:hover {{ transform: scale(1.03); color: white; }}

.result {{
    text-align:center; border-radius:18px; padding:1.2rem; margin-top:1.2rem;
    font-size:1.6rem; font-weight:800; color:white;
    border: 1px solid rgba(255,255,255,0.5);
}}
.positive {{ background: rgba(46, 204, 113, 0.6); }}
.negative {{ background: rgba(231, 76, 60, 0.6); }}
.neutral  {{ background: rgba(149, 165, 166, 0.6); }}

.footer {{ text-align:center; color:#ddd; font-size:0.85rem; margin-top:2rem; }}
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
        st.markdown(f'<div class="result {pred}">{icons.get(pred, "")} {pred.upper()}</div>',
                    unsafe_allow_html=True)
        if hasattr(model, "predict_proba"):
            conf = model.predict_proba(vec).max() * 100
            st.markdown(f"<p style='text-align:center;margin-top:0.6rem;'>Confidence: <b>{conf:.1f}%</b></p>",
                        unsafe_allow_html=True)
    else:
        st.warning("Please enter a comment first.")

st.markdown('<p class="footer">Built with Machine Learning (TF-IDF + scikit-learn) • AIC354</p>',
            unsafe_allow_html=True)
