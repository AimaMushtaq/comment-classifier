import streamlit as st
import joblib, re

st.set_page_config(page_title="Comment Classifier", page_icon="💬")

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

st.title("💬 Social Media Comment Classifier")
st.write("Type a comment to find out if it is **Positive**, **Negative** or **Neutral**.")

comment = st.text_area("Enter a comment", height=120)

if st.button("Predict"):
    if comment.strip():
        pred = model.predict(tfidf.transform([clean(comment)]))[0]
        icons = {"positive": "😊", "negative": "😠", "neutral": "😐"}
        st.success(f"Prediction: {pred.upper()} {icons.get(pred, '')}")
    else:
        st.warning("Please enter a comment first.")
