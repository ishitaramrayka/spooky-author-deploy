"""
Streamlit app: Spooky Author Identifier
Deploys the logistic-regression pipeline from the Oct 15 TDD (Scikit-Learn Pipelines).

Run locally:  streamlit run streamlit_app/streamlit_app.py   -> http://localhost:8501
Deploy:       push the repo to GitHub, then create an app on share.streamlit.io
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import stylometrics  # noqa: F401  (the saved pipeline needs this module to rebuild its custom transformer)

# Path(__file__).parent = "the folder this file is in". Streamlit Community Cloud runs
# apps from the repository root, so a bare "spooky_author_model.joblib" would not be found.
MODEL_PATH = Path(__file__).parent / "spooky_author_model.joblib"

AUTHORS = {"EAP": "Edgar Allan Poe", "HPL": "H. P. Lovecraft", "MWS": "Mary Shelley"}

EXAMPLES = [
    "There is no passion in nature so demoniacally impatient, as that of him who, shuddering upon the edge of a precipice, thus meditates a Plunge.",
    "Then came the first scratching and fumbling at the dormer window that looked out high above the other roofs of the city.",
    "Through my father's exertions a part of the inheritance of Elizabeth had been restored to her by the Austrian government.",
    "The TA stared at the empty notebook, and a cold dread crept over the class.",
]

st.set_page_config(page_title="Spooky Author Identifier", page_icon="👻")


# Streamlit re-runs this whole script on every interaction. @st.cache_resource makes
# load_model() run once; every later re-run (and every visitor) reuses the same model.
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

# 1) Text on the page
st.title("👻 Spooky Author Identifier")
st.write(
    "Paste a sentence and the model guesses whether **Edgar Allan Poe**, "
    "**H. P. Lovecraft** or **Mary Shelley** wrote it."
)

# 2) Input widgets: each call draws a widget AND returns its current value
example = st.selectbox("Start from an example (optional)", ["(write your own)"] + EXAMPLES)
text = st.text_area("Sentence", value="" if example == "(write your own)" else example, height=120)

# 3) A button returns True only on the re-run triggered by clicking it
if st.button("Identify author", type="primary"):
    if not text.strip():
        st.warning("Please type a sentence first.")
    else:
        probs = model.predict_proba(pd.DataFrame({"text": [text]}))[0]
        result = pd.Series(
            {AUTHORS[c]: float(p) for c, p in zip(model.classes_, probs)}, name="Probability"
        ).sort_values(ascending=False)

        # 4) Output elements
        st.success(f"Most likely author: **{result.index[0]}** ({result.iloc[0]:.0%})")
        st.bar_chart(result * 100, horizontal=True, sort=False, color="#db5c2a", y_label="Probability (%)")

st.caption(
    "Logistic-regression pipeline from the Oct 15 *Scikit-Learn Pipelines* TDD (about 82% test accuracy). "
    "It always picks one of these three authors, even for sentences they could never have written."
)
