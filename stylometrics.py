"""
Custom scikit-learn transformer from the Oct 15 Tool Deep Dive
("Scikit-Learn Pipelines" by Peyton Joyce), moved into its own module.

Why a separate file? A saved (pickled) pipeline only stores a *reference* to this
class ("stylometrics.StylometricExtractor"), not its code. Any program that loads
the model (our Gradio and Streamlit apps) must be able to `import stylometrics`,
so this file is shipped next to every app.
"""
import re
import string

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

FEATURE_NAMES = [
    "n_chars",
    "n_words",
    "avg_word_len",
    "n_punctuation",
    "n_commas",
    "n_semicolons",
    "n_capletters",
    "stopword_ratio",
]


class StylometricExtractor(BaseEstimator, TransformerMixin):
    """Turns each sentence into 8 writing-style ("stylometric") numbers."""

    def fit(self, X, y=None):
        """Stateless: there is nothing to learn, so just return self."""
        return self

    def transform(self, X):
        """Takes a 1-D list/Series of strings and returns an (n_samples, 8) array."""
        features = []

        for text in X:
            # Word count (avoid dividing by zero on empty text)
            words = text.split()
            n_words = len(words) if len(words) > 0 else 1

            # Punctuation & capital-letter counts
            n_punctuation = sum(1 for c in text if c in string.punctuation)
            n_commas = text.count(",")
            n_semicolons = text.count(";")
            n_capletters = sum(1 for c in text if c.isupper())

            # Characters excluding punctuation and spaces, then average word length
            clean_text = re.sub(r"[^\w]", "", text.lower())
            n_chars = len(clean_text)
            avg_word_len = n_chars / n_words

            # Share of very common "stop words" (a, an, the, is, to, ...)
            n_stopwords = sum(1 for w in words if w.lower() in ENGLISH_STOP_WORDS)
            stopword_ratio = n_stopwords / n_words

            features.append([
                n_chars,
                n_words,
                avg_word_len,
                n_punctuation,
                n_commas,
                n_semicolons,
                n_capletters,
                stopword_ratio,
            ])

        return np.array(features)
