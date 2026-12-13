import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from encoders import Encoder, encoder_folder
from features import style_matrix, word_shapes
from neural import MAX_TOKENS, neural_features
from validation import SEED, excerpt


def fit_base(texts, labels, style):
    samples = [excerpt(text) for text in texts]
    shapes = [word_shapes(text) for text in texts]
    models = {
        "char": make_pipeline(
            TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=105_000,
                            min_df=3, sublinear_tf=True, dtype=np.float32),
            LogisticRegression(C=4, max_iter=500, class_weight="balanced", random_state=SEED),
        ),
        "word": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), max_features=90_000, min_df=2,
                            sublinear_tf=True, dtype=np.float32),
            LogisticRegression(C=6, max_iter=500, class_weight="balanced", random_state=SEED),
        ),
        "shape": make_pipeline(
            TfidfVectorizer(analyzer="char", ngram_range=(2, 6), max_features=60_000,
                            min_df=4, sublinear_tf=True, dtype=np.float32,
                            lowercase=False),
            LogisticRegression(C=5, max_iter=500, class_weight="balanced", random_state=SEED),
        ),
        "style": HistGradientBoostingClassifier(
            learning_rate=.065, max_iter=240, max_leaf_nodes=15, min_samples_leaf=18,
            l2_regularization=1.5, early_stopping=False, class_weight="balanced", random_state=SEED,
        ),
    }
    matrices = {"style": style, "shape": shapes, "char": samples, "word": samples}
    for name, model in models.items():
        model.fit(matrices[name], labels)
    return models


def scores_base(models, texts, style):
    samples = [excerpt(text) for text in texts]
    matrices = {"style": style, "char": samples, "word": samples}
    if "shape" in models:
        matrices["shape"] = [word_shapes(text) for text in texts]
    return {name: model.decision_function(matrices[name]) for name, model in models.items()}


def meta_matrix(scores, names, style):
    raw = np.column_stack([scores[name] for name in names]).clip(-35, 35)
    ru = np.clip(style[:, 1] * 2.5, 0, 1)
    latin = np.clip(style[:, 2] * 2.5, 0, 1)
    length = style[:, 0]
    short = np.clip((7.5 - length) / 3, 0, 1)
    return np.column_stack((raw, raw * ru[:, None], raw * latin[:, None],
                            raw * short[:, None], length, ru, latin))


def meta_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=.25, max_iter=300, random_state=SEED))


class Detector:
    def __init__(self, artifact, folder, threads=None):
        self.artifact = artifact
        self.threads = threads or min(4, os.cpu_count() or 1)
        self.encoders = {
            name: Encoder(encoder_folder(folder, name), threads=self.threads, max_tokens=MAX_TOKENS,
                          embedding=name == "xlm_repr")
            for name in artifact["encoders"]
        }

    def scores(self, texts):
        style = style_matrix(texts)
        scores = scores_base(self.artifact["base"], texts, style)
        for name, encoder in self.encoders.items():
            value = neural_features(texts, None, name, encoder=encoder)
            if name == "xlm_repr":
                scores["xlm"] = value[:, 0]
                if name in self.artifact["embeddings"]:
                    scores[name] = self.artifact["embeddings"][name].decision_function(value[:, 1:])
            elif name == "e5":
                scores[name] = self.artifact["embeddings"][name].decision_function(value)
            else:
                scores[name] = value
        matrix = meta_matrix(scores, self.artifact["features"], style)
        return self.artifact["meta"].decision_function(matrix)
