"""Train-only TF-IDF features and SVM subset objective."""
from __future__ import annotations

import re

import numpy as np
from niapy.problems import Problem
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.svm import SVC


class LemmaTokenizer:
    def __init__(self):
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer

        self.stopwords = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def __call__(self, text):
        return [self.lemmatizer.lemmatize(t) for t in re.findall(r"[a-zA-Z]+", text.lower())
                if t not in self.stopwords]


def vectorize(train, test, min_df=3, max_features=None, lemmatize=False):
    """Fit the vocabulary and IDF solely on the supplied training documents."""
    kwargs = dict(min_df=min_df, max_features=max_features, sublinear_tf=True,
                  norm="l2", dtype=np.float64)
    if lemmatize:
        kwargs.update(tokenizer=LemmaTokenizer(), token_pattern=None)
    else:
        kwargs.update(stop_words=sorted(ENGLISH_STOP_WORDS), token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    vectorizer = TfidfVectorizer(**kwargs)
    X = vectorizer.fit_transform([r.text for r in train])
    Xt = vectorizer.transform([r.text for r in test])
    return X, Xt, vectorizer.get_feature_names_out()


def decode_mask(scores, percent=None):
    """Threshold at 0.5 or retain an exact, deterministic top-k subset."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected a nonempty finite 1D score vector.")
    if percent is None:
        mask = scores > 0.5
        # Avoid an empty subset; choose the first maximum on ties.
        if not mask.any():
            mask[int(np.argmax(scores))] = True
        return mask
    if not 0 < percent <= 100:
        raise ValueError("Feature percentage must be in (0,100].")
    k = max(1, int(np.ceil(len(scores) * percent / 100)))
    mask = np.zeros(len(scores), dtype=bool)
    mask[np.argsort(-scores, kind="stable")[:k]] = True
    return mask


class SVMFeatureSelection(Problem):
    """Minimize alpha*(1-CV accuracy)+(1-alpha)*selected fraction."""

    def __init__(self, X, y, groups, percent=None, alpha=0.99, folds=2, seed=1234, jobs=1):
        super().__init__(dimension=X.shape[1], lower=0, upper=1)
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0,1].")
        if folds < 2:
            raise ValueError("At least two CV folds are required.")
        self.X, self.y, self.percent, self.alpha, self.jobs = X, np.asarray(y), percent, alpha, jobs
        self.splits = list(StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
                           .split(X, y, groups))
        classes = set(y)
        for train, valid in self.splits:
            if set(self.y[train]) != classes or set(self.y[valid]) != classes:
                raise ValueError("Every fold must contain all classes; increase sample size or reduce folds.")
        self.cache = {}
        self.evaluations = 0

    def _evaluate(self, x):
        mask = decode_mask(x, self.percent)
        key = np.packbits(mask).tobytes()
        if key not in self.cache:
            accuracy = cross_val_score(SVC(), self.X[:, mask], self.y,
                                       cv=self.splits, n_jobs=self.jobs, error_score="raise").mean()
            self.cache[key] = float(self.alpha * (1 - accuracy)
                                    + (1 - self.alpha) * mask.mean())
            self.evaluations += 1
        return self.cache[key]
