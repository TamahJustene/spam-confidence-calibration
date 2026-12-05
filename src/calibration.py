"""Post-hoc calibration methods for binary classifiers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _clip_probs(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def binary_entropy_normalized(y_prob: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalized Shannon entropy of Bernoulli(p) in [0, 1]."""
    p = _clip_probs(y_prob, eps)
    h = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    return h / np.log(2.0)


@dataclass
class SemanticFeatureExtractor:
    """TF-IDF class-centroid semantic ambiguity (information-theoretic)."""

    max_features: int = 10000
    vectorizer: TfidfVectorizer | None = None
    centroid_pos: np.ndarray | None = None
    centroid_neg: np.ndarray | None = None

    def fit(self, texts: list[str], labels: np.ndarray) -> "SemanticFeatureExtractor":
        labels = np.asarray(labels, dtype=int)
        self.vectorizer = TfidfVectorizer(max_features=self.max_features, ngram_range=(1, 2), min_df=2)
        x = self.vectorizer.fit_transform(texts)
        pos = labels == 1
        neg = labels == 0
        if not np.any(pos) or not np.any(neg):
            raise ValueError("SemanticFeatureExtractor needs both classes in fit data")
        self.centroid_pos = np.asarray(x[pos].mean(axis=0)).ravel()
        self.centroid_neg = np.asarray(x[neg].mean(axis=0)).ravel()
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        assert self.vectorizer is not None
        assert self.centroid_pos is not None
        assert self.centroid_neg is not None
        x = self.vectorizer.transform(texts)
        cp = self.centroid_pos
        cn = self.centroid_neg
        sp = np.maximum(np.asarray(x @ cp).ravel(), 0.0)
        sn = np.maximum(np.asarray(x @ cn).ravel(), 0.0)
        total = sp + sn + 1e-8
        q0, q1 = sn / total, sp / total
        entropy = np.where(q0 > 0, -q0 * np.log(np.maximum(q0, 1e-12)), 0.0)
        entropy += np.where(q1 > 0, -q1 * np.log(np.maximum(q1, 1e-12)), 0.0)
        return np.asarray(entropy / np.log(2.0), dtype=float)


@dataclass
class TemperatureScaler:
    temperature: float = 1.0

    def fit(self, y_true: np.ndarray, y_prob: np.ndarray) -> "TemperatureScaler":
        y_true = np.asarray(y_true, dtype=float)
        p = _clip_probs(y_prob)
        z = logit(p)

        def nll(t: float) -> float:
            t = max(float(t), 1e-3)
            pc = expit(z / t)
            pc = _clip_probs(pc)
            return float(-np.mean(y_true * np.log(pc) + (1 - y_true) * np.log(1 - pc)))

        res = minimize(lambda x: nll(x[0]), x0=[1.0], bounds=[(1e-3, 50.0)], method="L-BFGS-B")
        self.temperature = float(res.x[0])
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        p = _clip_probs(y_prob)
        return expit(logit(p) / self.temperature)


@dataclass
class PlattScaler:
    model: LogisticRegression | None = None

    def fit(self, y_true: np.ndarray, y_prob: np.ndarray) -> "PlattScaler":
        p = _clip_probs(y_prob)
        x = logit(p).reshape(-1, 1)
        self.model = LogisticRegression(max_iter=1000)
        self.model.fit(x, y_true)
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        assert self.model is not None
        p = _clip_probs(y_prob)
        x = logit(p).reshape(-1, 1)
        return self.model.predict_proba(x)[:, 1]


@dataclass
class IsotonicCalibrator:
    model: IsotonicRegression | None = None

    def fit(self, y_true: np.ndarray, y_prob: np.ndarray) -> "IsotonicCalibrator":
        self.model = IsotonicRegression(out_of_bounds="clip")
        self.model.fit(_clip_probs(y_prob), y_true)
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        assert self.model is not None
        return self.model.predict(_clip_probs(y_prob))


@dataclass
class BetaCalibrator:
    """Beta calibration via logistic map on log(p) and log(1-p)."""

    model: LogisticRegression | None = None

    def fit(self, y_true: np.ndarray, y_prob: np.ndarray) -> "BetaCalibrator":
        p = _clip_probs(y_prob)
        x = np.column_stack([np.log(p), np.log(1.0 - p)])
        self.model = LogisticRegression(max_iter=2000)
        self.model.fit(x, y_true)
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        assert self.model is not None
        p = _clip_probs(y_prob)
        x = np.column_stack([np.log(p), np.log(1.0 - p)])
        return self.model.predict_proba(x)[:, 1]


@dataclass
class AdaptiveInfoCalibrator:
    """Per-sample temperature from predictive entropy + semantic ambiguity."""

    use_uncertainty: bool = True
    use_semantic: bool = True
    adaptive: bool = True
    coef: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    semantic_extractor: SemanticFeatureExtractor | None = None

    def _temperatures(self, y_prob: np.ndarray, semantic: np.ndarray) -> np.ndarray:
        u = binary_entropy_normalized(y_prob)
        log_t = np.full_like(u, self.coef[0], dtype=float)
        if self.adaptive and self.use_uncertainty:
            log_t = log_t + self.coef[1] * u
        if self.adaptive and self.use_semantic:
            log_t = log_t + self.coef[2] * semantic
        return np.clip(np.exp(log_t), 1e-3, 50.0)

    def fit(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        *,
        texts: list[str] | None = None,
        semantic_scores: np.ndarray | None = None,
        train_texts: list[str] | None = None,
        train_labels: np.ndarray | None = None,
    ) -> "AdaptiveInfoCalibrator":
        y_true = np.asarray(y_true, dtype=float)
        p = _clip_probs(y_prob)
        z = logit(p)

        if self.use_semantic:
            if semantic_scores is not None:
                semantic = np.asarray(semantic_scores, dtype=float)
            elif texts is not None and train_texts is not None and train_labels is not None:
                self.semantic_extractor = SemanticFeatureExtractor().fit(train_texts, train_labels)
                semantic = self.semantic_extractor.transform(texts)
            else:
                raise ValueError("semantic calibration requires texts + train_texts or semantic_scores")
        else:
            semantic = np.zeros_like(p)

        u = binary_entropy_normalized(p)
        x_feat = np.column_stack([np.ones(len(p)), u, semantic])

        def mask_coef(c: np.ndarray) -> np.ndarray:
            c = np.asarray(c, dtype=float).copy()
            if not self.adaptive:
                c[1] = 0.0
                c[2] = 0.0
            else:
                if not self.use_uncertainty:
                    c[1] = 0.0
                if not self.use_semantic:
                    c[2] = 0.0
            return c

        def nll(params: np.ndarray) -> float:
            c = mask_coef(params)
            log_t = x_feat @ c
            t = np.clip(np.exp(log_t), 1e-3, 50.0)
            pc = _clip_probs(expit(z / t))
            return float(-np.mean(y_true * np.log(pc) + (1 - y_true) * np.log(1 - pc)))

        x0 = np.array([0.0, 0.0, 0.0])
        bounds = [(-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)]
        res = minimize(nll, x0=x0, bounds=bounds, method="L-BFGS-B")
        self.coef = mask_coef(res.x)
        return self

    def transform(
        self,
        y_prob: np.ndarray,
        *,
        texts: list[str] | None = None,
        semantic_scores: np.ndarray | None = None,
    ) -> np.ndarray:
        p = _clip_probs(y_prob)
        z = logit(p)
        if self.use_semantic:
            if semantic_scores is not None:
                semantic = np.asarray(semantic_scores, dtype=float)
            elif texts is not None and self.semantic_extractor is not None:
                semantic = self.semantic_extractor.transform(texts)
            else:
                raise ValueError("semantic transform requires texts or semantic_scores")
        else:
            semantic = np.zeros_like(p)
        t = self._temperatures(p, semantic)
        return _clip_probs(expit(z / t))
