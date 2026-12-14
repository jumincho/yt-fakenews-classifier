"""The ``baseline`` backend: TF-IDF + logistic regression.

Word uni- and bigrams with sublinear term frequency feed an L2-regularised logistic
regression (hyper-parameters in :class:`ytfakenews.config.BaselineConfig`). It trains
in seconds on a CPU and is the default model of the CLI. The fitted scikit-learn
pipeline is saved as ``model.joblib``.

Because the model is linear, every score can be taken apart: :meth:`BaselineClassifier.explain`
lists the n-grams of a text that move it most towards FAKE or REAL, and
:mod:`ytfakenews.web` exports the weights so a browser can score text without Python.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ytfakenews.artifacts import save_model_dir
from ytfakenews.config import DEFAULT_BASELINE_DIR, DEFAULT_DATA_PATH, BaselineConfig, SplitConfig
from ytfakenews.data import prepare_splits
from ytfakenews.errors import ModelLoadError
from ytfakenews.evaluation import evaluate_splits

__all__ = [
    "MODEL_FILE",
    "BaselineClassifier",
    "Cue",
    "build_pipeline",
    "train_baseline",
]

logger = logging.getLogger(__name__)

MODEL_FILE = "model.joblib"


def _logistic_regression(config: BaselineConfig) -> LogisticRegression:
    """L2 logistic regression with the newton-cg solver.

    scikit-learn 1.10 deprecated ``C`` in favour of ``alpha = 1 / C`` and the liblinear
    solver. Older releases only know ``C``, so the strength is passed in whichever form
    the installed version understands and the fitted model is the same.
    """
    strength: dict[str, float] = (
        {"alpha": config.alpha}
        if "alpha" in LogisticRegression().get_params()
        else {"C": 1.0 / config.alpha}
    )
    return LogisticRegression(
        **strength,
        solver="newton-cg",
        tol=config.tol,
        max_iter=config.max_iter,
        random_state=config.seed,
    )


@dataclass(frozen=True)
class Cue:
    """An n-gram of a text and how much it moved the text's log-odds towards FAKE."""

    ngram: str
    count: int
    weight: float
    """Positive pushes towards FAKE, negative towards REAL."""


def build_pipeline(config: BaselineConfig | None = None) -> Pipeline:
    """Create the unfitted scikit-learn pipeline."""
    config = config or BaselineConfig()
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, config.ngram_max),
                    min_df=config.min_df,
                    max_df=config.max_df,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            ("logreg", _logistic_regression(config)),
        ]
    )


class BaselineClassifier:
    """A fitted TF-IDF + logistic-regression pipeline. Implements ``Classifier``."""

    backend = "baseline"

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline

    @classmethod
    def fit(
        cls, texts: Sequence[str], labels: ArrayLike, config: BaselineConfig | None = None
    ) -> BaselineClassifier:
        pipeline = build_pipeline(config)
        pipeline.fit(list(texts), np.asarray(labels, dtype=int))
        return cls(pipeline)

    @property
    def n_features(self) -> int:
        return len(self.pipeline.named_steps["tfidf"].vocabulary_)

    def predict_proba(self, texts: Sequence[str]) -> NDArray[np.float64]:
        if len(texts) == 0:
            return np.empty(0, dtype=np.float64)
        probabilities = self.pipeline.predict_proba(list(texts))
        fake_column = list(self.pipeline.classes_).index(1)
        return np.asarray(probabilities[:, fake_column], dtype=np.float64)

    def top_features(self, n: int = 15) -> dict[str, list[list[Any]]]:
        """The ``n`` n-grams with the largest weights towards each label."""
        vocabulary = self.pipeline.named_steps["tfidf"].get_feature_names_out()
        weights = self.pipeline.named_steps["logreg"].coef_[0]
        order = np.argsort(weights)
        return {
            "FAKE": [[str(vocabulary[i]), round(float(weights[i]), 3)] for i in order[::-1][:n]],
            "REAL": [[str(vocabulary[i]), round(float(weights[i]), 3)] for i in order[:n]],
        }

    def explain(self, text: str, n: int = 10) -> dict[str, list[Cue]]:
        """The ``n`` n-grams of ``text`` that push its score most towards each label.

        A cue's weight is its TF-IDF value in ``text`` times the model's coefficient, so
        the weights of all n-grams plus the intercept add up to the text's log-odds of
        FAKE. Pass the cleaned text (:func:`ytfakenews.text.clean_text`) for transcripts.
        """
        tfidf = self.pipeline.named_steps["tfidf"]
        coef = self.pipeline.named_steps["logreg"].coef_[0]
        vector = tfidf.transform([text])
        counts = tfidf.build_analyzer()(text)
        names = tfidf.get_feature_names_out()
        tally: dict[str, int] = {}
        for gram in counts:
            tally[gram] = tally.get(gram, 0) + 1
        cues = [
            Cue(str(names[i]), tally.get(str(names[i]), 0), float(value * coef[i]))
            for i, value in zip(vector.indices, vector.data, strict=True)
        ]
        fake = sorted((c for c in cues if c.weight > 0), key=lambda c: -c.weight)[:n]
        real = sorted((c for c in cues if c.weight < 0), key=lambda c: c.weight)[:n]
        return {"FAKE": fake, "REAL": real}

    def save(self, directory: str | Path) -> Path:
        """Write ``model.joblib`` into ``directory`` (created if needed)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        tfidf = self.pipeline.named_steps["tfidf"]
        # Older scikit-learn keeps every pruned term for introspection. Inference does
        # not need it and it can dominate the file size.
        if getattr(tfidf, "stop_words_", None) is not None:
            tfidf.stop_words_ = None
        path = directory / MODEL_FILE
        joblib.dump(self.pipeline, path, compress=3)
        return path

    @classmethod
    def load(cls, directory: str | Path) -> BaselineClassifier:
        """Load ``model.joblib``. Joblib files are pickles: only load trusted models."""
        path = Path(directory) / MODEL_FILE
        if not path.is_file():
            raise ModelLoadError(f"baseline model file not found: {path}")
        pipeline = joblib.load(path)
        if not isinstance(pipeline, Pipeline):
            raise ModelLoadError(f"{path} does not contain a scikit-learn pipeline")
        return cls(pipeline)


def train_baseline(
    data_path: str | Path = DEFAULT_DATA_PATH,
    output_dir: str | Path = DEFAULT_BASELINE_DIR,
    *,
    config: BaselineConfig | None = None,
    split: SplitConfig | None = None,
) -> dict[str, Any]:
    """Train on the train split, evaluate on validation and test, save everything.

    Writes ``model.joblib``, ``metrics.json`` and ``manifest.json`` to ``output_dir``
    and returns the metrics.
    """
    config = config or BaselineConfig()
    splits, provenance = prepare_splits(data_path, split)

    logger.info("Fitting TF-IDF + logistic regression on %d articles", len(splits.train))
    started = time.perf_counter()
    classifier = BaselineClassifier.fit(
        splits.train["text"].tolist(), splits.train["label"].to_numpy(), config
    )
    fit_seconds = time.perf_counter() - started

    metrics: dict[str, Any] = {
        "backend": BaselineClassifier.backend,
        **evaluate_splits(classifier, splits),
        "fit_seconds": round(fit_seconds, 2),
        "n_features": classifier.n_features,
        "top_features": classifier.top_features(),
        "data": provenance,
    }
    save_model_dir(
        output_dir,
        classifier.save,
        backend=BaselineClassifier.backend,
        config=asdict(config),
        data=provenance,
        metrics=metrics,
    )
    logger.debug("Saved baseline model to %s", output_dir)
    return metrics
