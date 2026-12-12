"""Export a baseline model so a browser can run it.

The TF-IDF + logistic-regression baseline is small and linear, which makes it easy to
run without Python: :func:`export_web` writes three files that ``web/engine.js``
reads to reproduce :class:`~ytfakenews.models.baseline.BaselineClassifier` exactly,
including the transcript cleanup and chunking of :mod:`ytfakenews.predict`.

``model.json``
    Format version, tokenizer settings, the HTML entity tables of :func:`html.unescape`,
    intercept, chunking defaults, the model's metrics and the SHA-256 of the two other
    files.
``vocab.txt``
    One n-gram per line, in feature order.
``weights.bin``
    Little-endian float32 arrays: the IDF of every feature, then its coefficient.

The test suite checks that the browser engine and the Python package agree.
"""

from __future__ import annotations

import hashlib
import html
import html.entities
import json
import sys
import unicodedata
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from ytfakenews import __version__
from ytfakenews.artifacts import read_manifest
from ytfakenews.errors import ModelLoadError
from ytfakenews.models.baseline import BaselineClassifier
from ytfakenews.predict import DEFAULT_CHUNK_WORDS, DEFAULT_OVERLAP, DEFAULT_THRESHOLD

__all__ = ["FORMAT", "export_web"]

FORMAT = "ytfakenews-web/1"
_TOKEN_PATTERN = r"(?u)\b\w\w+\b"


@cache
def _combining_ranges() -> list[list[int]]:
    """Code point ranges that ``strip_accents="unicode"`` removes after NFKD.

    scikit-learn drops every character whose canonical combining class is not zero.
    JavaScript has no way to ask for that class, so the ranges travel with the model.
    """
    return _ranges([c for c in range(sys.maxunicode + 1) if unicodedata.combining(chr(c))])


def _ranges(codes: list[int]) -> list[list[int]]:
    ranges: list[list[int]] = []
    for code in sorted(codes):
        if ranges and ranges[-1][1] == code - 1:
            ranges[-1][1] = code
        else:
            ranges.append([code, code])
    return ranges


def _html_tables() -> dict[str, Any]:
    """What :func:`html.unescape` needs, so the browser decodes entities the same way."""
    invalid_codepoints: set[int] = html._invalid_codepoints  # type: ignore[attr-defined]
    invalid_charrefs: dict[int, str] = html._invalid_charrefs  # type: ignore[attr-defined]
    return {
        "named": html.entities.html5,
        "invalid_charrefs": {str(code): text for code, text in invalid_charrefs.items()},
        "invalid_codepoints": _ranges(list(invalid_codepoints)),
    }


def _check_vectorizer(tfidf: Any) -> None:
    """Refuse settings the browser engine does not implement."""
    expected = {
        "analyzer": "word",
        "lowercase": True,
        "strip_accents": "unicode",
        "token_pattern": _TOKEN_PATTERN,
        "tokenizer": None,
        "preprocessor": None,
        "stop_words": None,
        "norm": "l2",
        "use_idf": True,
        "sublinear_tf": True,
        "binary": False,
    }
    params = tfidf.get_params()
    wrong = {key: params[key] for key, value in expected.items() if params[key] != value}
    if wrong:
        raise ModelLoadError(f"the browser engine does not support these TF-IDF settings: {wrong}")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = ("n", "accuracy", "precision", "recall", "f1", "roc_auc")
    return {
        split: {key: metrics[split][key] for key in keys}
        for split in ("validation", "test")
        if split in metrics
    }


def export_web(
    classifier: BaselineClassifier, model_dir: str | Path, output_dir: str | Path
) -> list[Path]:
    """Write ``model.json``, ``vocab.txt`` and ``weights.bin`` to ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tfidf = classifier.pipeline.named_steps["tfidf"]
    logreg = classifier.pipeline.named_steps["logreg"]
    _check_vectorizer(tfidf)

    terms = tfidf.get_feature_names_out()
    if any("\n" in term for term in terms):  # impossible with the token pattern above
        raise ModelLoadError("an n-gram contains a line break")
    vocab_path = output_dir / "vocab.txt"
    vocab_path.write_text("\n".join(terms) + "\n", encoding="utf-8", newline="\n")

    weights_path = output_dir / "weights.bin"
    weights = np.concatenate([tfidf.idf_, logreg.coef_[0]]).astype("<f4")
    weights_path.write_bytes(weights.tobytes())

    manifest = read_manifest(model_dir)
    metrics_path = Path(model_dir) / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    model = {
        "format": FORMAT,
        "exported_by": f"ytfakenews {__version__}",
        "backend": classifier.backend,
        "n_features": len(terms),
        "intercept": float(logreg.intercept_[0]),
        "tokenizer": {
            "lowercase": True,
            "strip_accents": "unicode",
            "token_pattern": _TOKEN_PATTERN,
            "ngram_range": list(tfidf.ngram_range),
            "combining": _combining_ranges(),
            "unicode_version": unicodedata.unidata_version,
        },
        "html": _html_tables(),
        "defaults": {
            "chunk_words": DEFAULT_CHUNK_WORDS,
            "overlap": DEFAULT_OVERLAP,
            "threshold": DEFAULT_THRESHOLD,
        },
        "config": manifest.config,
        "data": {
            key: manifest.data[key]
            for key in ("sha256", "cleaning", "split")
            if key in manifest.data
        },
        "environment": manifest.environment,
        "metrics": _summary(metrics),
        "top_features": metrics.get("top_features"),
        "files": {
            "vocab": {"path": vocab_path.name, "sha256": _sha256(vocab_path)},
            "weights": {
                "path": weights_path.name,
                "sha256": _sha256(weights_path),
                "dtype": "float32le",
                "layout": ["idf", "coef"],
            },
        },
    }
    model_path = output_dir / "model.json"
    model_path.write_text(json.dumps(model, ensure_ascii=False) + "\n", encoding="utf-8")
    return [model_path, vocab_path, weights_path]
