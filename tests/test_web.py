"""The browser engine (web/engine.js) must give the same results as the package.

The tests run the engine with Node and skip when Node is not installed. CI also runs
them against the real baseline: set YTFAKENEWS_WEB_MODEL to a trained baseline
directory to compare every test article of the bundled dataset.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.helpers import FIXTURES
from ytfakenews.artifacts import read_manifest
from ytfakenews.cli import main
from ytfakenews.data import prepare_splits
from ytfakenews.models.baseline import BaselineClassifier
from ytfakenews.predict import classify_text
from ytfakenews.text import clean_text, read_transcript
from ytfakenews.web import FORMAT

ROOT = Path(__file__).parents[1]
HARNESS = ROOT / "tests" / "web" / "harness.mjs"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

# Inputs that exercise every cleanup and tokenizer rule the engine reimplements.
TRICKY = [
    "Officials said the committee report was released on Tuesday.",
    "SHOCKING truth they HIDE!!! Share this before it's deleted >> wake up",
    "Café déjà vu, naïve coöperation, Ångström, Œuvre, ﬁnance, ² ½ x²",
    "Tags <i>italic</i> <font color='red'>red</font> <c.colorE5E5E5>cue</c> a < b > c",
    "Entities &amp; &lt;b&gt; &quot;q&quot; &#39; &#x27; &nbsp; &amp &notit; &#128;",
    "More entities &#0; &#xD800; &#1114112; &#x1F600; &bogus; &AMP; &ampx",
    "00:00:01,250 --> 00:00:04,000 align:start Timed line at 10:30 and 01:02:03.450 here",
    "[Music] ♪ la la ♪ [Applause] [BLANK_AUDIO] >> next speaker >>> again",
    "Ünïcödé ΣΊΣΥΦΟΣ ΌΣΟΣ İstanbul straße ǅemal ﬀ ᾈ",
    "한국어 자막 문장입니다 뉴스 기자 日本語のニュース 中文新闻 报道 ١٢٣ ٤٥٦",
    "snake_case under_score __dunder__ x y z a1 1a 2016 2,016 3.5",
    "tab\tseparated\u3000ideographic\u2028line\u00a0nbsp\u200bzero\ufeffbom\x1cfs\x85nel",
    "emoji \U0001f642 \U0001f44d\U0001f3fd combined e\u0301 n\u0303 a\u0308",
    "jamo \u1112\u1161\u11ab",
    "word " * 700,
    "   ",
    "",
]


def _run(model_dir: Path, texts: list[str], files: Sequence[tuple[str, str]] = ()) -> Any:
    request = {"model_dir": str(model_dir), "texts": texts, "files": list(files)}
    result = subprocess.run(
        [str(NODE), str(HARNESS)],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def web_model(baseline_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("web")
    assert main(["export-web", "--model", str(baseline_dir), "--output-dir", str(out), "-q"]) == 0
    return out


def _compare(classifier: BaselineClassifier, texts: list[str], output: Any) -> None:
    analyzer = classifier.pipeline.named_steps["tfidf"].build_analyzer()
    for text, got in zip(texts, output["texts"], strict=True):
        cleaned = clean_text(text)
        assert got["cleaned"] == cleaned, text
        assert got["analyzed"] == analyzer(text), text
        assert got["p_fake_raw"] == pytest.approx(classifier.predict_proba([text])[0], abs=1e-6)
        if not cleaned:
            assert got["prediction"] is None
            continue
        expected = classify_text(text, classifier)
        prediction = got["prediction"]
        assert prediction["label"] == expected.label
        assert prediction["n_words"] == expected.n_words
        assert prediction["p_fake"] == pytest.approx(expected.p_fake, abs=1e-6)
        assert [c[:2] for c in prediction["chunks"]] == [
            [c.start_word, c.end_word] for c in expected.chunks
        ]
        cues = classifier.explain(cleaned, 5)
        for label in ("FAKE", "REAL"):
            # Weights are compared, not n-grams: float32 weights can reorder near-ties.
            assert [c["weight"] for c in got["explain"][label]] == pytest.approx(
                [c.weight for c in cues[label]], abs=1e-6
            )
        intercept = float(classifier.pipeline.named_steps["logreg"].intercept_[0])
        assert got["word_weight_sum"] == pytest.approx(got["log_odds"] - intercept, abs=1e-9)


def test_export_web_files(web_model: Path, baseline_dir: Path) -> None:
    meta = json.loads((web_model / "model.json").read_text(encoding="utf-8"))
    assert meta["format"] == FORMAT
    assert meta["config"] == read_manifest(baseline_dir).config
    classifier = BaselineClassifier.load(baseline_dir)
    assert meta["n_features"] == classifier.n_features
    vocab = (web_model / "vocab.txt").read_text(encoding="utf-8").splitlines()
    assert len(vocab) == meta["n_features"]
    assert (web_model / "weights.bin").stat().st_size == 8 * meta["n_features"]


def test_engine_matches_python_on_tricky_text(web_model: Path, baseline_dir: Path) -> None:
    classifier = BaselineClassifier.load(baseline_dir)
    _compare(classifier, TRICKY, _run(web_model, TRICKY))


def test_engine_reads_subtitles_like_python(web_model: Path) -> None:
    files = [
        (path.name, path.read_text(encoding="utf-8-sig"))
        for path in (FIXTURES / "sample.srt", FIXTURES / "youtube_auto.vtt")
    ]
    output = _run(web_model, [], files)
    expected = [read_transcript(FIXTURES / name) for name, _ in files]
    assert output["files"] == expected


def test_export_web_refuses_a_transformer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "manifest.json").write_text(
        json.dumps(
            {
                "backend": "transformer",
                "package_version": "0",
                "created_at": "now",
                "format_version": 1,
            }
        ),
        encoding="utf-8",
    )
    assert main(["export-web", "--model", str(model), "--output-dir", str(tmp_path / "out")]) == 1
    assert "transformer" in capsys.readouterr().err


@pytest.mark.skipif(
    not os.environ.get("YTFAKENEWS_WEB_MODEL"), reason="set YTFAKENEWS_WEB_MODEL to run"
)
def test_engine_matches_python_on_the_test_split(tmp_path: Path) -> None:
    model_dir = Path(os.environ["YTFAKENEWS_WEB_MODEL"])
    classifier = BaselineClassifier.load(model_dir)
    assert main(["export-web", "--model", str(model_dir), "--output-dir", str(tmp_path), "-q"]) == 0
    manifest = read_manifest(model_dir)
    splits, _ = prepare_splits(ROOT / manifest.data["path"])
    texts = splits.test["text"].tolist()
    _compare(classifier, texts, _run(tmp_path, texts))
