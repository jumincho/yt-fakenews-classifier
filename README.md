<div align="center">

🇺🇸 **English** | 🇰🇷 [한국어](README.ko.md) | 🇨🇳 [简体中文](README.zh-CN.md) | 🇭🇰 [繁體中文](README.zh-HK.md) | 🇯🇵 [日本語](README.ja.md)

<a href="https://jumincho.github.io/yt-fakenews-classifier/"><img src="docs/banner.svg" alt="A small CRT television shows REAL for a local news transcript and FAKE for a sensational one, next to the transcript with the deciding words tinted" width="880"></a>

# yt-fakenews-classifier

**Transcribe a YouTube video and score how much its transcript reads like fake news,
with a model small enough to inspect word by word.**

[![CI](https://github.com/jumincho/yt-fakenews-classifier/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jumincho/yt-fakenews-classifier/actions/workflows/ci.yml)
[![Demo](https://img.shields.io/badge/demo-in%20your%20browser-d7263d.svg)](https://jumincho.github.io/yt-fakenews-classifier/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jumincho/yt-fakenews-classifier/blob/main/notebooks/colab_quickstart.ipynb)

**[Try the demo](https://jumincho.github.io/yt-fakenews-classifier/)**: paste a transcript and the
model scores it in your browser.

</div>

## Overview

`ytfakenews` is a command-line tool and Python package that

1. downloads a video's audio with [yt-dlp](https://github.com/yt-dlp/yt-dlp) and transcribes it
   locally with [faster-whisper](https://github.com/SYSTRAN/faster-whisper), or uses the video's
   own captions,
2. cleans the transcript and splits it into overlapping 300-word chunks,
3. scores every chunk with a classifier trained on news articles labelled REAL or FAKE and
   reports the mean P(fake) as the verdict, together with the per-chunk scores and, on request,
   the words that moved the score most.

Two classifiers share one interface. The TF-IDF + logistic-regression **baseline** trains in
about 15 seconds on a CPU (test accuracy 0.957, F1 0.958), explains every verdict and also runs
in the browser. A fine-tuned **XLM-RoBERTa** encoder is there for users with a GPU.

> [!IMPORTANT]
> The classifier learned what 2016-era FAKE and REAL *articles* look like: their style,
> vocabulary and traces of the websites they were collected from. It does not check facts.
> On a spoken transcript its verdict is a style signal, not a judgement of truth. Read the
> [model card](#model-card-and-limitations) before you use a result.

## How it works

```mermaid
flowchart LR
    url(["YouTube URL"]) --> dl["yt-dlp<br/>audio-only stream"]
    dl --> asr["faster-whisper<br/>voice-activity filter"]
    url -.->|"--captions"| cap["YouTube captions<br/>rolling repeats removed"]
    asr --> tr["transcript<br/>.txt / .srt / .json"]
    cap --> tr
    tr --> chunks["cleanup and<br/>300-word chunks"]
    chunks --> clf{"baseline or<br/>transformer"}
    clf --> scores["P(fake)<br/>per chunk"]
    scores --> verdict(["mean >= 0.5: FAKE<br/>otherwise REAL"])
```

- **Download.** yt-dlp's Python API fetches the best audio-only stream. Nothing is re-encoded,
  so ffmpeg is not needed. A local audio or video file can be used instead of a URL.
- **Speech-to-text.** faster-whisper runs Whisper on CTranslate2 with the Silero
  voice-activity filter (the `small` model by default) and decodes audio with PyAV, so it
  needs neither ffmpeg nor PyTorch. `--translate` makes Whisper transcribe straight into
  English.
- **Captions** (`--captions`). The uploader's subtitles are preferred over YouTube's automatic
  captions. The rolling repeats of automatic captions are removed, and tracks that YouTube
  machine-translated are flagged in the transcript's JSON.
- **Cleanup and chunking.** Timestamps, markup, annotations such as `[Music]` and `>>` speaker
  markers are removed. The text is then covered by the fewest 300-word windows that overlap by
  at least 50 words. The windows are evenly spaced, so there is no short tail chunk.
- **Classification.** Every chunk gets a P(fake). The transcript's P(fake) is their mean and
  the label is FAKE when the mean is at least 0.5 (`--threshold`). The mean weighs every part
  of a video equally, and the per-chunk scores show where a verdict comes from.

## Quickstart

```bash
git clone https://github.com/jumincho/yt-fakenews-classifier.git
cd yt-fakenews-classifier
python -m venv .venv && source .venv/bin/activate
pip install -e ".[asr]"

ytfakenews train baseline      # about 15 seconds on a CPU, writes models/baseline/
ytfakenews run "https://www.youtube.com/watch?v=VIDEO_ID" --explain
```

`run` saves the transcript as `outputs/<video id>.txt`, `.srt` and `.json` and prints the
verdict with the per-chunk scores. The first transcription downloads the Whisper model from
the Hugging Face Hub. Use `--captions` to skip Whisper, `--language ko` to name the spoken
language instead of detecting it, or `--whisper-model large-v3` for better transcripts. The
[Colab quickstart](notebooks/colab_quickstart.ipynb) runs the same steps in the browser.

This is what the output looks like for the two fictional transcripts in
[`examples/`](examples/) read as one text, scored by the baseline trained above:

```console
$ cat examples/transcript_local_news.txt examples/transcript_sensational.txt \
    | ytfakenews predict - --chunk-words 150 --overlap 30
FAKE  P(fake) = 0.700  (threshold 0.50, mean over 4 chunks)
model: models/baseline (baseline), input: 503 words

chunk  words        P(fake)  preview
    1  0-150          0.540  Good evening, and thanks for joining us. I'm at City Hall, where ...
    2  117-267        0.369  the public library and keeps property tax rates unchanged. City staff presented ...
    3  235-385        0.923  weekend, the farmers market returns on Saturday morning at the fairgrounds, and ...
    4  353-503        0.967  leave the house. And who gets that data? Nobody will answer that ...
```

Scored separately, the [local-news transcript](examples/transcript_local_news.txt) is
labelled REAL (P(fake) = 0.356) and the [sensational one](examples/transcript_sensational.txt)
FAKE (0.977). Both were written for this repository and describe nothing real.

### See why

`--explain` lists the n-grams of the input that pushed its log-odds furthest towards each label.
A weight is the n-gram's TF-IDF value times its coefficient, so the weights of all n-grams and
the intercept add up to the log-odds of P(fake).

```console
$ ytfakenews predict examples/transcript_sensational.txt --explain 6
FAKE  P(fake) = 0.977  (threshold 0.50, mean over 1 chunk)
model: models/baseline (baseline), input: 238 words

towards FAKE   weight     towards REAL   weight
share          +0.320     told           -0.127
your           +0.315     but            -0.127
share this     +0.294     now before     -0.119
you            +0.216     about          -0.086
source         +0.173     tell           -0.083
mainstream     +0.119     last month     -0.081
```

The cues show the style the model reacts to. Second person, calls to share and talk about the
mainstream media lean FAKE, while reported speech ("told", "said") leans REAL. Explanations are
available for the baseline only.

### Installation options

| Install | Enables | Main dependencies |
| --- | --- | --- |
| `pip install -e .` | `train baseline`, `evaluate`, `predict`, `export-web` | numpy, pandas, scikit-learn, joblib |
| `pip install -e ".[asr]"` | `transcribe`, `run` | yt-dlp (with yt-dlp-ejs and Deno), faster-whisper |
| `pip install -e ".[transformer]"` | the transformer backend | PyTorch, transformers, accelerate |
| `pip install -e ".[dev]"` | tests and linters | pytest, ruff, mypy |

The package is not published on PyPI. Outside a clone it installs from GitHub, for example
`pip install "ytfakenews[asr] @ git+https://github.com/jumincho/yt-fakenews-classifier"`.
Training then needs `--data PATH` because the dataset lives in the repository. A command that
needs a missing extra says which one to install. Recent yt-dlp versions need a JavaScript
runtime for full YouTube support, which the `asr` extra installs (Deno) through yt-dlp's own
extras. If YouTube downloads start to fail, update yt-dlp first.

### Python API

```python
from ytfakenews import classify_text, load_classifier
from ytfakenews.text import read_transcript

classifier = load_classifier("models/baseline")
text = read_transcript("examples/transcript_sensational.txt")
prediction = classify_text(text, classifier)
print(prediction.label, round(prediction.p_fake, 3))  # FAKE 0.977
for chunk in prediction.chunks:
    print(chunk.start_word, chunk.end_word, round(chunk.p_fake, 3))
for cue in classifier.explain(text, n=3)["FAKE"]:
    print(cue.ngram, cue.count, round(cue.weight, 3))  # share 2 0.32 ...
```

Training and transcription work from Python as well. The trainers take the dataclasses of
`ytfakenews.config`, which hold every default, and `transcribe_source` is the first half of
`run`:

```python
from ytfakenews.asr import transcribe_source  # needs the asr extra
from ytfakenews.config import BaselineConfig
from ytfakenews.models.baseline import train_baseline

metrics = train_baseline(output_dir="models/baseline-a16", config=BaselineConfig(alpha=1 / 16))
print(metrics["validation"]["f1"])

transcript, files = transcribe_source("https://www.youtube.com/watch?v=VIDEO_ID", captions=True)
print(classify_text(transcript.text, classifier).label, files.txt)
```

## Demo in the browser

The [demo](https://jumincho.github.io/yt-fakenews-classifier/) runs the trained baseline on
your machine. Nothing you paste leaves the page. Paste a transcript, open a `.txt`, `.srt` or
`.vtt` file or try one of the two examples, and the page shows

- the verdict on a small CRT set, with the threshold on a slider,
- one bar per 300-word chunk, coloured from REAL blue to FAKE red,
- the transcript as a caption track with every word tinted by how much it pushed the score,
- the n-grams that weighed most on each side, and the model's held-out test metrics.

`ytfakenews export-web` writes the fitted vectorizer and the coefficients to `web/model/`
(about 4 MB, 0.7 MB of it compressed vocabulary), and [`web/engine.js`](web/engine.js)
reimplements the cleanup, the tokenizer, TF-IDF and the logistic regression in plain
JavaScript. CI scores all 606 test articles and a set of tricky inputs (accents, HTML entities,
Korean, Greek and Turkish case, emoji) in both languages and requires the same words, chunks and
probabilities to within 1e-6. The site has no build step:

```bash
scripts/build_site.sh _site          # trains the baseline if needed, then exports it
python -m http.server -d _site 8000  # open http://localhost:8000
```

Every push to `main` publishes the site with [the Pages workflow](.github/workflows/pages.yml).

## Training and evaluation

### Data

[`data/fake_or_real_news.zip`](data/fake_or_real_news.zip) is the public fake_or_real_news
dataset (distributed via Kaggle): English news articles, mostly about US politics around the
2016 election, each labelled REAL or FAKE. It is read straight from the ZIP. The models see
the article body only, not the headline, because transcripts have no headline.

| Cleaning step | Articles |
| --- | ---: |
| Rows in the CSV | 6,335 (REAL 3,171, FAKE 3,164) |
| Empty body, dropped | 36 (all FAKE) |
| Same body with both labels, dropped | 0 |
| Repeated body, later copies dropped | 241 (29 of them identical in title, body and label) |
| **Kept** | **6,058 (REAL 2,989, FAKE 3,069)** |
| Stratified split, seed 42 | 4,846 train, 606 validation, 606 test |

Removing repeated bodies matters because some bodies appear under several different titles. A
copy on each side of the split would inflate the test scores.

### Baseline results

TF-IDF over word uni- and bigrams (sublinear tf, `min_df` 3, `max_df` 0.9, 209,137 features)
feeds a logistic regression with L2 strength `alpha` = 1/32, solved with newton-cg to a
tolerance of 1e-8. Precision, recall and F1 treat FAKE as the positive class. Every row comes
from these commands, run from the repository root:

```bash
ytfakenews train baseline               # seed 42 by default, validation and test rows
ytfakenews evaluate --chunked           # the transcript path: cleanup, 300-word chunks, mean
ytfakenews evaluate --max-words 100     # only the first 100 words of each article (also 50, 200, 300)
```

| Split and input | n | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation, full article | 606 | 0.9505 | 0.9453 | 0.9577 | 0.9515 | 0.9899 |
| **Test, full article** | 606 | **0.9571** | **0.9547** | **0.9609** | **0.9578** | **0.9895** |
| Test, 300-word chunks averaged | 606 | 0.9389 | 0.9116 | 0.9739 | 0.9417 | 0.9853 |
| Test, first 300 words | 606 | 0.9323 | 0.8982 | 0.9772 | 0.9360 | 0.9830 |
| Test, first 200 words | 606 | 0.9125 | 0.8671 | 0.9772 | 0.9188 | 0.9817 |
| Test, first 100 words | 606 | 0.8498 | 0.7784 | 0.9837 | 0.8691 | 0.9759 |
| Test, first 50 words | 606 | 0.7970 | 0.7170 | 0.9902 | 0.8317 | 0.9664 |

On the full test articles, 285 of 299 REAL and 295 of 307 FAKE articles are classified
correctly. Shorter inputs push REAL articles towards FAKE. The chunked path labels 29 of the
299 REAL test articles FAKE, and with only the first 100 words it is 86, while FAKE recall
stays above 0.97. ROC-AUC falls much less than accuracy, which suggests that a threshold
calibrated for short inputs would recover part of the loss. That is not implemented.

`alpha` was chosen on the validation split, where F1 is 0.9353 at 1/4, 0.9467 at 1/16, 0.9515
at 1/32 and 0.9498 at 1/128 (`ytfakenews train baseline --alpha 0.0625`, and so on). The test
split was not used for any choice. `alpha` is 1/C. scikit-learn 1.10 replaced `C` with `alpha`
and is phasing out the liblinear solver that earlier versions of this project used. newton-cg
with a tight tolerance reaches the same optimum, so the numbers did not change, and older
scikit-learn releases get `C = 1/alpha`. The numbers were measured with Python 3.13,
scikit-learn 1.10.0, NumPy 2.5.3 and pandas 3.0.5. CI retrains the baseline on every push, puts
the test metrics in the job summary and uploads the metrics and the manifest as an artifact.

### Transformer

The transformer has not been fine-tuned at full scale yet, so **no transformer results are
reported**. CI runs the complete training, saving, loading and prediction path with a tiny,
randomly initialised model on a CPU. To produce the numbers on a GPU, for example a free Colab
T4:

```bash
pip install -e ".[transformer]"
ytfakenews train transformer                        # xlm-roberta-base, seed 42, same split
ytfakenews evaluate --model models/transformer --chunked
```

The defaults are 512-token inputs with head+tail truncation (the first 128 and the last 382
tokens of long articles), batch size 8 with 2 gradient-accumulation steps, learning rate 2e-5
with 10% warm-up and weight decay 0.01, and at most 4 epochs with early stopping after 2
epochs without a better validation F1. fp16 is used on CUDA and the seed is 42.
`models/transformer/metrics.json` stores the validation and test metrics and the training log.
`--model-name` accepts any encoder from the Hugging Face Hub or a local directory, including an
NLI checkpoint such as `symanto/xlm-roberta-base-snli-mnli-anli-xnli`, whose three-way head is
replaced by a new REAL/FAKE head.

Why a multilingual model: XLM-RoBERTa was pretrained on about 100 languages with a shared
vocabulary, so a classifier fine-tuned on English articles can be applied to, for example, a
Korean transcript (zero-shot cross-lingual transfer). Whether that transfer works for this
task is untested. The other route for non-English videos is `--translate`, which has Whisper
produce an English transcript for either backend.

## CLI reference

Every command has `--help`. `-v` shows debug output and `-q` hides progress messages. The exit
code is 0 on success, 1 on an error (reported in one line on stderr), 2 for invalid arguments
and 130 when interrupted.

| Command | What it does | Options you will use |
| --- | --- | --- |
| `ytfakenews transcribe URL_OR_FILE` | Writes `<id>.txt`, `.srt` and `.json` to `outputs/` | `--captions`, `--language`, `--translate`, `--whisper-model`, `--device`, `--compute-type`, `--keep-audio`, `-o` |
| `ytfakenews train baseline` | Trains, evaluates and saves the baseline | `--data`, `--seed`, `--val-size`, `--test-size`, `--alpha`, `--min-df`, `--max-df`, `--ngram-max`, `--output-dir` |
| `ytfakenews train transformer` | Fine-tunes, evaluates and saves a transformer | `--model-name`, `--epochs`, `--patience`, `--batch-size`, `--grad-accum`, `--lr`, `--max-length`, `--head-tokens`, `--max-train-samples`, `--fp16`/`--no-fp16`, `--cpu` |
| `ytfakenews evaluate` | Metrics on the split a model was trained with | `--model`, `--split`, `--chunked`, `--max-words`, `--json`, `--output` |
| `ytfakenews predict FILE` | Classifies a `.txt`, `.srt` or `.vtt` file, `-` for stdin, or `--text` | `--model`, `--chunk-words`, `--overlap`, `--threshold`, `--explain`, `--device`, `--json` |
| `ytfakenews run URL_OR_FILE` | `transcribe`, then `predict` | the options of both |
| `ytfakenews export-web` | Writes a baseline in the format the demo page loads | `--model`, `--output-dir` |

`predict --json` prints the verdict and the chunk scores (shortened here):

```json
{
  "model": {"path": "models/baseline", "backend": "baseline"},
  "prediction": {
    "label": "FAKE",
    "p_fake": 0.9772652175007179,
    "threshold": 0.5,
    "n_words": 238,
    "chunk_words": 300,
    "overlap": 50,
    "chunks": [{"index": 0, "start_word": 0, "end_word": 238, "p_fake": 0.9772652175007179, "preview": "Okay, everybody, listen up, ..."}],
    "n_chunks": 1,
    "aggregation": "mean"
  }
}
```

With `--explain` the JSON gains `explanation`, which lists the cues for each label as
`{"ngram", "count", "weight"}`. `run --json` adds `source`, `video` (id, title, URL, channel,
duration, upload date) and `transcript` (source, language, details, number of segments and file
paths).

A trained model directory holds the model files, `metrics.json` and a `manifest.json` that
records the backend, the configuration, the data provenance (dataset path and SHA-256,
cleaning statistics and split) and the versions of Python and the main libraries. `evaluate`
uses it to rebuild the exact split. Models are loaded with joblib (pickle) or PyTorch, so only
load model directories you trust. The files that `export-web` writes are plain JSON, text and
float32 numbers and run no code.

## Project structure

```text
yt-fakenews-classifier/
├── src/ytfakenews/
│   ├── cli/                command-line interface
│   │   ├── parser.py       commands and options
│   │   ├── commands.py     what each command does
│   │   └── output.py       tables, verdicts, cues and JSON
│   ├── asr/                speech-to-text (asr extra)
│   │   ├── youtube.py      yt-dlp: audio download and captions
│   │   ├── whisper.py      faster-whisper transcription
│   │   └── transcript.py   transcript type and its .txt/.srt/.json files
│   ├── models/             classifier protocol, backend registry, load_classifier
│   │   ├── baseline.py     TF-IDF + logistic regression, explanations
│   │   └── transformer.py  fine-tuning and inference (transformer extra)
│   ├── config.py           paths, data split and hyper-parameter defaults
│   ├── data.py             dataset loading, cleaning and splitting
│   ├── text.py             SRT/WebVTT parsing, cleanup, chunking
│   ├── predict.py          chunk scoring and averaging for any backend
│   ├── evaluation.py       metrics
│   ├── web.py              export of the baseline for the browser
│   ├── artifacts.py        model directories: manifest.json, metrics.json
│   ├── errors.py           user-facing exceptions
│   └── _optional.py        imports of optional dependencies
├── web/                    demo page: engine.js, tv.js, app.js, i18n.js, index.html
├── scripts/build_site.sh   builds the demo into a static folder
├── tests/                  offline pytest suite, fixtures and the Node harness
├── data/                   fake_or_real_news.zip
├── examples/               two fictional transcripts
├── notebooks/              colab_quickstart.ipynb
├── docs/banner.svg         the animation at the top of this file
├── .github/workflows/      ci.yml, pages.yml
└── pyproject.toml
```

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
mypy        # strict, on the package and the tests
pytest      # offline, tests that need an extra or Node are skipped without it
```

The full suite adds the transformer smoke test (a tiny random BERT with a tokenizer built on
the fly), downloads from a local HTTP server with the real yt-dlp and decodes audio with the
real faster-whisper. The last line checks the browser engine on every test article:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[asr,transformer,dev]"
YTFAKENEWS_REQUIRE_EXTRAS=1 HF_HUB_OFFLINE=1 pytest
YTFAKENEWS_WEB_MODEL=models/baseline pytest tests/test_web.py
```

[CI](.github/workflows/ci.yml) runs the linters, the type checker and the tests on Python
3.11, 3.13 and 3.15, retrains the baseline on the bundled data, checks the browser engine
against Python on every test article, tests the oldest dependency versions that
`pyproject.toml` allows and runs the full suite with CPU-only PyTorch.

## Model card and limitations

- **Intended use.** Teaching and experiments, such as studying how a classifier trained in one
  domain behaves in another. It is not suitable for moderation, fact-checking or decisions
  about people or channels.
- **Training data.** About six thousand English articles, mostly on US politics around the
  2016 election, each labelled REAL or FAKE as a whole. Other periods, topics and countries
  are out of distribution.
- **What the baseline learned.** Its strongest FAKE features include "2016", "october",
  "november 2016", "hillary", "share", "via", "print" and "source". Its strongest REAL features
  include "said", "gop", "he said", "percent", "sen" and "tuesday" (the full lists are in
  `models/baseline/metrics.json` after training and on the demo page). These are dates,
  leftovers of the collected web pages and wire-service phrasing: cues about where and when a
  text was published, not about whether it is true. The high test scores mostly show how well
  such cues separate the two groups of websites.
- **From articles to speech.** Transcripts have no headline or byline, use conversational
  language and contain recognition errors and little punctuation. The scores are not
  calibrated for them. Already on articles, chunking and short inputs shift predictions
  towards FAKE (see the results table), so a short video is more likely to be labelled FAKE.
- **Language.** The training data is English. `--translate` and the multilingual transformer
  are two ways to process other languages. Neither has been evaluated for this task.
- **Transcripts.** Whisper and YouTube's automatic captions both make recognition errors, and
  automatic captions in a language other than the spoken one are machine translations.
- **A label is not a finding.** FAKE means "resembles the FAKE articles of the training set".
  Do not publish or act on it as a claim that a video is false.

## License

The code is released under the [MIT License](LICENSE), copyright (c) 2023 jumincho. The bundled
dataset is redistributed as published on Kaggle and is not covered by that license.

## Credits

The December 2026 remake of this project, including the demo page and these READMEs, was done
by Claude in Claude Duet, using the [Claude Duet promotional credit (December offer)](https://support.claude.com/en/articles/18709048-claude-duet-promotional-credit-december-offer).
