// The ytfakenews baseline in the browser.
//
// A port of the Python package's transcript path: subtitle parsing (ytfakenews.text),
// cleanup, word-window chunking and the mean over chunks (ytfakenews.predict), and the
// TF-IDF + logistic-regression model (scikit-learn's TfidfVectorizer and
// LogisticRegression). It reads the files that `ytfakenews export-web` writes and gives
// the same probabilities as Python, which tests/test_web.py checks with Node.
//
// No dependencies, no build step: the module runs as is in a browser and in Node.

export const FORMAT = "ytfakenews-web/1";

// Python's str.split() and re's \s treat these code points as whitespace.
const WS = "\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
// Python's \w and \d for str patterns.
const W = "\\p{L}\\p{N}_";
const D = "\\p{Nd}";

const splitWords = (text) => text.split(new RegExp(`[${WS}]+`, "u")).filter(Boolean);
const pyStrip = (text) => text.replace(new RegExp(`^[${WS}]+|[${WS}]+$`, "gu"), "");

// ------------------------------------------------------------------------ HTML entities

/** Python's html.unescape, given the tables that export-web stores in model.json. */
export function makeUnescape(tables) {
  const named = tables.named;
  const invalidCharrefs = tables.invalid_charrefs;
  const invalidCodepoints = tables.invalid_codepoints;
  const isInvalidCodepoint = (code) => invalidCodepoints.some(([a, b]) => code >= a && code <= b);
  const charref = /&(#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[^\t\n\f <&#;]{1,32};?)/g;
  const replace = (_, s) => {
    if (s[0] === "#") {
      const digits = s[1] === "x" || s[1] === "X" ? s.slice(2) : s.slice(1);
      const num = parseInt(digits.replace(/;$/, ""), s[1] === "x" || s[1] === "X" ? 16 : 10);
      if (Object.hasOwn(invalidCharrefs, String(num))) return invalidCharrefs[String(num)];
      if ((num >= 0xd800 && num <= 0xdfff) || num > 0x10ffff) return "�";
      if (isInvalidCodepoint(num)) return "";
      return String.fromCodePoint(num);
    }
    if (Object.hasOwn(named, s)) return named[s];
    // The longest name that is an entity on its own, as html.unescape does.
    for (let x = s.length - 1; x > 1; x--) {
      if (Object.hasOwn(named, s.slice(0, x))) return named[s.slice(0, x)] + s.slice(x);
    }
    return "&" + s;
  };
  return (text) => (text.includes("&") ? text.replace(charref, replace) : text);
}

// ---------------------------------------------------------------------- SRT and WebVTT

const TIMESTAMP = "(?:[0-9]+:)?[0-9]{1,2}:[0-9]{2}(?:[.,][0-9]{1,3})?";
const CUE_TIMING = new RegExp(`^[${WS}]*(${TIMESTAMP})[${WS}]*-->[${WS}]*(${TIMESTAMP})`, "u");
const TAG = /<\/?[A-Za-z0-9][^<>\n]*>/g;
const ASS_OVERRIDE = /\{\\[^{}]*\}/g;
const CUE_NUMBER = new RegExp(`^[${D}]+$`, "u");

export function parseTimestamp(value) {
  const parts = pyStrip(value).replaceAll(",", ".").split(":");
  if (parts.length !== 2 && parts.length !== 3) throw new Error(`invalid timestamp: ${value}`);
  const hours = parts.length === 3 ? Number(parts[0]) : 0;
  return hours * 3600 + Number(parts.at(-2)) * 60 + Number(parts.at(-1));
}

function* iterCues(content, endsCue) {
  const lines = content.replace(/^﻿+/, "").replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n");
  let start = 0;
  let end = 0;
  let payload = null;
  for (const line of lines) {
    const timing = CUE_TIMING.exec(line);
    if (timing) {
      if (payload !== null) {
        if (payload.length && CUE_NUMBER.test(pyStrip(payload.at(-1)))) {
          payload.pop();
        }
        yield [start, end, payload];
      }
      start = parseTimestamp(timing[1]);
      end = parseTimestamp(timing[2]);
      payload = [];
    } else if (payload !== null) {
      if (endsCue(line)) {
        yield [start, end, payload];
        payload = null;
      } else {
        payload.push(line);
      }
    }
  }
  if (payload !== null) yield [start, end, payload];
}

function makeSubtitleParsers(unescape) {
  const cleanCueLine = (line) =>
    splitWords(unescape(line.replace(ASS_OVERRIDE, "").replace(TAG, ""))).join(" ");

  const parseSrt = (content) => {
    const segments = [];
    for (const [start, end, payload] of iterCues(content, (line) => !pyStrip(line))) {
      const text = payload.map(cleanCueLine).filter(Boolean).join(" ");
      if (text) segments.push({ start, end, text });
    }
    return segments;
  };

  // YouTube's automatic captions repeat the line on screen in every cue: keep each
  // spoken word once, like ytfakenews.text.parse_vtt.
  const parseVtt = (content, dedupe = true) => {
    const cues = [];
    for (const [start, end, payload] of iterCues(content, (line) => line === "")) {
      cues.push([start, end, payload.map(cleanCueLine).filter(Boolean)]);
    }
    if (!dedupe) {
      return cues.filter(([, , l]) => l.length).map(([start, end, l]) => ({ start, end, text: l.join(" ") }));
    }
    const segments = [];
    let previous = [];
    for (const [start, end, lines] of cues) {
      const fresh = [];
      for (const line of lines) {
        if (previous.includes(line)) continue;
        let shown = "";
        for (const p of previous) {
          if (line.startsWith(p + " ") && p.length > shown.length) shown = p;
        }
        const newWords = pyStrip(line.slice(shown.length));
        if (newWords) fresh.push(newWords);
      }
      previous = lines;
      if (fresh.length) segments.push({ start, end, text: fresh.join(" ") });
    }
    return segments;
  };
  return { parseSrt, parseVtt };
}

// ---------------------------------------------------------------------------- cleanup

function makeCleanText(unescape) {
  const timingRange = new RegExp(`${TIMESTAMP.replaceAll("[0-9]", `[${D}]`)}[${WS}]*-->[${WS}]*${TIMESTAMP.replaceAll("[0-9]", `[${D}]`)}[^\\n]*`, "gu");
  const subtitleTimestamp = new RegExp(`(?<![${W}])(?:[${D}]+:)?[${D}]{1,2}:[${D}]{2}[.,][${D}]{3}(?![${W}])`, "gu");
  const annotation = /\[[^[\]\n]*\]/g;
  const musicNotes = /[♪♫♬]/g;
  const speakerChange = />>+/g;
  return (text) =>
    splitWords(
      unescape(text)
        .replace(timingRange, " ")
        .replace(subtitleTimestamp, " ")
        .replace(TAG, "")
        .replace(annotation, " ")
        .replace(musicNotes, " ")
        .replace(speakerChange, " "),
    ).join(" ");
}

// --------------------------------------------------------------------------- chunking

/** Word windows like ytfakenews.text.chunk_spans: fewest windows, evenly spaced. */
export function chunkSpans(nWords, maxWords = 300, overlap = 50) {
  if (maxWords < 1) throw new Error("maxWords must be at least 1");
  if (!(overlap >= 0 && overlap < maxWords)) throw new Error("overlap must be in [0, maxWords)");
  if (nWords <= 0) return [];
  if (nWords <= maxWords) return [[0, nWords]];
  const stride = maxWords - overlap;
  const nChunks = Math.ceil((nWords - overlap) / stride);
  const lastStart = nWords - maxWords;
  return Array.from({ length: nChunks }, (_, i) => {
    const start = Math.floor((i * lastStart) / (nChunks - 1));
    return [start, start + maxWords];
  });
}

// ------------------------------------------------------------------------------ model

const TOKEN = new RegExp(`[${W}]{2,}`, "gu");

export class Model {
  /**
   * @param {object} meta parsed model.json
   * @param {string} vocabText contents of vocab.txt
   * @param {ArrayBuffer} weightsBuffer contents of weights.bin
   */
  constructor(meta, vocabText, weightsBuffer) {
    if (meta.format !== FORMAT) throw new Error(`unsupported model format ${meta.format}`);
    const n = meta.n_features;
    const terms = vocabText.split("\n");
    if (terms.at(-1) === "") terms.pop();
    if (terms.length !== n) throw new Error(`vocab.txt has ${terms.length} terms, expected ${n}`);
    if (weightsBuffer.byteLength !== 8 * n) throw new Error("weights.bin has the wrong size");
    const view = new DataView(weightsBuffer);
    this.idf = new Float64Array(n);
    this.coef = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      this.idf[i] = view.getFloat32(4 * i, true);
      this.coef[i] = view.getFloat32(4 * (n + i), true);
    }
    this.meta = meta;
    this.terms = terms;
    this.index = new Map(terms.map((term, i) => [term, i]));
    this.intercept = meta.intercept;
    this.defaults = meta.defaults;
    const [minN, maxN] = meta.tokenizer.ngram_range;
    this.minN = minN;
    this.maxN = maxN;
    const combining = meta.tokenizer.combining;
    this.combining = new RegExp(
      `[${combining.map(([a, b]) => (a === b ? `\\u{${a.toString(16)}}` : `\\u{${a.toString(16)}}-\\u{${b.toString(16)}}`)).join("")}]`,
      "gu",
    );
    const unescape = makeUnescape(meta.html);
    this.cleanText = makeCleanText(unescape);
    Object.assign(this, makeSubtitleParsers(unescape));
  }

  /** Fetch model.json, vocab.txt and weights.bin from `baseUrl`, reporting progress. */
  static async load(baseUrl, onProgress = () => {}) {
    const base = baseUrl.endsWith("/") ? baseUrl : baseUrl + "/";
    const meta = await (await fetch(base + "model.json")).json();
    const files = [meta.files.vocab, meta.files.weights];
    const received = [0, 0];
    const totals = [0, 0];
    const report = () => {
      const total = totals[0] && totals[1] ? totals[0] + totals[1] : 0;
      onProgress(received[0] + received[1], total);
    };
    const download = async (file, i) => {
      const response = await fetch(base + file.path);
      if (!response.ok) throw new Error(`${file.path}: HTTP ${response.status}`);
      // Content-Length is the compressed size when the server gzips, so it is a hint.
      totals[i] = Number(response.headers.get("content-length")) || 0;
      const reader = response.body.getReader();
      const parts = [];
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(value);
        received[i] += value.length;
        if (received[i] > totals[i]) totals[i] = 0;
        report();
      }
      const bytes = new Uint8Array(parts.reduce((sum, p) => sum + p.length, 0));
      let offset = 0;
      for (const p of parts) {
        bytes.set(p, offset);
        offset += p.length;
      }
      return bytes;
    };
    const [vocabBytes, weightBytes] = await Promise.all(files.map(download));
    return new Model(meta, new TextDecoder().decode(vocabBytes), weightBytes.buffer);
  }

  /** scikit-learn's preprocessing: lowercase, then strip_accents="unicode". */
  preprocess(text) {
    const lower = text.toLowerCase();
    // eslint-disable-next-line no-control-regex
    if (/^[\x00-\x7f]*$/.test(lower)) return lower;
    return lower.normalize("NFKD").replace(this.combining, "");
  }

  tokens(text) {
    return this.preprocess(text).match(TOKEN) ?? [];
  }

  /** The word n-grams of a token list, in scikit-learn's order. */
  ngrams(tokens) {
    const grams = this.minN === 1 ? [...tokens] : [];
    for (let n = Math.max(this.minN, 2); n <= this.maxN; n++) {
      for (let i = 0; i + n <= tokens.length; i++) grams.push(tokens.slice(i, i + n).join(" "));
    }
    return grams;
  }

  /** Sparse TF-IDF vector of `text` as a Map from feature index to value. */
  vectorize(text) {
    return this.vectorizeTokens(this.tokens(text));
  }

  vectorizeTokens(tokens) {
    const counts = new Map();
    for (const gram of this.ngrams(tokens)) {
      const i = this.index.get(gram);
      if (i !== undefined) counts.set(i, (counts.get(i) ?? 0) + 1);
    }
    const vector = new Map();
    let norm = 0;
    for (const [i, count] of counts) {
      const value = (1 + Math.log(count)) * this.idf[i];
      vector.set(i, value);
      norm += value * value;
    }
    norm = Math.sqrt(norm);
    if (norm > 0) for (const [i, value] of vector) vector.set(i, value / norm);
    return { vector, counts };
  }

  logOdds(text) {
    let z = this.intercept;
    for (const [i, value] of this.vectorize(text).vector) z += value * this.coef[i];
    return z;
  }

  /** P(fake) of one text, without cleanup or chunking. */
  pFake(text) {
    return 1 / (1 + Math.exp(-this.logOdds(text)));
  }

  /** Like ytfakenews.predict.classify_text: cleanup, chunks, mean P(fake). */
  classify(text, { chunkWords, overlap, threshold, clean = true } = {}) {
    chunkWords ??= this.defaults.chunk_words;
    overlap ??= this.defaults.overlap;
    threshold ??= this.defaults.threshold;
    const words = splitWords(clean ? this.cleanText(text) : text);
    if (!words.length) return null;
    const chunks = chunkSpans(words.length, chunkWords, overlap).map(([start, end], index) => ({
      index,
      start,
      end,
      pFake: this.pFake(words.slice(start, end).join(" ")),
    }));
    const pFake = chunks.reduce((sum, c) => sum + c.pFake, 0) / chunks.length;
    return {
      label: pFake >= threshold ? "FAKE" : "REAL",
      pFake,
      threshold,
      nWords: words.length,
      chunkWords,
      overlap,
      chunks,
      words,
    };
  }

  /**
   * The n-grams of `text` that move its log-odds most towards each label, like
   * BaselineClassifier.explain. Pass cleaned text for transcripts.
   */
  explain(text, n = 10) {
    const { vector, counts } = this.vectorize(text);
    const cues = [...vector].map(([i, value]) => ({
      ngram: this.terms[i],
      count: counts.get(i),
      weight: value * this.coef[i],
    }));
    return {
      FAKE: cues.filter((c) => c.weight > 0).sort((a, b) => b.weight - a.weight).slice(0, n),
      REAL: cues.filter((c) => c.weight < 0).sort((a, b) => a.weight - b.weight).slice(0, n),
    };
  }

  /**
   * How much each word of a cleaned text pushes the whole text towards FAKE (positive)
   * or REAL (negative). An n-gram's contribution is shared by its occurrences and, for
   * a bigram, by its two words. The weights add up to the log-odds minus the intercept.
   */
  wordWeights(words) {
    const tokensOf = words.map((word) => this.tokens(word));
    const flat = tokensOf.flat();
    const owner = tokensOf.flatMap((tokens, w) => tokens.map(() => w));
    const { vector, counts } = this.vectorizeTokens(flat);
    const perOccurrence = new Map();
    for (const [i, value] of vector) perOccurrence.set(i, (value * this.coef[i]) / counts.get(i));
    const weights = new Float64Array(words.length);
    for (let n = this.minN; n <= this.maxN; n++) {
      for (let t = 0; t + n <= flat.length; t++) {
        const i = this.index.get(flat.slice(t, t + n).join(" "));
        if (i === undefined) continue;
        const share = perOccurrence.get(i) / n;
        for (let k = t; k < t + n; k++) weights[owner[k]] += share;
      }
    }
    return weights;
  }
}

/** Read an uploaded .srt, .vtt or plain-text transcript, like read_transcript. */
export function readTranscript(model, name, content) {
  const lower = name.toLowerCase();
  const text = content.replace(/^﻿/, "");
  if (lower.endsWith(".srt")) return model.parseSrt(text).map((s) => s.text).join("\n");
  if (lower.endsWith(".vtt")) return model.parseVtt(text).map((s) => s.text).join("\n");
  return text;
}
