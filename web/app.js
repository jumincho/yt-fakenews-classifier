// Wires the page to the engine and the screen.

import { Model, readTranscript } from "./engine.js";
import { STRINGS } from "./i18n.js";
import { Screen } from "./tv.js";

const $ = (selector) => document.querySelector(selector);
const textarea = $("#transcript");
const thresholdInput = $("#threshold");
const MAX_RENDERED_WORDS = 8000;

// The page starts in English. A language picked with the switch is kept under this page's own
// key. The demos on this site used to share the key "lang", which is no longer read.
const LANG_KEY = "yt-fakenews-classifier.language";
let lang = savedLanguage() ?? "en";
let model = null;
let result = null;
let screen = null;
let loadState = { kind: "loading", fraction: null };

const t = () => STRINGS[lang];

// ----------------------------------------------------------------------- language

function savedLanguage() {
  try {
    const saved = localStorage.getItem(LANG_KEY);
    return saved === "ko" || saved === "en" ? saved : null;
  } catch {
    return null;
  }
}

function applyLanguage() {
  document.documentElement.lang = lang;
  for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t()[el.dataset.i18n];
  for (const el of document.querySelectorAll("[data-i18n-placeholder]")) {
    el.placeholder = t()[el.dataset.i18nPlaceholder];
  }
  $("#lang").textContent = t().switchTo;
  $("#lang").lang = lang === "en" ? "ko" : "en";
  if (model) renderModelFacts();
  refreshScreen();
  renderMeta();
  if (result) renderDetails();
}

$("#lang").addEventListener("click", () => {
  lang = lang === "en" ? "ko" : "en";
  try {
    localStorage.setItem(LANG_KEY, lang);
  } catch {
    // Storage can be off in private windows. The choice then lasts for this visit only.
  }
  applyLanguage();
});

// -------------------------------------------------------------------------- input

let pending = 0;
function scheduleScore() {
  clearTimeout(pending);
  pending = setTimeout(score, 120);
}

function score() {
  if (!model) return;
  const threshold = Number(thresholdInput.value);
  result = model.classify(textarea.value, { threshold });
  refreshScreen();
  renderMeta();
  renderDetails();
}

textarea.addEventListener("input", scheduleScore);

thresholdInput.addEventListener("input", () => {
  const threshold = Number(thresholdInput.value);
  $("#threshold-value").textContent = threshold.toFixed(2);
  if (result) {
    result = { ...result, threshold, label: result.pFake >= threshold ? "FAKE" : "REAL" };
    refreshScreen();
    renderMeta();
  }
});

for (const button of document.querySelectorAll("[data-sample]")) {
  button.addEventListener("click", async () => {
    const response = await fetch(`samples/${button.dataset.sample}.txt`);
    textarea.value = await response.text();
    score();
  });
}

$("#open-file").addEventListener("click", () => $("#file").click());
$("#file").addEventListener("change", (event) => {
  const [file] = event.target.files;
  if (file) loadFile(file);
  event.target.value = "";
});

textarea.addEventListener("dragover", (event) => {
  event.preventDefault();
  textarea.classList.add("is-drop");
});
textarea.addEventListener("dragleave", () => textarea.classList.remove("is-drop"));
textarea.addEventListener("drop", (event) => {
  event.preventDefault();
  textarea.classList.remove("is-drop");
  const [file] = event.dataTransfer.files;
  if (file) loadFile(file);
});

let fileNote = "";
async function loadFile(file) {
  const bytes = await file.arrayBuffer();
  let content;
  try {
    content = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    fileNote = t().fileUnreadable(file.name);
    renderMeta();
    return;
  }
  textarea.value = model ? readTranscript(model, file.name, content) : content;
  fileNote = t().fileRead(file.name);
  score();
}

// ------------------------------------------------------------------------- output

function refreshScreen() {
  if (!screen) return;
  if (loadState.kind === "loading") {
    const pct = loadState.fraction == null ? null : Math.round(loadState.fraction * 100);
    screen.standby(loadState.fraction, t().loading(pct));
  } else if (loadState.kind === "failed") {
    screen.message(t().failedTitle, t().failedDetail);
  } else if (!result) {
    screen.noSignal(t().noSignal);
  } else {
    screen.verdict(result, { channel: t().channel, words: t().wordsOnScreen(result.nWords) });
  }
  $("#verdict-text").textContent = result ? t().live(result) : "";
}

function renderMeta() {
  const meta = $("#meta");
  if (loadState.kind === "loading") meta.textContent = t().metaLoading;
  else if (loadState.kind === "failed") meta.textContent = t().failedMeta(loadState.error);
  else meta.textContent = [fileNote, result ? t().meta(result) : t().metaEmpty].filter(Boolean).join(" ");
  fileNote = "";
}

const mix = (p) => `color-mix(in srgb, var(--fake) ${Math.round(p * 100)}%, var(--real))`;

function renderDetails() {
  $("#chunks-section").hidden = !result;
  $("#reading-section").hidden = !result;
  if (!result) return;

  // Chunk strip
  const strip = $("#strip");
  strip.replaceChildren(
    ...result.chunks.map((chunk) => {
      const li = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.title = t().chunk(chunk);
      button.setAttribute("aria-label", t().chunk(chunk));
      button.innerHTML = `<span class="strip__bar"></span><span class="strip__label">${chunk.pFake.toFixed(2)}</span>`;
      button.querySelector(".strip__bar").style.setProperty("--bar", mix(chunk.pFake));
      button.addEventListener("click", () => focusChunk(chunk, button));
      li.append(button);
      return li;
    }),
  );

  // Caption track with word weights
  const words = result.words.slice(0, MAX_RENDERED_WORDS);
  const weights = model.wordWeights(result.words);
  const magnitudes = [...weights].map(Math.abs).sort((a, b) => a - b);
  const scale = magnitudes[Math.floor(magnitudes.length * 0.97)] || 1;
  const caption = $("#caption");
  const fragment = document.createDocumentFragment();
  words.forEach((word, i) => {
    const span = document.createElement("span");
    span.textContent = word;
    span.dataset.i = i;
    const w = weights[i];
    if (Math.abs(w) > scale * 0.04) {
      const alpha = Math.min(1, Math.abs(w) / scale) ** 0.8 * 0.85;
      span.style.background = w > 0 ? `rgb(215 38 61 / ${alpha})` : `rgb(61 123 224 / ${alpha})`;
      span.dataset.w = "";
      span.title = t().weight(w);
    }
    fragment.append(span, " ");
  });
  if (result.words.length > MAX_RENDERED_WORDS) fragment.append("…");
  caption.replaceChildren(fragment);

  // Cue lists
  const cues = model.explain(result.words.join(" "), 8);
  for (const [label, list] of [["FAKE", $("#cues-fake")], ["REAL", $("#cues-real")]]) {
    list.replaceChildren(
      ...cues[label].map((cue) => {
        const li = document.createElement("li");
        li.innerHTML = "<span></span><span></span>";
        li.firstChild.textContent = cue.count > 1 ? `${cue.ngram} ×${cue.count}` : cue.ngram;
        li.lastChild.textContent = (cue.weight > 0 ? "+" : "") + cue.weight.toFixed(3);
        return li;
      }),
    );
  }
}

function focusChunk(chunk, button) {
  for (const other of document.querySelectorAll("#strip button")) other.removeAttribute("aria-current");
  button.setAttribute("aria-current", "true");
  const caption = $("#caption");
  for (const mark of caption.querySelectorAll("[data-chunk]")) {
    mark.removeAttribute("data-chunk");
    mark.style.outline = "";
  }
  for (let i = chunk.start; i < Math.min(chunk.end, MAX_RENDERED_WORDS); i++) {
    const span = caption.querySelector(`[data-i="${i}"]`);
    if (span) {
      span.dataset.chunk = "";
      span.style.outline = "1px solid rgb(255 210 63 / 0.55)";
    }
  }
  const first = caption.querySelector(`[data-i="${chunk.start}"]`);
  if (first) caption.scrollTo({ top: first.offsetTop - caption.offsetTop - 16, behavior: "smooth" });
}

function renderModelFacts() {
  const test = model.meta.metrics.test;
  const names = t().metricNames;
  const body = $("#metrics tbody");
  body.replaceChildren(
    ...Object.entries(names).map(([key, name]) => {
      const row = document.createElement("tr");
      row.innerHTML = "<th scope='row'></th><td></td>";
      row.firstChild.textContent = name;
      row.lastChild.textContent = test[key].toFixed(3);
      return row;
    }),
  );
  $("#metrics caption").textContent = `${t().metricsCaption}, ${t().tested(test.n)}`;
  const top = model.meta.top_features;
  for (const [label, list] of [["FAKE", $("#learned-fake")], ["REAL", $("#learned-real")]]) {
    list.replaceChildren(
      ...top[label].slice(0, 12).map(([gram]) => {
        const li = document.createElement("li");
        li.textContent = gram;
        return li;
      }),
    );
  }
}

// -------------------------------------------------------------------------- start

async function start() {
  await document.fonts.load("8px Silkscreen").catch(() => {});
  screen = new Screen($("#tv"));
  applyLanguage();
  try {
    model = await Model.load("model/", (received, total) => {
      loadState = { kind: "loading", fraction: total ? Math.min(1, received / total) : null };
      refreshScreen();
    });
  } catch (error) {
    loadState = { kind: "failed", error: error.message };
    refreshScreen();
    renderMeta();
    return;
  }
  loadState = { kind: "ready" };
  renderModelFacts();
  if (textarea.value.trim()) score();
  else {
    refreshScreen();
    renderMeta();
  }
}

start();
