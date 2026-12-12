// Runs web/engine.js under Node for tests/test_web.py.
// Reads {"model_dir": ..., "texts": [...], "files": [[name, content], ...]} on stdin and
// prints what the engine makes of them as JSON.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Model, readTranscript } from "../../web/engine.js";

const request = JSON.parse(readFileSync(0, "utf8"));
const dir = request.model_dir;
const weights = readFileSync(join(dir, "weights.bin"));
const model = new Model(
  JSON.parse(readFileSync(join(dir, "model.json"), "utf8")),
  readFileSync(join(dir, "vocab.txt"), "utf8"),
  weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength),
);

const texts = request.texts.map((text) => {
  const cleaned = model.cleanText(text);
  const prediction = model.classify(text);
  return {
    cleaned,
    analyzed: model.ngrams(model.tokens(text)),
    p_fake_raw: model.pFake(text),
    prediction: prediction && {
      label: prediction.label,
      p_fake: prediction.pFake,
      n_words: prediction.nWords,
      chunks: prediction.chunks.map((c) => [c.start, c.end, c.pFake]),
    },
    explain: cleaned ? model.explain(cleaned, 5) : null,
    word_weight_sum: cleaned ? model.wordWeights(cleaned.split(" ")).reduce((a, b) => a + b, 0) : 0,
    log_odds: cleaned ? model.logOdds(cleaned) : null,
  };
});
const files = (request.files ?? []).map(([name, content]) => readTranscript(model, name, content));
process.stdout.write(JSON.stringify({ texts, files }));
