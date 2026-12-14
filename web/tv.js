// The verdict screen: a 320x180 canvas drawn like an old CRT.
//
// It is the one place where the demo uses pixels and motion. The screen shows a test
// card while the model downloads, static when there is nothing to score, and the
// verdict otherwise. It powers on for the first verdict, glitches when the label flips
// and powers off when the text is cleared. With reduced motion it simply cuts.

const W = 320;
const H = 180;
const COLORS = {
  fake: "#ff3b4e",
  real: "#5b94f0",
  white: "#f4f4f4",
  dim: "#8a93a3",
  cue: "#ffd23f",
};
const BARS = ["#c0c0c0", "#c0c000", "#00c0c0", "#00c000", "#c000c0", "#c00000", "#0000c0"];

const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function makeCanvas() {
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  return canvas;
}

/** Draw `text` with hard pixel edges: render it, then snap every pixel's alpha. */
function pixelText(ctx, text, x, y, { size = 8, color = COLORS.white, align = "left" } = {}) {
  const scratch = document.createElement("canvas");
  const sctx = scratch.getContext("2d");
  sctx.font = `${size}px Silkscreen`;
  const width = Math.ceil(sctx.measureText(text).width) + 2;
  scratch.width = width;
  scratch.height = Math.ceil(size * 1.4);
  sctx.font = `${size}px Silkscreen`;
  sctx.textBaseline = "top";
  sctx.fillStyle = color;
  sctx.fillText(text, 1, 0);
  const image = sctx.getImageData(0, 0, scratch.width, scratch.height);
  for (let i = 3; i < image.data.length; i += 4) image.data[i] = image.data[i] > 110 ? 255 : 0;
  sctx.putImageData(image, 0, 0);
  const left = align === "center" ? x - width / 2 : align === "right" ? x - width : x;
  ctx.drawImage(scratch, Math.round(left), Math.round(y));
  return width;
}

export class Screen {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.ctx.imageSmoothingEnabled = false;
    this.frame = makeCanvas(); // what the screen should show
    this.previous = makeCanvas(); // what it showed before the last change
    this.state = { kind: "off" };
    this.transition = null;
    this.noiseTimer = 0;
    this.tick = this.tick.bind(this);
    requestAnimationFrame(this.tick);
  }

  /** Test card with download progress (`fraction` may be null when the size is unknown). */
  standby(fraction, label) {
    this.show({ kind: "standby", fraction, label });
  }

  noSignal(label) {
    this.show({ kind: "nosignal", label });
  }

  message(title, detail) {
    this.show({ kind: "message", title, detail });
  }

  verdict(result, labels) {
    this.show({ kind: "verdict", result, labels });
  }

  show(state) {
    const before = this.state.kind;
    const flipped =
      state.kind === "verdict" && before === "verdict" && state.result.label !== this.state.result.label;
    this.previous.getContext("2d").drawImage(this.frame, 0, 0);
    this.state = state;
    this.render(this.frame.getContext("2d"));
    if (reducedMotion()) {
      this.transition = null;
    } else if (state.kind === "verdict" && before !== "verdict") {
      this.transition = { kind: "on", start: performance.now(), length: 420 };
    } else if (flipped) {
      this.transition = { kind: "glitch", start: performance.now(), length: 320 };
    } else if (state.kind === "nosignal" && before === "verdict") {
      this.transition = { kind: "off", start: performance.now(), length: 380 };
    }
  }

  render(ctx) {
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, W, H);
    const s = this.state;
    if (s.kind === "standby") this.renderStandby(ctx, s);
    if (s.kind === "nosignal") this.renderNoise(ctx, s);
    if (s.kind === "message") {
      pixelText(ctx, s.title, W / 2, 62, { size: 16, color: COLORS.cue, align: "center" });
      pixelText(ctx, s.detail, W / 2, 96, { size: 8, color: COLORS.dim, align: "center" });
    }
    if (s.kind === "verdict") this.renderVerdict(ctx, s);
  }

  renderStandby(ctx, { fraction, label }) {
    const barWidth = W / BARS.length;
    BARS.forEach((color, i) => {
      ctx.fillStyle = color;
      ctx.fillRect(Math.round(i * barWidth), 0, Math.ceil(barWidth), 120);
    });
    ctx.fillStyle = "#101010";
    ctx.fillRect(0, 120, W, H - 120);
    ctx.fillStyle = "#000";
    ctx.fillRect(60, 52, 200, 50);
    pixelText(ctx, "PLEASE STAND BY", W / 2, 58, { size: 8, color: COLORS.white, align: "center" });
    pixelText(ctx, label, W / 2, 72, { size: 8, color: COLORS.dim, align: "center" });
    ctx.fillStyle = "#333";
    ctx.fillRect(72, 88, 176, 6);
    ctx.fillStyle = COLORS.cue;
    const filled = fraction == null ? ((performance.now() / 8) % 176) : Math.round(176 * fraction);
    ctx.fillRect(72, 88, Math.max(2, filled), 6);
    pixelText(ctx, "YT-FAKENEWS-CLASSIFIER", W / 2, 140, { size: 8, color: COLORS.dim, align: "center" });
  }

  renderNoise(ctx, { label }) {
    const image = ctx.createImageData(W, H);
    for (let i = 0; i < image.data.length; i += 4) {
      const v = Math.random() * 70;
      image.data[i] = image.data[i + 1] = image.data[i + 2] = v;
      image.data[i + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
    ctx.fillStyle = "#000";
    ctx.fillRect(98, 78, 124, 22);
    pixelText(ctx, label, W / 2, 84, { size: 8, color: COLORS.white, align: "center" });
  }

  renderVerdict(ctx, { result, labels }) {
    const fake = result.label === "FAKE";
    const color = fake ? COLORS.fake : COLORS.real;
    pixelText(ctx, labels.channel, 14, 12, { size: 8, color: COLORS.dim });
    pixelText(ctx, labels.words, W - 14, 12, { size: 8, color: COLORS.dim, align: "right" });
    pixelText(ctx, result.label, W / 2, 38, { size: 48, color, align: "center" });
    pixelText(ctx, `P(FAKE) ${result.pFake.toFixed(3)}`, W / 2, 108, {
      size: 8,
      color: COLORS.white,
      align: "center",
    });
    // Meter: the mean P(fake) with the threshold as a tick.
    const left = 24;
    const width = W - 48;
    ctx.fillStyle = "#262b33";
    ctx.fillRect(left, 132, width, 10);
    ctx.fillStyle = color;
    ctx.fillRect(left, 132, Math.max(1, Math.round(width * result.pFake)), 10);
    ctx.fillStyle = COLORS.cue;
    ctx.fillRect(left + Math.round(width * result.threshold) - 1, 128, 2, 18);
    pixelText(ctx, "REAL", left, 150, { size: 8, color: COLORS.dim });
    pixelText(ctx, "FAKE", left + width, 150, { size: 8, color: COLORS.dim, align: "right" });
  }

  tick(now) {
    const { ctx } = this;
    // Static keeps moving, slowly, unless motion is reduced.
    if (this.state.kind === "nosignal" && !reducedMotion() && now - this.noiseTimer > 90) {
      this.noiseTimer = now;
      this.render(this.frame.getContext("2d"));
    }
    if (this.state.kind === "standby" && this.state.fraction == null) {
      this.render(this.frame.getContext("2d"));
    }
    const t = this.transition;
    if (!t) {
      ctx.drawImage(this.frame, 0, 0);
    } else {
      const p = Math.min(1, (now - t.start) / t.length);
      if (t.kind === "on") this.drawPowerOn(p);
      if (t.kind === "off") this.drawPowerOff(p);
      if (t.kind === "glitch") this.drawGlitch(p);
      if (p >= 1) this.transition = null;
    }
    requestAnimationFrame(this.tick);
  }

  drawPowerOn(p) {
    const { ctx } = this;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, W, H);
    if (p < 0.35) {
      // A bright line grows out from the centre.
      const w = Math.round(W * (p / 0.35));
      ctx.fillStyle = "#fff";
      ctx.fillRect(Math.round((W - w) / 2), H / 2 - 1, w, 2);
      return;
    }
    const q = (p - 0.35) / 0.65;
    const h = Math.max(2, Math.round(H * q));
    ctx.drawImage(this.frame, 0, 0, W, H, 0, Math.round((H - h) / 2), W, h);
    ctx.fillStyle = `rgba(255,255,255,${(1 - q) * 0.6})`;
    ctx.fillRect(0, Math.round((H - h) / 2), W, h);
  }

  drawPowerOff(p) {
    const { ctx } = this;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, W, H);
    if (p < 0.55) {
      const q = p / 0.55;
      const h = Math.max(2, Math.round(H * (1 - q)));
      ctx.drawImage(this.previous, 0, 0, W, H, 0, Math.round((H - h) / 2), W, h);
      ctx.fillStyle = `rgba(255,255,255,${q * 0.8})`;
      ctx.fillRect(0, Math.round((H - h) / 2), W, h);
      return;
    }
    const q = (p - 0.55) / 0.45;
    const w = Math.max(2, Math.round(W * (1 - q)));
    ctx.fillStyle = "#fff";
    ctx.fillRect(Math.round((W - w) / 2), H / 2 - 1, w, 2);
  }

  drawGlitch(p) {
    const { ctx } = this;
    const source = p < 0.5 ? this.previous : this.frame;
    ctx.drawImage(source, 0, 0);
    const strength = 1 - Math.abs(p - 0.5) * 2;
    for (let y = 0; y < H; y += 4 + Math.floor(Math.random() * 10)) {
      const h = 2 + Math.floor(Math.random() * 6);
      const shift = Math.round((Math.random() - 0.5) * 60 * strength);
      ctx.drawImage(source, 0, y, W, h, shift, y, W, h);
    }
    ctx.globalCompositeOperation = "lighter";
    ctx.globalAlpha = 0.35 * strength;
    ctx.drawImage(this.frame, Math.round(4 * strength), 0);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = "source-over";
  }
}
