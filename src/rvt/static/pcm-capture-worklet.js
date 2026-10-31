// AudioWorklet: native-rate Float32 mic audio -> 16 kHz mono PCM16 LE, 20 ms frames.
//
// Resampling (sampleRate is the AudioContext rate, a global in this scope):
//   1. Low-pass with a moving average ("box filter") as long as the decimation
//      ratio, so content above the new Nyquist (8 kHz) is attenuated before we
//      throw samples away. For 48 kHz that is a 3-tap average.
//   2. Read the filtered stream at fractional positions 0, r, 2r, ... (r =
//      sampleRate / 16000) using linear interpolation between neighbours. This
//      handles integer ratios (48k -> r = 3) and non-integer ones (44.1k ->
//      r = 2.75625) with the same code.
// Every 320 output samples (20 ms) a frame is transferred to the main thread
// together with its RMS level for the meter.

const OUT_RATE = 16000;
const FRAME = 320; // 20 ms at 16 kHz -> 640 bytes

class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / OUT_RATE;
    this.taps = Math.max(1, Math.round(this.ratio));
    this.ring = new Float32Array(this.taps);
    this.ringPos = 0;
    this.ringSum = 0;
    this.prev = 0;   // previous filtered sample (index n - 1)
    this.n = 0;      // index of the current filtered sample
    this.t = 0;      // next output position, in filtered-sample units
    this.frame = new Int16Array(FRAME);
    this.fill = 0;
    this.sumSq = 0;
  }

  push(v) {
    const s = Math.max(-1, Math.min(1, v));
    this.frame[this.fill++] = s < 0 ? s * 0x8000 : s * 0x7fff;
    this.sumSq += s * s;
    if (this.fill === FRAME) {
      const rms = Math.sqrt(this.sumSq / FRAME);
      // Int16Array is little-endian on every platform browsers run on.
      this.port.postMessage({ pcm: this.frame.buffer, rms }, [this.frame.buffer]);
      this.frame = new Int16Array(FRAME);
      this.fill = 0;
      this.sumSq = 0;
    }
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true; // no input yet (or mic stopped): keep the node alive
    for (let i = 0; i < ch.length; i++) {
      // 1. moving-average low-pass
      this.ringSum += ch[i] - this.ring[this.ringPos];
      this.ring[this.ringPos] = ch[i];
      this.ringPos = (this.ringPos + 1) % this.taps;
      const f = this.ringSum / this.taps;
      // 2. emit every output sample whose position falls in (n - 1, n]
      while (this.t <= this.n) {
        const frac = this.t - (this.n - 1); // 0..1 between prev and f
        this.push(this.prev + (f - this.prev) * frac);
        this.t += this.ratio;
      }
      this.prev = f;
      this.n++;
    }
    // Rebase the counters now and then so float precision never degrades.
    if (this.n > 1e6) { this.t -= this.n; this.n = 0; }
    // Recompute the running sum (a few taps, cheap) so float rounding never drifts.
    this.ringSum = this.ring.reduce((a, b) => a + b, 0);
    return true;
  }
}

registerProcessor('pcm-capture', PcmCaptureProcessor);
