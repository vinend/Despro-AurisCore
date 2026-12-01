import type { AnalysisMode } from "./analysis-result.ts";

const FILTER_RATE = 16_000;
const LIMIT = 0.99;
const HOP = 256;
const FFT_SIZE = HOP * 2;
const HISTORY_FRAMES = Math.floor(5 * FILTER_RATE / HOP);

// Frozen Butterworth SOS coefficients from the three app-v1 handoffs.
const HEART_SOS = [
  [0.00012699706423980106, 0.00025399412847960213, 0.00012699706423980106, -1.6238608948987374, 0.6648258007470215],
  [1, 2, 1, -1.7956226586027528, 0.8457496121170819],
  [1, -2, 1, -1.9848345414022803, 0.9849033892517322],
  [1, -2, 1, -1.9942327885294873, 0.9942953813375041],
];
const LUNG_SOS = [
  [0.008608697208874819, 0.017217394417749637, 0.008608697208874819, -0.9321840550087833, 0.24764872083913161],
  [1, 2, 1, -1.143849098995032, 0.6042562289306549],
  [1, -2, 1, -1.923575220261108, 0.9253348863560725],
  [1, -2, 1, -1.970872363850193, 0.9724296607445968],
];
const ABDOMEN_SOS = [
  [0.0030512214778501707, 0.006102442955700341, 0.0030512214778501707, -1.191026988643446, 0.37770852598049487],
  [1, 2, 1, -1.4089753879235192, 0.6850945924720306],
  [1, -2, 1, -1.9217635015138188, 0.9236411313693967],
  [1, -2, 1, -1.9716312725244018, 0.9731998712300002],
];

class BandPass {
  private readonly state: Float64Array;

  constructor(private readonly coefficients: number[][]) {
    this.state = new Float64Array(coefficients.length * 2);
  }

  sample(value: number): number {
    for (let i = 0; i < this.coefficients.length; i++) {
      const [b0, b1, b2, a1, a2] = this.coefficients[i];
      const j = i * 2;
      const output = b0 * value + this.state[j];
      this.state[j] = b1 * value - a1 * output + this.state[j + 1];
      this.state[j + 1] = b2 * value - a2 * output;
      value = output;
    }
    return value;
  }
}

function fft(real: Float64Array, imag: Float64Array, inverse: boolean): void {
  for (let i = 1, j = 0; i < FFT_SIZE; i++) {
    let bit = FFT_SIZE >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [real[i], real[j]] = [real[j], real[i]];
      [imag[i], imag[j]] = [imag[j], imag[i]];
    }
  }
  for (let span = 2; span <= FFT_SIZE; span *= 2) {
    const angle = (inverse ? 2 : -2) * Math.PI / span;
    const cosine = Math.cos(angle), sine = Math.sin(angle);
    const half = span / 2;
    for (let start = 0; start < FFT_SIZE; start += span) {
      let c = 1, s = 0;
      for (let i = start; i < start + half; i++) {
        const j = i + half;
        const r = c * real[j] - s * imag[j];
        const q = c * imag[j] + s * real[j];
        real[j] = real[i] - r;
        imag[j] = imag[i] - q;
        real[i] += r;
        imag[i] += q;
        [c, s] = [c * cosine - s * sine, s * cosine + c * sine];
      }
    }
  }
  if (inverse) for (let i = 0; i < FFT_SIZE; i++) real[i] /= FFT_SIZE;
}

/** App-v1 stationary noise reduction with a fixed, packet-independent delay. */
class StationaryDenoiser {
  private readonly window = Float64Array.from({ length: FFT_SIZE },
    (_, i) => Math.sqrt(0.5 - 0.5 * Math.cos(2 * Math.PI * i / FFT_SIZE)));
  private readonly frame = new Float64Array(FFT_SIZE);
  private readonly real = new Float64Array(FFT_SIZE);
  private readonly imag = new Float64Array(FFT_SIZE);
  private readonly overlap = new Float64Array(HOP);
  private readonly output = new Float64Array(HOP);
  private readonly lowBin = Math.ceil(100 * FFT_SIZE / FILTER_RATE);
  private readonly bins: number;
  private readonly psd: Float64Array;
  private readonly history: Float64Array;
  private frameIndex = 0;
  private offset = 0;

  constructor(highFrequency: number) {
    this.bins = Math.floor(highFrequency * FFT_SIZE / FILTER_RATE) - this.lowBin + 1;
    this.psd = new Float64Array(this.bins);
    this.history = new Float64Array(HISTORY_FRAMES * this.bins);
  }

  sample(value: number): number {
    // Emit the previous hop while collecting the next one. Together with
    // overlap-add, this gives exactly 512 samples of buffering at 16 kHz.
    const output = this.output[this.offset];
    this.frame[HOP + this.offset++] = value;
    if (this.offset === HOP) {
      this.renderHop();
      this.offset = 0;
    }
    return output;
  }

  private renderHop(): void {
    for (let i = 0; i < FFT_SIZE; i++) this.real[i] = this.frame[i] * this.window[i];
    this.imag.fill(0);
    fft(this.real, this.imag, false);
    const frames = Math.min(this.frameIndex + 1, HISTORY_FRAMES);
    const base = (this.frameIndex % HISTORY_FRAMES) * this.bins;
    for (let i = 0; i < this.bins; i++) {
      const bin = this.lowBin + i;
      const power = this.real[bin] ** 2 + this.imag[bin] ** 2;
      const smooth = this.frameIndex === 0 ? power : 0.8 * this.psd[i] + 0.2 * power;
      this.psd[i] = smooth;
      this.history[base + i] = smooth;
      if (frames <= 8) continue;
      let minimum = smooth;
      for (let j = 0; j < frames; j++) minimum = Math.min(minimum, this.history[j * this.bins + i]);
      const gain = Math.max(1 - 1.5 * 1.5 * minimum / (power + 1e-20), 0.3);
      this.real[bin] *= gain;
      this.imag[bin] *= gain;
      this.real[FFT_SIZE - bin] = this.real[bin];
      this.imag[FFT_SIZE - bin] = -this.imag[bin];
    }
    fft(this.real, this.imag, true);
    for (let i = 0; i < HOP; i++) {
      this.output[i] = this.overlap[i] + this.real[i] * this.window[i];
      this.overlap[i] = this.real[HOP + i] * this.window[HOP + i];
    }
    this.frame.copyWithin(0, HOP);
    this.frameIndex++;
  }
}

export function appAudioFilterVersion(mode: AnalysisMode, rate: number) {
  if (rate !== 4000 && rate !== 8000 && rate !== FILTER_RATE) return null;
  if (mode === "heart") return "heart-app-v1";
  if (mode === "lung") return "lung-app-v1";
  if (mode === "abdomen") return "abd-app-v1-mono";
  return null;
}

/** Processes presentation PCM only. Create a fresh filter after each stream break. */
export class AppAudioPreprocessor {
  readonly delaySamples: number;
  private readonly factor: number;
  private readonly bandPass: BandPass;
  private readonly denoiser: StationaryDenoiser | null;
  private previous: number | undefined;

  constructor(mode: AnalysisMode, sampleRate: number) {
    if (!appAudioFilterVersion(mode, sampleRate)) throw new Error("Unsupported presentation filter");
    this.factor = FILTER_RATE / sampleRate;
    this.bandPass = new BandPass({ heart: HEART_SOS, lung: LUNG_SOS, abdomen: ABDOMEN_SOS }[mode]);
    this.denoiser = mode === "heart" ? null : new StationaryDenoiser(mode === "lung" ? 2000 : 1500);
    this.delaySamples = this.denoiser ? FFT_SIZE / this.factor : 0;
  }

  process(samples: ArrayLike<number>): Int16Array {
    const output = new Int16Array(samples.length);
    for (let i = 0; i < samples.length; i++) {
      const current = samples[i] / 32768;
      const previous = this.previous ?? current;
      let filtered = 0;
      // Interpolate to 16 kHz, then retain the sample on the original PCM clock.
      for (let step = 1; step <= this.factor; step++) {
        const bandLimited = this.bandPass.sample(previous + (current - previous) * step / this.factor);
        filtered = this.denoiser ? this.denoiser.sample(bandLimited) : bandLimited;
      }
      this.previous = current;
      output[i] = Math.round(Math.max(-LIMIT, Math.min(LIMIT, filtered)) * 32768);
    }
    return output;
  }

  /** Flush and remove the fixed buffering delay from a complete replay. */
  static forReplay(mode: AnalysisMode, rate: number, samples: Int16Array): Int16Array {
    const filter = new AppAudioPreprocessor(mode, rate);
    const padded = new Int16Array(samples.length + filter.delaySamples);
    padded.set(samples);
    return filter.process(padded).subarray(filter.delaySamples);
  }
}
