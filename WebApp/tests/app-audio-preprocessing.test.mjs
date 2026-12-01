import assert from "node:assert/strict";
import test from "node:test";
import { AppAudioPreprocessor } from "../src/lib/auriscore/app-audio-preprocessing.ts";
import { pcmToWavFile } from "../src/lib/auriscore/heart-audio-source.ts";
import { recordingPresentation, recordingWaveform } from "../src/lib/auriscore/recording-waveform.ts";

const referenceSamples = Int16Array.from({ length: 16_000 * 6 }, (_, i) =>
  (i * 379) % 16001 - 8000 + (i * 97) % 4001 - 2000);

// Synthetic reference values from the supplied Python implementations at 16 kHz.
// A zero reference isolates the mono Abdomen stages in the reference test only.
const indices = [19, 122, 256, 1023, 2123, 3456, 8001, 19017, 43751, 80031, 93655];
const expected = {
  heart: [-5763, 4168, 5278, 2419, -2335, 2749, -4536, -4222, -1377, -3262, -3189],
  lung: [3818, 4542, -2661, -4861, -1289, 1838, 751, 373, -851, 483, -577],
  abdomen: [3208, 4659, -1242, -8443, -1186, 2125, 660, 91, -712, 547, -201],
};

for (const mode of Object.keys(expected)) {
  test(`${mode} presentation matches the aligned 16 kHz reference`, () => {
    const actual = AppAudioPreprocessor.forReplay(mode, 16_000, referenceSamples);
    assert.deepEqual(indices.map(i => actual[i]), expected[mode]);
  });

  test(`${mode} 8 kHz processing preserves length and is independent of packet boundaries`, () => {
    const samples = referenceSamples.slice(0, 15_917);
    const original = samples.slice();
    const whole = new AppAudioPreprocessor(mode, 8000).process(samples);
    const streaming = new AppAudioPreprocessor(mode, 8000);
    const joined = new Int16Array(samples.length);
    for (let start = 0; start < samples.length; start += 400)
      joined.set(streaming.process(samples.subarray(start, start + 400)), start);
    assert.deepEqual(joined, whole);
    assert.deepEqual(samples, original);
    assert.notDeepEqual(joined, original);
    assert.ok(joined.every(value => Math.abs(value) <= Math.round(0.99 * 32768)));
    assert.ok(joined.subarray(0, streaming.delaySamples).every(value => value === 0));
    const replay = AppAudioPreprocessor.forReplay(mode, 8000, samples);
    assert.equal(replay.length, samples.length);
    assert.deepEqual(replay.subarray(0, samples.length - streaming.delaySamples), joined.subarray(streaming.delaySamples));
    assert.ok(new AppAudioPreprocessor(mode, 8000).process(new Int16Array(2400)).every(value => value === 0));
  });
}

test("filtered replay preserves the original WAV bytes, duration, and sample rate", async () => {
  const waveform = referenceSamples.slice(0, 4000);
  const wav = await pcmToWavFile({ waveform, sampleRate: 4000 }).arrayBuffer();
  const original = wav.slice(0);
  const replay = recordingPresentation(wav, "abdomen");
  assert.equal(replay.version, "abd-app-v1-mono");
  assert.notDeepEqual(replay.buffer, original);
  assert.deepEqual(wav, original);
  assert.equal(recordingWaveform(replay.buffer).duration, 1);
  assert.equal(recordingWaveform(replay.buffer).nyquist, 2000);
  const legacy = await pcmToWavFile({ waveform, sampleRate: 44100 }).arrayBuffer();
  assert.deepEqual(recordingPresentation(legacy, "heart"), { buffer: legacy, version: null });
});
