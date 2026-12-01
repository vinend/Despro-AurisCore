# ARCHITECTURE.md

The WebApp has a presentation-only PCM path for live listening, live waveform
and recorded playback. Heart uses `heart-app-v1`, Lung uses `lung-app-v1`, and
Abdomen uses `abd-app-v1-mono`. Recording, signal quality, model inference and
private storage receive the original PCM or WAV through their existing paths.

Cloud device controls now use the existing account boundary: a verified Supabase
session and server-provisioned assignment replace manual operator-code entry.
The browser checks /api/device-access before opening the cloud socket and obtains
fresh account credentials on every reconnect. The gateway validates account
access before Redis lease acquisition and every 30 seconds while connected.
Account switches disconnect the prior account's stream. ESP32 authentication,
PCM, inference model selection and storage ownership remain unchanged.

The root account-entry screen mounts the examination workspace after session
restoration or an explicit guest choice. `/settings` hosts profile/email
management separately from device capture. Storage ownership rules are unchanged.

Account persistence uses the dedicated AurisCore Supabase project in Singapore.
Supabase Auth owns credentials and verified email. PostgreSQL owns profiles and
immutable session metadata/results, and a private Storage bucket owns WAV bytes.
Browser requests carry the individual Auth session. RLS checks ownership for
every profile, session and object. An IndexedDB outbox retains pending uploads
until the database marks them ready. The inference service receives audio for
analysis through the existing operator-authorized API.

The optional Vercel engineering path uses separate ESP32 and browser WSS
connections to Next.js Functions. Redis Pub/Sub joins connections across
Function instances. The browser assembles the existing analysis windows and
the Next.js API forwards authorized requests to a Python Function running the
shared analysis service. The LAN gateway and retained Python worker remain
available for offline engineering use. See [the runbook](hosting/vercel/README.md).

2026-11-16 update: the new S3 passes the isolated Wi-Fi/gateway test with default
brownout protection. Historical reset failures below describe earlier boards/tests.
The main workspace remains the user-facing application. Wi-Fi configuration runs
temporarily on a password-protected device AP, without an installed phone app.
It is separate from analysis and leaves model/result/audio contracts unchanged.
Physical microphone and phone acceptance are distinct from software/link checks.

Dual-path networking (2026-11-14): router Wi-Fi and phone-hotspot/cellular are both
supported by one configurable Wi-Fi client, not mutually exclusive firmware builds.
Saved profiles have a priority and per-network gateway address. Association failure
rotates profiles; no model, DSP or transport contract changes between networks.
This does not provide a direct cellular modem or native BLE phone relay. Radio
startup remains blocked by observed brownout/POWERON resets on this board.
Electrical and SDK causes remain unresolved. A separate BLE initialization test
also resets, including a control built with Arduino 2.0.14 / ESP-IDF 4.4.6.

Local Wi-Fi acquisition prototype (2026-11-14): a separate Arduino sketch under
`Firmware/wifi-capture` connects real dual-slot I2S capture to the existing gateway
v2 interface. Only organ-slot audio is published; ANC and ECG forwarding are not
implemented by this prototype. SSID/password/gateway host are provisioned locally
and retained on-device, never bound to a particular campus network. USB-v4 remains
the rollback path. No cloud endpoint or BLE/native-phone implementation is activated.

## 1. Architecture authority

Product requirements come from `PRD.md`. This document defines **how the current architecture satisfies those requirements**.

If implementation is incomplete relative to the PRD, record an implementation gap. Do not silently redefine the product around current code.

Accepted cross-module architecture decisions belong in `DECISIONS.md`.

---

## 2. System overview

AurisCore uses a distributed cyber-physical architecture.

```text
+----------------------+
| Physical Stethoscope |
| ESP32-S3             |
+----------+-----------+
           |
           | BLE audio / metadata
           v
+----------------------+
| Mobile Application   |
| Flutter / Dart       |
+----------+-----------+
           |
           +----------------------------+
           |                            |
           v                            v
+---------------------------+   +----------------------+
| Local Analysis Layer      |   | Backend / Storage    |
| quality + DSP + local AI  |   | optional sync        |
+-------------+-------------+   +----------------------+
              |
              v
+---------------------------+
| CDS / Visualization /     |
| Session / Report UI       |
+---------------------------+
```

Optional real-time remote path:

```text
Mobile
  |
  | WebRTC P2P
  v
Remote clinician/browser client
```

Core examination analysis must remain offline-capable.

---

## 3. Architecture principles

### 3.1 Offline-first analysis

Core organ analysis must not require backend connectivity.

### 3.2 Clear separation of concerns

Keep these concerns separable:

- acquisition;
- signal-quality validation;
- preprocessing;
- DSP/event analysis;
- AI inference;
- result aggregation;
- visualization;
- storage;
- remote streaming.

### 3.3 Replaceable audio sources

The analysis layer should accept audio independent of whether it originated from:

- BLE;
- WAV/file simulator;
- mobile recording/session cache.

The current WebApp development adapter uses `PcgCaptureBuffer` as a common
PCM-to-`AnalysisReadyAudio` boundary. File WAV input and captured mock/WebSocket
PCM now enter the shared `OrganAnalysisService` through a WAV upload. A
`BleAudioSource` adapter accepts an injected firmware transport and decoder;
physical BLE discovery/packet decoding remains pending confirmed firmware
UUIDs and byte layout. The analysis result schema is unchanged.

### 3.4 Versioned analysis

Version independently where practical:

- result schema;
- preprocessing;
- DSP algorithm configuration;
- AI model;
- threshold/calibration;
- mobile integration contract.

### 3.5 Research/production separation

`AnalysisService` provides the shared recorded-audio quality/routing boundary.
Organ backends are explicitly registered, versioned, loaded lazily once per
service instance and called under a per-backend lock. A persistent JSON-lines
worker retains those instances across recordings. Heart DSP is the default;
model-backed Heart and Abdomen adapters now accept explicitly selected, verified
deployment packages. Saved research candidates do not activate inference.

`AI-Pipeline/src/auriscore/model_audit.py` audits standalone CNN artifacts and
creates immutable engineering candidate packages outside experiment directories.
It preserves source metadata while exposing a normalized Heart/Abdomen contract.
Structural validity and synthetic runtime success do not authorize deployment.

Experiment directories and research scripts are not production APIs.

The mobile path consumes a frozen/versioned analysis package or service boundary, not arbitrary files from the latest experiment directory.

---

## 4. Heart architecture — required three-branch design

The Heart product architecture is:

```text
                         HEART AUDIO
                              |
                    SignalQualityGate
                              |
                     HeartPreprocessor
                              |
              +---------------+---------------+
              |               |               |
              v               v               v
      HeartRhythmDSP   CardiacEventDSP    MurmurInference
              |               |               |
          BPM / beat       S1 / S2        probability
          intervals        systole /       threshold
              |            diastole       Present/Absent
              v               |
      rhythm category      S3 / S4
              |               |
              +---------------+---------------+
                              |
                              v
                    HeartResultAggregator
                              |
                              v
                    Unified Heart Result
```

**The Murmur CNN is one branch, not the entire Heart system.**

### 4.1 Branch A — Heart Rhythm DSP

Responsibilities:

- consume Heart audio and/or S1 event timing;
- compute beat intervals;
- compute BPM;
- produce report-aligned prototype rhythm category;
- expose algorithm/config version.

### 4.2 Branch B — Cardiac Event DSP

Responsibilities:

- identify S1/S2 events;
- derive systolic/diastolic regions;
- identify S3/S4 candidates using configured report-derived logic;
- emit event timestamps for visualization;
- expose algorithm/config version.

### 4.3 Branch C — Murmur AI

Responsibilities:

- consume the configured murmur preprocessing representation;
- produce murmur probability/score;
- apply a versioned threshold;
- return `present|absent` screening output;
- expose model/preprocessing/threshold versions.

Current trained target remains Murmur Absent vs Present. It is not a disease classifier.

### 4.4 Heart result aggregation

The aggregator combines the three branches into one versioned Heart result without hiding branch-level provenance.

The UI should not need to know TensorFlow/Keras internals or DSP implementation details.

For the current WebApp file demo, the browser sends a selected WAV to a
Next.js route handler. That handler invokes the existing CPU-only Python Heart
DSP CLI with WAV bytes on stdin and returns `heart-analysis-v1`. The browser
validates the versioned JSON and renders it through a `HeartAnalysisService`
interface. This development bridge does not replace the eventual offline
mobile analysis service or its device audio adapter.

The current Python prototype implements the CPU-only quality gate, Rhythm DSP,
Cardiac Event DSP, and result assembly in `AI-Pipeline/src/auriscore/heart_dsp.py`
and `heart_result.py`. The DSP uses a separate 20–150 Hz path and does not
change Murmur AI preprocessing. `analyze_heart(audio, sample_rate, murmur=...)`
accepts an optional frozen Murmur result through a small adapter; an unavailable
Murmur branch remains explicit. This is a research/integration boundary, not yet
the mobile `HeartAnalysisService`. Synthetic engineering tests do not establish
event-detection accuracy on labeled recordings.

---

## 5. Organ-level architecture

Do not force Heart, Lung, and Abdomen into one universal classifier merely for convenience.

```text
Auscultation mode router
        |
        +--> HeartAnalysisService
        |       +--> Rhythm DSP
        |       +--> Cardiac Event DSP
        |       +--> Murmur AI
        |
        +--> LungAnalysisService
        |
        +--> AbdomenAnalysisService
```

Lung and Abdomen may use different combinations of DSP and AI depending on the validated design.

---

## 6. Mobile architecture

Suggested feature structure:

```text
lib/
  core/
    ble/
    audio/
    storage/
    networking/
    models/
  features/
    device/
    dashboard/
    auscultation/
    analysis/
    patients/
    reports/
    telehealth/
```

Recommended service boundaries:

```text
AudioInputService
SignalQualityService
HeartAnalysisService
LungAnalysisService
AbdomenAnalysisService
SessionRepository
DeviceRepository
TelehealthService
```

The UI consumes typed, versioned results.

---

## 7. Research experiment architecture

Each completed Heart AI experiment writes to a unique immutable directory:

```text
AI-Pipeline/results/EXP-HNNN-name/
```

Machine-readable JSON/CSV and saved models are sources of truth. PNG figures are derived artifacts.

Long-running managed training may use request/status/history/checkpoint artifacts. Research queues must remain independent from the mobile inference path.

External validation and sealed test access follow `AI_PIPELINE.md` and `AGENTS.md`.

---

## 8. Backend architecture

Recommended logical responsibilities:

```text
API
Authentication integration
Session Service
Patient Metadata Service
Recording Metadata Service
Analysis Result Service
Report Service
Telehealth Signaling
```

Storage concept:

```text
structured metadata -> selected database
large audio object   -> file/object storage when required
live media           -> WebRTC path, not database persistence
```

Backend availability must not be required for local Heart/Lung/Abdomen analysis.

---

## 9. Security and privacy boundaries

Sensitive data must not be:

- unnecessarily logged in plain text;
- committed to Git;
- embedded in fixtures using real identities;
- sent to cloud services without an explicit approved design.

Use anonymized/generated development data.

Project-report references to encryption, standards, or compliance are design targets unless implementation and verification establish otherwise.

---

## 10. Source-of-truth order

When documents/code disagree:

1. `PRD.md` for required product behavior;
2. accepted `DECISIONS.md` entries for architecture choices;
3. this document for component structure;
4. `INTEGRATION.md` for interface details;
5. subsystem documentation;
6. current implementation state.

If implementation intentionally deviates from product requirements, resolve it explicitly through PRD/ADR updates rather than silently accepting the drift.

## Heart inference extension (step 3)

The existing Python Heart backend now supports verified final Murmur packages through
HeartInferenceBackend. Rhythm and cardiac-event DSP remain independent branches.
The existing Next.js WAV bridge can enable this adapter via AURISCORE_HEART_PACKAGE;
no separate HTTP service is introduced. See AI-Pipeline/docs/heart_inference.md.

## Abdomen inference extension (phase 4)

AbdomenInferenceBackend runs frozen window-level bowel activity on the existing
AnalysisService. One worker can retain both Heart and Abdomen models. Results use
abdomen-analysis-v1 inside organ-analysis-v1. Window activity remains separate
from bowel-event DSP, rate/variability and pattern categorization. The existing
WebApp Abdomen client/HTTP wiring is implemented in phase 5. See
AI-Pipeline/docs/abdomen_inference.md for the eligibility and output contracts.

## Existing app integration (phase 5)

The main WebApp recording flow now captures PCM and calls real analysis instead
of fake classification. Heart and Abdomen share upload, playback and bounded
in-memory analysis history. A retained Python JSONL worker per Node process is
shared across existing/new endpoints; model instances survive individual HTTP
requests. Browser execution still requires the local Python backend and does not
establish native mobile offline inference. See WebApp/docs/organ-analysis.md.

## Current Wi-Fi device integration (2026-10-10)

The earlier BLE/mobile overview is an eventual target, not the current web
transport. The selected prototype uses ESP32 Wi-Fi publisher -> device-gateway
mini-service -> browser PCM dispatcher -> waveform/listening/recording. Completed
WAV recordings reuse /api/analysis and the retained Python service. No audio
database/media service is introduced. Gateway handles pairing, readiness, commands,
stream continuity and bounded connections; browser listening resampling is
separate from original PCM recording. Physical acquisition/firmware validation
remain pending. See DEVICE_STREAMING_PROTOCOL.md and WebApp/docs/device-streaming.md.

## Lung implementation state

Lung reuses AnalysisService and the retained Python worker. Separate Lung modules
handle offline data, fitting, evaluation and packages. AURISCORE_LUNG_PACKAGE
registers an approved package; none is active yet. The WebApp records/uploads WAV
and validates lung-analysis-v1, showing phases/events and nullable respiratory
measurements. Transport remains organ-independent; native mobile remains pending.

Lung research localization uses a shared versioned frame decoder in
`lung_temporal.py`, separate from experiment loading/evaluation in
`lung_localization.py`. Existing live packages select their decoder from frozen
evaluation evidence. Research WAV commands never register a backend or change
eligibility. See AI-Pipeline/docs/lung_localization.md.

## Continuous inference preview

Validated WebSocket packets feed a bounded browser PCM ring when the operator
enables **Prediksi langsung**. A window is offered roughly every second after
warm-up, with at most one in-flight request per browser hook. The binary PCM
endpoint calls the retained Python worker's existing PCM path, preserving
package checks, preprocessing, tensor geometry and thresholds. Gaps, stalls
and organ changes invalidate old results. Preview results are not saved in
recorded-session history.

Device workspace update (2026-11-14): the public main screen uses only the
physical gateway adapter, initially disconnected until pairing is submitted.
Simulator adapters remain isolated development/test tools. The LAN launcher
passes its selected IP to Next's development-origin allowlist. This does not
change the signal-processing, model, native mobile or result-schema boundaries.

Client diagnostics keep the rolling PCM level/saturation meter separate from
backend quality decisions. Gateway RTT uses authenticated application echoes
on the existing control channel; inference timing retains the existing live
request timer. Neither is presented as full sensor-to-result latency.


The organ result views share EvidenceTimeline for explicit absolute start/end
times. Heart exports pre-aggregation CNN window scores through its existing
backend. Abdomen uses existing classifier activity windows, and Lung keeps its
frame interval decoder. Each timeline describes its temporal evidence and
unavailable/empty state. Research model activation remains a separate decision.

## Local Lung research release integration

The engineering launcher can now select the tracked three-class L030
checkpoint. Its retained Python backend pools complete clips and leaves
respiratory measurements unavailable. Hosting includes the three L030 runtime
assets in the image and keeps Heart and Abdomen in the private model mount.

The optional engineering backend supports a hash-bound Lung release using the
same source config, normalization and saved thresholds. It reuses the research
frame decoder for exploratory intervals and retains partial respiratory states.
It does not create a final deployment package or modify weights. The main UI
now uses only device streaming/capture, while file endpoints remain available
for engineering verification.
