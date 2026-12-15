# backend/ — multimodal screening pipeline

Liveness gate → language ID → acoustic path + transcript path → fusion.

A styled, interactive version of the diagram below (with the same file reference) is published at:
https://claude.ai/code/artifact/e2175f90-05b5-40b5-b662-0a910665ebff

> **Scope note:** this is a screening/referral aid, not a diagnostic device. Every disorder score carries a confidence value and an abstain option; bipolar-state and PTSD-hyperarousal are adjunct/state signals that require repeated sampling, never a single-session diagnostic claim. Crisis detection and escalation are **not implemented** — see `models/semantic/pipeline.py`. Their absence means "not checked," never "clear."

## Data flow

```mermaid
flowchart TD
    AUD(["Audio input"]) --> PRE["models/common/audio_quality.py
preprocess + quality gate"]
    PRE -- fail --> ABST(["abstain:
insufficient signal"])
    PRE -- pass --> LIVE["models/common/liveness_gate.py
anti-spoof (Spectra-AASIST3)"]
    LIVE -- spoofed --> STOPN(["stop:
not suitable for analysis"])
    LIVE -- bonafide --> LID["models/common/language_id.py
Whisper audio language ID"]

    LID --> NSP
    LID --> SEP

    subgraph NS["models/non_semantic/  —  acoustic path"]
      NSP["pipeline.py
orchestrator"] --> FEAT["acoustic_features.py
eGeMAPS v02 + pause timing"]
      FEAT --> KIN["kintsugi_backbone.py
Kintsugi DAM"]
      FEAT --> BASE["baseline_store.py
per-user rolling z-scores"]
      KIN --> DH["disorder_heads.py"]
      BASE --> DH
      DH --> DEPR["depression / anxiety"]
      DH --> BIP["bipolar / PTSD (adjunct)"]
      FEAT --> EMB["embedding_backbones.py
emotion2vec + TRILLsson"]
      EMB --> BIO["biomarker_heads.py
emotion / vocal bursts / prosody"]
    end

    subgraph SM["models/semantic/  —  transcript path"]
      SEP["pipeline.py
orchestrator"] --> ASRN["asr.py
Whisper transcription"]
      ASRN --> LREF["language_refine.py
IndicLID refinement"]
      LREF --> SENT["transcript_sentiment.py
multilingual sentiment"]
    end

    DEPR --> FUSE
    BIP --> FUSE
    BIO --> FUSE
    SENT --> FUSE["models/fusion/fusion.py
acoustic-primary + sentiment boost"]
    FUSE --> REPORT(["FusedReport"])

    classDef common fill:#3d4864,stroke:#252c40,color:#fff;
    classDef ns fill:#5a3fc0,stroke:#3d2a86,color:#fff;
    classDef sem fill:#0b6f66,stroke:#074a44,color:#fff;
    classDef fus fill:#8a5c06,stroke:#5f3f04,color:#fff;
    classDef danger fill:#921f39,stroke:#671327,color:#fff;
    classDef terminus fill:#eef0f2,stroke:#8b98b8,color:#14161c,stroke-width:2px;

    class PRE,LIVE,LID common;
    class NSP,FEAT,KIN,BASE,DH,DEPR,BIP,EMB,BIO ns;
    class SEP,ASRN,LREF,SENT sem;
    class FUSE fus;
    class ABST,STOPN danger;
    class AUD,REPORT terminus;
```

**Legend:** 🔵 slate = `models/common/` shared stages · 🟣 violet = `models/non_semantic/` acoustic path · 🟢 teal = `models/semantic/` transcript path · 🟠 amber = `models/fusion/` · 🔴 red = halt/abstain paths.

## Shared foundation

Imported throughout; no flow edge of their own.

| File | Purpose |
|---|---|
| `models/common/config.py` | Every threshold and optional component as one dataclass tree (ingest, liveness, language ID, embeddings, fusion weights) — swapping a model or licensing decision is a one-line change here, not code surgery. |
| `models/common/schemas.py` | Every typed object passed between stages — quality reports, scores, embeddings, the final `FusedReport`. Nothing crosses a stage boundary as a bare dict. |
| `models/common/abstain_gate.py` | The one place "insufficient signal" gets decided — a failed quality gate or low confidence turns into the same abstain shape everywhere, instead of four heads each rolling their own. |
| `models/common/hf_custom_module.py` | Downloads a Hugging Face repo snapshot and imports its bespoke Python module by file path. Kintsugi DAM and the liveness gate both ship custom code instead of a standard model class, so they share this loader. |

## `models/common/` — preprocessing, safety gates, shared types

| File | Role | Purpose |
|---|---|---|
| `audio_quality.py` | gate | Resamples to mono 16kHz, runs VAD, estimates SNR and clipping, and checks the clip is actually speech (not music/song) before anything downstream sees it. |
| `liveness_gate.py` | gate | Anti-spoof check via Spectra-AASIST3 (Apache-2.0, verified against its real source after a deprecated/non-commercial candidate was ruled out). Fail-closed: audio it can't verify is never scored. |
| `language_id.py` | detector | Whisper's built-in audio-level language classifier. Shares one loaded Whisper model with `models/semantic/asr.py` rather than loading it twice. |

## `models/non_semantic/` — the acoustic path (diagram 3a)

| File | Role | Purpose |
|---|---|---|
| `pipeline.py` | orchestrator | Runs this whole path in order and assembles the result: features → Kintsugi + baseline heads → embeddings → biomarkers. |
| `acoustic_features.py` | extractor | eGeMAPS v02 via openSMILE (88 features), plus pause count/duration and response-latency stats derived from the VAD mask that eGeMAPS itself doesn't provide. |
| `kintsugi_backbone.py` | backbone | Wraps the open-sourced Kintsugi Health DAM model for single-session depression/anxiety scoring — valid for a single sitting, unlike the two heads below. |
| `baseline_store.py` | state | Per-user rolling mean/variance (Welford's algorithm) over a small set of acoustic features. Exists solely so bipolar/PTSD scoring can compare a session against a person's own history. |
| `disorder_heads.py` | heads | Produces all four `DisorderScore`s. Depression/anxiety come from Kintsugi; bipolar-state/PTSD-hyperarousal are a baseline-deviation heuristic that abstains until 3+ prior sessions exist. |
| `embedding_backbones.py` | backbone | Runs emotion2vec and TRILLsson side by side on the same clip, so the two can be compared before committing to one as the biomarker backbone. |
| `biomarker_heads.py` | heads | Emotion (real — emotion2vec's native classifier), vocal bursts (an honest stub: no pretrained detector exists yet), and prosody (a summary of features already computed, not a new model). |

## `models/semantic/` — the transcript path (diagram 3b, minus crisis-check)

| File | Role | Purpose |
|---|---|---|
| `pipeline.py` | orchestrator | ASR → language refinement → sentiment. Crisis detection has no field here at all — its absence means "not checked," never "clear." |
| `asr.py` | extractor | Transcribes with Whisper using the tag from `models/common/language_id.py`, or lets Whisper auto-detect per segment if that confidence was too low. |
| `language_refine.py` | detector | Re-checks language & script with IndicLID — a text classifier, which is exactly why this runs on the transcript rather than at the audio-level ID stage. |
| `transcript_sentiment.py` | extractor | Coarse positive/neutral/negative tone on the transcript via a multilingual model that includes Hindi — general valence only, not a mental-health-specific signal. |

## `models/fusion/` — where the two paths meet

| File | Role | Purpose |
|---|---|---|
| `fusion.py` | combiner | Acoustic score is primary; sentiment can only nudge it upward, never down. Quantized severity buckets (Kintsugi's default mode) get a note instead of a fabricated numeric blend. |

## `models/` — top-level entry point

| File | Role | Purpose |
|---|---|---|
| `models/pipeline.py` | entry point | `run_pipeline()` — the function everything above exists to support. Preprocess → liveness → language ID → both paths → fuse → return one `FusedReport`. |

Each package also has an `__init__.py` that only re-exports its entry point — omitted above, no logic to describe.

## Setup

See `requirements.txt`. Two dependencies need manual setup beyond `pip install`:

- **openSMILE** — the open-source build is licensed for private/research/educational use only. A commercial license from audEERING (info@audeering.com) is required before any commercial launch.
- **IndicLID** (`models/semantic/language_refine.py`) — not pip-installable. Clone [AI4Bharat/IndicLID](https://github.com/AI4Bharat/IndicLID), follow its README to fetch model weights, and put it on `PYTHONPATH`.
