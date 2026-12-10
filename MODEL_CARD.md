---
license: apache-2.0
base_model: CohereLabs/cohere-transcribe-2.0-nano
library_name: transformers
pipeline_tag: automatic-speech-recognition
language:
  - hi
  - mr
  - en
datasets:
  - dianavdavidson/MUCS-Hinglish
  - google/fleurs
  - ai4bharat/IndicVoices
tags:
  - automatic-speech-recognition
  - hinglish
  - marathi
  - romanized-transcripts
  - cohere-transcribe-2
---

# Cohere Transcribe 2 Nano, fine-tuned for romanised Hinglish and Marathi

Unofficial fine-tune of [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).
Not affiliated with, endorsed by, or supported by Cohere or Cohere Labs. The base model is
Apache-2.0; this derivative is released under the same licence.

It transcribes Hindi-English code-switched speech and Marathi speech and writes the transcript in
Latin script (casual romanisation, no punctuation), which is how the fine-tuning targets were
written.

## What it does

- Input: 16 kHz mono audio, any length (the base model chunks long audio internally).
- Output: one romanised transcript per clip, lowercase, no punctuation, numbers as words.
- Language slot: `language="en"`. The base model has no `hi` or `mr` prompt token; the fine-tune
  was trained through the `en` slot, so you must use `en` for both languages.
- Transcript mode: `verbatim` (default) matches training.

## What it does not do

- It does not output Devanagari. It does not add punctuation or casing.
- It is not a translator; code-switched English words stay as spoken.
- It was trained on 30 hours of audio and is tuned for these two languages. It is not a general
  multilingual model any more; expect the base model's 14-language behaviour to have degraded.
- No speaker diarisation.

## Training data

30 hours total, all romanised before training:

| Source | Language | Hours | Clips | Licence |
| --- | --- | --- | --- | --- |
| `dianavdavidson/MUCS-Hinglish` (MUCS 2021, OpenSLR SLR104) | Hinglish | 10.0 | 5,411 | card says CC-BY-4.0; upstream SLR104 is CC BY-SA 4.0 |
| `google/fleurs` `mr_in` | Marathi | 3.0 | 825 | CC-BY-4.0 |
| `ai4bharat/IndicVoices` marathi | Marathi | 12.0 | 5,398 | CC-BY-4.0 (gated) |
| `ai4bharat/IndicVoices` hindi | Hindi | 5.0 | 2,651 | CC-BY-4.0 (gated) |

No audio or transcripts from these datasets are redistributed here. Only the fine-tuned weights
are published. See `ATTRIBUTION.md` for the required notices and citations.

## Training setup

- Base: `CohereLabs/cohere-transcribe-2.0-nano`, loaded in float32.
- Frozen: encoder except the last 2 layers; decoder fully trainable.
- Targets: `en` prompt plus romanised text, byte-level, 3% held out as a test split.
- 4 epochs, batch 4 with 8-step gradient accumulation, AdamW at 3e-5 with cosine decay, fp16 autocast.
- Hardware: one free Kaggle GPU. Training script and conversion tooling: see the GitHub repo.

## Evaluation

Held-out clips from the 3% test split of the same mix, greedy decode, no external LM. WER and CER
computed on the raw romanised strings.

| Test set | n | Base WER | Fine-tuned WER | Fine-tuned CER |
| --- | --- | --- | --- | --- |
| MUCS-Hinglish | 85 | 65.5% | 23.5% | 15.0% |
| IndicVoices Marathi | 78 | 101.6% | 43.7% | 14.5% |
| IndicVoices Hindi | 28 | 94.7% | 56.5% | 42.0% |

These are small samples (28 to 85 clips) from the same corpora as training, so treat them as a
sanity check, not a benchmark. Marathi and Hindi conversational WER is still high.

## Usage

```python
import numpy as np, soundfile as sf
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

repo = "sohamvjadhav/cohere-transcribe-2-nano-hinglish-marathi"
proc = AutoProcessor.from_pretrained(repo)
model = AutoModelForSpeechSeq2Seq.from_pretrained(repo)

audio, sr = sf.read("clip.wav", dtype="float32")   # 16 kHz mono
assert sr == 16000
inputs = proc.apply_transcription_request(audio, language="en")
out = model.generate(**inputs, max_new_tokens=200)
print(proc.decode(out, skip_special_tokens=True))
```

### GGUF (transcribe.cpp, CrispASR, Hex)

A Q8_0 GGUF built with transcribe.cpp's own converter lives in this repo under `gguf/`:

- `hex-nano-Q8_0.gguf`, 527,798,400 bytes, sha256 `96c00c12270eed69d94adbb8c0a1b1c5adc4b01e0db04c01265ac2c2181c311c`
- header: `general.architecture cohere_v2`, `stt.variant cohere-transcribe-2.0-nano`,
  `general.languages` the base model's 14 codes, tensors F32 + Q8_0 only.

```bash
transcribe-cli -m hex-nano-Q8_0.gguf -l en --timestamps none clip.wav
```

## Limitations

- Trained on technical-lecture Hinglish and read Marathi; other registers and accents are untested.
- Romanisation is not standardised. It follows the training targets, which use a casual spelling
  with `v` for `w`, single vowels, no aspiration distinctions in places.
- Small evaluation samples, single seed, no ablation against the base model beyond the table above.
- Inherits the base model's failure modes, including on music, heavy noise and overlapping speech.

## Licence and attribution

Apache-2.0, the same as the base model. You must keep the Apache-2.0 licence text, keep the
attribution notices for Cohere and Cohere Labs, and state that the weights were modified by
fine-tuning. Do not imply Cohere endorsement. See `ATTRIBUTION.md`.

## Citation

Cite the base model and every dataset used. The base model's BibTeX entry is on
[its model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), under Citation;
copy it verbatim rather than retyping the author list.

FLEURS: Conneau et al., *FLEURS: Few-shot Learning Evaluation of Universal Representations of
Speech*, arXiv:2205.12446. IndicVoices: arXiv:2403.01926. MUCS 2021: OpenSLR SLR104.
