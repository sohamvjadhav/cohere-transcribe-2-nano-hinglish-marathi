# cohere-transcribe-2-nano-hinglish-marathi

A fine-tune of [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
for romanised Hinglish and Marathi speech, plus the tooling that turned it into a Q8_0 GGUF that
runs in transcribe.cpp, CrispASR and Hex.

Weights and model card: **https://huggingface.co/sohamvjadhav/cohere-transcribe-2-nano-hinglish-marathi**

## Results

Held-out clips from the fine-tuning mix, greedy decode:

| Test set | n | Base WER | Fine-tuned WER | Fine-tuned CER |
| --- | --- | --- | --- | --- |
| MUCS-Hinglish | 85 | 65.5% | 23.5% | 15.0% |
| IndicVoices Marathi | 78 | 101.6% | 43.7% | 14.5% |
| IndicVoices Hindi | 28 | 94.7% | 56.5% | 42.0% |

Small samples from the same corpora as training. See `samples.md` for full transcripts with
references.

## What is here

```
README.md                  this file
ATTRIBUTION.md             licence notices and required attribution
samples.md                 three transcripts with references
MODEL_CARD.md              the model card, mirrored from the Hugging Face repo
convert_to_gguf.py         wrapper around transcribe.cpp's converter (see its docstring)
build_gguf_kaggle_cell.py  the Kaggle cell that builds and quantises the GGUF end to end
upload_to_hf_kaggle_cell.py the Kaggle cell that uploads the checkpoint and GGUF to Hugging Face
```

Training ran in a Kaggle notebook on a free GPU: the fine-tune used 30 hours of audio (MUCS 2021
Hinglish 10 h, FLEURS Marathi 3 h, IndicVoices Marathi 12 h and Hindi 5 h), romanised targets, the
decoder plus the last 2 encoder layers trainable, 4 epochs at 3e-5.

## The GGUF

`hex-nano-Q8_0.gguf`, 527,798,400 bytes, sha256
`96c00c12270eed69d94adbb8c0a1b1c5adc4b01e0db04c01265ac2c2181c311c`, lives in the Hugging Face
model repo under `gguf/`:

https://huggingface.co/sohamvjadhav/cohere-transcribe-2-nano-hinglish-marathi/tree/main/gguf

It is not committed here. GitHub blocks files over 100 MB, and Git LFS would burn the free 1 GB
monthly bandwidth on the first few downloads. The model repo is the download location.

Header fields, as the file declares them:

- `general.architecture` = `cohere_v2`
- `stt.variant` = `cohere-transcribe-2.0-nano`
- `general.languages` = the base model's 14 language codes
- tensors: F32 (580) and Q8_0 (335), nothing else

Run it:

```bash
transcribe-cli -m hex-nano-Q8_0.gguf -l en --timestamps none clip.wav
```

`-l en` is correct for both languages: the base model has no Hindi or Marathi prompt token, and
the fine-tune trained through the English slot.

## Reproducing the conversion

```bash
git clone https://github.com/handy-computer/transcribe.cpp
cd transcribe.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DTRANSCRIBE_BUILD_TOOLS=ON
cmake --build build -j4
pip install gguf "git+https://github.com/huggingface/transformers.git"

python /path/to/convert_to_gguf.py /path/to/checkpoint_dir /tmp/hex-nano-BF16.gguf \
    CohereLabs/cohere-transcribe-2.0-nano

build/bin/transcribe-quantize /tmp/hex-nano-BF16.gguf /tmp/hex-nano-Q8_0.gguf --quant Q8_0
```

Two things bite here, both handled by `convert_to_gguf.py` and worth knowing if you write your own:

1. The checkpoint must be bfloat16. `save_pretrained` on a float32 model stores float32, and the
   converter rejects it with `source dtype torch.float32, expected bfloat16`.
2. The converter expects four module constants that released Transformers does not expose, and it
   needs `chat_template.jinja` in the checkpoint directory or `apply_transcription_request` fails.

## Licence

Apache-2.0, inherited from the base model. Not affiliated with or endorsed by Cohere. See
`ATTRIBUTION.md` before redistributing.
