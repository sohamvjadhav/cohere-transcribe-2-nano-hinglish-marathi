# Attribution and licence notices

This repository contains a fine-tune of Cohere Transcribe 2 Nano. Keep all of the notices below
when you redistribute the weights, the GGUF, or anything built from them.

## Base model

- **CohereLabs/cohere-transcribe-2.0-nano**, developed by Cohere and Cohere Labs.
  https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano
- Licence: Apache License 2.0. The model card states: "This model is governed by an Apache 2.0
  license."
- This repository is a modified version of those weights. Apache-2.0 section 4(b) requires a
  prominent notice that the files were changed: the weights here were fine-tuned on the data
  listed below, stored in bfloat16, and repackaged; the architecture is unchanged.
- Apache-2.0 section 6 does not grant trademark rights. This is an unofficial fine-tune and is
  not endorsed by Cohere or Cohere Labs.

## Datasets used for fine-tuning

| Dataset | What was used | Licence | Required attribution |
| --- | --- | --- | --- |
| `dianavdavidson/MUCS-Hinglish` | 10.0 h Hinglish audio + transcripts | CC-BY-4.0 as declared on the HF card | The card describes itself as a Transformers-compatible version of the MUCS 2021 Hinglish set, whose upstream distribution is OpenSLR SLR104. Attribute both the HF mirror and OpenSLR SLR104. |
| OpenSLR SLR104 (MUCS 2021) | upstream of the above | **CC BY-SA 4.0** (stated on https://www.openslr.org/104/) | Same as above. Note the ShareAlike element. |
| `google/fleurs` (`mr_in`) | 3.0 h Marathi audio + transcripts | CC-BY-4.0 | "All datasets are licensed under the Creative Commons license (CC-BY)." Cite Conneau et al., FLEURS, arXiv:2205.12446. |
| `ai4bharat/IndicVoices` (marathi, hindi) | 12.0 h Marathi + 5.0 h Hindi | CC-BY-4.0 (dataset is gated on Hugging Face) | Cite AI4Bharat, IndicVoices, arXiv:2403.01926. |

No audio or transcript material from any of these datasets is redistributed in this repository.
Only model weights are published.

## Suggested attribution block

Copy this into any downstream README or product page:

> Fine-tuned from Cohere Transcribe 2 Nano (Cohere Labs, Apache-2.0). Trained on MUCS 2021
> Hinglish (via the dianavdavidson/MUCS-Hinglish mirror; upstream OpenSLR SLR104, CC BY-SA 4.0),
> Google FLEURS Marathi (CC-BY-4.0) and AI4Bharat IndicVoices Marathi and Hindi (CC-BY-4.0).
> Not affiliated with or endorsed by Cohere.

## Licence of this repository

- Weights and model card: Apache-2.0, inherited from the base model.
- Code in this repository: Apache-2.0.
