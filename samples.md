# Sample transcripts

Generated with transcribe.cpp's `transcribe-cli` on the Q8_0 GGUF
(`transcribe-cli -m hex-nano-Q8_0.gguf -l en --timestamps none clip.wav`), about 5x realtime on
the CPU of a free Kaggle notebook. References are the dataset ground truth.

## 1. Hinglish, MUCS-Hinglish test row 0 (8.3 s)

Model: `libreoffice impress mein ek prastuti document banana aur buniyadi formatting ke is spoken tutorial mein aapka svagt hai`

Reference: लिबर ऑफिस impress में एक प्रस्तुति document बनाना और बुनियादी formatting के इस spoken tutorial में आपका स्वागत है

## 2. Marathi, FLEURS mr_in test row 0 (8.2 s)

Model: `poliks adhik shakshandra shikhr solanki yanni sangitle ki aaropit chehra jaghun gheun kurta tadardhal`

Reference: पोलिस अधीक्षक चंद्र शेखर सोलंकी यांनी सांगितले की आरोपी चेहरा झाकून घेऊन कोर्टात हजर झाला

The model drops the final clause on this clip. Word-level accuracy is uneven on proper nouns.

## 3. Marathi, FLEURS mr_in test row 2 (12.7 s)

Model: `je koni unch bhagat kinva parvatanvaril rastyavrun gadi chalvanar aahet tyanni him barf kinva gotn bindu khalil tapmanachi shakyata vicharat ghyavi`

Reference: जे कोणी उंच भागात किंवा पर्वतांवरील रस्त्यावरून गाडी चालवणार आहेत त्यांनी हिम बर्फ किंवा गोठणबिंदूखालील तापमानाची शक्यता विचारात घ्यावी

## Notes

- Output is romanised because the fine-tune targets were romanised. The references are in Devanagari.
- Spelling follows the training targets, not a standard romanisation scheme: `v` for `w`, single
  vowels, simplified aspiration, no punctuation.
- These three clips are the smoke test, not a benchmark. The WER numbers in the model card come
  from the held-out split.
