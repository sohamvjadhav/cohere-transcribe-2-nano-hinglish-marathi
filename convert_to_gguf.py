"""Convert a Cohere Transcribe 2.0 Nano fine-tune to GGUF with transcribe.cpp.

Usage, inside a clone of https://github.com/handy-computer/transcribe.cpp:

    python convert_to_gguf.py <checkpoint_dir> <out.gguf> <base_repo_id>

<checkpoint_dir> must contain config.json, model.safetensors, tokenizer.json,
tokenizer_config.json, processor_config.json, chat_template.jinja,
special_tokens_map.json and alignment_tokenizer/.

Why this wrapper exists: transcribe.cpp's scripts/convert-cohere_v2.py is written against
Cohere's unreleased Transformers build (5.24.0.dev0), which exposed four module-level names in
transformers.models.cohere_asr_v2.processing_cohere_asr_v2 that the released Transformers does
not have: SPM_WORD_START, CTC_UNKNOWN_PIECE, TRANSCRIPT_MODES and _normalize_ctc_piece. The
wrapper supplies them from the model's own config, then replaces the converter's reconstructed
CTC class vocabulary with the one shipped in the checkpoint's alignment_tokenizer, which is the
authoritative class list. Everything else runs unmodified, including the converter's tensor-level
verification.

Requirements: pip install gguf transformers (from git main), torch, safetensors.
"""

import sys, json, re, unicodedata, importlib.util
from pathlib import Path
MODEL_DIR = Path(sys.argv[1]); OUT = sys.argv[2]; REPO = sys.argv[3]
import transformers
import transformers.models.cohere_asr_v2.processing_cohere_asr_v2 as P
print('PATCH: transformers', transformers.__version__, flush=True)
print('PATCH: present before shim:', [n for n in ('SPM_WORD_START','CTC_UNKNOWN_PIECE','TRANSCRIPT_MODES','_normalize_ctc_piece','LANGUAGES','_NO_SPACE_LANGS') if hasattr(P, n)], flush=True)
P.SPM_WORD_START = '\u2581'
P.TRANSCRIPT_MODES = ('verbatim', 'clean')
P.CTC_UNKNOWN_PIECE = '<unk>'
_BYTE = re.compile(r'^<0x[0-9A-Fa-f]{2}>$')
def _normalize_ctc_piece(piece):
    if _BYTE.match(piece):
        return piece
    return unicodedata.normalize('NFKC', piece).casefold()
P._normalize_ctc_piece = _normalize_ctc_piece
spec = importlib.util.spec_from_file_location('conv', '/kaggle/working/tcpp/scripts/convert-cohere_v2.py')
conv = importlib.util.module_from_spec(spec); sys.modules['conv'] = conv; spec.loader.exec_module(conv)
def al_vocab(tok, P_):
    al = json.loads((MODEL_DIR/'alignment_tokenizer'/'tokenizer.json').read_text())['model']['vocab']
    blank = max(al.values())
    if al.get('\u2581') != blank:
        raise ValueError('alignment tokenizer: the bare word start is not at the highest id')
    pieces = {p: i for p, i in al.items() if not (p == '\u2581' and i == blank)}
    have = set(pieces.values())
    for i in range(blank):
        if i not in have:
            pieces['<unused:%d>' % i] = i
    print('PATCH: ctc vocab %d classes, blank id %d, unnamed slots %d' % (len(pieces), blank, sum(1 for p in pieces if p.startswith('<unused:'))), flush=True)
    return pieces
conv.ctc_vocabulary = al_vocab
raise SystemExit(conv.main(['convert-cohere_v2.py', str(MODEL_DIR), OUT, '--variant', 'cohere-transcribe-2.0-nano', '--repo-id', REPO]))
