# The Kaggle notebook cell used to build the Q8_0 GGUF from the nano-v4 checkpoint.
# Run it in a fresh Kaggle notebook with the iteration-4 checkpoint added as input.

import os, glob, json, subprocess, traceback, time, shutil
W='/kaggle/working'; T=W+'/tcpp'; D=W+'/ck'
BASE='CohereLabs/cohere-transcribe-2.0-nano'
PATCH = r'''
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
'''
def sh(c, timeout=7200):
    print('\n>>> '+c, flush=True)
    try:
        p=subprocess.run(c, shell=True, executable='/bin/bash', capture_output=True, text=True, timeout=timeout)
        out=(p.stdout or '')[-9000:]; err=(p.stderr or '')[-5000:]
        if out: print(out, flush=True)
        if err: print('STDERR:', err, flush=True)
        print('RC=%d'%p.returncode, flush=True)
        return p.returncode
    except Exception as e:
        print('EXC', repr(e), flush=True); return -1
def step(name, fn):
    print('\n######## %s'%name, flush=True); t=time.time()
    try: fn()
    except Exception: traceback.print_exc()
    print('######## %s done in %.0fs'%(name, time.time()-t), flush=True)

def s0():
    for p in sorted(glob.glob('/kaggle/input/*/*')): print('IN', p)
    os.makedirs(W+'/clips', exist_ok=True)
    if not glob.glob(W+'/clips/*.wav'):
        import numpy as np, soundfile as sf, librosa
        from datasets import load_dataset
        def save(row, path):
            a=row['audio']; arr=np.asarray(a['array'],dtype=np.float32); sr=a['sampling_rate']
            if sr!=16000: arr=librosa.resample(arr, orig_sr=sr, target_sr=16000)
            sf.write(path, arr, 16000)
        ds=load_dataset('parquet', data_files='hf://datasets/google/fleurs/parquet-data/mr_in/test-00000-of-00001.parquet', split='train')
        save(ds[0], W+'/clips/mr_0.wav'); save(ds[2], W+'/clips/mr_2.wav')
        print('REF_MR_0', ds[0]['transcription']); print('REF_MR_2', ds[2]['transcription'])
        ds2=load_dataset('parquet', data_files='hf://datasets/dianavdavidson/MUCS-Hinglish/data/test-00000-of-00002.parquet', split='train')
        save(ds2[0], W+'/clips/hi_0.wav'); print('REF_HI_0', ds2[0]['transcript'])
    print('CLIPS', sorted(glob.glob(W+'/clips/*.wav')))

def s1():
    sh('cd %s && git clone --depth 1 https://github.com/handy-computer/transcribe.cpp tcpp'%W)
    sh('cd %s && git log -1 --format=%%H'%T)

def s2():
    sh('cd %s && cmake -B build -DCMAKE_BUILD_TYPE=Release -DTRANSCRIBE_BUILD_TOOLS=ON > %s/cmake.log 2>&1; tail -3 %s/cmake.log'%(T,W,W))
    sh('cd %s && cmake --build build -j4 > %s/build.log 2>&1; tail -6 %s/build.log'%(T,W,W))
    sh('ls -l %s/build/bin/ | head'%T)

def s3():
    import requests
    os.makedirs(D, exist_ok=True)
    B='https://huggingface.co/%s/resolve/main/'%BASE
    for fn in ['config.json','processor_config.json','generation_config.json','tokenizer.json','tokenizer_config.json','chat_template.jinja','special_tokens_map.json']:
        r=requests.get(B+fn); open(os.path.join(D,fn),'wb').write(r.content); print('get',fn,r.status_code)
    ck=glob.glob('/kaggle/input/**/nano-v4/model.safetensors', recursive=True)[0]
    print('ckpt', ck)
    import torch
    import safetensors.torch as st
    from safetensors.torch import safe_open
    sd={}; cast=[]; census={}
    with safe_open(ck,'pt') as g:
        for k in g.keys():
            t=g.get_tensor(k)
            census[str(t.dtype)]=census.get(str(t.dtype),0)+1
            if t.dtype!=torch.bfloat16:
                cast.append(k); t=t.to(torch.bfloat16)
            sd[k[6:] if k.startswith('model.') else k]=t
    print('tensors', len(sd), 'source dtype census', census, 'cast to bf16', len(cast), cast[:5])
    st.save_file(sd, D+'/model.safetensors', metadata={'format':'pt','residual_stream_scale':'64'})
    del sd
    src=os.path.dirname(ck)
    if os.path.isdir(src+'/alignment_tokenizer') and not os.path.isdir(D+'/alignment_tokenizer'):
        shutil.copytree(src+'/alignment_tokenizer', D+'/alignment_tokenizer')
    print('prep files', sorted(os.listdir(D)))
    print('proc keys', list(json.load(open(D+'/processor_config.json'))))

def s4():
    sh('pip install -q gguf "git+https://github.com/huggingface/transformers.git"')
    open(W+'/patch_conv.py','w').write(PATCH)
    print('wrote patch_conv.py', os.path.getsize(W+'/patch_conv.py'), flush=True)
    sh('python %s/patch_conv.py %s %s/hex-nano-BF16.gguf %s'%(W,D,W,BASE))
    sh('ls -l %s/*.gguf'%W)

def hdr(path):
    from gguf import GGUFReader
    r=GGUFReader(path)
    print('--- header of', os.path.basename(path))
    for k in ['general.architecture','stt.variant','general.name','stt.frontend.type']:
        if k in r.fields:
            try: v=r.fields[k].contents()
            except Exception: v=str(r.fields[k].parts[r.fields[k].data[0]])
            print('  %-28s %s'%(k, str(v)[:160]))
    if 'general.languages' in r.fields:
        try: langs=r.fields['general.languages'].contents()
        except Exception: langs='?'
        print('  %-28s %s'%('general.languages', str(langs)[:200]))
    types={}
    for t in r.tensors: types[t.tensor_type.name]=types.get(t.tensor_type.name,0)+1
    print('  tensor types', types)
    bad=[t.name for t in r.tensors if t.tensor_type.name not in ('F32','F16','Q8_0')]
    print('  disallowed-dtype tensors', len(bad), bad[:6])
    return types

def s5():
    q8=W+'/hex-nano-Q8_0.gguf'
    sh('%s/build/bin/transcribe-quantize %s/hex-nano-BF16.gguf %s --quant Q8_0'%(T,W,q8))
    types=hdr(q8)
    if any(k not in ('F32','F16','Q8_0') for k in types):
        print('!! leftover non-Hex dtype, doing BF16 -> F16 -> Q8_0')
        sh('%s/build/bin/transcribe-quantize %s/hex-nano-BF16.gguf %s/hex-nano-F16.gguf --quant F16'%(T,W,W))
        sh('%s/build/bin/transcribe-quantize %s/hex-nano-F16.gguf %s --quant Q8_0'%(T,W,q8))
        hdr(q8)
    sh('ls -l %s/*.gguf'%W)

def s6():
    clips=sorted(glob.glob(W+'/clips/*.wav'))
    pick=[c for c in clips if c.endswith(('hi_0.wav','mr_2.wav','mr_0.wav'))] or clips[:2]
    for c in pick:
        print('\n@@@ %s'%os.path.basename(c), flush=True)
        sh('%s/build/bin/transcribe-cli -m %s/hex-nano-Q8_0.gguf -l en --timestamps none %s 2>&1 | tail -4'%(T,W,c))

def s7():
    sh('sha256sum %s/*.gguf; ls -l %s/*.gguf'%(W,W))

for n,f in [('0-inputs',s0),('1-clone',s1),('2-build',s2),('3-prep',s3),('4-convert',s4),('5-quantize',s5),('6-test',s6),('7-hash',s7)]:
    step(n,f)
print('\nALL DONE')
