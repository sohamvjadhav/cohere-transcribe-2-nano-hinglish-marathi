# Upload the fine-tuned checkpoint and the Q8_0 GGUF to Hugging Face, from inside Kaggle.
#
# One-time setup:
#   1. Add-ons > Secrets > add a secret named HF_TOKEN holding a Hugging Face WRITE token for
#      sohamvjadhav (Settings > Access Tokens > Write). Attach it to this notebook.
#   2. Add the Version 8 output of this notebook as input: Add Input > Your Work > Notebooks >
#      notebookde9298f9f8 > Version 8. That gives the cell the `ck/` checkpoint directory and
#      hex-nano-Q8_0.gguf, which are not in a fresh session's /kaggle/working.
#   3. Run this cell. It prints the identity it authenticated as, the staged file list, and the
#      final repo file list with sizes.
#
# The model card, ATTRIBUTION.md and LICENSE are pulled from the public GitHub repo so there is
# one source of truth for the text.

import glob, shutil, sys
from pathlib import Path

REPO = "sohamvjadhav/cohere-transcribe-2-nano-hinglish-marathi"
GH_RAW = "https://raw.githubusercontent.com/sohamvjadhav/cohere-transcribe-2-nano-hinglish-marathi/main"
STAGE = Path("/kaggle/working/hf-upload")


def find(pattern, fallback):
    hits = sorted(glob.glob(pattern, recursive=True))
    if hits:
        return Path(hits[0])
    p = Path(fallback)
    return p if p.exists() else None


ck = find("/kaggle/input/**/ck/model.safetensors", "/kaggle/working/ck/model.safetensors")
if ck is None:
    sys.exit("checkpoint not found: add the Version 8 output of this notebook as input")
CK = ck.parent
gguf = find("/kaggle/input/**/hex-nano-Q8_0.gguf", "/kaggle/working/hex-nano-Q8_0.gguf")
if gguf is None:
    sys.exit("hex-nano-Q8_0.gguf not found: add the Version 8 output of this notebook as input")
print("checkpoint:", CK)
print("gguf:", gguf, gguf.stat().st_size, "bytes")

from kaggle_secrets import UserSecretsClient
from huggingface_hub import HfApi, login

token = UserSecretsClient().get_secret("HF_TOKEN")
login(token=token, add_to_git_credential=False)
api = HfApi(token=token)

me = api.whoami()
print("authenticated as:", me.get("name"), "| orgs:", [o["name"] for o in me.get("orgs", [])])
if me.get("name") != "sohamvjadhav":
    sys.exit("refusing to upload: the HF_TOKEN belongs to %r, not sohamvjadhav" % me.get("name"))

api.create_repo(repo_id=REPO, repo_type="model", private=False, exist_ok=True)
print("repo ready:", REPO)

if STAGE.exists():
    shutil.rmtree(STAGE)
STAGE.mkdir(parents=True)
for p in CK.iterdir():
    if p.name in {"README.md", "LICENSE", "ATTRIBUTION.md", ".gitattributes"}:
        continue
    (shutil.copytree if p.is_dir() else shutil.copy2)(p, STAGE / p.name)

import requests

for name, target in (("MODEL_CARD.md", "README.md"), ("ATTRIBUTION.md", "ATTRIBUTION.md"), ("LICENSE", "LICENSE")):
    r = requests.get(f"{GH_RAW}/{name}", timeout=60)
    r.raise_for_status()
    (STAGE / target).write_bytes(r.content)
    print("fetched", name, len(r.content), "bytes")

(STAGE / "gguf").mkdir(exist_ok=True)
shutil.copy2(gguf, STAGE / "gguf" / gguf.name)
(STAGE / ".gitattributes").write_text(
    "*.safetensors filter=lfs diff=lfs merge=lfs -text\n"
    "*.gguf filter=lfs diff=lfs merge=lfs -text\n"
    "*.bin filter=lfs diff=lfs merge=lfs -text\n"
)

print("\nstaging:")
for p in sorted(STAGE.rglob("*")):
    print("  ", p.relative_to(STAGE), p.stat().st_size if p.is_file() else "<dir>")

api.upload_folder(
    repo_id=REPO,
    repo_type="model",
    folder_path=str(STAGE),
    commit_message="Fine-tuned Cohere Transcribe 2 Nano for romanised Hinglish and Marathi, with Q8_0 GGUF",
)

info = api.repo_info(REPO, repo_type="model", files_metadata=True)
print("\nrepo:", info.id, "| private:", info.private, "| files:", len(info.siblings))
total = 0
for s in sorted(info.siblings, key=lambda s: s.rfilename):
    size = s.size or 0
    total += size
    print("  %-55s %12d" % (s.rfilename, size))
print("  total bytes:", total)
print("\nhttps://huggingface.co/%s" % REPO)
