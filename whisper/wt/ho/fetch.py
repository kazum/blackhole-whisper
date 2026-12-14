"""Anonymous download of single files from public HF dataset repos into /work/heldout/raw/<repo with __>/.
usage: python3 -I fetch.py <repo> <file> [<file> ...]"""
import sys, os
from huggingface_hub import hf_hub_download
repo = sys.argv[1]
d = "/work/heldout/raw/" + repo.replace("/", "__")
os.makedirs(d, exist_ok=True)
for f in sys.argv[2:]:
    p = hf_hub_download(repo, f, repo_type="dataset", local_dir=d, token=False)
    print("GOT", p, os.path.getsize(p), flush=True)
