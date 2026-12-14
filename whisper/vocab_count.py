"""Count how often each Whisper token occurs in a large English and a large Japanese text corpus.

usage (inside the container): python3 /work/vocab_count.py en|ja
English: wikitext-103 (train). Japanese: one shard of Japanese Wikipedia (20231101), first ~400 MB of text.
Writes /work/vocab/counts_<lang>.npy (one count per token id).
"""
import os, re, sys, time
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import WhisperTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
lang = sys.argv[1]
tok = WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo")
bt = tok.backend_tokenizer
V = len(tok)
counts = np.zeros(V, dtype=np.int64)


def add(texts):
    for e in bt.encode_batch(texts, add_special_tokens=False):
        counts[:] += np.bincount(np.asarray(e.ids, dtype=np.int64), minlength=V)


FIX = [(" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", "."), (" ,", ","), (" .", "."), (" ;", ";"), (" :", ":"), (" 's", "'s"),
       ("( ", "("), (" )", ")"), (" n't", "n't"), (" 't", "'t"), (" 're", "'re"), (" 've", "'ve"), (" 'll", "'ll"),
       (" 'd", "'d"), (" 'm", "'m")]
QUOTE = re.compile(r'" ([^"]*?) "')   # wikitext writes quotations as: " text "
SENT = re.compile(r"(?<=[.!?])\s+")
t0, nchar, batch = time.time(), 0, []
if lang == "en":
    files = [hf_hub_download("Salesforce/wikitext", f"wikitext-103-raw-v1/train-0000{i}-of-00002.parquet", repo_type="dataset",
                             local_dir="/work/corpora") for i in (0, 1)]
    for p in files:
        pf = pq.ParquetFile(p)
        for rg in range(pf.num_row_groups):
            for line in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
                line = line.strip()
                if len(line) < 30 or line.startswith("="):
                    continue
                for a, b in FIX:
                    line = line.replace(a, b)
                line = QUOTE.sub(r'"\1"', line)
                batch.append(" " + line); nchar += len(line)
                # Whisper output often starts without a leading space: count sentence-initial forms as well
                batch.extend(SENT.split(line))
                if len(batch) >= 20000:
                    add(batch); batch = []
else:
    p = hf_hub_download("wikimedia/wikipedia", "20231101.ja/train-00010-of-00015.parquet", repo_type="dataset", local_dir="/work/corpora")
    pf = pq.ParquetFile(p)
    for rg in range(pf.num_row_groups):
        for doc in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
            for line in doc.split("\n"):
                line = line.strip()
                if len(line) < 15:
                    continue
                batch.append(line); nchar += len(line)
                if len(batch) >= 20000:
                    add(batch); batch = []
        if nchar > 150e6:   # ~400 MB of UTF-8 text
            break
if batch:
    add(batch)
np.save(f"/work/vocab/counts_{lang}.npy", counts)
print(f"COUNT {lang}: {nchar/1e6:.0f}M characters, {counts.sum()/1e6:.1f}M tokens, {int((counts>0).sum())} distinct tokens, {time.time()-t0:.0f} s", flush=True)
