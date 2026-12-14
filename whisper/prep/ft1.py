import time, json, os, numpy as np, soundfile as sf, torch
from transformers import WhisperProcessor
proc = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo")
fe = proc.feature_extractor
print(fe.dither, fe.do_normalize if hasattr(fe,'do_normalize') else None, fe.padding_value, fe.n_fft, fe.hop_length, torch.backends.mkl.is_available(), torch.get_num_threads())
meta = json.load(open("/work/fleurs_ja/meta.json"))[:40]
auds = [sf.read("/work/fleurs_ja/"+m["file"], dtype="float32")[0] for m in meta]
for nt in (16, 8, 4, 2, 1):
    torch.set_num_threads(nt)
    ts=[]; tw=[]
    for a in auds:
        t0=time.perf_counter(); f=proc(a, sampling_rate=16000, return_tensors="pt").input_features; ts.append(time.perf_counter()-t0)
        w = np.zeros((1,480000),np.float32); w[0,:len(a)]=a
        t0=time.perf_counter(); fe._torch_extract_fbank_features(w); tw.append(time.perf_counter()-t0)
    print(nt, "proc %.2f ms  fbank only %.2f ms" % (np.median(ts)*1e3, np.median(tw)*1e3))
