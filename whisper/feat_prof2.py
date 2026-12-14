"""Host-only: FastLogMel's statements timed in sequence, as the call runs them (no device)."""
import sys, time
import numpy as np
import soundfile as sf
import torch
sys.path.insert(0, "/work")
from transformers import WhisperProcessor
from feat_fast import FastLogMel, N_FFT, HOP, N_FRAMES, N_SAMPLES

if len(sys.argv) > 1 and int(sys.argv[1]):
    torch.set_num_threads(int(sys.argv[1]))
proc = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo")
ff = FastLogMel(proc.feature_extractor)
clips = [sf.read(f"/work/fleurs_ja/f{i:04d}.wav", dtype="float32")[0] for i in range(40)]
P = time.perf_counter


def call(audio, T):
    t = [P()]
    a = np.asarray(audio)
    a = a[:N_SAMPLES]
    n = ff.frames_needed(len(a))
    npad = (n - 1) * HOP + N_FFT
    xp = np.zeros((1, npad), np.float32)
    h = N_FFT // 2
    m = min(len(a), npad - h)
    xp[0, h:h + m] = a[:m]
    xp[0, :h] = xp[0, 2 * h:h:-1]
    t.append(P())
    stft = torch.stft(torch.from_numpy(xp), N_FFT, HOP, window=ff.win, center=False, return_complex=True)
    t.append(P())
    ab = stft.abs()
    t.append(P())
    mag = (ab ** 2).contiguous()
    t.append(P())
    mel = ff.mf.T @ mag
    t.append(P())
    log = torch.clamp(mel, min=1e-10).log10()
    t.append(P())
    log = torch.maximum(log, log.max() - 8.0)
    t.append(P())
    out = torch.empty((1, mel.shape[1], N_FRAMES), dtype=torch.float32)
    torch.div(log + 4.0, 4.0, out=out[:, :, :n])
    t.append(P())
    out[:, :, n:] = out[:, :, n - 1:n]
    t.append(P())
    T.append(np.diff(t))
    return out


names = ["pad", "stft", "abs", "square", "mel matmul", "clamp + log10", "max, maximum", "empty, scale", "fill the rest"]
for mode, pause in (("back to back", 0), ("20 ms apart", 0.02)):
    T = []
    for c in clips[:5]:
        call(c, [])
    for c in clips:
        for _ in range(3):
            if pause:
                time.sleep(pause)
            assert torch.equal(call(c, T), ff(c))
    T = np.array(T) * 1e3
    med = np.median(T, 0)
    print(f"{mode}, threads {torch.get_num_threads()}: " + ", ".join(f"{k} {v:.3f}" for k, v in zip(names, med)) + f" | sum {med.sum():.3f}, median of the calls {np.median(T.sum(1)):.3f} ms")
