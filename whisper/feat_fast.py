"""Whisper log-mel features, bit-identical to transformers' WhisperFeatureExtractor (torch path, dither 0, no
normalisation), computed only over the frames that see the audio.

A clip of L < 30 s samples is zero-padded to 480,000 samples; frame t of the centred STFT (n_fft 400, hop 160, reflect
padding of 200 at both ends) covers padded samples [160 t - 200, 160 t + 200). Every frame with 160 t - 200 >= L (and
away from the right edge, whose reflection only sees zeros as long as L < 480,000 - 201) is all zeros: its mel energy
is 0, log10(clamp(0, 1e-10)) is a constant, and after the `max - 8` clamp and the (x + 4) / 4 scaling it is one value
for the whole clip. So: STFT / |.|^2 / mel matmul / log10 on the first n frames (the audio frames plus a few zero
frames, rounded up), the global max over those (the zero frames contribute the same constant as the full computation),
clamp + scale, and every later column gets the value computed for the first zero frame.

Bit-identity is not guaranteed by construction (vectorised vs scalar tails, matmul blocking could in principle depend
on the number of columns); it is checked against the HF processor on every clip of both evaluation sets
(feat_check.py). Falls back to the full computation when there are no zero frames to skip.
"""
import os
import numpy as np
import torch

N_SAMPLES, HOP, N_FFT, N_FRAMES = 480000, 160, 400, 3000


class FastLogMel:
    def __init__(self, fe, round_to=64, extra=8, threads=None):
        """fe: transformers WhisperFeatureExtractor (its mel filters; settings asserted). round_to / extra: number of
        computed frames = audio frames + `extra` zero frames, rounded up to a multiple of `round_to`."""
        assert fe.n_fft == N_FFT and fe.hop_length == HOP and fe.n_samples == N_SAMPLES and fe.nb_max_frames == N_FRAMES
        assert fe.dither == 0.0 and not getattr(fe, "do_normalize", False) and fe.padding_value == 0.0
        self.fe = fe
        self.win = torch.hann_window(N_FFT)
        self.mf = torch.from_numpy(fe.mel_filters).to(torch.float32)
        self.round_to, self.extra = round_to, extra
        self.full = 0                                   # clips computed the HF way (no zero frames to skip)
        # FEAT_PAR=1: the padded STFT input is a torch.empty buffer filled by torch's (parallel) copy_, every sample
        # written once; 0: np.zeros + copies on the main thread (the earlier code). Same values either way.
        self.par = os.environ.get("FEAT_PAR", "1") != "0"
        self.alt = os.environ.get("FEAT_PAR", "1") in ("alt", "alt1")   # (measurement only: switch on every call;
        self._altp = os.environ.get("FEAT_PAR", "1") == "alt1"          #  alt: ON first, alt1: OFF first)
        if threads:
            torch.set_num_threads(threads)

    def frames_needed(self, L):
        """number of leading frames to compute for a clip of L samples, or None = compute all"""
        if L > N_SAMPLES - N_FFT:                       # the right-edge reflection could see audio
            return None
        na = -(-(L + N_FFT // 2) // HOP)                # frames with 160 t - 200 < L
        n = -(-(na + self.extra) // self.round_to) * self.round_to
        return n if n < N_FRAMES else None

    def __call__(self, audio, width=None):
        """audio: 1-D float32 numpy array (16 kHz). Returns input_features [1, 128, 3000] float32 (torch).
        width: None, or a function n -> W (n <= W <= 3000; n = frames_needed): the caller uses only the first W frames,
        and the result is then [1, 128, W] (the constant tail written up to W only). Ignored when n is None (full)."""
        a = np.asarray(audio)
        if a.dtype == np.float64:
            a = a.astype(np.float32)
        a = a[:N_SAMPLES]
        n = self.frames_needed(len(a))
        self.last_n = n                                 # (enc_pipe FE_SHORT: the constant tail starts before frame n - 7)
        if n is None:
            self.full += 1
            return self.fe(a, sampling_rate=16000, return_tensors="pt").input_features
        # the reflect-padded signal (as torch.stft(center=True) pads it) for frames 0..n-1, built by copying: padded[j] =
        # x[200 - j] for j < 200, x[j - 200] after; x = the clip followed by zeros
        npad = (n - 1) * HOP + N_FFT
        h = N_FFT // 2
        m = min(len(a), npad - h)
        if self.alt:
            self.par = not self._altp
            self._altp = self.par
        if self.par:
            xt = torch.empty((1, npad), dtype=torch.float32)
            xt[0, h:h + m].copy_(torch.from_numpy(np.ascontiguousarray(a[:m])))
            xt[0, h + m:].zero_()
            xt[0, :h].copy_(xt[0, h + 1:2 * h + 1].flip(0))                                    # x[200], ..., x[1]
        else:
            xp = np.zeros((1, npad), np.float32)
            xp[0, h:h + m] = a[:m]
            xp[0, :h] = xp[0, 2 * h:h:-1]                                                      # x[200], ..., x[1]
            xt = torch.from_numpy(xp)
        stft = torch.stft(xt, N_FFT, HOP, window=self.win, center=False, return_complex=True)  # [1, 201, n]
        mag = (stft.abs() ** 2).contiguous()
        mel = self.mf.T @ mag                                                                  # [1, 128, n]
        log = torch.clamp(mel, min=1e-10).log10()
        log = torch.maximum(log, log.max() - 8.0)
        W = N_FRAMES if width is None else width(n)
        assert n <= W <= N_FRAMES, (n, W)
        out = torch.empty((1, mel.shape[1], W), dtype=torch.float32)
        torch.div(log + 4.0, 4.0, out=out[:, :, :n])
        if W > n:
            out[:, :, n:] = out[:, :, n - 1:n]                                                # a zero frame
        return out
