"""xattn=1 in the pipeline: are the resident cross-attention keys/values prepared on the card (SramWhisper.encode)
the same as the host path (FusedLayer.set_encoder) for the same encoder output?

  cd /tt && python3 /work/xattn_kv_check.py <language> <clip_dir> <keep.json> <clip file> [--opt k=v ...] [--enc fast8]
"""
import argparse, json, os, sys
import soundfile as sf
import torch
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sram_decoder as S
import sram_whisper as W
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

ap = argparse.ArgumentParser()
ap.add_argument("language"); ap.add_argument("clip_dir"); ap.add_argument("keep"); ap.add_argument("clip")
ap.add_argument("--opt", action="append", default=[]); ap.add_argument("--enc", default="fast8")
a = ap.parse_args()
opts = {k: int(v) if v.isdigit() else v for k, v in (o.split("=") for o in a.opt)}


def pcc(x, y):
    return float(torch.corrcoef(torch.stack([x.flatten().double(), y.flatten().double()]))[0, 1])


dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
try:
    import enc_variants
    enc_variants.install(a.enc)
    w = W.SramWhisper(dev, a.language, json.load(open(a.keep)), opts, lookahead=2)
    audio, _ = sf.read(os.path.join(a.clip_dir, a.clip), dtype="float32")
    for j in range(3):
        text, ids, m = w.transcribe(audio, a.clip)
        print(f"RES run {j}: kv_ms {m['kv_ms']:.2f} reload_ms {m['reload_ms']:.2f} loop_ms {m['loop_ms']:.1f} tokens {m['tokens']} | {text!r}", flush=True)
    print(f"RES ids {ids}", flush=True)
    # the views now hold what encode() put there (decoding does not write them)
    card = [(ttnn.to_torch(l.kt).float(), ttnn.to_torch(l.vt).float()) for l in w.dec.layers]
    enc = ttnn.to_torch(w.enc_out).float().reshape(S.S_ENC, S.DM)        # the same encoder output
    w.dec.set_encoder(enc)                                                 # host path into the same views
    host = [(ttnn.to_torch(l.kt).float(), ttnn.to_torch(l.vt).float()) for l in w.dec.layers]
    for i, ((kc, vc), (kh, vh)) in enumerate(zip(card, host)):
        for name, c, h, pad in (("kt", kc, kh, kc[..., S.S_ENC:]), ("vt", vc, vh, vc[..., S.S_ENC:, :])):
            sl = (..., slice(0, S.S_ENC)) if name == "kt" else (..., slice(0, S.S_ENC), slice(None))
            cd, hd = c[sl], h[sl]
            rel = float((cd - hd).norm() / hd.norm())
            print(f"RES layer {i} {name} {tuple(c.shape)}: pcc {pcc(cd, hd):.6f} max|diff| {float((cd - hd).abs().max()):.4f} "
                  f"(max|host| {float(hd.abs().max()):.3f}) rel {rel:.4f} | pad region max|card| {float(pad.abs().max()):.3g} "
                  f"finite {bool(torch.isfinite(c).all())}", flush=True)
    # wrong-layout control: the card's kt against the host's kt without transpose / scale must look bad
    kc, kh = card[0][0], host[0][0]
    print(f"RES control layer 0: pcc(card kt, host kt / 0.125) {pcc(kc[..., :S.S_ENC], kh[..., :S.S_ENC] * 8):.4f} (scale-free, should match pcc above); "
          f"max ratio {float(kc[..., :S.S_ENC].abs().max() / kh[..., :S.S_ENC].abs().max()):.4f} (1.0 = same scale)", flush=True)
    # decode with the host-prepared views (no encode in between)
    text2, ids2, _ = w.decode(w.early_stop)[:3]
    print(f"RES decode with host-path K/V: ids identical to card-path ids: {ids2 == ids} | {text2!r}", flush=True)
except Exception as e:  # noqa
    import traceback
    traceback.print_exc()
    print(f"ERR {type(e).__name__}: {str(e)[:900]}", flush=True)
ttnn.close_mesh_device(dev)
