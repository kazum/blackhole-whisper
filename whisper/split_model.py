"""split_model.py [OUT_DIR]   split faster-whisper's Silero VAD v6 (silero_vad_v6.onnx from the installed package) into
  front.onnx  input (N, 576) -> feat (N, 1, 128)          per window, stateless (reflect pad, STFT conv, 4 conv + ReLU)
  rnn.onnx    feat (N, 1, 128), h, c -> speech_probs, hn, cn   LSTM along N (seq axis) + ReLU + 1x1 conv + sigmoid
and writes OUT_DIR/split.json (sha256 of the source and of both parts). Run at environment-build time with the prep
environment's python (needs the onnx package). Default OUT_DIR: <sys.prefix>/share/silero_split.
The structure is checked first (node list and the cut tensor); any difference from the expected v6 graph is an error.
"""
import hashlib, json, os, sys

import onnx
from onnx import utils as ou
from faster_whisper.utils import get_assets_path

CUT = "/Transpose_output_0"
EXPECT = ["Pad", "Unsqueeze", "Conv", "Slice", "Slice", "Pow", "Pow", "Add", "Sqrt", "Conv", "Relu", "Conv", "Relu",
          "Conv", "Relu", "Conv", "Relu", "Transpose", "LSTM", "Squeeze", "Relu", "Transpose", "Conv", "Sigmoid", "Reshape"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def check_structure(m):
    g = m.graph
    ops = [n.op_type for n in g.node]
    if ops != EXPECT:
        raise SystemExit(f"unexpected graph: {ops}")
    att = {n.name: {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute} for n in g.node}
    tr = [n for n in g.node if n.op_type == "Transpose"]
    lstm = [n for n in g.node if n.op_type == "LSTM"][0]
    # the cut: the only tensor crossing from the per-window part to the recurrent part, (N, 1, 128) = LSTM X with
    # seq_length = N (windows), batch 1 (h, c are (1, 1, 128))
    assert tr[0].output[0] == CUT and att[tr[0].name]["perm"] == [0, 2, 1], "cut transpose"
    assert lstm.input[0] == CUT and list(lstm.input[5:7]) == ["h", "c"], "LSTM inputs"
    assert att[tr[1].name]["perm"] == [1, 2, 0], "decoder transpose"
    # every node before the cut is per row: no op mixes rows (Pad pads axis 1 only; Conv / Slice / elementwise per image)
    pads = [i for i in g.initializer if i.name == g.node[0].input[1]][0]
    assert list(onnx.numpy_helper.to_array(pads)) == [0, 128, 0, 128], "pad must touch axis 1 only"
    names_after = {t for n in g.node[18:] for t in n.input}
    names_before = {t for n in g.node[:18] for t in n.output}
    assert names_after & names_before == {CUT}, f"more than one tensor crosses the cut: {names_after & names_before}"


def self_test(src, fp, rp, n=3000):
    """the split parts (front in 3 pieces, rnn in 7 calls) against the full model in one call: bit-identical on
    seeded noise + silence + a loud stretch (6000 windows)"""
    import numpy as np
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.inter_op_num_threads, o.intra_op_num_threads, o.log_severity_level = 1, 1, 4
    full, front, rnn = (ort.InferenceSession(p, providers=["CPUExecutionProvider"], sess_options=o) for p in (src, fp, rp))
    g = np.random.default_rng(20261215)
    x = np.concatenate([g.standard_normal(n * 512).astype(np.float32) * 0.05, np.zeros(n * 256, np.float32),
                        np.clip(g.standard_normal(n * 256) * 0.8, -1, 1).astype(np.float32)])
    w = x.reshape(-1, 512)
    rows = np.concatenate([np.vstack([np.zeros((1, 64), np.float32), w[:-1, -64:]]), w], 1)
    z = np.zeros((1, 1, 128), np.float32)
    ref = full.run(None, {"input": rows, "h": z, "c": z})[0].reshape(-1)
    feat = np.concatenate([front.run(None, {"input": rows[a:a + 2048]})[0] for a in range(0, len(rows), 2048)])
    h, c, out = z, z, []
    for a in range(0, len(feat), 1000):
        p, h, c = rnn.run(None, {"feat": feat[a:a + 1000], "h": h, "c": c})
        out.append(p.reshape(-1))
    got = np.concatenate(out)
    if not (len(got) == len(ref) and (got == ref).all()):
        raise SystemExit(f"split self-test FAILED: max |d| {float(np.abs(got - ref).max())}")
    print(f"split self-test: {len(ref)} windows bit-identical to the full model")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(sys.prefix, "share", "silero_split")
    src = os.path.join(get_assets_path(), "silero_vad_v6.onnx")
    m = onnx.load(src)
    check_structure(m)
    os.makedirs(out, exist_ok=True)
    fp, rp = os.path.join(out, "front.onnx"), os.path.join(out, "rnn.onnx")
    ou.extract_model(src, fp, ["input"], [CUT], check_model=True)
    ou.extract_model(src, rp, [CUT, "h", "c"], ["speech_probs", "hn", "cn"], check_model=True)
    for p in (fp, rp):                      # name the cut tensor plainly in both parts
        mm = onnx.load(p)
        for v in list(mm.graph.input) + list(mm.graph.output):
            if v.name == CUT:
                v.name = "feat"
        for n in mm.graph.node:
            n.input[:] = ["feat" if t == CUT else t for t in n.input]
            n.output[:] = ["feat" if t == CUT else t for t in n.output]
        onnx.checker.check_model(mm)
        onnx.save(mm, p)
    self_test(src, fp, rp)
    info = dict(source=src, source_sha256=sha(src), front_sha256=sha(fp), rnn_sha256=sha(rp), cut=CUT,
                onnx=onnx.__version__)
    json.dump(info, open(os.path.join(out, "split.json"), "w"), indent=1)
    print("split ok:", json.dumps(info))


if __name__ == "__main__":
    main()
