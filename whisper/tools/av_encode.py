"""av_encode.py IN OUT CONTAINER CODEC [BITRATE]   re-encode audio with PyAV (prep environment: /opt/asr-prep/venv/bin/python):
e.g. "ipod aac" = M4A, "mp3 libmp3lame" = MP3, "flac flac" = FLAC. Mono, the input's rate. Used by serve_test.py and the
long-audio format test."""
import sys
import av

src, dst, fmt, codec = sys.argv[1:5]
rate = int(sys.argv[5]) if len(sys.argv) > 5 else None
with av.open(src) as i, av.open(dst, "w", format=fmt) as o:
    ist = i.streams.audio[0]
    ost = o.add_stream(codec, rate=ist.codec_context.sample_rate, layout="mono")
    if rate:
        ost.bit_rate = rate
    rs = av.AudioResampler(format=ost.codec_context.format.name if ost.codec_context.format else "fltp", layout="mono",
                           rate=ist.codec_context.sample_rate)
    for fr in i.decode(ist):
        for f2 in rs.resample(fr):
            for p in ost.encode(f2):
                o.mux(p)
    for f2 in rs.resample(None):
        for p in ost.encode(f2):
            o.mux(p)
    for p in ost.encode(None):
        o.mux(p)
