"""List files / gating / licence of candidate public dataset repos (anonymous)."""
import sys
from huggingface_hub import HfApi
api = HfApi(token=False)
for r in sys.argv[1:]:
    try:
        info = api.dataset_info(r, files_metadata=True)
        lic = (info.card_data or {}).get("license") if info.card_data else None
        files = [(s.rfilename, s.size) for s in info.siblings]
        print(f"REPO {r} gated={info.gated} private={info.private} license={lic} nfiles={len(files)}")
        for f, s in files[:400]:
            if not f.startswith(".") :
                print(f"   {f} {s}")
    except Exception as e:
        print(f"REPO {r} ERROR {type(e).__name__}: {str(e)[:200]}")
