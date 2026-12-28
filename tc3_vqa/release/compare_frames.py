# Compares frames rebuilt by the released scripts/fetch_frames.py with the frames used to build the benchmark.
# Both images get the released caption masks, are reduced to 160x90 gray, and are compared by Pearson correlation.
from tc3_vqa.paths import FRAMES, RELEASE, WORK
import csv, json, os, sys
from collections import Counter, defaultdict
import numpy as np
from PIL import Image, ImageDraw

DEP = RELEASE   # deposit whose frame list is tested
ORIG = FRAMES
OUT = os.environ.get("TC3_VQA_RECON_OUT", WORK + "/revision/frame_reconstruction")
MATCH = 0.90                                    # correlation at or above which a rebuilt frame counts as the same image


def load(path, rects):
    im = Image.open(path).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    for x0, y0, x1, y1 in rects:
        d.rectangle([x0 * W, y0 * H, x1 * W, y1 * H], fill=(0, 0, 0))
    return np.asarray(im.convert("L").resize((160, 90), Image.BILINEAR), dtype=np.float32), (W, H)


def main(rebuilt_dir, log_path):
    skipped = {l.split()[1].rstrip(":") for l in open(log_path) if l.startswith("[skip]")}
    refs = {}
    for it in map(json.loads, open(f"{DEP}/data/items.jsonl")):
        for f in it["frame_refs"]:
            if not f.get("local_path"):
                refs[f["frame_id"]] = (it["video_id"], f["mask_rects"], it["requires_login"], it["item_id"])
    rows = []
    for fid, (vid, rects, login, iid) in sorted(refs.items()):
        orig = os.path.join(ORIG, vid, fid.split("__", 1)[1])
        new = os.path.join(rebuilt_dir, fid)
        r = {"frame_id": fid, "video_id": vid, "requires_login": login, "status": None, "corr": None}
        if vid in skipped:
            r["status"] = "download_failed"
        elif not os.path.exists(new):
            r["status"] = "grab_failed"
        else:
            a, sa = load(orig, rects)
            b, sb = load(new, rects)
            c = float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if a.std() > 0 and b.std() > 0 else float(np.abs(a - b).mean() < 2)
            r.update(corr=round(c, 4), status="match" if c >= MATCH else "mismatch", orig_size=sa, new_size=sb)
        rows.append(r)
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame_id", "video_id", "requires_login", "status", "corr", "orig_size", "new_size"])
        w.writeheader(); w.writerows(rows)
    by_vid = defaultdict(Counter)
    for r in rows:
        by_vid[r["video_id"]][r["status"]] += 1
    item_ok = defaultdict(lambda: True)
    for it in map(json.loads, open(f"{DEP}/data/items.jsonl")):
        for f in it["frame_refs"]:
            if not f.get("local_path"):
                item_ok[it["item_id"]] &= next(x for x in rows if x["frame_id"] == f["frame_id"])["status"] == "match"
    corr = [r["corr"] for r in rows if r["corr"] is not None]
    summ = {"frames_to_rebuild": len(rows), "frames_by_status": Counter(r["status"] for r in rows),
            "videos_to_rebuild": len(by_vid),
            "videos_all_frames_match": sum(1 for c in by_vid.values() if set(c) == {"match"}),
            "videos_download_failed": sum(1 for c in by_vid.values() if "download_failed" in c),
            "download_failed_login": sorted({r["video_id"] for r in rows if r["status"] == "download_failed" and r["requires_login"]}),
            "download_failed_other": sorted({r["video_id"] for r in rows if r["status"] == "download_failed" and not r["requires_login"]}),
            "items_needing_rebuild": len(item_ok), "items_fully_rebuilt": sum(item_ok.values()),
            "corr_quantiles": [round(float(q), 4) for q in np.quantile(corr, [0, .05, .25, .5])] if corr else None,
            "match_threshold": MATCH}
    json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
