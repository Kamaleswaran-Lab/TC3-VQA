# Restricts the per-frame results of the frame-reconstruction test (compare_frames.py) to the frames of a later
# build of the release and recomputes the summary with the same definitions. No frame is downloaded or compared again.
# Usage: subset_frame_reconstruction.py <deposit_dir> <source_result_dir> <out_dir>
import csv, json, os, shutil, sys
from collections import Counter, defaultdict
import numpy as np

FIELDS = ["frame_id", "video_id", "requires_login", "status", "corr", "orig_size", "new_size"]


def main(dep, src, out):
    items = [json.loads(l) for l in open(f"{dep}/data/items.jsonl")]
    need = {f["frame_id"] for it in items for f in it["frame_refs"] if not f.get("local_path")}
    old = json.load(open(f"{src}/summary.json"))
    rows = [r for r in csv.DictReader(open(f"{src}/frames.csv")) if r["frame_id"] in need]
    assert {r["frame_id"] for r in rows} == need, "the stored test does not cover every frame of this deposit"
    st = {r["frame_id"]: r["status"] for r in rows}
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    by_vid = defaultdict(Counter)
    for r in rows:
        by_vid[r["video_id"]][r["status"]] += 1
    item_ok = {it["item_id"]: all(st[f["frame_id"]] == "match" for f in it["frame_refs"] if not f.get("local_path"))
               for it in items if any(not f.get("local_path") for f in it["frame_refs"])}
    corr = [float(r["corr"]) for r in rows if r["corr"] != ""]
    failed = lambda login: sorted({r["video_id"] for r in rows if r["status"] == "download_failed" and (r["requires_login"] == "True") == login})
    summ = {"frames_to_rebuild": len(rows), "frames_by_status": dict(sorted(Counter(st.values()).items())),
            "videos_to_rebuild": len(by_vid),
            "videos_all_frames_match": sum(1 for c in by_vid.values() if set(c) == {"match"}),
            "videos_download_failed": sum(1 for c in by_vid.values() if "download_failed" in c),
            "download_failed_login": failed(True), "download_failed_other": failed(False),
            "items_needing_rebuild": len(item_ok), "items_fully_rebuilt": sum(item_ok.values()),
            "corr_quantiles": [round(float(q), 4) for q in np.quantile(corr, [0, .05, .25, .5])],
            "match_threshold": old["match_threshold"],
            "subset_of": f"per-frame results of the test on {old['frames_to_rebuild']} frames, restricted to the frames of this release"}
    json.dump(summ, open(f"{out}/summary.json", "w"), indent=1)
    shutil.copy2(f"{src}/download_dates.json", f"{out}/download_dates.json")
    print("frame reconstruction subset:", summ["frames_to_rebuild"], summ["frames_by_status"], summ["items_needing_rebuild"], summ["items_fully_rebuilt"])


if __name__ == "__main__":
    main(*sys.argv[1:4])
