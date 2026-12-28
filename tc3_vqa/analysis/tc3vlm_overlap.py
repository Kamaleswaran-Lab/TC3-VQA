# Quantifies the overlap between TC3-VQA and the earlier TC3-VLM data: videos, time ranges and question text.
from tc3_vqa.paths import RELEASE, WORK
import json, csv, re, difflib, os
from collections import Counter, defaultdict

V1 = WORK + "/tc3vlm"
V1_POOL = WORK + "/tc3vlm/videos.csv"
DEP = RELEASE
OUT = WORK + "/revision/tc3vlm_overlap.json"
SPLITS = ("train", "val", "test")


def main():
    v1 = {sp: [json.loads(l) for l in open(f"{V1}/{sp}.jsonl")] for sp in SPLITS}
    vids = {sp: {r["metadata"]["video_id"] for r in rows} for sp, rows in v1.items()}
    assert not (vids["train"] & vids["test"]) and not (vids["train"] & vids["val"]) and not (vids["val"] & vids["test"])
    pool = {r["video_id"] for r in csv.DictReader(open(V1_POOL))}
    items = [json.loads(l) for l in open(f"{DEP}/data/items.jsonl")]
    rel = {x["video_id"] for x in items}
    cand = {r["video_id"] for r in csv.DictReader(open(f"{DEP}/meta/candidate_videos.csv"))}

    def split_of(v):
        s = [sp for sp in SPLITS if v in vids[sp]]
        return s[0] if s else "not_in_tc3vlm"

    chunks = defaultdict(list)
    v1_text = defaultdict(list)
    for sp, rows in v1.items():
        for r in rows:
            v = r["metadata"]["video_id"]
            chunks[v].append((r["start_time"], r["end_time"]))
            v1_text[v].append(re.sub(r"^<video>\n", "", r["conversations"][0]["value"]).lower())
            v1_text[v].append(r["conversations"][1]["value"].lower())

    per_item, time_overlap = {}, Counter()
    sims = []
    for x in items:
        a, b = x["segment"]["t_start_s"], x["segment"]["t_end_s"]
        inside = any(cs < b and a < ce for cs, ce in chunks.get(x["video_id"], []))
        time_overlap[(split_of(x["video_id"]), inside)] += 1
        per_item[x["item_id"]] = split_of(x["video_id"])
        for q in x["questions"]:
            for text in (q["question"], q.get("answer_normalized") or q.get("answer") or ""):
                if not text or text == "REFUSE":
                    continue
                t = text.lower()
                m = max((difflib.SequenceMatcher(None, t, u).ratio() for u in v1_text.get(x["video_id"], [])), default=0.0)
                sims.append(m)
    res = {
        "tc3vlm_videos": {sp: len(v) for sp, v in vids.items()}, "tc3vlm_download_pool": len(pool),
        "candidate_videos_407_in_tc3vlm_pool": len(cand & pool),
        "released_videos": len(rel),
        "released_videos_by_tc3vlm_split": dict(Counter(split_of(v) for v in rel)),
        "released_items_by_tc3vlm_split": dict(Counter(per_item.values())),
        "items_whose_segment_lies_in_a_tc3vlm_qa_time_range": {f"{k[0]}|{k[1]}": n for k, n in time_overlap.items()},
        "text_similarity_to_same_video_tc3vlm_qa": {
            "n_texts": len(sims), "max": round(max(sims), 3),
            ">=0.9": sum(s >= .9 for s in sims), ">=0.8": sum(s >= .8 for s in sims), ">=0.7": sum(s >= .7 for s in sims)},
        "per_item_tc3vlm_split": per_item,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_item_tc3vlm_split"}, indent=1))


if __name__ == "__main__":
    main()
