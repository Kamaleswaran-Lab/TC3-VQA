# Adds the pairs of the third and fourth duplicate-footage passes (2026-12-24) to revision/duplicate_footage.json and
# marks which pairs join two videos in one production group of the video split (build_splits.py reads `grouped`).
# Grouped: every pair judged same_footage in any pass, every uncertain pair for which grouping was recommended, and
# every pair flagged as the same production. The file of the first two passes is kept beside the new one and is the
# input, so the script can be rerun.
from tc3_vqa.paths import WORK
import json, os, shutil
from collections import Counter

REV = WORK + "/revision"
CUR, OLD = f"{REV}/duplicate_footage.json", f"{REV}/duplicate_footage_before_2026_12_24.json"
CHK = f"{REV}/duplicate_check_2026_12_24"


def main():
    if not os.path.exists(OLD):
        shutil.copy2(CUR, OLD)
    old = json.load(open(OLD))
    v3, v4 = json.load(open(f"{CHK}/verdicts.json")), json.load(open(f"{CHK}/verdicts_band2.json"))
    pairs = []
    for p in old["pairs"]:
        p = dict(p, **{"pass": 2 if p.get("found") == "second pass" else 1, "grouped": p["verdict"] == "same_footage"})
        p.pop("found", None)
        pairs.append(p)
    new = []
    for n, v in ((3, v3), (4, v4)):
        for p in v["pairs"] + v["incidental_findings"]:
            same_prod = p["verdict"] == "same_production" or bool(p.get("same_production"))
            grouped = p["verdict"] == "same_footage" or same_prod or (p["verdict"] == "uncertain" and bool(p.get("recommend_group")))
            if not grouped:
                continue
            sim = p.get("similarities", {})
            new.append({"video_a": p["video_a"], "video_b": p["video_b"], "pass": n, "verdict": p["verdict"],
                        "same_production": same_prod, "confidence": p.get("confidence"),
                        "candidate": p.get("in_candidate_list", True),      # false: seen while checking other pairs
                        "siglip_item_cosine": sim.get("item_siglip_max"),
                        "siglip_frame_cosine": sim.get("frame_siglip_max", sim.get("frame_siglip_max_all_frames")),
                        "dinov2_frame_cosine": sim.get("frame_dinov2_max", sim.get("frame_dinov2_max_all_frames")),
                        "split_before_regrouping": [p.get("current_split_a"), p.get("current_split_b")],
                        "reason": p["reason"], "grouped": True})
    key = lambda p: frozenset((p["video_a"], p["video_b"]))
    newkeys = {key(p) for p in new}
    for p in pairs:                                   # 2026-12-03 verdict contradicted by a later pass: grouping wins
        if p["verdict"] != "same_footage" and key(p) in newkeys:
            later = next(q for q in new if key(q) == key(p))
            p["superseded"] = f"pass {later['pass']} judged this pair {later['verdict']}; the videos are grouped"
    for i, p in enumerate(new, start=max(p["rank"] for p in pairs) + 1):
        p["rank"] = i
    c3, c4 = v3["counts"], v4["counts"]
    res = v4["residual_not_inspected"]
    out = {
        "note": "Reviewed pairs of source videos. Pairs with grouped = true join the two videos in one production group "
                "(column video_group of video_split.csv): the same recording, the same production session, or, for pairs "
                "with same_production = true, the same producer, set or animation series. Verdicts are visual judgments "
                "of sampled frames, not similarity cut-offs.",
        "passes": {
            "1": {"date": old["reviewed"], "compared": old["method"], "video_pairs_viewed": 19},
            "2": {"date": "2026-12-22", "compared": "every pair of answerable items from different videos with cosine >= 0.95 between "
                  "their mean SigLIP frame features; nine of the 15 pairs lay inside a group declared in pass 1 and six were new",
                  "item_pairs_viewed": 15},
            "3": {"date": v3["date"], "compared": "video pairs from different groups with item SigLIP >= 0.90, frame DINOv2 >= 0.85 "
                  "or frame SigLIP >= 0.93 over the frames of answerable items", "video_pairs_evaluated": c3["video_pairs_evaluated"],
                  "video_pairs_viewed": c3["candidate_video_pairs"], "by_verdict": c3["by_verdict"],
                  "same_scene_type_flagged_same_production": sum(1 for p in v3["pairs"] if p["verdict"] == "same_scene_type" and p.get("same_production"))},
            "4": {"date": v4["date"], "compared": "video pairs from different groups with item SigLIP in [0.85, 0.90), and pairs with "
                  "frame SigLIP >= 0.93 or frame DINOv2 >= 0.85 over all frames with features (886 frames of the 180 videos)",
                  "video_pairs_evaluated": c4["cross_group_released_video_pairs"], "video_pairs_viewed": c4["candidate_video_pairs"],
                  "by_verdict": c4["by_verdict"]}},
        "not_inspected": {
            "video_pairs": res["video_pairs_total"], "with_item_siglip_below_0.85": res["with_item_siglip_below_085"],
            "without_a_pair_of_answerable_items": res["without_any_answerable_item_pair"],
            "max_frame_siglip": res["max_frame_siglip_in_residual"], "max_frame_dinov2": res["max_frame_dinov2_in_residual"],
            "why_not_clean": "Only sampled frames were compared (about five per video, one for some videos). One same-recording pair "
                             "of pass 4 has an item similarity of 0.74 and was found only because both videos had a frame of the shared "
                             "clip; a shared clip without a sampled frame on one side leaves no trace in these similarities. Two pairs "
                             "were found outside the candidate lists while other pairs were checked."},
        "grouped_pairs_by_pass": dict(sorted(Counter(str(p["pass"]) for p in pairs + new if p["grouped"]).items())),
        "pairs": pairs + new}
    json.dump(out, open(CUR, "w"), indent=1)
    print("pairs", len(out["pairs"]), "| grouped by pass", out["grouped_pairs_by_pass"],
          "| new distinct video pairs", len(newkeys), "| superseded", sum("superseded" in p for p in pairs))


if __name__ == "__main__":
    main()
