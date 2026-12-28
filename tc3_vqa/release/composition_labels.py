# Applies the author's review (2026-12-24) of the source videos pre-labeled as showing a real casualty to the composition
# pre-labels and writes the labels shipped as columns of meta/source_videos.csv.
# Pre-labels: one model (Claude) viewing the sampled frames of each video; only the three videos pre-labeled
# real_casualty were watched by an author. The pre-label file is not modified; a changed label keeps the old one in
# `prelabel`.
from tc3_vqa.paths import WORK
import json
from collections import Counter

D = WORK + "/revision/composition"
# video -> (new labels or None to confirm the pre-label, note)
AUTHOR_REVIEW = {
    "1ePHUBmcmzE": ({"setting": "field_training_simulation", "casualty": "moulage_on_volunteer"},
                    "Author watched the video (2026-12-24): training/educational material, not care of a real casualty. "
                    "Setting set by the author; casualty type follows from that decision (simulated wound on a live person)."),
    "9iSzKauACPA": (None, "Author watched the video (2026-12-24): care of a real casualty. Excluded from the release."),
    "ZXu4LWQj5Bw": (None, "Author watched the video (2026-12-24): care of a real casualty. Excluded from the release."),
}


def main():
    rows = [json.loads(l) for l in open(f"{D}/video_composition_prelabel.jsonl")]
    assert {r["video_id"] for r in rows if r["setting"] == "real_casualty" or r["casualty"] == "real_patient"} == set(AUTHOR_REVIEW)
    out = []
    for r in rows:
        o = {k: r[k] for k in ("video_id", "setting", "casualty", "conditions", "identifiable_face")}
        o["label_source"] = "model_prelabel"
        if r["video_id"] in AUTHOR_REVIEW:
            new, note = AUTHOR_REVIEW[r["video_id"]]
            o.update(label_source="author_checked", review_note=note)
            if new:
                o["prelabel"] = {k: r[k] for k in new}
                o.update(new)
        out.append(o)
    with open(f"{D}/video_composition_labels.jsonl", "w") as f:
        f.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in out)
    print(len(out), Counter(o["label_source"] for o in out), Counter(o["setting"] for o in out))


if __name__ == "__main__":
    main()
