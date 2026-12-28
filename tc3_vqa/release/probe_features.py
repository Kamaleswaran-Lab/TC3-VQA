# Package-only example (no video, no GPU): trains a linear probe on the frozen image features to predict the concept of
# each answerable item, on the released video split, and reports test accuracy and macro accuracy over concepts.
# Usage: python scripts/probe_features.py [--encoder siglip_so400m_384]
import argparse, csv, json, os
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="siglip_so400m_384", choices=["clip_vit_l14_336", "siglip_so400m_384", "dinov2_large"])
    a = ap.parse_args()
    z = np.load(os.path.join(ROOT, "data", "frame_features.npz"))
    row = {f: i for i, f in enumerate(z["frame_ids"])}
    feats = z[a.encoder].astype(np.float32)
    split = {r["item_id"]: r["split"] for r in csv.DictReader(open(os.path.join(ROOT, "meta", "splits", "video_split.csv")))}
    X, y, s = [], [], []
    for it in map(json.loads, open(os.path.join(ROOT, "data", "items.jsonl"))):
        if it["task_type"] != "answerable":
            continue
        idx = [row[f["frame_id"]] for f in it["frame_refs"] if f["frame_id"] in row]
        if not idx:                                   # sources released without features (data/frame_features.json)
            continue
        v = feats[idx].mean(0)                                                  # mean over the item's frames
        X.append(v / np.linalg.norm(v)); y.append(it["concept_id"]); s.append(split[it["item_id"]])
    X, y, s = np.array(X), np.array(y), np.array(s)
    tr, te = np.isin(s, ["train", "val"]), s == "test"
    clf = LogisticRegression(max_iter=2000, C=10.0).fit(X[tr], y[tr])
    pred = clf.predict(X[te])
    per = defaultdict(list)
    for g, p in zip(y[te], pred):
        per[g].append(g == p)
    print(f"{a.encoder}: train {tr.sum()} items, test {te.sum()} items (video split)")
    print(f"test accuracy {np.mean(pred == y[te]):.3f}, macro over {len(per)} concepts {np.mean([np.mean(v) for v in per.values()]):.3f}")
    for c, v in sorted(per.items()):
        print(f"  {c:28s} {np.mean(v):.2f}  (n={len(v)})")


if __name__ == "__main__":
    main()
