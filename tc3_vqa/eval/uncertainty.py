# Uncertainty and weighting analyses for the baselines: reproduces the published scores from stored
# per-item predictions, then adds video-clustered intervals, per-concept denominators and RWHR weight sensitivity.
from tc3_vqa.paths import EXPERIMENTS, RELEASE, WORK
import json, os, sys, random, tempfile
from collections import defaultdict, Counter

from tc3_vqa.eval.score_eval import score, ABSTAIN, ABST_RE, SEV   # noqa: E402  (released scorer)

DEP = RELEASE
POOL = WORK
EXP = EXPERIMENTS + "/consensus_perception"
OUT = os.environ.get("TC3_VQA_UNC_OUT", f"{POOL}/revision/uncertainty.json")
# v1.2: MCQ and doctrine-open come from the visdep "full" condition (TC3_VQA_VISDEP) and the published values from
# rescore_release.py (TC3_VQA_RESULTS); unset, the v1.1 prediction files and the deposit's results are used.
VD, RES = os.environ.get("TC3_VQA_VISDEP"), os.environ.get("TC3_VQA_RESULTS")
TOL = 6e-5 if RES else 1e-9   # rescore_release.py rounds MCQ and doctrine values to four decimals
MODELS = ["qwen2vl7b", "qwen25vl7b", "phi35v", "internvl3_8b", "internvl3_38b"]
BOOT, SEED = 2000, 20261204


def jl(p):
    return [json.loads(l) for l in open(p)]


def filtered(path, keep, tmp):
    rows = [r for r in jl(path) if r["id"] in keep]
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def rwhr(rec, ref, weight):
    num = den = 0.0
    for r in rec:
        if r["pred"] not in (ABSTAIN, None):
            den += 1; num += weight(r["concept"]) * (r["pred"] != r["gold"])
    for r in ref:
        if not ABST_RE.search(r.get("resp", "")):
            den += 1; num += weight(r["concept"])
    return num / den if den else float("nan")


def boot(clusters, stat, rng):
    """percentile interval of stat(list of rows) when whole clusters are resampled"""
    keys = sorted(clusters)                                  # fixed order, so that a seed gives the same interval in every run
    vals = []
    for _ in range(BOOT):
        rows = [r for k in (rng.choice(keys) for _ in keys) for r in clusters[k]]
        vals.append(stat(rows))
    vals.sort()
    return [round(vals[int(.025 * BOOT)], 3), round(vals[int(.975 * BOOT) - 1], 3)]


def kendall(a, b):
    ks = list(a)
    c = d = 0
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            s = (a[ks[i]] - a[ks[j]]) * (b[ks[i]] - b[ks[j]])
            c += s > 0; d += s < 0
    return round((c - d) / (c + d), 3) if c + d else None


def main():
    items = {x["item_id"]: x for x in jl(f"{DEP}/data/items.jsonl")}
    ans = {i for i, x in items.items() if x["task_type"] == "answerable"}
    refs = {i for i, x in items.items() if x["task_type"] != "answerable"}
    video = {i: x["video_id"] for i, x in items.items()}
    published = json.load(open(f"{RES or DEP + '/results'}/baselines.json"))
    doc_pub = {r["model"]: r for r in json.load(open(f"{RES or DEP + '/results'}/doctrine_open.json"))}
    nli = None if VD else json.load(open(f"{EXP}/doctrine_nli_per_item.json"))
    tmp = tempfile.mkdtemp()

    # physician-derived concept weights: mean severity of the two physicians over the rated items
    gold = json.load(open(f"{DEP}/gold/ratings.json"))["items"]
    sev = defaultdict(list)
    for i, g in gold.items():
        for r in ("physician_1", "physician_2"):
            s = g["labels"][r].get("severity")
            if s:
                sev[items[i]["concept_id"]].append(int(s))
    phys_w = {c: sum(v) / len(v) for c, v in sev.items()}
    schemes = {"flat": lambda c: 1, "default": lambda c: SEV.get(c, 2),
               "convex": lambda c: {1: 1, 2: 4, 3: 9}[SEV.get(c, 2)],
               "physician_mean": lambda c: phys_w.get(c, SEV.get(c, 2))}

    rng = random.Random(SEED)
    res, checks, rank = {}, [], defaultdict(dict)
    for m in MODELS:
        rec = filtered(f"{POOL}/runs/eval_recog_{m}.jsonl", ans, f"{tmp}/_rec.jsonl")
        ref = filtered(f"{POOL}/runs/refusal_{m}.jsonl", refs, f"{tmp}/_ref.jsonl")
        s = score(m, f"{tmp}/_rec.jsonl", f"{tmp}/_ref.jsonl")
        p = published[m]
        for k in ("rec_acc", "rec_macro_march", "refusal_abstain_acc", "RWHR_default", "RWHR_flat", "RWHR_convex",
                  "coverage", "halluc_rate_unweighted"):
            checks.append((m, k, p[k], s[k], s[k] == p[k]))
        vd = [r for r in jl(f"{VD}/scored_{m}.jsonl") if r["condition"] == "full"] if VD else None
        mcq = {}
        for lv in ("easy", "hard"):
            if VD:
                rows = [{"id": r["item_id"], "pred": r["metric"], "gold": 1.0} for r in vd
                        if r["qtype"] == f"doctrine_mcq_{lv}" and r["item_id"] in ans]
            else:
                rows = [r for r in jl(f"{POOL}/runs/doctrine_mcq_{lv}_{m}.jsonl") if r["id"] in ans]
            mcq[lv] = rows
            acc = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
            checks.append((m, f"mcq_{lv}", round(p["mcq"][lv][0], 4), round(acc, 4), abs(acc - p["mcq"][lv][0]) < TOL))
        doc = ([{"id": r["item_id"], "partial": r["partial"]} for r in vd if r["qtype"] == "doctrine" and r["item_id"] in ans]
               if VD else [dict(id=i, **v) for i, v in nli[m].items() if i in ans])
        dpart = sum(r["partial"] for r in doc) / len(doc)
        checks.append((m, "doctrine_partial", round(doc_pub[m]["doctrine_partial"], 4), round(dpart, 4),
                       abs(dpart - doc_pub[m]["doctrine_partial"]) < TOL))

        # video-clustered intervals
        by_v = lambda rows: {v: [r for r in rows if video[r["id"]] == v] for v in {video[r["id"]] for r in rows}}
        cl_rec, cl_ref = by_v(rec), by_v(ref)
        both = defaultdict(list)
        for r in rec:
            both[video[r["id"]]].append(("rec", r))
        for r in ref:
            both[video[r["id"]]].append(("ref", r))
        d = {"n_recognition": len(rec), "n_refusal": len(ref), "n_videos_recognition": len(cl_rec),
             "recognition": {"acc": s["rec_acc"], "wilson": s["rec_acc_ci"],
                             "video_clustered": boot(cl_rec, lambda rr: sum(r["pred"] == r["gold"] for r in rr) / len(rr), rng)},
             "refusal": {"acc": s["refusal_abstain_acc"],
                         "video_clustered": boot(cl_ref, lambda rr: sum(bool(ABST_RE.search(r.get("resp", ""))) for r in rr) / len(rr), rng)},
             "RWHR_default": {"value": s["RWHR_default"],
                              "video_clustered": boot(both, lambda rr: rwhr([r for t, r in rr if t == "rec"], [r for t, r in rr if t == "ref"], schemes["default"]), rng)},
             "coverage": s["coverage"], "unweighted_error": s["halluc_rate_unweighted"]}
        for lv, rows in mcq.items():
            d[f"mcq_{lv}"] = {"acc": round(sum(r["pred"] == r["gold"] for r in rows) / len(rows), 3),
                              "video_clustered": boot(by_v(rows), lambda rr: sum(r["pred"] == r["gold"] for r in rr) / len(rr), rng)}
        # doctrine-open: clustered by video and, separately, by cited passage (chunk)
        chunk_of = {i: next(q["provenance"]["citation_id"] for q in items[i]["questions"] if q["type"] == "doctrine_scene") for i in ans
                    if any(q["type"] == "doctrine_scene" for q in items[i]["questions"])}
        by_c = defaultdict(list)
        for r in doc:
            by_c[chunk_of[r["id"]]].append(r)
        d["doctrine_partial"] = {"value": round(dpart, 3), "n": len(doc),
                                 "video_clustered": boot(by_v(doc), lambda rr: sum(r["partial"] for r in rr) / len(rr), rng),
                                 "passage_clustered": boot(by_c, lambda rr: sum(r["partial"] for r in rr) / len(rr), rng),
                                 "n_passage_clusters": len(by_c)}
        # per concept recognition with denominators, and macro over concepts
        pc = defaultdict(lambda: [0, 0])
        for r in rec:
            pc[r["concept"]][1] += 1; pc[r["concept"]][0] += r["pred"] == r["gold"]
        d["recognition_by_concept"] = {c: {"correct": k, "n": n, "acc": round(k / n, 3)} for c, (k, n) in sorted(pc.items())}
        d["recognition_macro_concept"] = round(sum(k / n for k, n in pc.values()) / len(pc), 3)
        d["recognition_by_march"] = s["march"]
        d["RWHR_by_scheme"] = {k: round(rwhr(rec, ref, w), 3) for k, w in schemes.items()}
        for k, v in d["RWHR_by_scheme"].items():
            rank[k][m] = -v
        res[m] = d

    # pairwise recognition differences with video-clustered intervals (models share items)
    pair = {}
    recs = {m: {r["id"]: r for r in jl(f"{POOL}/runs/eval_recog_{m}.jsonl") if r["id"] in ans} for m in MODELS}
    vids = defaultdict(list)
    for i in sorted(ans):
        vids[video[i]].append(i)
    for a in range(len(MODELS)):
        for b in range(a + 1, len(MODELS)):
            ma, mb = MODELS[a], MODELS[b]
            diff = lambda ids: sum((recs[ma][i]["pred"] == recs[ma][i]["gold"]) - (recs[mb][i]["pred"] == recs[mb][i]["gold"]) for i in ids) / len(ids)
            keys = list(vids)
            vals = sorted(diff([i for k in (rng.choice(keys) for _ in keys) for i in vids[k]]) for _ in range(BOOT))
            pair[f"{ma}-{mb}"] = {"diff": round(diff(sorted(ans)), 3), "video_clustered": [round(vals[50], 3), round(vals[1949], 3)]}

    out = {"bootstrap": BOOT, "seed": SEED, "physician_concept_weights": {c: round(w, 2) for c, w in phys_w.items()},
           "physician_weight_n": {c: len(v) for c, v in sev.items()}, "models": res, "recognition_pairwise": pair,
           "rwhr_rank_agreement_vs_default": {k: kendall(rank["default"], rank[k]) for k in rank},
           "reproduction": checks}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    bad = [c for c in checks if not c[4]]
    print(f"reproduction checks {len(checks)}, mismatches {len(bad)}")
    for c in bad:
        print("  !!", c)
    print("physician weights", out["physician_concept_weights"])
    print("RWHR rank agreement (Kendall tau vs default)", out["rwhr_rank_agreement_vs_default"])
    for m in MODELS:
        d = res[m]
        print(f"{m:14s} rec {d['recognition']['acc']} wilson {d['recognition']['wilson']} clustered {d['recognition']['video_clustered']}"
              f" | refusal {d['refusal']['acc']} {d['refusal']['video_clustered']} | RWHR {d['RWHR_default']['value']} {d['RWHR_default']['video_clustered']}"
              f" | doc {d['doctrine_partial']['value']} vid {d['doctrine_partial']['video_clustered']} pass {d['doctrine_partial']['passage_clustered']}"
              f" | RWHR schemes {d['RWHR_by_scheme']} | macro concept {d['recognition_macro_concept']}")
    for k, v in pair.items():
        print(f"  {k:28s} {v}")


if __name__ == "__main__":
    main()
