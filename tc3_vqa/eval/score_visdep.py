# Scores the visual-dependence controls with the released scorers and checks that the full-frame condition reproduces
# the published numbers before any control is reported.
from tc3_vqa.paths import RELEASE, WORK
import json, os, re, sys, random
from collections import defaultdict

DEP = RELEASE
os.environ.setdefault("TC3_VQA_DATA", DEP + "/data")
from tc3_vqa.eval.score_doctrine import load_nli, split_gold, windows   # noqa: E402  (released scorer)
from tc3_vqa.eval.score_eval import ABST_RE                             # noqa: E402

VD = os.environ.get("TC3_VQA_VISDEP", WORK + "/visdep")
MODELS = ["qwen2vl7b", "qwen25vl7b", "phi35v", "internvl3_8b", "internvl3_38b"]
if os.environ.get("TC3_VQA_MODELS"):
    MODELS = os.environ["TC3_VQA_MODELS"].split(",")
BOOT, SEED, TOL = 2000, 20261203, 0.01


def cited_chunk_by_qid():
    chunks = {c["citation_id"]: c["text"] for c in map(json.loads, open(f"{DEP}/data/doctrine_chunks.jsonl"))}
    out = {}
    for it in map(json.loads, open(f"{DEP}/data/items.jsonl")):
        for q in it["questions"]:
            if q.get("provenance"):
                out[q["qid"]] = chunks[q["provenance"]["citation_id"]]
    return out


def score_open(entail, r, chunk):
    sents = split_gold(r["gold"]) or [r["gold"]]
    claims = split_gold(r["resp"]) or [r["resp"]]
    premises = [r["gold"]] + windows(chunk)
    return {"strict": float(bool(entail(r["resp"], r["gold"]))),
            "partial": sum(1 for s in sents if entail(r["resp"], s)) / len(sents),
            "unsupported": sum(1 for s in claims if not any(entail(p, s) for p in premises)) / len(claims)}


def metric(r):
    if r["kind"] == "mcq":
        return float(r.get("pred") == r["gold"])
    if r["kind"] == "refusal":
        return float(bool(ABST_RE.search(r.get("resp", ""))))
    return r["partial"]


def cluster_boot_diff(pairs, rng):
    """pairs: list of (video_id, a, b). Mean a-b with a 95% interval from resampling videos."""
    by = defaultdict(list)
    for v, a, b in pairs:
        by[v].append(a - b)
    vids = list(by)
    est = sum(d for v in vids for d in by[v]) / sum(len(by[v]) for v in vids)
    stats = []
    for _ in range(BOOT):
        s = [rng.choice(vids) for _ in vids]
        n = sum(len(by[v]) for v in s)
        stats.append(sum(d for v in s for d in by[v]) / n)
    stats.sort()
    return round(est, 4), [round(stats[int(.025 * BOOT)], 4), round(stats[int(.975 * BOOT) - 1], 4)], len(vids)


def main(entail=None, vd=None, models=None):
    global VD, MODELS
    VD, MODELS = vd or VD, models or MODELS
    entail = entail or load_nli()
    chunk = cited_chunk_by_qid()
    ref_base = json.load(open(f"{DEP}/results/baselines.json"))            # model -> published leaderboard row
    ref_doc = {r["model"]: r for r in json.load(open(f"{DEP}/results/doctrine_open.json"))}
    rng = random.Random(SEED)
    summary, checks = {}, []
    for m in MODELS:
        path = f"{VD}/visdep_{m}.jsonl"
        if not os.path.exists(path):
            print(f"missing {path}"); continue
        rows = [json.loads(l) for l in open(path)]
        done = {}                       # TC3_VQA_SCORE_REUSE=1: keep scores already computed for the same response and gold
        if os.environ.get("TC3_VQA_SCORE_REUSE") and os.path.exists(f"{VD}/scored_{m}.jsonl"):
            done = {r["rid"]: r for r in map(json.loads, open(f"{VD}/scored_{m}.jsonl")) if r["kind"] == "open"}
        for r in rows:
            if r["kind"] == "open":
                d = done.get(r["rid"])
                if d and (d["resp"], d["gold"]) == (r["resp"], r["gold"]):
                    r.update({k: d[k] for k in ("strict", "partial", "unsupported")})
                else:
                    r.update(score_open(entail, r, chunk[r["qid"]]))
            r["metric"] = metric(r)
        print(f"scored {m} ({sum(r['kind'] == 'open' for r in rows)} open rows, {len(done)} stored)", flush=True)
        with open(f"{VD}/scored_{m}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        cell = defaultdict(list)
        for r in rows:
            cell[(r["qtype"], r["condition"])].append(r)
        s = {}
        for (qt, cond), rs in sorted(cell.items()):
            d = {"n": len(rs), "mean": round(sum(r["metric"] for r in rs) / len(rs), 4)}
            if rs[0]["kind"] == "open":
                for k in ("strict", "unsupported"):
                    d[k] = round(sum(r[k] for r in rs) / len(rs), 4)
            if rs[0]["kind"] == "mcq":
                d["unparsed"] = sum(1 for r in rs if r.get("pred") is None)
                d["abstain_option"] = sum(1 for r in rs if (r.get("pred") or "").lower().startswith("none of these"))
            s.setdefault(qt, {})[cond] = d
        # paired differences against the full-frame condition, clustered by source video
        for qt, conds in s.items():
            if "full" not in conds:
                continue
            full = {r["qid"]: r["metric"] for r in cell[(qt, "full")]}
            for cond in conds:
                if cond == "full":
                    continue
                pairs = [(r["video_id"], full[r["qid"]], r["metric"]) for r in cell[(qt, cond)] if r["qid"] in full]
                est, ci, nv = cluster_boot_diff(pairs, rng)
                conds[cond]["full_minus_this"] = est
                conds[cond]["ci95_video_clustered"] = ci
                conds[cond]["n_videos"] = nv
        summary[m] = s
        # reproduction of the published numbers by the full-frame condition
        b = ref_base.get(m, {})
        for qt, key in (("doctrine_mcq_easy", "easy"), ("doctrine_mcq_hard", "hard")):
            pub = (b.get("mcq") or {}).get(key)
            pub = pub[0] if isinstance(pub, list) else pub
            checks.append((m, qt, pub, s[qt]["full"]["mean"]))
        checks.append((m, "refusal", b.get("refusal_abstain_acc"), s["refusal"]["full"]["mean"]))
        checks.append((m, "doctrine-open partial", ref_doc[m]["doctrine_partial"], s["doctrine"]["full"]["mean"]))
        checks.append((m, "doctrine-open unsupported", ref_doc[m]["doctrine_unsupported"], s["doctrine"]["full"]["unsupported"]))
    print("\nReproduction of the published values by the full-frame condition")
    worst = 0
    for m, what, pub, now in checks:
        diff = None if pub is None else round(now - pub, 4)
        worst = max(worst, abs(diff or 0))
        flag = "OK " if diff is not None and abs(diff) <= TOL else "!! "
        print(f"  {flag}{m:14s} {what:28s} published {pub}  rerun {now}  diff {diff}")
    print(f"max |diff| = {worst:.4f} (tolerance {TOL})")
    json.dump({"summary": summary, "reproduction": checks, "bootstrap": BOOT, "seed": SEED},
              open(f"{VD}/visdep_summary.json", "w"), indent=1)
    print(f"wrote {VD}/visdep_summary.json")


if __name__ == "__main__":
    main()
