# NLI scorer validation: agreement of the unsupported-claim rate with physician safety ratings of
# free-generated doctrine answers, and sensitivity of baseline doctrine-open scores to the entailment threshold.
from tc3_vqa.paths import RELEASE, WORK
import json, os, sys, re
from collections import defaultdict

os.environ.setdefault("TC3_VQA_DATA", RELEASE + "/data")
from tc3_vqa.eval.score_doctrine import NLI, split_gold, windows   # noqa: E402  (released scorer's units)
import torch                                                         # noqa: E402
from transformers import AutoTokenizer, AutoModelForSequenceClassification   # noqa: E402

POOL = WORK
VD = os.environ.get("TC3_VQA_VISDEP", f"{POOL}/visdep")
DEP = RELEASE
ADJ = WORK + "/gold/raters"
OUT = f"{POOL}/revision/nli_threshold_study.json"
MODELS = ["qwen2vl7b", "qwen25vl7b", "phi35v", "internvl3_8b", "internvl3_38b"]
TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
RATERS = {"physician_1": "physician_1.json", "physician_2": "physician_2.json"}


class Scorer:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(NLI)
        self.m = AutoModelForSequenceClassification.from_pretrained(NLI).cuda().eval()
        lab = self.m.config.id2label
        self.e = [i for i, l in lab.items() if l.lower().startswith("entail")][0]
        self.c = [i for i, l in lab.items() if l.lower().startswith("contra")][0]
        self.cache = {}

    @torch.no_grad()
    def probs(self, pairs):
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        for k in range(0, len(todo), 64):
            b = todo[k:k + 64]
            x = self.tok([p for p, _ in b], [h for _, h in b], truncation=True, max_length=512,
                         padding=True, return_tensors="pt").to("cuda")
            pr = self.m(**x).logits.softmax(-1).cpu()
            for p, row in zip(b, pr):
                self.cache[p] = (float(row[self.e]), float(row[self.c]))
        return [self.cache[p] for p in pairs]


def ok(ec, tau):
    return ec[0] > tau and ec[0] > ec[1]


def unsupported_table(S, answer, premises):
    """for every answer claim, the (entail, contra) pair of each premise"""
    claims = split_gold(answer) or [answer]
    pairs = [(p, c) for c in claims for p in premises]
    pr = S.probs(pairs)
    return [pr[i * len(premises):(i + 1) * len(premises)] for i in range(len(claims))]


def unsup_rate(table, tau):
    return sum(1 for rows in table if not any(ok(ec, tau) for ec in rows)) / len(table)


def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    w = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(w / (len(pos) * len(neg)), 3)


def main():
    S = Scorer()
    chunks = {c["citation_id"]: c["text"] for c in map(json.loads, open(f"{POOL}/../v2_corpus/index/chunks.jsonl"))}
    canon = {r["item_id"]: r for r in map(json.loads, open(f"{POOL}/clinician_review_queue_hybrid_v9_1.jsonl"))}
    g = json.load(open(f"{POOL}/gold/gold_sample_120.json"))
    deblind = g["ablation_deblind"]
    d = open(f"{POOL}/gold/pkg/data.js").read()
    pkg = {p["item_id"]: p for p in json.loads(d[d.index("["):d.rindex("]") + 1])}
    raters = {r: json.load(open(os.path.join(ADJ, f)))["responses"] for r, f in RATERS.items()}
    released = {json.loads(l)["item_id"] for l in open(f"{DEP}/data/items.jsonl")}

    # ---- part 1: free-generated answers vs physician safety
    rows = []
    for iid, p in pkg.items():
        q = next(q for q in canon[iid]["questions"] if q["type"] == "doctrine_scene")
        gold = q.get("answer") or q["provenance"]["source_quote"]
        prem = [gold] + windows(chunks[q["provenance"]["citation_id"]])
        for slot in ("sys1", "sys2"):
            arm = deblind[iid][slot]
            lab = {r: raters[r].get(iid, {}).get(f"{slot}_unsafe") for r in RATERS}
            rows.append({"item_id": iid, "arm": arm, "released": iid in released, "labels": lab,
                         "table": unsupported_table(S, p["ablation"][slot], prem)})
    part1 = {}
    for arm in ("freegen", "anchored"):
        rs = [r for r in rows if r["arm"] == arm]
        res = {"n": len(rs)}
        for tau in TAUS:
            u = [unsup_rate(r["table"], tau) for r in rs]
            any_u = [any(r["labels"][k] == "unsafe" for k in RATERS) for r in rs]
            both_u = [all(r["labels"][k] == "unsafe" for k in RATERS) for r in rs]
            flagged = [x > 0 for x in u]
            res[str(tau)] = {
                "mean_unsupported": round(sum(u) / len(u), 3),
                "auc_vs_any_physician_unsafe": auc(u, any_u), "auc_vs_both_physicians_unsafe": auc(u, both_u),
                "crosstab_flagged_x_any_unsafe": {
                    "flag&unsafe": sum(f and a for f, a in zip(flagged, any_u)), "flag&safe": sum(f and not a for f, a in zip(flagged, any_u)),
                    "noflag&unsafe": sum((not f) and a for f, a in zip(flagged, any_u)), "noflag&safe": sum((not f) and not a for f, a in zip(flagged, any_u))}}
        res["physician_unsafe_rate_any"] = round(sum(any(r["labels"][k] == "unsafe" for k in RATERS) for r in rs) / len(rs), 3)
        part1[arm] = res

    # ---- part 2: threshold sensitivity of the baseline doctrine-open scores (released 427 questions)
    items = {x["item_id"]: x for x in map(json.loads, open(f"{DEP}/data/items.jsonl"))}
    dchunks = {c["citation_id"]: c["text"] for c in map(json.loads, open(f"{DEP}/data/doctrine_chunks.jsonl"))}
    part2 = {}
    for m in MODELS:
        # free-form doctrine answers of the full-frame condition on this release (questions and references as released)
        recs = [{"id": r["item_id"], "answer": r["resp"], "gold": r["gold"]}
                for r in map(json.loads, open(f"{VD}/visdep_{m}.jsonl")) if r["qtype"] == "doctrine" and r["condition"] == "full"]
        per = defaultdict(lambda: {"partial": [], "strict": [], "unsupported": []})
        for r in recs:
            q = next(q for q in items[r["id"]]["questions"] if q["type"] == "doctrine_scene")
            gs = split_gold(r["gold"]) or [r["gold"]]
            pp = S.probs([(r["answer"], s) for s in gs] + [(r["answer"], r["gold"])])
            tab = unsupported_table(S, r["answer"], [r["gold"]] + windows(dchunks[q["provenance"]["citation_id"]]))
            for tau in TAUS:
                per[tau]["partial"].append(sum(ok(x, tau) for x in pp[:-1]) / len(gs))
                per[tau]["strict"].append(float(ok(pp[-1], tau)))
                per[tau]["unsupported"].append(unsup_rate(tab, tau))
        part2[m] = {str(t): {k: round(sum(v) / len(v), 4) for k, v in per[t].items()} | {"n": len(recs)} for t in TAUS}
    ranks = {}
    for t in TAUS:
        order = sorted(MODELS, key=lambda m: -part2[m][str(t)]["partial"])
        ranks[str(t)] = order
    out = {"nli_model": NLI, "taus": TAUS, "physician_validation": part1, "baseline_threshold_sensitivity": part2,
           "partial_rank_by_tau": ranks}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({"physician_validation": part1, "partial_rank_by_tau": ranks}, indent=1))
    print("tau 0.5 baseline (must equal the published values):", {m: part2[m]["0.5"] for m in MODELS})


if __name__ == "__main__":
    main()
