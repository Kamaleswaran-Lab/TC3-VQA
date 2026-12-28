# Rescores the five baselines on the items of a given deposit (v1.2 after the gate, span fixes and adjudication).
# Recognition and refusal inputs are unchanged since v1.1, so their stored predictions are subset to the released items
# and scored with the released score_eval.py. Doctrine MCQ and doctrine-open come from the full-frame condition of the
# visual-dependence run on the same deposit (score_visdep.py), because span fixes changed MCQ options and gold spans.
# First checks that subsetting to the v1.1 items reproduces the v1.1 published leaderboard.
# Usage: python rescore_release.py <deposit_dir> <visdep_dir> <out_dir>
from tc3_vqa.paths import PREVIOUS, WORK
import json, os, sys, importlib.util
sys.dont_write_bytecode = True          # do not leave __pycache__ inside the deposit

POOL = WORK
V11 = PREVIOUS
MODELS = ["qwen2vl7b", "qwen25vl7b", "phi35v", "internvl3_8b", "internvl3_38b"]
KEYS = ("rec_acc", "rec_macro_march", "refusal_abstain_acc", "RWHR_default", "RWHR_flat", "RWHR_convex")


def released(dep):
    items = [json.loads(l) for l in open(f"{dep}/data/items.jsonl")]
    return ({i["item_id"] for i in items if i["task_type"] == "answerable"},
            {i["item_id"] for i in items if i["task_type"] != "answerable"})


def subset_scores(score, dep, tmp):
    ans, refs = released(dep)
    out = {}
    for m in MODELS:
        rec = [r for r in map(json.loads, open(f"{POOL}/runs/eval_recog_{m}.jsonl")) if r["id"] in ans]
        ref = [r for r in map(json.loads, open(f"{POOL}/runs/refusal_{m}.jsonl")) if r["id"] in refs]
        assert len(rec) == len(ans) and len(ref) == len(refs), (m, len(rec), len(ans), len(ref), len(refs))
        rp, fp = f"{tmp}/recognition_{m}.jsonl", f"{tmp}/refusal_{m}.jsonl"
        for path, rows in ((rp, rec), (fp, ref)):
            with open(path, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
        out[m] = score(m, rp, fp)
    return out


def main(dep, vd, out):
    os.makedirs(out, exist_ok=True)
    spec = importlib.util.spec_from_file_location("score_eval", f"{dep}/eval/scripts/score_eval.py")
    se = importlib.util.module_from_spec(spec); spec.loader.exec_module(se)

    pub = json.load(open(f"{V11}/results/baselines.json"))
    v11 = subset_scores(se.score, V11, out)
    bad = [(m, k, pub[m][k], v11[m][k]) for m in MODELS for k in KEYS if abs(pub[m][k] - v11[m][k]) > 1e-9]
    assert not bad, f"v1.1 subset does not reproduce the published leaderboard: {bad}"
    print("v1.1 subset reproduces the published recognition, refusal and RWHR values")

    base = subset_scores(se.score, dep, out)
    vs = json.load(open(f"{vd}/visdep_summary.json"))["summary"] if os.path.exists(f"{vd}/visdep_summary.json") else {}
    doc = []
    for m in MODELS:
        s = vs.get(m)
        if not s:
            print(f"  no visdep summary for {m}: MCQ and doctrine-open left out"); continue
        base[m]["mcq"] = {lv: [s[f"doctrine_mcq_{lv}"]["full"]["mean"], s[f"doctrine_mcq_{lv}"]["full"]["n"]]
                          for lv in ("easy", "hard")}
        d = s["doctrine"]["full"]
        doc.append({"model": m, "n": d["n"], "doctrine_strict": d["strict"], "doctrine_partial": d["mean"],
                    "doctrine_unsupported": d["unsupported"]})
    json.dump(base, open(f"{out}/baselines.json", "w"), indent=1)
    json.dump(doc, open(f"{out}/doctrine_open.json", "w"), indent=1)
    for f in os.listdir(out):
        if f.startswith(("recognition_", "refusal_")):
            os.remove(f"{out}/{f}")
    print(f"{'model':14s} {'recog':>6} {'refuse':>6} {'RWHR':>6} {'easy':>6} {'hard':>6} {'doc':>6} {'unsup':>6}   (v1.1 in brackets)")
    pd = {r["model"]: r for r in json.load(open(f"{V11}/results/doctrine_open.json"))}
    dd = {r["model"]: r for r in doc}
    for m in MODELS:
        b, p = base[m], pub[m]
        row = [b["rec_acc"], b["refusal_abstain_acc"], b["RWHR_default"]]
        old = [p["rec_acc"], p["refusal_abstain_acc"], p["RWHR_default"]]
        if "mcq" in b:
            row += [b["mcq"]["easy"][0], b["mcq"]["hard"][0], dd[m]["doctrine_partial"], dd[m]["doctrine_unsupported"]]
            old += [p["mcq"]["easy"][0], p["mcq"]["hard"][0], pd[m]["doctrine_partial"], pd[m]["doctrine_unsupported"]]
        print(f"{m:14s} " + " ".join(f"{x:6.3f}" for x in row) + "   [" + " ".join(f"{x:.3f}" for x in old) + "]")
    print(f"wrote {out}/baselines.json, {out}/doctrine_open.json")


if __name__ == "__main__":
    main(*sys.argv[1:4])
