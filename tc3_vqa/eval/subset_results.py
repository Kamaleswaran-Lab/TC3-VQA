# Results of the five checkpoints on the adjudicated subset, on strata of the automated checks and on the full release. Recognition uses the stored predictions; doctrine MCQ and doctrine-open use the full-frame rows
# of the visual-dependence run on the same release. Writes <out>/adjudicated_subset.json.
# Usage: python subset_results.py <deposit_dir> <visdep_dir> <out_dir>
from tc3_vqa.paths import WORK
import csv, json, sys

POOL = WORK
MODELS = ["qwen2vl7b", "qwen25vl7b", "phi35v", "internvl3_8b", "internvl3_38b"]


def mean(v):
    return [round(sum(v) / len(v), 4), len(v)] if v else [None, 0]


def main(dep, vd, out):
    items = {x["item_id"]: x for x in map(json.loads, open(f"{dep}/data/items.jsonl")) if x["task_type"] == "answerable"}
    sub = list(csv.DictReader(open(f"{dep}/meta/splits/adjudicated_subset.csv")))
    rated = {r["item_id"] for r in sub}
    unc = {r["qid"] for r in sub if r["uncertain"] == "True"}
    high = {r["item_id"] for r in csv.DictReader(open(f"{dep}/meta/splits/consensus_subset.csv"))}
    assert high == {i for i, x in items.items() if x["audit"]["concept_visible"] == "yes" and x["consensus_endorsements"] >= 5}
    split = {r["item_id"]: r["split"] for r in csv.DictReader(open(f"{dep}/meta/splits/video_split.csv"))}
    test = {i for i in items if split[i] == "test"}
    sets = {"full_release": set(items), "adjudicated_subset": rated, "not_reviewed": set(items) - rated,
            "model_consensus_subset": high, "partly_visible_or_3to4_endorsements": set(items) - high,
            "test_split": test, "test_split_adjudicated": test & rated, "test_split_model_consensus_subset": test & high}
    res = {"description": "accuracy or score, and number of questions, per model and item set; "
                          "'adjudicated_subset_without_uncertain' drops the questions marked uncertain (adjudication.uncertain, "
                          "for any reason); 'model_consensus_subset' is meta/splits/consensus_subset.csv; the 'test_split' sets "
                          "use meta/splits/video_split.csv. Recognition is one question per item, so it is dropped for an item "
                          "whose recognition question is marked uncertain",
           "items": {k: len(v) for k, v in sets.items()}, "uncertain_questions": len(unc), "models": {}}
    for m in MODELS:
        rec = {r["id"]: float(r["pred"] == r["gold"]) for r in map(json.loads, open(f"{POOL}/runs/eval_recog_{m}.jsonl")) if r["id"] in items}
        rows = [r for r in map(json.loads, open(f"{vd}/scored_{m}.jsonl")) if r["condition"] == "full"]
        assert len(rec) == len(items), (m, len(rec))
        tasks = {"recognition": [(i, f"{i}#0", v) for i, v in rec.items()]}
        for qt in ("doctrine_mcq_easy", "doctrine_mcq_hard", "doctrine", "reasoning", "how"):
            tasks[qt] = [(r["item_id"], r["qid"], r["metric"]) for r in rows if r["qtype"] == qt]
        tasks["doctrine_unsupported"] = [(r["item_id"], r["qid"], r["unsupported"]) for r in rows if r["qtype"] == "doctrine"]
        o = {}
        for name, ids in sets.items():
            o[name] = {t: mean([v for i, q, v in rs if i in ids]) for t, rs in tasks.items()}
        o["adjudicated_subset_without_uncertain"] = {t: mean([v for i, q, v in rs if i in rated and q not in unc])
                                                     for t, rs in tasks.items()}
        res["models"][m] = o
    json.dump(res, open(f"{out}/adjudicated_subset.json", "w"), indent=1)
    for m in MODELS:
        print(m, {k: v["recognition"] for k, v in res["models"][m].items()})


if __name__ == "__main__":
    main(*sys.argv[1:4])
