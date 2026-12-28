# Ceiling of the released doctrine-open scorer (gold answer submitted as the model answer).
from tc3_vqa.paths import RELEASE, WORK
import json, os, sys
os.environ.setdefault("TC3_VQA_DATA", RELEASE + "/data")
from tc3_vqa.eval.score_doctrine import load_nli, score_record
DEP = RELEASE + "/data"
entail = load_nli()
chunks = {c["citation_id"]: c["text"] for c in map(json.loads, open(f"{DEP}/doctrine_chunks.jsonl"))}
res = {}
for l in open(f"{DEP}/items.jsonl"):
    it = json.loads(l)
    if it["task_type"] != "answerable": continue
    for q in it["questions"]:
        if q["type"] not in ("doctrine_scene", "reasoning", "how"): continue
        r = {"answer": q["answer"], "gold": q["answer"]}
        s = score_record(entail, r, chunks[q["provenance"]["citation_id"]])
        res.setdefault(q["type"], []).append(s)
out = {t: {k: round(sum(float(x[k]) for x in v) / len(v), 4) for k in ("strict", "partial", "unsupported")} | {"n": len(v)}
       for t, v in res.items()}
print(json.dumps(out, indent=1))
json.dump(out, open(WORK + "/revision/nli_scorer_ceiling.json", "w"), indent=1)
