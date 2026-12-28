# Recomputes the NLI release gate (tau 0.5) for every released cited answer, so per-answer scores
# can be deposited. Premise = windows of the cited chunk (a subset of the concept corpus C, so passing here implies
# passing against C). Sentence split and the 15-character rule follow nli_gate_concept.py.
from tc3_vqa.paths import RELEASE, WORK
import json, os, re, sys
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

os.environ.setdefault("TC3_VQA_DATA", RELEASE + "/data")
from tc3_vqa.eval.score_doctrine import NLI, windows          # noqa: E402

DEP = RELEASE + "/data"   # deposit data dir to score
OUT = WORK + "/revision/nli_gate_released.json"
TAU = 0.5
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def sents(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 15] or [text]


@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(NLI)
    m = AutoModelForSequenceClassification.from_pretrained(NLI).to(DEV).eval()
    ent = [i for i, l in m.config.id2label.items() if l.lower().startswith("entail")][0]
    chunks = {c["citation_id"]: c["text"] for c in map(json.loads, open(f"{DEP}/doctrine_chunks.jsonl"))}
    cache = {}

    def p_ent(prem, hyp):
        k = (prem, hyp)
        if k not in cache:
            x = tok(prem, hyp, truncation=True, max_length=512, return_tensors="pt").to(DEV)
            cache[k] = float(m(**x).logits.softmax(-1)[0, ent])
        return cache[k]

    rows = []
    for it in map(json.loads, open(f"{DEP}/items.jsonl")):
        for q in it["questions"]:
            p = q.get("provenance") or {}
            if "char_start" not in p:
                continue
            r = q.get("answer_normalized") or q["answer"]
            prem = windows(chunks[p["citation_id"]])
            per = [max(p_ent(w, s) for w in prem) for s in sents(r)]
            rows.append({"qid": q["qid"], "type": q["type"], "citation_id": p["citation_id"], "n_sentences": len(per),
                         "min_sentence_entailment": round(min(per), 4), "pass": min(per) >= TAU})
    n_pass = sum(r["pass"] for r in rows)
    out = {"nli_model": NLI, "tau": TAU, "premise": "windows of the cited chunk", "n": len(rows), "n_pass": n_pass,
           "rows": rows}
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"{n_pass}/{len(rows)} pass at tau {TAU}")
    for r in sorted(rows, key=lambda r: r["min_sentence_entailment"])[:15]:
        print(r)


if __name__ == "__main__":
    main()
