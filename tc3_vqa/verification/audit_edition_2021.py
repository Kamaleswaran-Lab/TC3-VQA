# Lists released answers quoted from the December 2021 CoTCCC guidelines for medical personnel whose text does not
# occur in the January 2024 CoTCCC guidelines, after whitespace, glyph and header normalization.
from tc3_vqa.paths import CORPUS, RELEASE, WORK
import json, re, sys, unicodedata
from tc3_vqa.release.answer_text import render

DEP = sys.argv[1] if len(sys.argv) > 1 else RELEASE
OUT = WORK + "/revision/edition_2021_vs_2024.json"
norm = lambda s: re.sub(r"[\s−–•.]+", " ", unicodedata.normalize("NFKC", s)).strip().lower()
t24 = norm(" ".join(render(json.loads(l)["text"]) for l in open(CORPUS + "/index/chunks.jsonl")
                     if json.loads(l)["source_id"] == "tccc_guidelines_2024_01_25"))
rows = []
for l in open(f"{DEP}/data/items.jsonl"):
    it = json.loads(l)
    for q in it["questions"]:
        p = q.get("provenance") or {}
        if p.get("source_id") == "tccc_guidelines_medical_personnel":
            rows.append({"qid": q["qid"], "concept_id": it["concept_id"], "type": q["type"],
                         "in_2024_verbatim": norm(render(q["answer"])) in t24, "answer": render(q["answer"])})
miss = [r for r in rows if not r["in_2024_verbatim"]]
json.dump({"n_cited_2021": len(rows), "n_not_in_2024": len(miss), "rows": rows}, open(OUT, "w"), indent=1, ensure_ascii=False)
print(len(rows), "cited from the 2021 edition;", len(miss), "not verbatim in 2024")
for t in sorted({r["answer"] for r in miss}):
    print(f"  [{sum(r['answer'] == t for r in miss)}] {t[:150]}")
