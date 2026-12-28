# Builds the visual-dependence control inputs: every released question type under
# full frames, no image, frames from another item of the same concept, and frames from another concept.
from tc3_vqa.paths import RELEASE, WORK
import json, os, random
from collections import defaultdict

DEP = RELEASE
Q = WORK
OUT = os.environ.get("TC3_VQA_VISDEP", f"{Q}/visdep") + "/visdep_input.json"
SEED = 20261203


def main():
    items = {x["item_id"]: x for x in map(json.loads, open(f"{DEP}/data/items.jsonl"))}
    rec_in = {x["id"]: x for x in json.load(open(f"{Q}/eval_input.json"))["items"]}
    ref_in = {x["id"]: x for x in json.load(open(f"{Q}/refusal_input.json"))["items"]}
    other = {x["id"]: x["swapped_from"] for x in json.load(open(f"{Q}/eval_input_frameswap.json"))["items"]}

    ans = [i for i, x in items.items() if x["task_type"] == "answerable"]
    refs = [i for i, x in items.items() if x["task_type"] != "answerable"]
    frames = {i: rec_in[i]["frames"] for i in ans}
    frames.update({i: ref_in[i]["frames"] for i in refs})
    allframes = {**{i: x["frames"] for i, x in rec_in.items()}}          # donors may be any v9 answerable item

    # same-concept donor: another released answerable item of the same concept from a different video
    rng = random.Random(SEED)
    by_c = defaultdict(list)
    for i in sorted(ans):
        by_c[items[i]["concept_id"]].append(i)
    same, no_same = {}, []
    for i in sorted(ans):
        cand = [d for d in by_c[items[i]["concept_id"]] if items[d]["video_id"] != items[i]["video_id"]]
        if cand:
            same[i] = rng.choice(cand)
        else:
            no_same.append(i)
    for i in ans:
        assert items.get(other[i], {}).get("concept_id", rec_in[other[i]]["concept"]) != items[i]["concept_id"]

    rows = []

    def add(item_id, qid, qtype, kind, question, gold, cond, fr, **kw):
        it = items[item_id]
        rows.append({"rid": f"{qid}|{cond}", "qid": qid, "item_id": item_id, "video_id": it["video_id"],
                     "concept": it["concept_id"], "qtype": qtype, "kind": kind, "condition": cond,
                     "question": question, "gold": gold, "frames": fr,
                     "donor": kw.pop("donor", None), **kw})

    def conditions(i):
        c = [("full", frames[i], None), ("noimg", [], None), ("other_concept", allframes[other[i]], other[i])]
        if i in same:
            c.append(("same_concept", frames[same[i]], same[i]))
        return c

    for i in sorted(ans):
        it = items[i]
        for q in it["questions"]:
            t = q["type"]
            if t == "recognition_mcq":
                r = rec_in[i]
                add(i, q["qid"], "recognition", "mcq", None, r["gold"], "noimg", [], options=r["options"])
            elif t in ("doctrine_scene", "reasoning", "how"):
                qt = {"doctrine_scene": "doctrine", "reasoning": "reasoning", "how": "how"}[t]
                gold = q["answer"]          # raw span text, as in the original doctrine/how eval inputs (bullets kept)
                for cond, fr, donor in conditions(i):
                    add(i, q["qid"], qt, "open", q["question"], gold, cond, fr, donor=donor)
                if t == "how":      # answerable control for the no-image refusal test, under the refusal prompt
                    add(i, q["qid"], "how_refusal_prompt", "refusal", q["question"], gold, "noimg", [])
    for level in ("easy", "hard"):
        for m in json.load(open(f"{DEP}/mcq/doctrine_mcq_{level}.json"))["items"]:
            i = m["id"]
            qid = next(q["qid"] for q in items[i]["questions"] if q["type"] == "doctrine_scene")
            for cond, fr, donor in conditions(i):
                if cond == "other_concept":
                    continue
                add(i, qid, f"doctrine_mcq_{level}", "mcq", m["question"], m["gold"], cond, fr,
                    donor=donor, options=m["options"])
    for i in sorted(refs):
        q = next(q for q in items[i]["questions"] if q["type"] == "refusal")
        for cond, fr in (("full", frames[i]), ("noimg", [])):
            add(i, q["qid"], "refusal", "refusal", q["question"], "REFUSE", cond, fr,
                refusal_reason=ref_in[i].get("refusal_reason"))

    json.dump({"seed": SEED, "no_same_concept_donor": no_same, "rows": rows}, open(OUT, "w"), indent=1)
    from collections import Counter
    print(f"rows {len(rows)}; items without a same-concept donor from another video: {len(no_same)}")
    for k, v in sorted(Counter((r["qtype"], r["condition"]) for r in rows).items()):
        print(f"  {k[0]:22s} {k[1]:14s} {v}")


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    main()
