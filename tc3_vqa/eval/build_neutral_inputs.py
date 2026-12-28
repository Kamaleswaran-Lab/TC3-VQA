# Builds the neutral-question control: the doctrine multiple-choice items (distractors from other concepts) with every
# question replaced by one that does not name the intervention. Options, reference answers and frames stay the same.
from tc3_vqa.paths import RELEASE, WORK
import json, os

VD = os.environ.get("TC3_VQA_VISDEP", WORK + "/visdep")
OUT = os.environ.get("TC3_VQA_NEUTRAL", WORK + "/neutral_question")
QUESTION = "Which statement gives the TCCC guidance that applies to the intervention being performed in this frame?"
# The recognition prompt mentions a "none of these" option, which these items do not have.
SYSTEM = ("You are answering a multiple-choice question about Tactical Combat Casualty Care (TCCC). "
          "Choose the single best option. Reply with only the option letter.")


def main():
    rows = json.load(open(f"{VD}/visdep_input.json"))["rows"]
    released = {x["id"]: x for x in json.load(open(f"{RELEASE}/mcq/doctrine_mcq_easy.json"))["items"]}
    # the multiple-choice rows have no other-concept condition; take the frames from the open doctrine question
    other = {r["item_id"]: r for r in rows if r["qtype"] == "doctrine" and r["condition"] == "other_concept"}
    out = []
    for r in rows:
        if r["qtype"] != "doctrine_mcq_easy":
            continue
        assert r["options"] == released[r["item_id"]]["options"]
        r = {**r, "qtype": "doctrine_mcq_neutral", "question": QUESTION}
        out.append(r)
        if r["condition"] == "full":
            o = other[r["item_id"]]
            out.append({**r, "condition": "other_concept", "rid": f"{r['qid']}|other_concept",
                        "frames": o["frames"], "donor": o["donor"]})
    os.makedirs(OUT, exist_ok=True)
    json.dump({"mcq_system": SYSTEM, "rows": out}, open(f"{OUT}/visdep_input.json", "w"), indent=1)
    print(f"{len(out)} rows, {len({r['item_id'] for r in out})} items")


if __name__ == "__main__":
    main()
