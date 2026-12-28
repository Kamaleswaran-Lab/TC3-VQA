# Applies the physician adjudication outcome (combine_decisions.py -> outcome.json) to the built release records
# before clean_release.py writes the deposit (item removals are applied earlier, in apply_exclusions.py), and ships the
# physicians' files and the outcome in gold/adjudication/.
from tc3_vqa.paths import WORK
import json, os, shutil

ADJ = WORK + "/adjudication"
OUTCOME = os.environ.get("TC3_VQA_ADJ_OUTCOME", f"{ADJ}/outcome.json")
STEP1 = f"{ADJ}/step1_physician_2.json"
CHANGES_ANSWER = ("extend_span", "replace_span", "edit")
# Reasons for adjudication.uncertain (field uncertain_reason; several are joined with ";"). The first three follow the
# physicians' recorded decisions. The last three were added by the authors afterwards without
# changing any recorded decision: the answer was kept although a physician's assessment of it was incomplete or
# incorrect; the rule on 2021-edition airway answers was decided by one physician; the physician's note on the
# loose-tourniquet rule contradicts the quoted answer.
BASIS_REASON = {"disagreement": "physicians_disagreed", "second_physician_missing": "no_second_decision", "agreement": "agreed_uncertain"}
RULE_REASON = {"airway_2021_edition": "rule_decided_by_one_physician", "loose_tourniquet": "scope_note_contradicts_answer"}
UNFAVORABLE = {"incomplete", "incorrect"}


def uncertain_reasons(out, qid, acts):
    why = []
    own = [a for a in acts if a["source"] == "question"]
    if own and own[0]["action"] == "uncertain":
        why.append(BASIS_REASON[own[0]["basis"]])
    if own and own[0]["action"] == "keep":
        q = out["questions"][qid]
        if {q["physician_2"].get("assessment"), q["physician_1"].get("assessment")} & UNFAVORABLE:
            why.append("kept_with_unfavorable_assessment")
    why += [RULE_REASON[a["source"]] for a in acts if a["source"] in RULE_REASON]
    return why


# Cited chunk that is not guidance for human casualties (JTS military working dog guideline); found in the 2026-12-21
# audit of the cited sections. Questions quoting it are removed.
OUT_OF_SCOPE = {"jts_cpgs_i_z:EMERGENCY CRICOTHYROTOMY TECHNIQUE FOR MWD:0023"}


def load():
    return json.load(open(OUTCOME)) if os.path.exists(OUTCOME) else None


def actions_for(out, qid):
    """question-level action first, then the rule effects it does not supersede"""
    acts = []
    if qid in out["questions"]:
        q = out["questions"][qid]
        acts.append({"source": "question", "basis": q["basis"], "action": q["action"], "payload": q["payload"]})
    for e in out["rule_effects"].get(qid, []):
        if not e.get("superseded_by_question_decision"):
            acts.append({"source": e["rule_id"], "basis": e["basis"], "action": e["action"], "payload": e["payload"]})
    return acts


def apply(recs):
    """Mutates the raw records in place; returns the qids whose answer the adjudication replaced (a span completion
    of the old answer no longer applies to them)."""
    out = load()
    if out is None:
        print("adjudication: no outcome file, nothing applied")
        return set()
    present = {r["item_id"] for r in recs}
    assert not present & set(out["removed_items"]), "adjudication-removed items must be dropped in apply_exclusions.py"
    n_removed = n_touched = n_scope = 0
    replaced = set()
    for r in recs:
        kept = []
        for q in r["questions"]:
            if (q.get("provenance") or {}).get("citation_id", q.get("source")) in OUT_OF_SCOPE:
                n_scope += 1
                continue
            acts = actions_for(out, q["qid"])
            if not acts:
                kept.append(q); continue
            if any(a["action"] in ("remove_question", "remove_item") for a in acts):
                n_removed += 1
                continue
            changed = [a for a in acts if a["action"] in CHANGES_ANSWER]
            assert len(changed) <= 1, (q["qid"], acts)
            if changed:
                replaced.add(q["qid"])
            scope = []
            for a in acts:
                p = a["payload"]
                if a["action"] in ("extend_span", "replace_span"):
                    q["answer"], q["source"], q["source_id"] = p["answer"], p["citation_id"], p["source_id"]
                    q["provenance"] = {"citation_id": p["citation_id"], "char_start": p["char_start"],
                                       "char_end": p["char_end"], "source_quote": p["answer"]}
                    if p.get("question"):
                        q["question"] = p["question"]
                elif a["action"] == "edit":
                    q["answer"], q["answer_origin"] = p["answer"], "physician_authored"
                elif a["action"] == "rewrite_question":
                    q["question"] = p["question"]
                elif a["action"] == "scope_note":
                    scope.append(p["scope_note"])
            if scope:
                q["scope_note"] = " ".join(scope)
            why = uncertain_reasons(out, q["qid"], acts)
            assert all(a["action"] != "uncertain" or a["source"] == "question" for a in acts), q["qid"]
            q["adjudication"] = {"decisions": [{"source": a["source"], "action": a["action"], "basis": a["basis"]} for a in acts],
                                 "uncertain": bool(why)}
            if why:
                q["adjudication"]["uncertain_reason"] = ";".join(why)
            n_touched += 1
            kept.append(q)
        r["questions"] = kept
    n_unc = sum(1 for r in recs for q in r["questions"] if (q.get("adjudication") or {}).get("uncertain"))
    from collections import Counter
    print("uncertain by reason:", dict(Counter(w for r in recs for q in r["questions"]
                                               for w in (q.get("adjudication") or {}).get("uncertain_reason", "").split(";") if w)))
    n_phys = sum(1 for r in recs for q in r["questions"] if q.get("answer_origin") == "physician_authored")
    print(f"out-of-scope source (veterinary guideline): {n_scope} questions removed")
    print(f"adjudication: {n_removed} questions removed, {n_touched} kept with a decision, {n_unc} marked uncertain, "
          f"{n_phys} physician-authored answers")
    return replaced


def write_gold(dep):
    """Ships both physicians' adjudication files (rater names replaced by the rating-slot names) and the outcome."""
    out = load()
    if out is None:
        return
    os.makedirs(f"{dep}/gold/adjudication", exist_ok=True)
    physician_1_path = out.get("physician_1_path")
    for src, dst in ((STEP1, "step1_physician_2.json"), (physician_1_path, "step2_physician_1.json")):
        if src and os.path.exists(src):
            d = json.load(open(src)); d.pop("rater", None)
            json.dump(slots(d), open(f"{dep}/gold/adjudication/{dst}", "w"), indent=1, ensure_ascii=False)
    o = {k: v for k, v in out.items() if k != "physician_1_path"}
    json.dump(slots(o), open(f"{dep}/gold/adjudication/outcome.json", "w"), indent=1, ensure_ascii=False)


def slots(d):
    """rating-slot names instead of initials, as in gold/ratings.json (physician 1 physician_1, physician 2 physician_2)"""
    s = json.dumps(d, ensure_ascii=False)
    for a, b in (('"agree_physician_2"', '"agree_physician_2"'), ('"physician_2":', '"physician_2":'), ('"physician_1":', '"physician_1":'),
                 ('"physician_1_saved_at":', '"physician_1_saved_at":')):
        s = s.replace(a, b)
    return json.loads(s)
