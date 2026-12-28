# Combines the two physicians' adjudication files into one final action per question and per rule. Physician 2 decided
# first (step 1); physician 1 then agreed with that decision or gave another (step 2). A decision on which both agree, or
# two decisions with the same effect, is applied. When they differ, or physician 1 gave none, the question is kept and
# marked uncertain; when physician 2 gave none, physician 1's decision is applied. Writes outcome.json, which
# apply_exclusions.py (item removals) and clean_release.py (question changes) read.
# Usage: python combine_decisions.py <physician 1 file> [out.json]
from tc3_vqa.paths import CORPUS, WORK
import json, re, sys
from collections import Counter
from tc3_vqa.release.answer_text import render

ADJ = WORK + "/adjudication"
CHUNKS = CORPUS + "/index/chunks.jsonl"
SCOPE = {"three_sided_taping": "Improvised occlusive dressing when no commercial chest seal is available.",
         "tourniquet_over_uniform": "Care Under Fire, or when the bleeding site is not apparent.",
         "airway_2021_edition": "TCCC Guidelines for Medical Personnel, December 2021 edition."}


def load_pkg():
    return json.loads(open(f"{ADJ}/pkg_step2/data.js").read().split("=", 1)[1].rstrip().rstrip(";"))


def combine(p2, p1, fields):
    """-> (final response or None, basis). p2/p1 are response dicts; fields must match for agreement."""
    key = fields[0]
    if not p1 or not p1.get(key):                             # no step-2 decision: nothing is applied
        return None, "second_physician_missing"
    if not p2 or not p2.get(key):
        return p1, "second_physician_only"
    if p1[key] == "agree_physician_2" or all(p1.get(f) == p2.get(f) for f in fields):
        return p2, "agreement"
    return None, "disagreement"


def chunk_span(cid, cs, ce):
    for c in map(json.loads, open(CHUNKS)):
        if c["citation_id"] == cid:
            return c["source_id"], c["text"][cs:ce]
    raise SystemExit(f"chunk not found: {cid}")


def question_action(q, final):
    """final decision -> (action, payload). Recognition removal removes the whole item (item policy)."""
    d, p = final["decision"], q["proposal"]
    if d == "accept_proposal":
        a = p["action"]
        if a == "remove":
            return ("remove_item" if q["axis"] == "recognition" or p.get("item_level") else "remove_question"), {}
        if a in ("keep", "uncertain"):
            return a, {}
        if a == "rewrite_question":
            return a, {"question": p["question"]}
        if a == "scope_note":
            return a, {"scope_note": p["scope_note"]}
        if a in ("extend_span", "replace_span"):
            src, text = chunk_span(p["citation_id"], p["char_start"], p["char_end"])
            same = lambda x: re.sub(r"-\s+", "-", render(x))      # proposals were typed with "life- threatening"
            assert same(text) == same(p["answer"]), (q["qid"], render(text), render(p["answer"]))
            out = {"citation_id": p["citation_id"], "source_id": src, "char_start": p["char_start"],
                   "char_end": p["char_end"], "answer": text}
            if p.get("question"):
                out["question"] = p["question"]
            return a, out
        raise SystemExit(f"unhandled proposal action {a} for {q['qid']}")
    if d == "remove":
        return ("remove_item" if q["axis"] == "recognition" else "remove_question"), {}
    if d == "edit":
        t = (final.get("edit_text") or "").strip()
        return ("edit", {"answer": t}) if t else ("uncertain", {"why": "edit chosen without answer text"})
    if d in ("keep", "uncertain"):
        return d, {}
    raise SystemExit(f"unhandled decision {d} for {q['qid']} (relabel needs a manual decision)")


def same_effect(q, p2, p1):
    """True when two different decisions change the question in the same way."""
    try:
        return question_action(q, p2) == question_action(q, p1)
    except SystemExit:                                       # relabel decisions are compared by label only
        return False


def main(physician_1_path, out_path=f"{ADJ}/outcome.json"):
    pkg, p1 = load_pkg(), json.load(open(physician_1_path))
    assert p1["package_version"] == pkg["package_version"], (p1["package_version"], pkg["package_version"])
    qs, removed_items = {}, set()
    for c in pkg["items"]:
        for q in c["questions"]:
            if not q["flagged"]:
                continue
            p2, a = q.get("physician_2") or {}, p1["responses"].get(q["qid"]) or {}
            final, basis = combine(p2, a, ("decision", "relabel_to", "edit_text"))
            if basis == "disagreement" and same_effect(q, p2, a):   # e.g. "keep as is" vs accepting a proposal to keep
                final, basis = p2, "agreement"
            action, payload = question_action(q, final) if final else ("uncertain", {})
            qs[q["qid"]] = {"item_id": c["item_id"], "axis": q["axis"], "basis": basis, "action": action,
                            "payload": payload, "physician_2": p2, "physician_1": a}
            if action == "remove_item":
                removed_items.add(c["item_id"])
    rules, effects = {}, {}
    for r in pkg["rules"]:
        p2, a = r.get("physician_2") or {}, p1["rules"].get(r["rule_id"]) or {}
        final, basis = combine(p2, a, ("choice",))
        choice = final["choice"] if final else "uncertain"
        rules[r["rule_id"]] = {"basis": basis, "choice": choice, "physician_2": p2, "physician_1": a}
        for qid in r["affected_qids"]:
            if choice == "keep":                              # recorded as a decision on every affected question
                eff = ("keep", {})
            elif choice == "scope":
                note = SCOPE.get(r["rule_id"]) or (final.get("note") or "").replace("tightl.y", "tightly").strip()
                note = re.sub(r"^Clarify that (.)", lambda m: m.group(1).upper(), note)   # the physician's note, as a statement
                assert note, r["rule_id"]
                eff = ("scope_note", {"scope_note": note})
            elif choice == "replace":
                ps = list(r["replacement_passages"].values())
                if len(ps) != 1:
                    raise SystemExit(f"{r['rule_id']}: 'replace' needs a per-question passage mapping")
                src, text = chunk_span(ps[0]["citation_id"], ps[0]["char_start"], ps[0]["char_end"])
                eff = ("replace_span", {"citation_id": ps[0]["citation_id"], "source_id": src,
                                        "char_start": ps[0]["char_start"], "char_end": ps[0]["char_end"], "answer": text})
            elif choice == "remove":
                eff = ("remove_question", {})
            elif choice == "uncertain":
                eff = ("uncertain", {})
            else:
                raise SystemExit(f"{r['rule_id']}: unhandled choice {choice}")
            effects.setdefault(qid, []).append({"rule_id": r["rule_id"], "basis": basis, "action": eff[0], "payload": eff[1]})
    # a question-level change of the answer (or a removal) supersedes a rule effect on the same question
    for qid, effs in effects.items():
        own = qs.get(qid, {}).get("action")
        for e in effs:        # also a question-level scope note: it already states the scope of the rule's note
            if own in ("remove_item", "remove_question", "replace_span", "edit") or own == e["action"] == "scope_note":
                e["superseded_by_question_decision"] = own
    out = {"package_version": pkg["package_version"], "physician_1_path": physician_1_path, "physician_1_saved_at": p1.get("saved_at"), "questions": qs, "rules": rules,
           "rule_effects": effects, "removed_items": sorted(removed_items)}
    json.dump(out, open(out_path, "w"), indent=1, ensure_ascii=False)
    print(f"questions {len(qs)}: " + ", ".join(f"{k} {v}" for k, v in Counter(x['basis'] for x in qs.values()).items()))
    print("  actions: " + ", ".join(f"{k} {v}" for k, v in Counter(x['action'] for x in qs.values()).most_common()))
    print(f"  items removed: {len(removed_items)}")
    for k, v in rules.items():
        n = sum(1 for e in effects.values() for x in e if x["rule_id"] == k and not x.get("superseded_by_question_decision"))
        print(f"rule {k}: {v['choice']} ({v['basis']}), applied to {n} questions")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
