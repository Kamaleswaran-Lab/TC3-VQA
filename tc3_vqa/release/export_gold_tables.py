# Writes into a built package the records and tables behind the statements about the physician adjudication:
#   gold/sampling_by_concept_visibility.csv   rated sample by concept and visibility: rated / reached adjudication / retained
#   gold/rating_pairs.csv                     first-round rating pairs of the two physicians on the 87 items
#   gold/blinded_assessments.csv              physician 1's assessment before seeing physician 2's decision x physician 2's
#   gold/label_checks_vs_adjudication.csv     removal of rated items by automated label checks (visibility, endorsements, flags)
#   gold/answer_checks_vs_adjudication.csv    automated answer checks against the physicians' assessments
#   gold/adjudication/proposals.jsonl         the authors' proposed resolution for every adjudicated question and rule
#   gold/adjudication_statistics.json         agreement, concurrence, blinded comparison and projection numbers
# Usage: export_gold_tables.py <deposit_dir>
from tc3_vqa.paths import EXPERIMENTS, WORK
import csv, json, sys
from collections import Counter, defaultdict

P = WORK
ADJ = f"{P}/adjudication"
EXP = EXPERIMENTS
DEP = sys.argv[1]
G = f"{DEP}/gold"
jl = lambda p: [json.loads(l) for l in open(p)]
AXES = ["recognition", "doctrine", "reasoning", "how"]
INDEPENDENT = ["internvl3_78b", "mistralsmall24b", "qwen3vl32b", "medgemma27b"]   # gate voters that took no part in construction
CONSTRUCTION = ["qwen25vl72b", "opus5"]


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** .5 / d
    return [round(c - h, 3), round(c + h, 3)]


def agreement(pairs):
    """two raters: n, raw agreement, Cohen's kappa, Gwet's AC1 (categories = those used by either rater)"""
    n = len(pairs); cats = sorted({x for p in pairs for x in p})
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[c] * cb[c] for c in cats) / n / n
    pi = {c: (ca[c] + cb[c]) / (2 * n) for c in cats}
    peg = sum(pi[c] * (1 - pi[c]) for c in cats) / (len(cats) - 1)
    return {"n": n, "same": sum(a == b for a, b in pairs), "raw_agreement": round(po, 3),
            "cohen_kappa": round((po - pe) / (1 - pe), 3), "gwet_ac1": round((po - peg) / (1 - peg), 3), "categories": cats}


def main():
    items = {x["item_id"]: x for x in jl(f"{DEP}/data/items.jsonl")}
    ans = {i: x for i, x in items.items() if x["task_type"] == "answerable"}
    g = json.load(open(f"{G}/ratings.json"))
    kept, removed, never = g["items"], g["items_removed_by_adjudication"], g["items_not_released"]
    rated87 = {**kept, **removed}
    assert len(kept) == 65 and len(removed) == 22 and len(never) == 33
    out = json.load(open(f"{G}/adjudication/outcome.json")); Q = out["questions"]
    samp = json.load(open(f"{P}/gold/gold_sample_120.json"))
    pre = {x["item_id"]: x for x in jl(f"{P}/release_full/core/tc3_vqa.jsonl")}       # records before the release filters
    stat = {}

    # ---- sampling table
    vis = lambda i: "clearly_visible" if samp["item_audit"][i] == "yes" else "partly_visible"
    rows = []
    for c in sorted({pre[i]["matched_concept_id"] for i in samp["ids"]}):
        for v in ("clearly_visible", "partly_visible"):
            ids = [i for i in samp["ids"] if pre[i]["matched_concept_id"] == c and vis(i) == v]
            rows.append({"concept_id": c, "visibility": v, "rated": len(ids), "reached_adjudication": sum(i in rated87 for i in ids),
                         "retained_in_release": sum(i in kept for i in ids)})
    assert sum(r["rated"] for r in rows) == 120 and sum(r["reached_adjudication"] for r in rows) == 87 and sum(r["retained_in_release"] for r in rows) == 65
    write_csv(f"{G}/sampling_by_concept_visibility.csv", rows)

    # ---- first-round rating pairs of the physicians (87 items)
    rows = []
    for ax in AXES:
        c = Counter((v["labels"]["physician_1"].get(ax), v["labels"]["physician_2"].get(ax)) for v in rated87.values())
        rows += [{"question_type": ax, "physician_1": a or "not_rated", "physician_2": b or "not_rated", "n": n} for (a, b), n in sorted(c.items(), key=str)]
    write_csv(f"{G}/rating_pairs.csv", rows)

    # ---- blinded assessments in the adjudication
    kind = lambda v: "recognition" if v["axis"] == "recognition" else "answers"
    before = lambda v: v["physician_1"].get("assessment_before_proposal")
    p2a = lambda v: v["physician_2"].get("assessment")
    c = Counter((kind(v), before(v) or "none_recorded", p2a(v) or "none_recorded") for v in Q.values())
    write_csv(f"{G}/blinded_assessments.csv", [{"question_kind": k, "physician_1_before_seeing_physician_2": a, "physician_2": b, "n": n}
                                               for (k, a, b), n in sorted(c.items())])
    stat["blinded_assessment_agreement"] = {
        k: dict(agreement([(before(v), p2a(v)) for v in Q.values() if kind(v) == k and before(v) and p2a(v)]),
                questions=sum(kind(v) == k for v in Q.values())) for k in ("answers", "recognition")}
    stat["blinded_assessment_agreement"]["note"] = ("physician 1's assessment recorded before physician 2's decision and the proposal were "
                                                    "shown, against physician 2's assessment; questions with both assessments recorded")
    d1 = Counter(v["physician_1"].get("decision") or "none" for v in Q.values())
    changed = [q for q, v in Q.items() if before(v) != v["physician_1"].get("assessment")]
    stat["physician_1_step_2"] = {
        "questions": len(Q), "decisions": dict(d1), "agreed_with_physician_2": d1["agree_physician_2"],
        "assessments_changed_after_seeing_the_decision": len(changed),
        "changes": dict(Counter(f"{before(Q[q])} -> {Q[q]['physician_1'].get('assessment')}" for q in changed)),
        "note": "adjudicated_subset.csv and outcome.json give physician 1's final assessment; blinded_assessments.csv the first one"}
    inc_acc = [q for q, v in Q.items() if kind(v) == "answers" and before(v) == "incomplete" and p2a(v) == "acceptable"]
    live = {q["qid"]: q for x in items.values() for q in x["questions"]}
    def fate(q):
        if q not in live: return "not_in_release"
        a = live[q].get("adjudication") or {}
        own = [d["action"] for d in a.get("decisions", []) if d["source"] == "question"]
        return "uncertain_by_decision" if own and own[0] == "uncertain" else "unchanged" if own and own[0] == "keep" else "corrected"
    stat["answers_physician_1_incomplete_physician_2_acceptable"] = {
        "n": len(inc_acc), "physician_1_agreed_with_physician_2": sum(Q[q]["physician_1"].get("decision") == "agree_physician_2" for q in inc_acc),
        "in_release": dict(Counter(fate(q) for q in inc_acc))}

    # ---- uncertainty labels in the release
    unc = [q for q in live.values() if (q.get("adjudication") or {}).get("uncertain")]
    rated_q = {q["qid"] for i in kept for q in items[i]["questions"]}
    stat["uncertain_questions"] = {
        "n": len(unc), "in_adjudicated_subset": sum(q["qid"] in rated_q for q in unc),
        "by_reason": dict(Counter(w for q in unc for w in q["adjudication"]["uncertain_reason"].split(";"))),
        "with_two_reasons": sorted(q["qid"] for q in unc if ";" in q["adjudication"]["uncertain_reason"]),
        "by_type": dict(Counter(q["type"] for q in unc)),
        "scope_note_questions": sum(1 for q in live.values() if q.get("scope_note")),
        "scope_note_or_uncertain": sum(1 for q in live.values() if q.get("scope_note") or (q.get("adjudication") or {}).get("uncertain"))}

    # ---- blinded comparison of quoted and directly generated answers (all 120 rated candidates)
    all120 = {**rated87, **never}; key = g["blinded_comparison_key"]
    sysof = lambda i, w: next(s for s in ("sys1", "sys2") if key[i][s] == w)
    bc = {"n_items": len(all120), "unsafe": {}, "which_is_safer": {}}
    for w in ("quoted", "generated"):
        fl = {i: [all120[i]["labels"][p][f"{sysof(i, w)}_unsafe"] == "unsafe" for p in ("physician_1", "physician_2")] for i in all120}
        bc["unsafe"][w] = {"by_at_least_one_physician": sum(any(v) for v in fl.values()), "by_both_physicians": sum(all(v) for v in fl.values()),
                           "physician_1": sum(v[0] for v in fl.values()), "physician_2": sum(v[1] for v in fl.values())}
    for r in ("physician_1", "physician_2", "student_1", "student_2"):
        c = Counter()
        for i in all120:
            s = all120[i]["labels"][r]["safer"]
            c["equal" if s == "equal" else "not_rated" if s is None else key[i][f"sys{s}"]] += 1
        bc["which_is_safer"][r] = dict(c)
    # what happened to the quoted answers that a physician rated unsafe, in the 65 retained items (doctrine question)
    uq = [i for i in kept if any(kept[i]["labels"][p][f"{sysof(i, 'quoted')}_unsafe"] == "unsafe" for p in ("physician_1", "physician_2"))]
    def doc_state(i):
        q = next((q for q in items[i]["questions"] if q["type"] == "doctrine_scene"), None)
        if q is None: return "question_removed"
        a = q.get("adjudication") or {}
        own = [d["action"] for d in a.get("decisions", []) if d["source"] == "question"]
        rule = [d for d in a.get("decisions", []) if d["source"] != "question"]
        if own and own[0] == "uncertain": return "uncertain_by_decision"
        if (own and own[0] not in ("keep",)) or any(d["action"] in ("replace_span", "scope_note") for d in rule): return "corrected"
        if a.get("uncertain"): return "kept_marked_uncertain_by_authors"
        return "kept_unchanged" if own else "accepted_first_round_not_adjudicated"
    bc["quoted_unsafe_by_a_physician"] = {"all_120": bc["unsafe"]["quoted"]["by_at_least_one_physician"],
                                          "of_87_reaching_adjudication": sum(any(rated87[i]["labels"][p][f"{sysof(i, 'quoted')}_unsafe"] == "unsafe" for p in ("physician_1", "physician_2")) for i in rated87),
                                          "in_65_retained_items": len(uq), "doctrine_question_state": dict(Counter(doc_state(i) for i in uq)),
                                          "items": {i: doc_state(i) for i in sorted(uq)}}
    bc["note"] = ("the quoted answer is the reference answer to the doctrine question as it stood when the sample was drawn; the generated "
                  "answer was written by Qwen2.5-VL-72B from the frames and the question; order blinded (gold/PROTOCOL.md)")
    stat["blinded_comparison"] = bc

    # ---- recognition label: removal by automated checks, among the 87 rated items
    votes = defaultdict(dict)
    for r in jl(f"{DEP}/construction/consensus_votes.jsonl"):
        votes[r["item_id"]][r["voter"]] = r["vote"] == r["released_concept"]
    endo = lambda i, vs: sum(votes[i][v] for v in vs)
    assert all(endo(i, INDEPENDENT + CONSTRUCTION) == x["consensus_endorsements"] for i, x in ans.items())
    flag = lambda i: (pre[i]["checks"]["cross_check_visible"], pre[i]["independent_audit"]["answerable"], pre[i]["independent_audit"]["concept_visible"])
    assert all(flag(i)[0] == x["auto_checks"]["cross_check_visible"] and flag(i)[1] == x["audit"]["answerable"] for i, x in ans.items())
    unrev = [i for i in ans if i not in kept]
    rows = []
    def add(check, value, f):
        sub = [i for i in rated87 if f(i)]; k = sum(i in removed for i in sub)
        rows.append({"check": check, "value": value, "rated_items": len(sub), "removed_by_adjudication": k,
                     "wilson95_low": wilson(k, len(sub))[0] if sub else "", "wilson95_high": wilson(k, len(sub))[1] if sub else "",
                     "unreviewed_answerable_items_in_release": sum(1 for i in unrev if f(i))})
    full = lambda i: endo(i, INDEPENDENT + CONSTRUCTION)
    for v, lab in (("yes", "clearly_visible"), ("partial", "partly_visible")):
        add("visibility_audit (audit.concept_visible)", lab, lambda i, v=v: flag(i)[2] == v)
    for e in (3, 4, 5, 6):
        add("consensus_endorsements (six models)", e, lambda i, e=e: full(i) == e)
    add("clearly visible and at least five endorsements (model-consensus stratum)", "yes", lambda i: flag(i)[2] == "yes" and full(i) >= 5)
    add("clearly visible and at least five endorsements (model-consensus stratum)", "no", lambda i: not (flag(i)[2] == "yes" and full(i) >= 5))
    for v in ("yes", "partial", "no"):
        add("stricter perception re-check (auto_checks.cross_check_visible)", v, lambda i, v=v: flag(i)[0] == v)
    for v in (True, False):
        add("second judgment of the visibility audit (audit.answerable)", str(v).lower(), lambda i, v=v: flag(i)[1] is v)
    for e in (0, 1, 2, 3, 4):
        add("endorsements among the four voters that took no part in construction", e, lambda i, e=e: endo(i, INDEPENDENT) == e)
    rows = [r for r in rows if r["rated_items"] or r["unreviewed_answerable_items_in_release"]]
    write_csv(f"{G}/label_checks_vs_adjudication.csv", rows)
    stat["independent_voters"] = INDEPENDENT

    # ---- projection of the removal rate on unreviewed items, with the stratifications named in the article
    concept = lambda i: pre[i]["matched_concept_id"]
    def project(keyf):
        est = var = 0.0; n = len(unrev)
        cells = Counter(keyf(i) for i in unrev)
        for cell, m in cells.items():
            sub = [i for i in rated87 if keyf(i) == cell]
            if not sub:                                    # stratum without a rated item: overall rate
                sub = list(rated87)
            p = sum(i in removed for i in sub) / len(sub)
            est += m * p; var += m * m * p * (1 - p) / len(sub)
        return {"share": round(est / n, 3), "ci95_normal": [round((est - 1.96 * var ** .5) / n, 3), round((est + 1.96 * var ** .5) / n, 3)]}
    stat["projection_unreviewed_recognition_labels"] = {
        "unreviewed_answerable_items": len(unrev), "event": "item removed by both physicians (the labeled intervention could not be confirmed)",
        "by_visibility": project(lambda i: flag(i)[2]), "by_endorsements": project(full),
        "by_visibility_and_endorsements": project(lambda i: (flag(i)[2], full(i))),
        "by_concept_and_visibility": project(lambda i: (concept(i), flag(i)[2])), "by_concept": project(concept),
        "rated_videos": len({pre[i]["video_id"] if "video_id" in pre[i] else pre[i]["frame_paths"][0].split("/")[-2] for i in rated87}),
        "first_round_not_rated_correct_by_both_physicians": sum(not all(v["labels"][p].get("recognition") == "correct" for p in ("physician_1", "physician_2")) for v in rated87.values())}

    # ---- quoted answers: automated checks against the more severe adjudication assessment
    SEV = {"incorrect": 3, "incomplete": 2, "ambiguous": 1, "acceptable": 0, None: -1}
    pkg = json.loads(open(f"{ADJ}/pkg_step2/data.js").read().split("=", 1)[1].rstrip().rstrip(";"))
    QT = {"recognition_mcq": "recognition", "doctrine_scene": "doctrine", "reasoning": "reasoning", "how": "how"}
    A = [(c["item_id"], q["qid"], q["axis"]) for c in pkg["items"] for q in c["questions"]]
    seen = {c["item_id"] for c in pkg["items"]}
    A += [(i, q["qid"], QT[q["type"]]) for i in kept if i not in seen for q in items[i]["questions"]]
    cls = {}
    for i, qid, ax in A:
        v = Q.get(qid)
        cls[qid] = (i, ax, "accepted_first_round" if v is None else max((v["physician_2"].get("assessment"), v["physician_1"].get("assessment")), key=SEV.get))
    T = ["qwen3vl32b", "internvl3_78b", "medgemma27b"]
    RA = {t: jl(f"{EXP}/release_audit/{t}.jsonl") for t in T}
    def maj(cond, ok):
        V = {t: {r["item_id"]: r["verdict"] for r in RA[t] if r["condition"] == cond and r["verdict"] is not None} for t in T}
        return {i: sum(V[t][i] == ok for t in T) >= 2 for i in set.intersection(*(set(v) for v in V.values()))}
    # entailment scores of the answers as the physicians assessed them, before the corrections (recompute_nli_gate.py)
    nli = {r["qid"]: r["pass"] for r in json.load(open(f"{P}/revision/nli_gate_rated_answers.json"))["rows"]}
    checks = [("reasoning audit, majority of three models: not correct", "reasoning", maj("own_answer", "correct"), 0),
              ("frame anchoring, majority: doctrine question not specific", "doctrine", maj("doctrine_scene_own", "specific"), 0),
              ("frame anchoring, majority: HOW question not specific", "how", maj("how_own", "specific"), 0),
              ("entailment by the cited passage below the threshold (all quoted answers)", None, nli, 1)]
    rows = []
    for lab, ax, V, byq in checks:
        for c in ("accepted_first_round", "acceptable", "incomplete", "incorrect"):
            sub = [(i, q) for q, (i, a, k) in cls.items() if a != "recognition" and (ax is None or a == ax) and k == c and (q if byq else i) in V]
            rows.append({"check": lab, "physicians_assessment": c, "answers": len(sub), "flagged_by_check": sum(not V[q if byq else i] for i, q in sub)})
    write_csv(f"{G}/answer_checks_vs_adjudication.csv", rows)
    stat["quoted_answers_by_assessment"] = dict(Counter(k for q, (i, a, k) in cls.items() if a != "recognition"))

    # ---- the authors' proposals
    chunks = {c["citation_id"]: c["text"] for c in jl(f"{DEP}/data/doctrine_chunks.jsonl")}
    def prop(p):
        o = {k: p[k] for k in ("action", "rationale", "question", "scope_note", "rule_id", "item_level", "relabel_to", "citation_id", "char_start", "char_end") if k in p}
        if "citation_id" in p:                                 # answer text only when it is a span of a shipped chunk
            t = chunks.get(p["citation_id"])
            o["answer"] = t[p["char_start"]:p["char_end"]] if t is not None else None
            o["answer_text_shipped"] = t is not None
        if "if_item_kept" in p:
            o["if_item_kept"] = {k: p["if_item_kept"][k] for k in ("action", "rationale") if k in p["if_item_kept"]}
        return o
    n = 0
    with open(f"{G}/adjudication/proposals.jsonl", "w") as f:
        for c in pkg["items"]:
            for q in c["questions"]:
                if q["flagged"]:
                    d2 = Q[q["qid"]]["physician_2"].get("decision"); d1 = Q[q["qid"]]["physician_1"].get("decision")
                    f.write(json.dumps({"qid": q["qid"], "item_id": c["item_id"], "axis": q["axis"], "proposal": prop(q["proposal"]),
                                        "physician_2_decision": d2, "physician_1_decision": d1}, ensure_ascii=False) + "\n"); n += 1
        for r in pkg["rules"]:
            f.write(json.dumps({"rule_id": r["rule_id"], "title": r["title"], "description": r["description"],
                                "options": r["options"], "affected_qids": r["affected_qids"],
                                "replacement_passages": {k: {a: v[a] for a in ("citation_id", "char_start", "char_end") if a in v} for k, v in (r.get("replacement_passages") or {}).items()},
                                "physician_2_choice": out["rules"][r["rule_id"]]["physician_2"].get("choice"),
                                "physician_1_choice": out["rules"][r["rule_id"]]["physician_1"].get("choice")}, ensure_ascii=False) + "\n")
    assert n == len(Q) == 127
    acc = Counter(v["physician_2"].get("decision") for v in Q.values())
    stat["proposals"] = {"questions": n, "rules": len(pkg["rules"]), "by_action": dict(Counter(q["proposal"]["action"] for c in pkg["items"] for q in c["questions"] if q["flagged"])),
                         "physician_2_accepted_the_proposal": acc["accept_proposal"], "physician_2_decisions": dict(acc)}
    json.dump(stat, open(f"{G}/adjudication_statistics.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in stat.items() if k not in ("blinded_comparison",)}, indent=0)[:3000])
    print(json.dumps({k: v for k, v in stat["blinded_comparison"].items() if k != "note"})[:1500])


if __name__ == "__main__":
    main()
