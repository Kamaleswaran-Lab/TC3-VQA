# Builds the construction-artifact folder for the deposit: video list, frame/window scores, the 1,515 candidates
# with perception and audit labels, per-item lineage with removal stage and reason, consensus votes, NLI gate scores.
# Identifiers, numbers and model-written text only: no pixels, no doctrine text beyond citation ids.
from tc3_vqa.paths import CORPUS, EXPERIMENTS, RELEASE, WORK
import csv, json, os, re, shutil, sys
from collections import Counter
from tc3_vqa.release.screen_descriptions import redact, redact_obj, find

P = WORK
A = f"{P}/stages"                                # item files saved after each construction stage
Q0 = f"{P}/stages/initial"
DEP = sys.argv[1] if len(sys.argv) > 1 else RELEASE   # built deposit to trace
CONS = EXPERIMENTS + "/consensus_perception"
REV = f"{P}/revision"
OUT = os.environ.get("TC3_VQA_CONSTRUCTION_OUT", f"{REV}/construction")
jl = lambda f: [json.loads(l) for l in open(f)]
CLEAN_WHY = {"no_refusal_reason": "no scene-specific reason for the missing information", "black_or_blank_frame": "black or blank frame"}
fid = lambda path: "{}__{}".format(*path.split("/")[-2:])          # public frame id = <video_id>__<basename>


README = """# Construction artifacts

Per-unit records of how TC3-VQA was built, from the video list to the released items. Identifiers, numbers and
model-written text only: no image pixels and no doctrine text beyond citation identifiers (three model descriptions
transcribe short on-screen CoTCCC guideline text). Frame ids follow the release (`<video_id>__<file name>`).

The model-written descriptions in `candidates.jsonl`, `consensus_votes.jsonl` and `lineage.csv` were screened by script
on 2026-12-24 for names read from name tapes or badges and for social-media handles in watermarks; @N_REDACT@ passages
in @N_REDACT_ROWS@ candidate records, none of them a released item, were replaced by `[name removed]` or
`[handle removed]`. Names of organizations and products were left. No person read the descriptions for this purpose.

| File | Rows | Content |
|---|---|---|
| videos.csv | 415 | collected videos, search list(s), whether frame selection processed them (8 IDs starting with "-" were not) |
| frames_scored.csv | 32,987 | candidate frames after shot splitting and image filtering, with quality metrics and the perception score |
| windows.csv | 17,055 | frame windows with verdict (8,012 keep) and the concept assigned to retained windows (5,051) |
| candidates.jsonl | 1,515 | candidate items after the per-video cap: perception output, cited doctrine id, cross-check, blinded visibility audit |
| lineage.csv | 1,708 | every candidate item and generated refusal: stage at which it was removed and the recorded reason (empty = released) |
| consensus_votes.jsonl | 3,258 | six-model recognition votes on the 543 answerable items entering the consensus gate |
| consensus_gate.json | 1 | rule, voters and the answerable items removed by the consensus gate |
| nli_entailment.json | per cited answer | entailment check recomputed on the released cited answers (diagnostic; see the paper) |
| sentence_boundary_audit.csv | 151 | cited answers of version 1.1 that began or ended inside a sentence: offsets before and after, kind, action, and the offsets in this release (offsets only, no text) |
| retrieval_queries.txt | 22 queries | PubMed and arXiv query strings behind the abstracts that widened retrieval (not cited by any answer), with the number of records each returned |
| model_use.csv | 35 | every model-use stage: model and checkpoint, prompt file, decoding settings, serving |
| prompts/ | 27 | prompt templates of the scripted stages, verbatim; runtime fields written `<<expression>>` |

`item_id` (ans_NNNNN) is stable from candidates.jsonl to the release. Refusal questions (ref_v6_NNNN) came from 240
generation jobs; 193 were kept and appear in lineage.csv (no identifiers were recorded for the other 47).

## Stages in lineage.csv

`removed_at` names the step at which a candidate left the pool, in the order the steps were run. The names are those
of the project records; the table gives the stage of the article's Methods that each belongs to. `reason` is the
reason recorded at the time (for the review rounds, the reviewing model's text).

| removed_at | Stage in the Methods |
|---|---|
| visibility_audit | Blinded visibility audit (Visual annotation and concept assignment): concept rated not visible |
| readiness_review, audit_round2, v4_defect_cleanup, v5_vision_audit | Four successive rounds of the review of each assembled item against its frames (Verification and release curation); the item was excluded as unusable |
| v7_detection_seeded_audit | Final consistency check of the concept label with the equipment annotations (Visual annotation and concept assignment); the item was converted to a refusal question, which was removed later |
| v9_census | Review of each assembled item after question generation (Verification and release curation); the item was converted to a refusal question, which was removed later |
| v9_1_refusal_cleanup | Removal of refusal questions without a scene-specific reason for the missing information or with a black or blank frame (Verification and release curation); the six generated refusal questions listed under this stage had a black or blank frame |
| source_availability | Removal of items whose source video was no longer available (first of the three release steps) |
| consensus_gate | Six-model consensus gate, and refusal items derived from an item it removed |
| label_error | Re-inspection of the frames during revision (two items labeled limb tourniquet that show junctional hemorrhage control) |
| physician_adjudication | Physician adjudication, and refusal items derived from an item it removed |
| real_casualty_footage | Exclusion of two source videos that show care of a real casualty, after review by an author (Data Overview), and the refusal item derived from an excluded item |

## model_use.csv

One row per stage at which a model was run, including stages whose output did not reach the release (the
detection-grounded generation arm, whose output no later construction step reads) and the comparisons reported in the
article. "inferred" after a checkpoint means that the run log names only the model repository and the revision is
that of the single locally cached snapshot. Claude stages were run in Claude Code, which did not log prompts or model
identifiers.
"""


def videos():
    lists = {n: [l.strip() for l in open(f"{A}/{n}_videos.txt") if l.strip()] for n in ("full", "ext", "dist")}
    entered = set(os.listdir(f"{P}/full_frames"))
    order = list(dict.fromkeys(v for n in lists for v in lists[n]))
    rows = [{"video_id": v, "lists": ";".join(n for n in lists if v in lists[n]), "entered_frame_selection": v in entered,
             "note": "" if v in entered else "not processed: ID starting with '-' was parsed as a command-line option"}
            for v in order]
    assert len(rows) == 415 and sum(r["entered_frame_selection"] for r in rows) == 407
    assert all(r["video_id"].startswith("-") for r in rows if not r["entered_frame_selection"])
    return rows


def frames_windows():
    F, W = [], []
    for v in sorted(os.listdir(f"{P}/full_frames")):
        for r in jl(f"{P}/full_frames/{v}/scored.jsonl"):
            r = dict(r); r["frame_id"] = fid(r.pop("frame_path")); F.append(r)
        for r in jl(f"{P}/full_frames/{v}/windows.jsonl"):
            r = dict(r); r["window_frames"] = ";".join(fid(x) for x in r["window_frames"]); W.append(r)
    assert len(F) == 32987 and len(W) == 17055 and Counter(w["verdict"] for w in W)["keep"] == 8012
    # concept assigned by the perception model to each retained window ("" = none, not eligible for the answerable pool)
    cc = {(r["video_id"], int(r["shot_idx"]), int(r["window_idx"])): r.get("matched_concept_id") or ""
          for r in jl(f"{A}/all_candidate_qa.jsonl")}
    for w in W:
        c = cc.get((w["video_id"], int(w["shot_idx"]), int(w["window_idx"])))
        w["assigned_concept"] = "" if c in (None, "none") else c
    assert len(cc) == 8012 and all((w["video_id"], int(w["shot_idx"]), int(w["window_idx"])) in cc
                                   for w in W if w["verdict"] == "keep")
    assert sum(bool(w["assigned_concept"]) for w in W) == 5051
    return F, W


def candidates():
    cand = json.load(open(f"{A}/candidate_verified_415.json"))
    aud = {a["id"]: a for a in json.load(open(f"{A}/audit_verdicts_merged_415.json"))}   # audit id = candidate index
    assert sorted(aud) == list(range(len(cand)))
    rows = []
    for i, c in enumerate(cand):
        a = aud[i]
        assert a["concept"] == c["matched_concept_id"]
        rows.append({"item_id": f"ans_{i:05d}", "video_id": c["video_id"], "shot_idx": int(c["shot_idx"]),
                     "window_idx": int(c["window_idx"]), "frame_ids": [fid(p) for p in c["frame_paths"]],
                     "perception": {"visual_observation": c["visual_observation"], "visible_evidence": c["visible_evidence"],
                                    "matched_concept_id": c["matched_concept_id"],
                                    "confidence": a.get("gen_confidence"), "safety_critical": c.get("safety_critical")},
                     "cited_doctrine_id": (c.get("source") or {}).get("citation_id"),
                     "cross_check": c.get("cross_check"),
                     "visibility_audit": {k: a[k] for k in ("concept_visible", "answerable", "confidence", "what_you_see")}})
    assert len(rows) == 1515
    out, n = zip(*(redact_obj(r) for r in rows))              # names from name tapes or badges, handles (screen_descriptions.py)
    assert not any(find(json.dumps(r, ensure_ascii=False)) for r in out)
    SCREEN.update(candidates_redacted_passages=sum(n), candidates_redacted_records=sum(k > 0 for k in n),
                  redacted_item_ids=[r["item_id"] for r, k in zip(out, n) if k])
    return list(out)


SCREEN = {"date": "2026-12-24", "method": "regular expressions for names after 'name tape', 'name badge', 'name tag', 'name patch' "
          "or 'uniform marked', and for @handles; matches replaced by a marker; no person read the descriptions"}


def boundary_audit(dep):
    """Per-answer records of the sentence-boundary audit of the version 1.1 answers: offsets only."""
    clip = json.load(open(f"{REV}/clipped_spans.json"))["rows"]
    old = {q["qid"]: q for l in open(f"{P}/release_full/core/tc3_vqa.jsonl") for q in json.loads(l)["questions"]}
    new = {q["qid"]: q for l in open(f"{dep}/data/items.jsonl") for q in json.loads(l)["questions"]}
    act = {"apply": "extended_to_sentence_boundary", "apply_after_header_removal": "extended_to_sentence_boundary",
           "keep_as_is": "kept_list_lead_in", "adjudication": "referred_to_physician_adjudication",
           "follow_rule_vitals_gated_indication": "referred_to_physician_adjudication"}
    rows = []
    for r in clip:
        o, n = old[r["qid"]]["provenance"], (new.get(r["qid"]) or {}).get("provenance")
        assert o["citation_id"] == r["citation_id"]
        rows.append({"qid": r["qid"], "type": r["type"], "citation_id": r["citation_id"],
                     "began_inside_sentence": r["clipped_start"], "ended_inside_sentence": r["clipped_end"],
                     "char_start_v1_1": o["char_start"], "char_end_v1_1": o["char_end"],
                     "char_start_sentence": r["char_start"], "char_end_sentence": r["char_end"], "words_added": r["added_words"],
                     "kind": r["kind"], "action": act[r["decision"]],
                     "question_in_release": r["qid"] in new,
                     "citation_id_release": n["citation_id"] if n else "", "char_start_release": n["char_start"] if n else "",
                     "char_end_release": n["char_end"] if n else ""})
    c = Counter(r["action"] for r in rows)
    assert len(rows) == 151 and c["extended_to_sentence_boundary"] == 125 and c["kept_list_lead_in"] == 6 and c["referred_to_physician_adjudication"] == 20
    return rows


def retrieval_queries():
    """PubMed and arXiv query strings of the retrieval-only abstracts, from the corpus code, with the
    number of record identifiers each query returned in the stored crawl."""
    from tc3_vqa.corpus import pubmed, arxiv
    raw = CORPUS + "/raw"
    pm = json.load(open(f"{raw}/pubmed_tccc_v1/per_query_pmids.json")); ax = json.load(open(f"{raw}/arxiv_tccc_v1/per_query_ids.json"))
    assert list(pm) == [k for k, _ in pubmed.TCCC_QUERIES] and list(ax) == [k for k, _ in arxiv.QUERIES]
    L = ["Query strings of the PubMed and arXiv abstracts in the retrieval corpus of TC3-VQA.",
         "The abstracts widened retrieval; no released answer cites them. Both crawls ran on 2026-05-14.", "",
         f"PubMed (E-utilities esearch, publication date from 2005; {len(set(sum(pm.values(), [])))} distinct records over {len(pm)} queries)", ""]
    for k, q in pubmed.TCCC_QUERIES:
        L += [f"[{k}] records returned: {len(pm[k])}", q, ""]
    L += [f"arXiv (API search_query; {len(set(sum(ax.values(), [])))} distinct records over {len(ax)} queries)", ""]
    for k, q in arxiv.QUERIES:
        L += [f"[{k}] records returned: {len(ax[k])}", q, ""]
    return "\n".join(L)


def lineage(cands):
    ids = lambda f, t="answerable": {r["item_id"] for r in jl(f) if r["task_type"] == t}
    rej1 = {r["item_id"]: r.get("reject_reason") for r in jl(f"{A}/audit_rejected.jsonl")}
    rej2 = {r["item_id"]: (r.get("audit2") or {}).get("issue") for r in jl(f"{A}/audit_rejected_round2.jsonl")}
    v4 = json.load(open(f"{A}/v4_repair_log.json"))
    v5 = {d["item_id"]: "; ".join(d["reasons"]) for d in json.load(open(f"{A}/v5_audit_log.json"))["dropped"]}
    clean = {d["item_id"]: d["why"] for d in json.load(open(f"{P}/refusal_audit/clean_v9_1.json"))["drop_detail"]}
    dropped = {d["item_id"]: d["reason"] for d in json.load(open(f"{DEP}/meta/dropped_items.json"))["items"]}
    released = {r["item_id"] for r in jl(f"{DEP}/data/items.jsonl")}
    ref = lambda f: ids(f, "refusal")
    n_adj = Counter(i[:3] for i, why in dropped.items() if why == "physician_adjudication")   # 0 before adjudication
    n_real = Counter(i[:3] for i, why in dropped.items() if why == "real_casualty_footage")
    stages = [  # (stage, answerable ids after the stage, expected count)
        ("visibility_audit", {c["item_id"] for c in cands if c["visibility_audit"]["concept_visible"] in ("yes", "partial")}, 806),
        ("readiness_review", ids(f"{Q0}/clinician_review_queue.jsonl"), 781),
        ("audit_round2", ids(f"{Q0}/clinician_review_queue_hybrid_v2.jsonl"), 757),
        ("v4_defect_cleanup", ids(f"{A}/clinician_review_queue_hybrid_v4.jsonl"), 737),
        ("v5_vision_audit", ids(f"{A}/clinician_review_queue_hybrid_v5.jsonl"), 602),
        ("v7_detection_seeded_audit", ids(f"{A}/clinician_review_queue_hybrid_v7.jsonl"), 576),
        ("v9_census", ids(f"{P}/clinician_review_queue_hybrid_v9.jsonl"), 559),
        ("source_availability", None, 543),
        ("consensus_gate", None, 427),          # v1.2: strict plurality (v1.1: 431)
        ("label_error", None, 425),
        ("physician_adjudication", None, 425 - n_adj["ans"]),
        ("real_casualty_footage", None, 425 - n_adj["ans"] - n_real["ans"])]
    alive = {c["item_id"] for c in cands}
    rows = {i: {"item_id": i, "task_type": "answerable", "removed_at": "", "reason": ""} for i in sorted(alive)}
    v7ref, v9ref = ref(f"{A}/clinician_review_queue_hybrid_v7.jsonl"), ref(f"{P}/clinician_review_queue_hybrid_v9.jsonl")
    for name, after, n in stages:
        if after is None:
            want = {"source_availability": "source_rights", "consensus_gate": "consensus_gate", "label_error": "label_error",
                    "physician_adjudication": "physician_adjudication", "real_casualty_footage": "real_casualty_footage"}[name]
            after = {i for i in alive if dropped.get(i) != want}
        assert after <= alive and len(after) == n, (name, len(after))
        for i in alive - after:
            why = {"visibility_audit": "concept not visible in the frames (blinded visibility audit)",
                   "readiness_review": rej1.get(i), "audit_round2": rej2.get(i),
                   "v4_defect_cleanup": "recorded as inaccurate" if i in v4["drop_inaccurate"] else "region too small" if i in v4["drop_tiny"] else None,
                   "v5_vision_audit": v5.get(i),
                   "v7_detection_seeded_audit": "converted to a refusal question (concept not confirmed); that question was removed later: " + CLEAN_WHY[clean.get(i)] if i in v7ref else None,
                   "v9_census": "converted to a refusal question (item review); that question was removed later: " + CLEAN_WHY[clean.get(i)] if i in v9ref else None,
                   "source_availability": "source_rights", "consensus_gate": "consensus_gate", "label_error": "label_error",
                   "physician_adjudication": "removed by the physician adjudication (the labeled intervention could not be confirmed from the frames)",
                   "real_casualty_footage": "source video shows care of a real casualty (excluded after author review)"}[name]
            assert why, (name, i)
            rows[i].update(removed_at=name, reason=why)
        alive = after
    assert alive == {i for i in released if i.startswith("ans_")}
    # refusals: 193 generated questions kept in v6 (47 of 240 generations were not kept; no IDs recorded for them)
    r6 = ref(f"{A}/clinician_review_queue_hybrid_v6.jsonl"); r91 = ref(f"{P}/clinician_review_queue_hybrid_v9_1.jsonl")
    assert len(r6) == 193 and len(r6 & r91) == 187
    for i in sorted(r6):
        r = {"item_id": i, "task_type": "refusal", "removed_at": "", "reason": ""}
        if i not in r91:
            r.update(removed_at="v9_1_refusal_cleanup", reason=CLEAN_WHY[clean[i]])
        elif i in dropped:
            r.update(removed_at={"source_rights": "source_availability"}.get(dropped[i], dropped[i]), reason=dropped[i])
        else:
            assert i in released
        rows[i] = r
    out = list(rows.values())
    k = 0
    for r in out:                                             # reasons of the review rounds are model-written text
        r["reason"], n = redact(r["reason"] or ""); k += n
    SCREEN["lineage_redacted_passages"] = k
    assert sum(not r["removed_at"] for r in out) == len(released) == 572 - sum(n_adj.values()) - sum(n_real.values())
    return out


def consensus():
    keep = ("item_id", "released_concept", "model", "parsed", "concept", "confidence", "vote", "observation")
    voters = json.load(open(f"{CONS}/gate_3of6.json"))["voters"]      # the six gate voters; other files are not votes
    rows = [dict({k: r.get(k) for k in keep}, voter=v) for v in voters for r in jl(f"{CONS}/{v}.jsonl")]
    k = 0
    for r in rows:
        r["observation"], n = redact(r["observation"] or ""); k += n
    SCREEN["consensus_votes_redacted_passages"] = k
    assert all(n == 543 for n in Counter(r["voter"] for r in rows).values()) and len(rows) == 6 * 543
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    write_csv(f"{OUT}/videos.csv", videos())
    F, W = frames_windows()
    write_csv(f"{OUT}/frames_scored.csv", F); write_csv(f"{OUT}/windows.csv", W)
    C = candidates()
    with open(f"{OUT}/candidates.jsonl", "w") as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in C)
    L = lineage(C)
    write_csv(f"{OUT}/lineage.csv", L)
    with open(f"{OUT}/consensus_votes.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in consensus())
    gate = json.load(open(f"{CONS}/gate_3of6.json"))
    drop = sorted(r["item_id"] for r in L if r["task_type"] == "answerable" and r["removed_at"] == "consensus_gate")
    json.dump({"rule": "keep an answerable item when at least 3 of the 6 voters named the released concept and no other "
                       "concept received as many votes ('none' votes do not count)", "voters": gate["voters"],
               "n_items_entering_gate": 543,
               "dropped": drop}, open(f"{OUT}/consensus_gate.json", "w"), indent=1)
    # entailment scores of the final released answers (nli_gate_incremental.py): corpus spans and physician-authored answers
    g = json.load(open(f"{REV}/nli_gate_released.json")); g.pop("deposit_data", None)
    for r in g["rows"]:
        r.setdefault("all_sentences_in_one_window", None)
    json.dump(g, open(f"{OUT}/nli_entailment.json", "w"), indent=1)
    write_csv(f"{OUT}/sentence_boundary_audit.csv", boundary_audit(DEP))
    open(f"{OUT}/retrieval_queries.txt", "w").write(retrieval_queries())
    json.dump(SCREEN, open(f"{REV}/description_screen.json", "w"), indent=1)
    open(f"{OUT}/README.md", "w").write(README.replace("@N_REDACT@", str(SCREEN["candidates_redacted_passages"] + SCREEN["lineage_redacted_passages"] + SCREEN["consensus_votes_redacted_passages"]))
                                        .replace("@N_REDACT_ROWS@", str(SCREEN["candidates_redacted_records"])))
    # no pixels, no absolute paths
    for name in os.listdir(OUT):
        if os.path.isdir(f"{OUT}/{name}"): continue
        s = open(f"{OUT}/{name}").read()
        assert not re.search(r"base64|data:image|/data/", s), name
    print(Counter((r["task_type"], r["removed_at"]) for r in L))


if __name__ == "__main__":
    main()
