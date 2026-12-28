# Builds reusable partitions: a source-video split that keeps production groups (videos with the same
# recording or from the same production, duplicate_footage.py), related frames and paired refusals together, and
# a doctrine-passage-disjoint split; both verified by assertion. Also writes the subset manifests, an opaque channel
# group per video and the channel concentration of the split.
from tc3_vqa.paths import RELEASE, WORK
import json, csv, hashlib, os, random, sys
from collections import Counter, defaultdict

DEP = sys.argv[1] if len(sys.argv) > 1 else RELEASE
REV = WORK + "/revision"
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{REV}/splits"
SEED, RESTARTS = 20261203, 40
TARGET = {"train": .7, "val": .1, "test": .2}
YTMETA = WORK + "/source_videos_ytmeta.csv"     # channel ids as collected (not shipped)


def channel_groups(videos):
    """video -> opaque channel group (c001, ...), or "" where no channel id was retrieved. The order of the labels
    follows a hash of the channel id, so a label says nothing about the channel."""
    cid = {r["video_id"]: r.get("channel_id") or "" for r in csv.DictReader(open(YTMETA))}
    ids = sorted({cid.get(v, "") for v in videos} - {""}, key=lambda c: hashlib.sha256(c.encode()).hexdigest())
    lab = {c: f"c{i + 1:03d}" for i, c in enumerate(ids)}
    return {v: lab.get(cid.get(v, ""), "") for v in videos}


def video_groups(items):
    par = {}

    def f(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for it in items:
        f(it["video_id"])
    for p in json.load(open(f"{REV}/duplicate_footage.json"))["pairs"]:
        if p["grouped"]:
            par[f(p["video_a"])] = f(p["video_b"])
    return {v: f(v) for v in par}


def objective(assign, groups, n_c, clean):
    cnt = {s: Counter() for s in TARGET}
    for g, s in assign.items():
        cnt[s].update(groups[g])
    tot = sum(n_c.values())
    err = 0.0
    for s, frac in TARGET.items():
        err += 3 * abs(sum(cnt[s].values()) - frac * tot) / tot
        for c, n in n_c.items():
            err += abs(cnt[s][c] - frac * n) / max(n, 1)
            if s != "train" and n >= 5 and cnt[s][c] == 0:
                err += 5                                           # every concept with >=5 items in val and test
    err += 0.5 * sum(sum(groups[g].values()) for g, s in assign.items() if s == "test" and not clean[g]) / tot
    return err


def main():
    items = [json.loads(l) for l in open(f"{DEP}/data/items.jsonl")]
    by_id = {x["item_id"]: x for x in items}
    tc3vlm = json.load(open(f"{REV}/tc3vlm_overlap.json"))["per_item_tc3vlm_split"]
    vg = video_groups(items)
    ans = [x for x in items if x["task_type"] == "answerable"]
    groups = defaultdict(Counter)                                   # group -> concept counts of answerable items
    clean = defaultdict(lambda: True)                               # group has no TC3-VLM training video
    for x in ans:
        g = vg[x["video_id"]]
        groups[g][x["concept_id"]] += 1
    for x in items:
        if tc3vlm[x["item_id"]] == "train":
            clean[vg[x["video_id"]]] = False
    n_c = Counter(x["concept_id"] for x in ans)

    chan = channel_groups({x["video_id"] for x in items})
    rng = random.Random(SEED)
    best = None
    gl = sorted(groups)
    for _ in range(RESTARTS):
        assign = {g: rng.choices(list(TARGET), weights=list(TARGET.values()))[0] for g in gl}
        cur = objective(assign, groups, n_c, clean)
        improved = True
        while improved:
            improved = False
            for g in rng.sample(gl, len(gl)):
                for s in TARGET:
                    if s == assign[g]:
                        continue
                    old = assign[g]; assign[g] = s
                    new = objective(assign, groups, n_c, clean)
                    if new < cur - 1e-12:
                        cur, improved = new, True
                    else:
                        assign[g] = old
        if best is None or cur < best[0]:
            best = (cur, dict(assign))
    assign = best[1]

    # every item, including refusals and items of groups with no answerable item, follows its video group
    rows = []
    for x in items:
        g = vg[x["video_id"]]
        s = assign.get(g)
        if s is None:                                                # refusal-only video group (parent not released)
            s = "train"
        rows.append({"item_id": x["item_id"], "task_type": x["task_type"], "concept_id": x["concept_id"],
                     "video_id": x["video_id"], "video_group": g, "channel_group": chan[x["video_id"]], "split": s,
                     "tc3vlm_split": tc3vlm[x["item_id"]]})
    split_of = {r["item_id"]: r["split"] for r in rows}

    # ---- verification
    orphan = [x["item_id"] for x in items if x["task_type"] != "answerable" and x["derived_from"] not in by_id]
    for x in items:
        if x["task_type"] != "answerable" and x["derived_from"] in by_id:
            assert split_of[x["item_id"]] == split_of[x["derived_from"]], x["item_id"]
    gsplit = defaultdict(set)
    fsplit = defaultdict(set)
    for r in rows:
        gsplit[r["video_group"]].add(r["split"])
        for fr in by_id[r["item_id"]]["frame_refs"]:
            fsplit[fr["frame_id"]].add(r["split"])
    assert all(len(v) == 1 for v in gsplit.values()), "video group across splits"
    assert all(len(v) == 1 for v in fsplit.values()), "frame across splits"

    # ---- passage-disjoint split over cited chunks
    # unit = cited passage: spans of one chunk that overlap are merged into one passage
    spans = defaultdict(list)
    for x in ans:
        for q in x["questions"]:
            pv = q.get("provenance")
            if pv:
                spans[pv["citation_id"]].append((pv["char_start"], pv["char_end"]))
    pid = {}
    for cid, ss in spans.items():
        k, end = -1, -1
        for a, b in sorted(set(ss)):
            if a >= end:
                k += 1
            end = max(end, b)
            pid[(cid, a, b)] = f"{cid}#{k}"
    # identical or contained text under different citation ids (e.g. guideline copies inside JTS files) is one passage
    import re
    chunk_text = {c["citation_id"]: c["text"] for c in map(json.loads, open(f"{DEP}/data/doctrine_chunks.jsonl"))}
    ptext = defaultdict(str)
    for (cid, a, b), p in pid.items():
        t = re.sub(r"\W+", " ", chunk_text[cid][a:b].lower()).strip()
        ptext[p] = max(ptext[p], t, key=len)
    up = {p: p for p in ptext}

    def uf(p):
        while up[p] != p:
            up[p] = up[up[p]]; p = up[p]
        return p
    plist = sorted(ptext)
    for i, p in enumerate(plist):
        for q in plist[i + 1:]:
            if p.split("#")[0] != q.split("#")[0] and (ptext[p] in ptext[q] or ptext[q] in ptext[p]):
                up[uf(p)] = uf(q)
    pid = {k: uf(v) for k, v in pid.items()}
    cites = {x["item_id"]: {pid[(q["provenance"]["citation_id"], q["provenance"]["char_start"], q["provenance"]["char_end"])]
                            for q in x["questions"] if q.get("provenance")} for x in ans}
    chunks = sorted(set().union(*cites.values()))                      # passages
    concept = {x["item_id"]: x["concept_id"] for x in ans}
    rngp = random.Random(SEED)

    def pobj(H):
        test = [i for i, c in cites.items() if c and c <= H]
        train = [i for i, c in cites.items() if not (c & H)]
        tc = Counter(concept[i] for i in test)
        miss = sum(1 for c, n in n_c.items() if n >= 5 and tc[c] == 0)
        over = sum(max(0, tc[c] - .35 * n) for c, n in n_c.items())   # no concept moved wholesale into test
        return (abs(len(test) - .2 * len(ans)) + .5 * (len(ans) - len(test) - len(train)) + 20 * miss + over,
                test, train)
    bestp = None
    for _ in range(RESTARTS):
        H = set(rngp.sample(chunks, len(chunks) // 4))
        cur = pobj(H)[0]
        improved = True
        while improved:
            improved = False
            for c in rngp.sample(chunks, len(chunks)):
                H2 = H ^ {c}
                v = pobj(H2)[0]
                if v < cur - 1e-12:
                    H, cur, improved = H2, v, True
        if bestp is None or cur < bestp[0]:
            bestp = (cur, set(H))
    H = bestp[1]
    _, ptest, ptrain = pobj(H)
    prow = []
    for x in items:
        i = x["item_id"] if x["task_type"] == "answerable" else x["derived_from"]   # orphan refusals -> excluded
        s = "test" if i in ptest else "train" if i in ptrain else "excluded"
        prow.append({"item_id": x["item_id"], "task_type": x["task_type"], "concept_id": x["concept_id"], "split": s})
    for i in ptest:
        assert not any(cites[i] & cites[j] for j in ptrain[:0]) and cites[i] <= H
    assert not any(cites[j] & H for j in ptrain)

    os.makedirs(OUT, exist_ok=True)
    for name, rr in (("video_split.csv", rows), ("passage_split.csv", prow)):
        with open(f"{OUT}/{name}", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)

    def table(rr):
        t = defaultdict(Counter)
        for r in rr:
            t[r["split"]][r["task_type"] if r["task_type"] != "answerable" else "answerable"] += 1
        return {s: dict(c) for s, c in t.items()}
    conc = defaultdict(Counter)
    for r in rows:
        if r["task_type"] == "answerable":
            conc[r["concept_id"]][r["split"]] += 1
    test_clean = sum(1 for r in rows if r["split"] == "test" and r["tc3vlm_split"] != "train")
    n_test = sum(1 for r in rows if r["split"] == "test")
    summ = {"seed": SEED, "refusals_whose_parent_is_not_released": orphan, "video_split": table(rows), "video_groups": len(gsplit),
            "video_split_by_concept_answerable": {c: dict(v) for c, v in conc.items()},
            "test_items_without_tc3vlm_training_video": [test_clean, n_test],
            "passage_split": table(prow), "held_out_passages": sorted(H), "n_cited_passages": len(chunks),
            "passage_test_concepts": dict(Counter(by_id[i]["concept_id"] for i in ptest))}
    # channel concentration: channels are known for the videos whose metadata could be read
    ans_rows = [r for r in rows if r["task_type"] == "answerable"]
    vch = {r["video_id"]: r["channel_group"] for r in rows}
    known = [v for v, c in vch.items() if c]
    per_v, per_a = Counter(vch[v] for v in known), Counter(r["channel_group"] for r in ans_rows if r["channel_group"])
    top = per_v.most_common(1)[0][0]
    train_ch = {r["channel_group"] for r in rows if r["split"] == "train" and r["channel_group"]}
    test_known = [r for r in rows if r["split"] == "test" and r["channel_group"]]
    test_ans = [r for r in test_known if r["task_type"] == "answerable"]
    multi = defaultdict(set)
    for v, g in vg.items():
        multi[g].add(v)
    summ["production_groups"] = {"groups": len(gsplit), "groups_with_more_than_one_video": sum(len(m) > 1 for m in multi.values()),
                                 "videos_in_those_groups": sum(len(m) for m in multi.values() if len(m) > 1),
                                 "largest_group_videos": max(len(m) for m in multi.values())}
    summ["channel_concentration"] = {
        "videos": len(vch), "videos_with_known_channel": len(known), "channels": len(per_v),
        "largest_channel": {"channel_group": top, "videos": per_v[top], "answerable_items": per_a[top]},
        "answerable_items": len(ans_rows), "answerable_items_with_known_channel": sum(per_a.values()),
        "test_items_with_known_channel": len(test_known),
        "test_items_whose_channel_is_in_train": sum(r["channel_group"] in train_ch for r in test_known),
        "test_answerable_with_known_channel": len(test_ans),
        "test_answerable_whose_channel_is_in_train": sum(r["channel_group"] in train_ch for r in test_ans)}
    sub = adjudicated_subset(items)
    summ["subsets_by_video_split"] = {name: dict(sorted(Counter(split_of[i] for i in ids).items())) for name, ids in sub.items()}
    json.dump(summ, open(f"{OUT}/splits_summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "held_out_passages"}, indent=1))


def adjudicated_subset(items):
    """Clinically adjudicated evaluation subset: the rated items that remain after the physician adjudication,
    one row per question with its adjudicated state."""
    rated = set(json.load(open(f"{DEP}/gold/ratings.json"))["items"])
    adj = json.load(open(f"{DEP}/gold/adjudication/outcome.json"))["questions"]   # both physicians' assessments
    rows = []
    for x in items:
        if x["item_id"] not in rated:
            continue
        for q in x["questions"]:
            dec = (q.get("adjudication") or {}).get("decisions", [])
            own = [d["action"] for d in dec if d["source"] == "question"]
            state = ("accepted_first_round" if not own else "uncertain" if own[0] == "uncertain"
                     else "kept" if own[0] == "keep" else "corrected")
            a2, a1 = ((adj[q["qid"]][p].get("assessment") or "" for p in ("physician_2", "physician_1")) if own else ("", ""))
            why = (q.get("adjudication") or {}).get("uncertain_reason", "")
            assert (state == "kept" and bool({a1, a2} & {"incomplete", "incorrect"})) == ("kept_with_unfavorable_assessment" in why), q["qid"]
            rows.append({"item_id": x["item_id"], "qid": q["qid"], "type": q["type"], "state": state,
                         "uncertain": bool((q.get("adjudication") or {}).get("uncertain")), "uncertain_reason": why,
                         "rule": ";".join(d["source"] for d in dec if d["source"] != "question"),
                         "assessment_physician_2": a2, "assessment_physician_1": a1,
                         "kept_with_unfavorable_assessment": state == "kept" and bool({a1, a2} & {"incomplete", "incorrect"})})
    with open(f"{OUT}/adjudicated_subset.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # model-consensus subset : selected by model agreement, not validated
    core = [{"item_id": x["item_id"], "concept_id": x["concept_id"], "review_tier": x["review_tier"]}
            for x in items if x["task_type"] == "answerable" and x["audit"]["concept_visible"] == "yes"
            and x["consensus_endorsements"] >= 5]
    assert {c["item_id"] for c in core if c["review_tier"] == "model_consensus"} == {x["item_id"] for x in items if x.get("review_tier") == "model_consensus"}
    with open(f"{OUT}/consensus_subset.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(core[0])); w.writeheader(); w.writerows(core)
    print("model-consensus subset:", len(core), "items", dict(Counter(c["review_tier"] for c in core)))
    # the reviewed cross-video pairs behind video_group; frame ids of sources that are not in this release remain
    dup = json.load(open(f"{REV}/duplicate_footage.json"))     # duplicate_footage.py
    dup["note"] += (" The comparisons used the features of every frame, computed for version 1.1; some pairs involve "
                    "sources for which version 1.2 ships no features or no item.")
    json.dump(dup, open(f"{OUT}/duplicate_footage.json", "w"), indent=1)
    print("adjudicated subset:", len({r["item_id"] for r in rows}), "items,", len(rows), "questions,",
          dict(Counter(r["state"] for r in rows)), "| kept with an unfavorable assessment:",
          dict(Counter(r["type"] for r in rows if r["kept_with_unfavorable_assessment"])))
    return {"adjudicated_subset": sorted({r["item_id"] for r in rows}), "model_consensus_subset": [c["item_id"] for c in core]}


if __name__ == "__main__":
    main()
