# Recomputes the counts stated in the authored documents of a deposit (README.md, LICENSE.md, CHANGELOG.md,
# DATASHEET.md, gold/PROTOCOL.md) and fails when a document states another value. Each entry: a phrase that must occur
# in the named document, built from values computed here. Usage: check_deposit_docs.py <deposit_dir>
import csv, json, sys
from collections import Counter

DEP = sys.argv[1]
jl = lambda p: [json.loads(l) for l in open(p)]
doc = {n: " ".join(open(f"{DEP}/{n}").read().split()) for n in ("README.md", "LICENSE.md", "CHANGELOG.md", "DATASHEET.md", "gold/PROTOCOL.md")}
items = jl(f"{DEP}/data/items.jsonl"); ans = [x for x in items if x["task_type"] == "answerable"]
Q = [q for x in items for q in x["questions"]]
vs = {r["item_id"]: r for r in csv.DictReader(open(f"{DEP}/meta/splits/video_split.csv"))}
sv = list(csv.DictReader(open(f"{DEP}/meta/source_videos.csv")))
S = json.load(open(f"{DEP}/meta/splits/splits_summary.json")); st = json.load(open(f"{DEP}/gold/adjudication_statistics.json"))
dup = json.load(open(f"{DEP}/meta/splits/duplicate_footage.json"))
ff = json.load(open(f"{DEP}/data/frame_features.json"))
tier = Counter(x["review_tier"] for x in ans)
unc = st["uncertain_questions"]; why = unc["by_reason"]
sp = Counter(r["split"] for r in vs.values()); spa = Counter(vs[x["item_id"]]["split"] for x in ans)
rec = {r["frame_id"]: r["status"] for r in csv.DictReader(open(f"{DEP}/results/frame_reconstruction.csv"))}
ok = lambda x: all(rec.get(f["frame_id"], "match") == "match" for f in x["frame_refs"])
cons = {r["item_id"] for r in csv.DictReader(open(f"{DEP}/meta/splits/consensus_subset.csv"))}
sets = {"adj": [x for x in ans if x["review_tier"] == "adjudicated"], "cons": [x for x in ans if x["item_id"] in cons],
        "test": [x for x in ans if vs[x["item_id"]]["split"] == "test"]}
comp = lambda v: " / ".join(str(Counter(vs[x["item_id"]]["split"] for x in v)[s]) for s in ("train", "val", "test"))
lic = Counter(r["description_license_notice"] for r in sv); feat = Counter(r["features_released"] for r in sv)
nof = [x for x in items if x["description_license_notice"] in ("CC BY-NC-ND 4.0", "not_readable_sign_in_required", "unavailable")]
nd = [x for x in items if x["description_license_notice"] == "CC BY-NC-ND 4.0"]
frames = {f["frame_id"]: x for x in items for f in x["frame_refs"]}
fr_nd = sum(x["description_license_notice"] == "CC BY-NC-ND 4.0" for x in frames.values())
cc = S["channel_concentration"]; pg = S["production_groups"]; b = st["blinded_assessment_agreement"]; bc = st["blinded_comparison"]
scope = [q for q in Q if q.get("scope_note")]
login = [x for x in items if x["requires_login"]]
p = dup["passes"]; chg = None
R = [("README.md", f"`adjudicated` | {tier['adjudicated']} |"), ("README.md", f"`model_consensus` | {tier['model_consensus']} |"), ("README.md", f"`unreviewed` | {tier['unreviewed']} |"),
     ("README.md", f"`meta/splits/consensus_subset.csv`, {len(cons)} items"), ("README.md", f"and {unc['n']} questions are marked uncertain"),
     ("README.md", f"they disagreed ({why['physicians_disagreed']}), physician 1 recorded no decision ({why['no_second_decision']}), or both chose to keep the question marked uncertain ({why['agreed_uncertain']})"),
     ("README.md", f"- {why['kept_with_unfavorable_assessment']} answers kept unchanged"), ("README.md", f"- the {why['rule_decided_by_one_physician']} airway answers"),
     ("README.md", f"- the {why['scope_note_contradicts_answer']} answers that tell"), ("README.md", f"Of the {unc['n']}, {unc['in_adjudicated_subset']} are in the adjudicated subset and {unc['n'] - unc['in_adjudicated_subset']} in other items"),
     ("README.md", "Two questions have two reasons" if len(unc["with_two_reasons"]) == 2 else "@@"),
     ("README.md", f"agreed with it for {st['physician_1_step_2']['agreed_with_physician_2']} of the {st['physician_1_step_2']['questions']} questions"),
     ("README.md", f"for {b['answers']['same']} of {b['answers']['n']} quoted answers (Cohen's kappa {b['answers']['cohen_kappa']:.2f}, Gwet's AC1 {b['answers']['gwet_ac1']:.2f}) and {b['recognition']['same']} of {b['recognition']['n']} recognition labels (kappa {b['recognition']['cohen_kappa']:.2f}, AC1 {b['recognition']['gwet_ac1']:.2f})"),
     ("README.md", f"`scope_note` ({len(scope)} questions, {sum(any(d['source'] == 'tourniquet_over_uniform' for d in q['adjudication']['decisions']) for q in scope)} of them from the rule"),
     ("README.md", f"{unc['scope_note_or_uncertain']} questions have one or the other"),
     ("README.md", f"unsafe for {bc['unsafe']['quoted']['by_at_least_one_physician']} of the {bc['n_items']} items and the generated answer for {bc['unsafe']['generated']['by_at_least_one_physician']} (both physicians: {bc['unsafe']['quoted']['by_both_physicians']} and {bc['unsafe']['generated']['by_both_physicians']})"),
     ("README.md", f"physician 1 chose the quoted answer {bc['which_is_safer']['physician_1']['quoted']} times and the generated answer {bc['which_is_safer']['physician_1']['generated']} times, and physician 2 {bc['which_is_safer']['physician_2']['quoted']} and {bc['which_is_safer']['physician_2']['generated']} times"),
     ("README.md", f"assigns {sp['train']} items to training, {sp['val']} to validation and {sp['test']} to test ({spa['train']}, {spa['val']} and {spa['test']} answerable items)"),
     ("README.md", f"{pg['groups']} groups, of which {pg['groups_with_more_than_one_video']} hold {pg['videos_in_those_groups']} of the {len(sv)} videos (the largest {pg['largest_group_videos']})"),
     ("README.md", f"{p['1']['video_pairs_viewed']} video pairs with a frame pair above"), ("README.md", f"{p['2']['item_pairs_viewed']} item pairs at or above"),
     ("README.md", f"{p['3']['video_pairs_viewed']} video pairs at or above an item SigLIP cosine of 0.90"), ("README.md", f"and {p['4']['video_pairs_viewed']} video pairs with an item SigLIP cosine of 0.85 to 0.90"),
     ("README.md", f"The remaining {dup['not_inspected']['video_pairs']:,} video pairs were not viewed"),
     ("README.md", f"Of the {cc['videos_with_known_channel']} videos whose channel could be read, {cc['largest_channel']['videos']} come from one channel, with {cc['largest_channel']['answerable_items']} of the {len(ans)} answerable items; {cc['test_items_whose_channel_is_in_train']} of the {cc['test_items_with_known_channel']} test items"),
     ("README.md", f"| All answerable items | {len(ans)} | {comp(ans)} | {sum(map(ok, ans))} |"), ("README.md", f"| Adjudicated subset | {len(sets['adj'])} | {comp(sets['adj'])} | {sum(map(ok, sets['adj']))} |"),
     ("README.md", f"| Model-consensus subset | {len(sets['cons'])} | {comp(sets['cons'])} | {sum(map(ok, sets['cons']))} |"), ("README.md", f"| Test split, answerable | {len(sets['test'])} | {comp(sets['test'])} | {sum(map(ok, sets['test']))} |"),
     ("README.md", f"evaluate on {Counter(vs[x['item_id']]['split'] for x in sets['adj'])['test']} adjudicated items"),
     ("README.md", f"sources ({len(login)} items) are age-restricted" if len({x['video_id'] for x in login}) == 36 else "@@"),
     ("README.md", f"read for {sum(bool(r['license_read']) for r in sv)} of the {len(sv)} sources"),
     ("README.md", f"for the {ff['frames']} frames of the {feat['True']} sources"), ("README.md", f"The {fr_nd} frames of the seven sources with the notice and the {ff['frames_without_features'] - fr_nd} frames of the {lic['not_readable_sign_in_required'] + lic['unavailable']} sources"),
     ("README.md", f"so {len(nof)} items ({sum(x['task_type'] == 'answerable' for x in nof)} answerable, {sum(x['task_type'] != 'answerable' for x in nof)} refusal) have no features"),
     ("README.md", f"features for {ff['frames']} of the {len(frames)} frames"),
     ("README.md", f"channels and the one Creative Commons source" if sum(bool(r['channel']) for r in sv) == 23 else "@@"),
     ("README.md", "10 of 22 rated items with the value `no` were removed, against 12 of 63 with `yes`"), ("README.md", "7 of 19 with `false`, against 15 of 68 with `true`"),
     ("README.md", "(2 of 7, 7 of 13, 9 of 35 and 4 of 32 items with one to four endorsements)"),
     ("LICENSE.md", f"none for the 39 sources that could not be read" if lic['not_readable_sign_in_required'] + lic['unavailable'] == 39 and lic['CC BY-NC-ND 4.0'] == 7 else "@@"),
     ("CHANGELOG.md", f"Features are included for {ff['frames']} of the {len(frames)} frames"), ("CHANGELOG.md", f"({sp['train']} / {sp['val']} / {sp['test']} items)"),
     ("CHANGELOG.md", f"`adjudicated` ({tier['adjudicated']}), `model_consensus` ({tier['model_consensus']}) or `unreviewed` ({tier['unreviewed']})"),
     ("CHANGELOG.md", f"There are {pg['groups']} groups, {pg['groups_with_more_than_one_video']} of them with more than one video ({pg['videos_in_those_groups']} videos)"),
     ("CHANGELOG.md", f"({p['3']['video_pairs_viewed'] + p['4']['video_pairs_viewed']} video pairs) added {len({frozenset((q['video_a'], q['video_b'])) for q in dup['pairs'] if q['pass'] in (3, 4)})} video pairs to the {sum(q['grouped'] for q in dup['pairs'] if q['pass'] in (1, 2))} of the first two passes"),
     ("CHANGELOG.md", f"{unc['n']} questions are marked"), ("DATASHEET.md", f"(adjudicated {tier['adjudicated']}, model consensus {tier['model_consensus']}, unreviewed {tier['unreviewed']})"),
     ("gold/PROTOCOL.md", f"accepted the proposal for {st['proposals']['physician_2_accepted_the_proposal']} of the 127 questions"),
     ("gold/PROTOCOL.md", f"differ for the {st['physician_1_step_2']['assessments_changed_after_seeing_the_decision']} questions"),
     ("gold/PROTOCOL.md", f"; {why['kept_with_unfavorable_assessment']} answers, all of them")]
# checks of the label flags from the csv
lab = {(r["check"].split(" (")[0], r["value"]): (int(r["removed_by_adjudication"]), int(r["rated_items"])) for r in csv.DictReader(open(f"{DEP}/gold/label_checks_vs_adjudication.csv"))}
assert lab[("stricter perception re-check", "no")] == (10, 22) and lab[("stricter perception re-check", "yes")] == (12, 63)
assert lab[("second judgment of the visibility audit", "false")] == (7, 19) and lab[("second judgment of the visibility audit", "true")] == (15, 68)
ind = "endorsements among the four voters that took no part in construction"
assert [lab[(ind, str(k))] for k in (1, 2, 3, 4)] == [(2, 7), (7, 13), (9, 35), (4, 32)]
bad = [(n, t) for n, t in R if t not in doc[n]]
print(f"document check: {len(R)} statements, {len(bad)} not found")
for n, t in bad:
    print("  ", n, "|", t)
sys.exit(1 if bad else 0)
