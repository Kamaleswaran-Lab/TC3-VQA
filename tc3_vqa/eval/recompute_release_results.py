# Recomputes the release-dependent results (recognition controls, three-model release audit, direct-generation
# comparison) from stored per-item outputs, restricted to the items of a deposit; writes them in the deposit's schema.
# The stored outputs were produced on the v1.1 inputs, so each function states which released questions it can cover.
# Usage: TC3_VQA_RELEASE=<package> python recompute_release_results.py [out_dir]   (default $TC3_VQA_WORK/results)
from tc3_vqa.paths import EXPERIMENTS, PREVIOUS, RELEASE, WORK
import json, math, os, sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
POOL = WORK
EXP = EXPERIMENTS
V11 = PREVIOUS       # the items the stored audit judged
DEP = RELEASE
BASELINES = ['qwen2vl7b', 'qwen25vl7b', 'phi35v', 'internvl3_8b', 'internvl3_38b']
AUDITORS = ['qwen3vl32b', 'internvl3_78b', 'medgemma27b']
ABSTAIN = 'None of these / cannot be determined from the image'
# audit task -> (primary condition, control condition, verdict that passes)
AUDIT_TASKS = {'answerability': ('refusal', 'how_same_frames', 'unanswerable'),
               'anchoring_doctrine': ('doctrine_scene_own', 'doctrine_scene_swapped', 'specific'),
               'anchoring_how': ('how_own', 'how_swapped', 'specific'),
               'reasoning': ('own_answer', 'swapped_answer', 'correct')}


def load_items(dep):
    return {x['item_id']: x for x in (json.loads(l) for l in open(f'{dep}/data/items.jsonl'))}


def qof(item, qtype):
    return next((q for q in item['questions'] if q['type'] == qtype), None)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0, c - h), min(1, c + h)]


# ---------------------------------------------------------------- recognition controls (results/controls.json)
def controls(dep=None):
    """Frame substitution and first-frame truncation on the released answerable items. Predictions are the stored
    control runs (default recognition wording for every item); the donor of substituted frames is the stored one."""
    items = load_items(dep or DEP)
    ans = {i for i, x in items.items() if x['task_type'] == 'answerable'}
    multi = {i for i in ans if len(items[i]['frame_refs']) > 1}
    rows = lambda kind, m: {r['id']: r for r in map(json.loads, open(f'{POOL}/runs/ctrl_{kind}_{m}.jsonl')) if r['id'] in ans}
    hit = lambda r: r.get('pred') == r.get('gold')
    out = {}
    for m in BASELINES:
        base, swap, one = rows('base543', m), rows('frameswap', m), rows('oneframe', m)
        assert set(base) == set(swap) == set(one) == ans, (m, len(base), len(swap), len(one), len(ans))
        k = sum(hit(r) for r in swap.values())
        b01 = sum(hit(base[i]) and not hit(one[i]) for i in multi)      # correct only with the full window
        b10 = sum(not hit(base[i]) and hit(one[i]) for i in multi)      # correct only with the first frame
        n = b01 + b10
        p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(b01, b10) + 1)) / 2 ** n) if n else 1.0
        out[m] = {'base': sum(hit(r) for r in base.values()) / len(ans), 'swap': k / len(ans),
                  'swap_ci': wilson(k, len(ans)),
                  'swap_abstain': sum(r.get('pred') == ABSTAIN for r in swap.values()) / len(ans),
                  'n_swap': len(ans), 'n_multi': len(multi),
                  'window': sum(hit(base[i]) for i in multi) / len(multi),
                  'one': sum(hit(one[i]) for i in multi) / len(multi), 'b01': b01, 'b10': b10, 'p': p}
    return out


def control_rerun_gap(dep=None):
    """largest |full-window control rerun - stored recognition run| over the released answerable items"""
    ans = {i for i, x in load_items(dep or DEP).items() if x['task_type'] == 'answerable'}
    gap = 0.0
    for m in BASELINES:
        a = [r for r in map(json.loads, open(f'{POOL}/runs/ctrl_base543_{m}.jsonl')) if r['id'] in ans]
        b = [r for r in map(json.loads, open(f'{POOL}/runs/eval_recog_{m}.jsonl')) if r['id'] in ans]
        acc = lambda rs: sum(r.get('pred') == r.get('gold') for r in rs) / len(rs)
        gap = max(gap, abs(acc(a) - acc(b)))
    return gap


# ---------------------------------------------------------------- release audit (results/release_audit.json)
def audit_coverage(dep=None):
    """Released judgements the stored audit covers: the judged text (v1.1) must equal the released text.
    Returns {condition: set of item ids} and, per task, the released questions left out with the reason."""
    new, old = load_items(dep or DEP), load_items(V11)
    ans = [i for i, x in new.items() if x['task_type'] == 'answerable']
    ref = [i for i, x in new.items() if x['task_type'] == 'refusal']
    keep, left_out = {}, {}
    same = lambda i, t, fields: qof(old[i], t) is not None and all(qof(old[i], t).get(f) == qof(new[i], t).get(f) for f in fields)
    assert all(same(i, 'refusal', ('question',)) for i in ref)
    keep['refusal'] = set(ref)
    # control: the HOW question of the answerable item whose frames the refusal reuses, when that question is released
    keep['how_same_frames'] = {i for i in ref if new[i].get('derived_from') in new and qof(new[new[i]['derived_from']], 'how')
                               and same(new[i]['derived_from'], 'how', ('question',))}
    for t, fields, conds, task in (('doctrine_scene', ('question',), ('doctrine_scene_own', 'doctrine_scene_swapped'), 'anchoring_doctrine'),
                                   ('how', ('question',), ('how_own', 'how_swapped'), 'anchoring_how'),
                                   ('reasoning', ('question', 'answer'), ('own_answer', 'swapped_answer'), 'reasoning')):
        have = [i for i in ans if qof(new[i], t)]
        ok = {i for i in have if same(i, t, fields)}
        for c in conds:
            keep[c] = ok
        left_out[task] = {'released_questions': len(have), 'covered': len(ok),
                          'changed_since_audit': sorted(set(have) - ok)}
    left_out['answerability'] = {'released_questions': len(ref), 'covered': len(ref), 'changed_since_audit': []}
    return keep, left_out


def ac1_binary(rows):
    r = len(rows[0])
    pa = sum((k * (k - 1) + (r - k) * (r - k - 1)) / (r * (r - 1)) for k in (sum(x) for x in rows)) / len(rows)
    pi = sum(sum(x) / r for x in rows) / len(rows)
    pe = 2 * pi * (1 - pi)
    return (pa - pe) / (1 - pe)


def release_audit(dep=None, gold=True):
    """Same schema as experiments/release_audit/release_audit_summary.json, over the covered released judgements."""
    dep = dep or DEP
    keep, left_out = audit_coverage(dep)
    R = {t: [r for r in map(json.loads, open(f'{EXP}/release_audit/{t}.jsonl')) if r['item_id'] in keep.get(r['condition'], ())]
         for t in AUDITORS}
    out = {'models': AUDITORS, 'tasks': {}, 'coverage': left_out,
           'note': 'verdicts were made on the version 1.1 text; a released question is included when its judged text '
                   '(question; for reasoning, question and answer) is unchanged in this release'}

    def dist(recs):
        c = Counter(r['verdict'] for r in recs)
        return {str(k) if k is not None else 'null': round(100 * v / len(recs), 1) for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))} | {'n': len(recs)}

    def pass_pct(recs, ok):           # over parsed verdicts, as reported in the table
        v = [r['verdict'] for r in recs if r['verdict'] is not None]
        return round(100 * sum(x == ok for x in v) / len(v), 1)

    def majority(cond, ok):
        V = {t: {r['item_id']: r['verdict'] for r in R[t] if r['condition'] == cond and r['verdict'] is not None} for t in AUDITORS}
        common = sorted(set.intersection(*(set(v) for v in V.values())))
        rows = [[V[t][i] == ok for t in AUDITORS] for i in common]
        return rows, common

    for name, (prim, ctl, ok) in AUDIT_TASKS.items():
        rec = {'pass_verdict': ok, 'per_model': {}, 'pass_pct': {}, 'control_pass_pct': {}}
        for t in AUDITORS:
            rec['per_model'][t] = {c: dist([r for r in R[t] if r['condition'] == c]) for c in (prim, ctl)}
            rec['pass_pct'][t] = pass_pct([r for r in R[t] if r['condition'] == prim], ok)
            rec['control_pass_pct'][t] = pass_pct([r for r in R[t] if r['condition'] == ctl], ok)
        rows, common = majority(prim, ok)
        rec['primary_all_parsed'] = len(common)
        rec['majority_pass_pct'] = round(100 * sum(sum(x) >= 2 for x in rows) / len(rows), 1)
        rec['ac1'] = round(ac1_binary(rows), 3)
        crow, ccommon = majority(ctl, ok)
        rec['control_all_parsed'] = len(ccommon)
        rec['control_majority_pass_pct'] = round(100 * sum(sum(x) >= 2 for x in crow) / len(crow), 1)
        if name == 'anchoring_doctrine':   # share of doctrine questions the majority judged generic on their own frames
            V = {t: {r['item_id']: r['verdict'] for r in R[t] if r['condition'] == prim} for t in AUDITORS}
            rec['majority_generic_pct'] = round(100 * sum(sum(V[t][i] == 'generic' for t in AUDITORS) >= 2 for i in common) / len(common), 1)
        out['tasks'][name] = rec

    if gold:   # reasoning verdicts against the two physicians' first-round ratings; both saw the version 1.1 answer,
        # so every rated item that reached the adjudication (87) is compared, whether or not its answer changed or the
        # adjudication removed the item later
        g = json.load(open(f'{dep}/gold/ratings.json'))
        g = {**g['items'], **g['items_removed_by_adjudication']}
        P = ('physician_1', 'physician_2')
        V = {t: {r['item_id']: r['verdict'] for r in map(json.loads, open(f'{EXP}/release_audit/{t}.jsonl'))
                 if r['condition'] == 'own_answer' and r['verdict'] is not None} for t in AUDITORS}
        cal = {}
        for name, vote in [(t, (lambda i, t=t: V[t][i] == 'correct')) for t in AUDITORS] + \
                          [('majority', lambda i: sum(V[t][i] == 'correct' for t in AUDITORS) >= 2)]:
            pairs = [(vote(i), [g[i]['labels'][p].get('reasoning') for p in P]) for i in g if all(i in V[t] for t in AUDITORS)]
            pairs = [(m, p) for m, p in pairs if None not in p]
            both = [m for m, p in pairs if all(x == 'correct' for x in p)]
            flag = [m for m, p in pairs if any(x != 'correct' for x in p)]
            cal[name] = {'n': len(pairs), 'model_correct_when_both_physicians_correct': [sum(both), len(both)],
                         'model_correct_when_a_physician_flags': [sum(flag), len(flag)]}
        cal['note'] = ('first-round ratings of the reasoning answer by both physicians on the rated items that reached the '
                       'adjudication, including the items it removed; verdicts and ratings refer to the version 1.1 answer')
        out['reasoning_vs_physicians'] = cal
    return out


# ---------------------------------------------------------------- direct-generation comparison
# The comparison is defined on the 288 pre-gate candidates whose concept the visibility audit confirmed (abl_figure_data.py),
# not on the released items: the consensus gate's voters include most generators, so released items are scenes those
# models already recognise. released_only=True gives the restriction to the deposit's items as a sensitivity analysis.
def _candidate_items(dep, released_only):
    from tc3_vqa.ablation import figure_data as F
    if not released_only:
        return F.ITEMS, None
    import tempfile
    rel = set(load_items(dep or DEP))
    tmp = tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False)
    tmp.writelines(l for l in open(F.ITEMS) if json.loads(l)['item_id'] in rel)
    tmp.close()
    return tmp.name, tmp.name


def model_authored_qa(dep=None, released_only=False):
    """results/model_authored_qa.json: off-concept and clean-QA rates of directly generated questions and answers"""
    from tc3_vqa.ablation import figure_data as F
    import contextlib, io, tempfile
    items, tmp = _candidate_items(dep, released_only)
    keep_items, keep_out = F.ITEMS, F.OUT
    out = Path(tempfile.mkstemp(suffix='.json')[1])
    try:
        F.ITEMS, F.OUT = items, out
        with contextlib.redirect_stdout(io.StringIO()):
            F.main()
        return json.load(open(out))
    finally:
        F.ITEMS, F.OUT = keep_items, keep_out
        out.unlink()
        if tmp:
            os.unlink(tmp)


def reference_vs_model_answers(dep=None, released_only=False, run='claude_answer_only_lso', axis='medical_accuracy'):
    """results/reference_vs_model_answers.json: paired judge ratings of reference and model answers (abl_paired_rubric.py)"""
    from collections import defaultdict
    import numpy as np
    from tc3_vqa.ablation import analyze as A
    from tc3_vqa.ablation import paired_rubric as PR
    rel = set(load_items(dep or DEP)) if released_only else None
    rdir = Path(A.OUT) / run
    key, J = A.load(rdir); M = A.record_metrics(key, J)
    recs = {json.loads(l)['rec_id']: json.loads(l) for l in open(rdir / 'judge_inputs.jsonl')}
    pair = defaultdict(dict)
    for rid, k in key.items():
        if k['type'] in A.OPEN and (rel is None or k['item_id'] in rel):
            pair[(k['item_id'], k['type'])][k['arm']] = (rid, k['video_id'])
    pairs = {p: d for p, d in pair.items() if 'A' in d and 'C' in d}
    out = {'axis': axis, 'pairs': len(pairs),
           'same_question': sum(recs[d['A'][0]]['question'] == recs[d['C'][0]]['question'] for d in pairs.values()),
           'same_packet': sum(recs[d['A'][0]]['packet'] == recs[d['C'][0]]['packet'] for d in pairs.values()), 'judges': {}}
    for j, label in PR.JUDGES:
        a, c, by_video = [], [], defaultdict(list)
        win = tie = loss = 0
        for d in pairs.values():
            sa, sc = M[j].get(d['A'][0], {}).get(axis), M[j].get(d['C'][0], {}).get(axis)
            if sa is None or sc is None:
                continue
            a.append(sa); c.append(sc); by_video[d['A'][1]].append(sc - sa)
            win += sc > sa; tie += sc == sa; loss += sc < sa
        lo, hi = PR.boot(by_video)
        out['judges'][j] = {'label': label, 'n': len(a), 'released': float(np.mean(a)), 'opus': float(np.mean(c)),
                            'diff_opus_minus_released': float(np.mean(c) - np.mean(a)), 'ci': [lo, hi],
                            'opus_higher': win, 'tie': tie, 'released_higher': loss}
    return out


if __name__ == '__main__':
    out = Path(sys.argv[1] if len(sys.argv) > 1 else f'{POOL}/results')
    out.mkdir(parents=True, exist_ok=True)
    assert not str(out.resolve()).startswith(str(Path(DEP).resolve())), 'do not write into the deposit'
    files = {'controls.json': controls(), 'release_audit.json': release_audit(),
             'model_authored_qa.json': model_authored_qa(), 'reference_vs_model_answers.json': reference_vs_model_answers(),
             'model_authored_qa_released_subset.json': model_authored_qa(released_only=True),
             'reference_vs_model_answers_released_subset.json': reference_vs_model_answers(released_only=True)}
    for name, data in files.items():
        json.dump(data, open(out / name, 'w'), indent=1)
    print(f'deposit {DEP}\nwrote to {out}: ' + ', '.join(files))
