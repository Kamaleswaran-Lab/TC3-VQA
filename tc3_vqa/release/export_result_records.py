# Writes the per-item records behind the reported numbers into a built deposit: baseline predictions,
# release-audit verdicts and per-frame reconstruction outcomes, each restricted to what the reported tables use, and
# checks that the deposited summaries are reproduced from them. Usage: export_result_records.py <deposit_dir> <visdep_dir>
from tc3_vqa.paths import EXPERIMENTS, WORK
import csv, importlib.util, json, os, re, shutil, sys
from collections import defaultdict

sys.dont_write_bytecode = True
POOL = WORK
EXP = EXPERIMENTS
RECON = f'{POOL}/revision/frame_reconstruction_released'   # v1.2 test subset to the released frames (subset_frame_reconstruction.py)
DEP, VD = sys.argv[1], sys.argv[2]
os.environ['TC3_DEP'] = DEP
from tc3_vqa.eval import recompute_release_results as RR   # noqa: E402  (coverage rule of the release-audit table)

LOCAL = re.compile(re.escape(os.path.expanduser('~')) + r'|/home/|~/workspace')
R = f'{DEP}/results'
jl = lambda p: [json.loads(l) for l in open(p)]


def write_jl(path, rows):
    with open(path, 'w') as f:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False)
            assert not LOCAL.search(line), (path, line[:200])
            f.write(line + '\n')


def predictions():
    items = jl(f'{DEP}/data/items.jsonl')
    ans = {x['item_id'] for x in items if x['task_type'] == 'answerable'}
    ref = {x['item_id'] for x in items if x['task_type'] != 'answerable'}
    qids = {q['qid'] for x in items for q in x['questions']}
    out = f'{R}/predictions'
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    spec = importlib.util.spec_from_file_location('score_eval', f'{DEP}/eval/scripts/score_eval.py')
    se = importlib.util.module_from_spec(spec); spec.loader.exec_module(se)
    base = json.load(open(f'{R}/baselines.json'))
    doc = {d['model']: d for d in json.load(open(f'{R}/doctrine_open.json'))}
    for m in RR.BASELINES:
        rec = [r for r in jl(f'{POOL}/runs/eval_recog_{m}.jsonl') if r['id'] in ans]
        rf = [r for r in jl(f'{POOL}/runs/refusal_{m}.jsonl') if r['id'] in ref]
        vd = jl(f'{VD}/scored_{m}.jsonl')
        assert len(rec) == len(ans) and len(rf) == len(ref), (m, len(rec), len(rf))
        assert all(r['item_id'] in ans | ref and r['qid'] in qids for r in vd), m
        write_jl(f'{out}/recognition_{m}.jsonl', rec)
        write_jl(f'{out}/refusal_{m}.jsonl', rf)
        write_jl(f'{out}/visual_dependence_{m}.jsonl', vd)
        # the deposited summaries follow from the deposited rows
        s = json.loads(json.dumps(se.score(m, f'{out}/recognition_{m}.jsonl', f'{out}/refusal_{m}.jsonl')))
        assert all(s[k] == base[m][k] for k in s), (m, [k for k in s if s[k] != base[m][k]])
        full = defaultdict(list)
        for r in vd:
            if r['condition'] == 'full':
                full[r['qtype']].append(r)
        mean = lambda rows, k='metric': round(sum(r[k] for r in rows) / len(rows), 4)
        for lv in ('easy', 'hard'):
            assert [mean(full[f'doctrine_mcq_{lv}']), len(full[f'doctrine_mcq_{lv}'])] == base[m]['mcq'][lv], (m, lv)
        d = full['doctrine']
        assert (len(d), mean(d), mean(d, 'strict'), mean(d, 'unsupported')) == \
               (doc[m]['n'], doc[m]['doctrine_partial'], doc[m]['doctrine_strict'], doc[m]['doctrine_unsupported']), m
    print(f'predictions: {len(RR.BASELINES)} models x (recognition {len(ans)}, refusal {len(ref)}, visual dependence); '
          'baselines.json and doctrine_open.json reproduced from them')


def audit_verdicts():
    keep, _ = RR.audit_coverage(DEP)
    g = json.load(open(f'{DEP}/gold/ratings.json'))
    rated = set(g['items']) | set(g['items_removed_by_adjudication'])
    out = f'{R}/release_audit_verdicts'
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    n = {}
    for t in RR.AUDITORS:
        rows = []
        for r in jl(f'{EXP}/release_audit/{t}.jsonl'):
            table = r['item_id'] in keep.get(r['condition'], ())
            if table or (r['condition'] == 'own_answer' and r['item_id'] in rated):
                rows.append({**r, 'in_release_audit_table': table})
        write_jl(f'{out}/{t}.jsonl', rows)
        n[t] = (len(rows), sum(r['in_release_audit_table'] for r in rows))
    # the summary is reproduced from the deposited rows
    summ = json.load(open(f'{R}/release_audit.json'))
    V = {t: jl(f'{out}/{t}.jsonl') for t in RR.AUDITORS}
    for name, (prim, _, ok) in RR.AUDIT_TASKS.items():
        for t in RR.AUDITORS:
            v = [r['verdict'] for r in V[t] if r['in_release_audit_table'] and r['condition'] == prim and r['verdict'] is not None]
            assert round(100 * sum(x == ok for x in v) / len(v), 1) == summ['tasks'][name]['pass_pct'][t], (name, t)
    print('release-audit verdicts (rows, of which in the table):', n)


def reconstruction():
    frames = {f['frame_id'] for x in jl(f'{DEP}/data/items.jsonl') for f in x['frame_refs'] if not f.get('local_path')}
    rows = list(csv.DictReader(open(f'{RECON}/frames.csv')))
    assert {r['frame_id'] for r in rows} == frames, 'the reconstruction test does not cover the frame list of this deposit'
    with open(f'{R}/frame_reconstruction.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['frame_id', 'video_id', 'requires_login', 'status', 'correlation'])
        for r in rows:
            w.writerow([r['frame_id'], r['video_id'], r['requires_login'], r['status'], r['corr']])
    s = json.load(open(f'{RECON}/summary.json'))
    s['test'] = ('scripts/fetch_frames.py run without a signed-in session; a rebuilt frame and the construction frame are '
                 'masked, reduced to 160x90 grey and compared by Pearson correlation')
    s['downloads'] = '2026-12-04, 2026-12-17 and 2026-12-21 (meta/source_videos.csv: status_checked)'
    json.dump(s, open(f'{R}/frame_reconstruction.json', 'w'), indent=1)
    print('frame reconstruction:', s['frames_by_status'])


if __name__ == '__main__':
    predictions(); audit_verdicts(); reconstruction()
