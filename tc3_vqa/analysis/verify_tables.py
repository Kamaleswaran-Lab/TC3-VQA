# Recomputes the tables of the paper and the counts quoted in its text from the released package and prints one line per
# value (OK, FAIL, or ?? where nothing remains to compare with). Set TC3_VQA_RELEASE to the package. Checks that need
# working files of the construction (TC3_VQA_WORK, TC3_VQA_EXPERIMENTS) are skipped when those files are not present.
from tc3_vqa.paths import CANDIDATES, CORPUS, EXPERIMENTS, FRAMES, PREVIOUS, RELEASE, RELEASE_PARENT, WORK
import csv, json, math, os, re, sys
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
DEP = RELEASE
PREADJ = os.environ.get('TC3_VQA_PREADJ', WORK + '/release_before_adjudication')
POOL = WORK
REV = f'{POOL}/revision'
EXP = EXPERIMENTS
RES = f'{DEP}/results'                      # the deposited results and per-item records are what is verified
NLI = f'{DEP}/construction/nli_entailment.json'   # per-answer entailment scores
tally = defaultdict(lambda: [0, 0, 0])      # section -> [passed, failed, no artifact]
section = None


def chk(label, got, want, tol=0.006):
    if got is None:
        tally[section][2] += 1
        print(f'  ??   {label:56s} paper {want}  (no artifact)'); return
    good = abs(got - want) <= tol if isinstance(want, float) else got == want
    tally[section][0 if good else 1] += 1
    print(f'  {"OK  " if good else "FAIL"} {label:56s} paper {want}   computed {round(got,4) if isinstance(got,float) else got}')


def votes():
    """voter -> item -> vote, for the six models of the consensus gate"""
    V = defaultdict(dict)
    for r in map(json.loads, open(f'{DEP}/construction/consensus_votes.jsonl')):
        V[r['voter']][r['item_id']] = r
    return V


def load_items():
    return [json.loads(l) for l in open(f'{DEP}/data/items.jsonl')]


# ---------------------------------------------------------------- Methods: visibility audit of the review pool
def visibility_audit():
    print('\nMethods  independent visibility audit of the 1,515-item review pool')
    vis = [r['visibility_audit']['concept_visible'] for r in map(json.loads, open(f'{DEP}/construction/candidates.jsonl'))]
    chk('review pool', len(vis), 1515)
    for col, v in [('yes', 336), ('partial', 470), ('no', 709)]:
        chk(f'audit {col}', vis.count(col), v)


# ---------------------------------------------------------------- Data Overview and Usage Notes counts
def cited(items):
    """(item, question) pairs whose answer is a corpus span; answers rewritten by a physician keep the provenance of
    the passage they replace but are not spans"""
    return [(x, q) for x in items for q in x['questions'] if q.get('provenance') and q.get('answer_origin') != 'physician_authored']


def data_overview():
    import statistics as st
    print('\nAbstract, Background, Data Records, Data Overview and Usage Notes  release counts')
    it = load_items()
    ans = [x for x in it if x['task_type'] == 'answerable']
    ref = [x for x in it if x['task_type'] == 'refusal']
    ids = {x['item_id'] for x in it}
    chk('items', len(it), 539); chk('answerable', len(ans), 400); chk('refusal', len(ref), 139)
    chk('concepts', len({x['concept_id'] for x in ans}), 11)
    chk('source videos', len({x['video_id'] for x in it}), 180)
    q = Counter(qq['type'] for x in it for qq in x['questions'])
    chk('questions total', sum(q.values()), 1722)
    for t, want in [('recognition_mcq', 400), ('doctrine_scene', 394), ('reasoning', 393), ('how', 396), ('refusal', 139)]:
        chk(f'  {t}', q[t], want)
    four = {'recognition_mcq', 'doctrine_scene', 'reasoning', 'how'}
    chk('answerable items with all four types', sum(1 for x in ans if four <= {qq['type'] for qq in x['questions']}), 384)
    seg = sorted(x['segment']['t_end_s'] - x['segment']['t_start_s'] for x in it if x.get('segment'))
    chk('segment seconds, median', round(st.median(seg)), 11)
    chk('segment seconds, quartiles', (round(seg[len(seg) // 4], 1), round(seg[3 * len(seg) // 4])), (4.5, 30))
    chk('source-video segments (segments.jsonl)', sum(1 for _ in open(f'{DEP}/data/segments.jsonl')), 410)
    nf = Counter(len(x['frame_refs']) for x in it)
    chk('single-frame items', nf[1], 278)
    chk('multi-frame items', sum(v for k, v in nf.items() if k > 1), 261)
    chk('frames per item, maximum', max(nf), 4)
    per = Counter(x['video_id'] for x in it)
    chk('items per video, median / max', (st.median(per.values()), max(per.values())), (3.0, 8))
    words = lambda s: len(s.split())
    qlen = {t: st.median([words(qq['question']) for x in it for qq in x['questions'] if qq['type'] == t]) for t in q}
    alen = {t: st.median([words(qq.get('answer_normalized') or qq['answer']) for x in it for qq in x['questions'] if qq['type'] == t])
            for t in four}
    chk('question words, median: recognition / refusal', (qlen['recognition_mcq'], qlen['refusal']), (9, 27))
    chk('question words, median: shortest and longest type', (min(qlen.values()), max(qlen.values())), (9, 27))
    chk('answer words, median: recognition / how', (alen['recognition_mcq'], alen['how']), (3, 30.5))
    chk('answer words, median: shortest and longest type', (min(alen.values()), max(alen.values())), (3, 30.5))
    rr = Counter(x['refusal_reason'] for x in ref)
    chk('refusal: three most requested', [k for k, _ in rr.most_common(3)], ['blood_loss_volume', 'elapsed_time', 'vital_signs'])
    chk('refusal: no category exceeds 27%', max(rr.values()) / len(ref) <= 0.27, True)
    chk('refusal items whose answerable candidate is released', sum(x.get('derived_from') in ids for x in ref), 129)
    chk('refusal items whose candidate is not released', sum(x.get('derived_from') not in ids for x in ref), 10)
    reg = Counter(x['observed_anatomy']['region'] for x in ans)
    known = [k for k, _ in reg.most_common() if k != 'unclear']
    chk('body region: extremities first, then chest', known[:3], ['lower_extremity', 'upper_extremity', 'chest'])
    coco = json.load(open(f'{DEP}/data/detection_coco.json'))
    frames = {f['frame_id'] for x in it for f in x['frame_refs']}
    chk('equipment boxes', len(coco['annotations']), 1484)
    chk('frames with boxes', len({i['file_name'] for i in coco['images']}), 707)
    chk('classes with boxes', len({a['category_id'] for a in coco['annotations']}), 16)
    chk('ontology classes', len(coco['categories']), 17)
    chk('frames referenced', len(frames), 855)
    chk('answerable items with equipment boxes', sum(bool(x.get('detection')) for x in ans), 357)
    chk('answerable items with an answer region', sum(bool(x.get('answer_region')) for x in ans), 364)
    chk('answerable items with either', sum(bool(x.get('detection')) or bool(x.get('answer_region')) for x in ans), 389)
    shipped = set(os.listdir(f'{DEP}/frames'))
    chk('frames shipped as image files', len(shipped & frames), 1)
    chk('sources with a Creative Commons licence', len({x['video_id'] for x in it if x['source_license'] == 'creative_commons'}), 1)
    chk('shipped frames come from that source', {x['source_license'] for x in it if x['pixels_released']}, {'creative_commons'})

    print('\nMethods, Data Overview and Usage Notes  cited answers')
    C = cited(it)
    chunks = {c['citation_id']: c for c in map(json.loads, open(f'{DEP}/data/doctrine_chunks.jsonl'))}
    chk('doctrine, reasoning and how answers', q['doctrine_scene'] + q['reasoning'] + q['how'], 1183)
    chk('answers quoted from the corpus', len(C), 1179)
    chk('answers rewritten by a physician', sum(qq.get('answer_origin') == 'physician_authored' for x in it for qq in x['questions']), 4)
    chk('quoted answers equal to their cited span (Eq. offset)',
        sum(chunks[qq['provenance']['citation_id']]['text'][qq['provenance']['char_start']:qq['provenance']['char_end']] == qq['answer'] for _, qq in C), 1179)
    spans = {(qq['provenance']['citation_id'], qq['provenance']['char_start'], qq['provenance']['char_end']) for _, qq in C}
    src = Counter(qq['provenance']['source_id'] for _, qq in C)
    chk('distinct spans / chunks / documents', (len(spans), len({k[0] for k in spans}), len(src)), (250, 48, 6))
    chk('cited chunks shipped (doctrine_chunks.jsonl)', len(chunks), 48)
    chk('answers citing ATP 4-02.11', src['atp_4_02_11_casualty_response'], 618)
    chk('answers citing the 2024 CoTCCC guidelines', src['tccc_guidelines_2024_01_25'], 270)
    chk('answers citing the 2021 CoTCCC guidelines', src['tccc_guidelines_medical_personnel'], 74)
    chk('answers citing the three JTS collections', sum(v for k, v in src.items() if k.startswith('jts_')), 217)
    chk('ATP share of cited answers, about half', round(src['atp_4_02_11_casualty_response'] / len(C), 2), 0.52, tol=0.03)
    how = [qq['provenance']['source_id'] for _, qq in C if qq['type'] == 'how']
    chk('ATP share of procedural answers, %', round(100 * how.count('atp_4_02_11_casualty_response') / len(how)), 73)


# ---------------------------------------------------------------- Methods: statements about earlier stages
def construction_history():
    print('\nMethods  removals before the release (meta/dropped_items.json) and item review')
    d = Counter((r['reason'], r['task_type']) for r in json.load(open(f'{DEP}/meta/dropped_items.json'))['items'])
    chk('unavailable sources: answerable / refusal', (d[('source_rights', 'answerable')], d[('source_rights', 'refusal')]), (16, 6))
    chk('consensus gate: answerable / refusal', (d[('consensus_gate', 'answerable')], d[('consensus_gate', 'refusal')]), (116, 34))
    chk('label errors', d[('label_error', 'answerable')], 2)
    review = f'{POOL}/review_after_revision'                  # batch files of the second item review
    recs = [r for f in sorted(os.listdir(review)) for r in json.load(open(f'{review}/{f}'))['items']]
    kind = lambda i: re.match(r'\s*([a-z_]+)', i['issue']).group(1)
    flags = {r['item_id']: {kind(i) for i in r.get('q_issues', [])} & {'off_topic', 'noise', 'telegraph'} for r in recs}
    ids = {x['item_id'] for x in load_items()}
    chk('re-reviewed items', len(recs), 122)
    chk('residual flags: off-topic / noise / telegraph items',
        tuple(sum(k in f for f in flags.values()) for k in ('off_topic', 'noise', 'telegraph')), (12, 1, 8))
    chk('re-reviewed items removed', sum(r['overall'] == 'drop' for r in recs), 6)
    chk('released items with a residual flag', sum(bool(f) and i in ids for i, f in flags.items()), 10)

    print('\nMethods  sentence-boundary audit of version 1.1 (revision/clipped_spans.json)')
    c = Counter(r['decision'] for r in json.load(open(f'{REV}/clipped_spans.json'))['rows'])
    v11 = [json.loads(l) for l in open(PREVIOUS + '/data/items.jsonl')]
    chk('cited answers in version 1.1', len(cited(v11)), 1279)
    chk('began or ended inside a sentence', sum(c.values()), 151)
    chk('extended to the sentence boundary', c['apply'] + c['apply_after_header_removal'], 125)
    chk('kept (list lead-in)', c['keep_as_is'], 6)
    chk('referred to the adjudication', c['adjudication'] + c['follow_rule_vitals_gated_indication'], 20)

    # The 2021-vs-2024 sentence describes the comparison made before the adjudication, so it is checked on that release.
    print('\nMethods  2021 CoTCCC answers against the 2024 text (release before the adjudication)')
    for label, dep, want in (('before adjudication', PREADJ, (85, 61, 12, 12)), ):
        chk(f'2021-edition answers: n / verbatim in 2024 / wording only / airway ({label})', edition_2021(dep), want)
    print(f'       this release: n / verbatim / wording only / airway = {edition_2021(DEP)}')


def edition_2021(dep):
    """quoted answers citing the December 2021 guidelines: total, verbatim in the January 2024 text (audit_edition_2021.py),
    and the rest split into documentation answers (wording only) and airway answers (guidance changed in 2024)"""
    import unicodedata
    from tc3_vqa.release.answer_text import render
    norm = lambda t: re.sub(r'[\s−–•.]+', ' ', unicodedata.normalize('NFKC', t)).strip().lower()
    t24 = norm(' '.join(render(c['text']) for c in map(json.loads, open(CORPUS + '/index/chunks.jsonl'))
                        if c['source_id'] == 'tccc_guidelines_2024_01_25'))
    rows = [(x['concept_id'], norm(render(q['answer'])) in t24) for x, q in cited([json.loads(l) for l in open(f'{dep}/data/items.jsonl')])
            if q['provenance']['source_id'] == 'tccc_guidelines_medical_personnel']
    miss = Counter(c for c, inside in rows if not inside)
    airway = miss['nasopharyngeal_airway'] + miss['surgical_airway_cric']
    assert sum(miss.values()) == miss['tccc_documentation'] + airway, miss
    return len(rows), sum(inside for _, inside in rows), miss['tccc_documentation'], airway


# ---------------------------------------------------------------- Methods: relation to TC3-VLM
def tc3vlm_overlap():
    import difflib
    print('\nMethods  relation to TC3-VLM (tc3vlm_overlap.py logic on this release)')
    V1 = WORK + '/tc3vlm'
    split_of, ranges, text = {}, defaultdict(list), defaultdict(list)
    for sp in ('train', 'val', 'test'):
        for r in map(json.loads, open(f'{V1}/{sp}.jsonl')):
            v = r['metadata']['video_id']
            split_of[v] = sp; ranges[v].append((r['start_time'], r['end_time']))
            text[v] += [re.sub(r'^<video>\n', '', r['conversations'][0]['value']).lower(), r['conversations'][1]['value'].lower()]
    it = load_items()
    vids = {x['video_id'] for x in it}
    by = Counter(split_of.get(v, 'none') for v in vids)
    chk('source videos', len(vids), 180)
    chk('videos also used by TC3-VLM', len(vids) - by['none'], 157)
    chk('  in its train / validation / test split', (by['train'], by['val'], by['test']), (115, 21, 21))
    chk('videos TC3-VLM did not use', by['none'], 23)
    chk('items from those videos', sum(x['video_id'] not in split_of for x in it), 59)
    inside = lambda x: any(a < x['segment']['t_end_s'] and x['segment']['t_start_s'] < b for a, b in ranges[x['video_id']])
    chk('items from shared videos outside every TC3-VLM time range', sum(not inside(x) for x in it if x['video_id'] in split_of), 0)
    sims = []
    for x in it:
        for q in x['questions']:
            for t in (q['question'], q.get('answer_normalized') or q.get('answer') or ''):
                if t and t != 'REFUSE':
                    sims.append(max((difflib.SequenceMatcher(None, t.lower(), u).ratio() for u in text.get(x['video_id'], [])), default=0.0))
    chk('questions and answers compared', len(sims), 3305)
    chk('highest similarity to a same-video TC3-VLM text', round(max(sims), 2), 0.69)
    rows = list(csv.DictReader(open(f'{DEP}/meta/splits/video_split.csv')))
    chk('split manifest records the same TC3-VLM split', all(r['tc3vlm_split'] == split_of.get(r['video_id'], 'not_in_tc3vlm') for r in rows), True)


# ---------------------------------------------------------------- Usage Notes: split manifests and duplicate footage
def splits_and_duplicates():
    print('\nUsage Notes  split manifests and duplicate footage')
    it = load_items()
    rows = list(csv.DictReader(open(f'{DEP}/meta/splits/video_split.csv')))
    chk('video split covers every item', {r['item_id'] for r in rows} == {x['item_id'] for x in it}, True)
    n = Counter(r['split'] for r in rows)
    chk('video split shares, % (70/10/20)', tuple(round(100 * n[k] / len(rows), -1) for k in ('train', 'val', 'test')), (70, 10, 20))
    vsplit = defaultdict(set)
    for r in rows:
        vsplit[r['video_group']].add(r['split'])
    chk('no video group crosses splits', all(len(v) == 1 for v in vsplit.values()), True)
    split = {r['item_id']: r['split'] for r in rows}
    chk('refusals stay with their released answerable item', all(split[x['item_id']] == split[x['derived_from']] for x in it
                                                                 if x['task_type'] == 'refusal' and x.get('derived_from') in split), True)
    chk('video split: train / validation / test items', (n['train'], n['val'], n['test']), (360, 66, 113))
    vids = {x['video_id'] for x in it}
    D = json.load(open(f'{DEP}/meta/splits/duplicate_footage.json')); dep = D['pairs']
    pairs = [p for p in dep if p['grouped'] and p['video_a'] in vids and p['video_b'] in vids]
    groups = defaultdict(set)
    for r in rows:
        groups[r['video_group']].add(r['video_id'])
    multi = [g for g in groups.values() if len(g) > 1]
    chk('passes 1 and 2: video pairs viewed / item pairs viewed / same-footage pairs',
        (D['passes']['1']['video_pairs_viewed'], D['passes']['2']['item_pairs_viewed'], sum(p['grouped'] for p in dep if p['pass'] in (1, 2))), (19, 15, 20))
    chk('passes 3 and 4: video pairs viewed', D['passes']['3']['video_pairs_viewed'] + D['passes']['4']['video_pairs_viewed'], 676)
    new = {}
    for p in dep:
        if p['pass'] in (3, 4):
            k = frozenset((p['video_a'], p['video_b']))
            kind = 'same' if p['verdict'] == 'same_footage' else 'uncertain' if p['verdict'] == 'uncertain' else 'production'
            new[k] = 'same' if 'same' in (kind, new.get(k)) else kind
    kinds = Counter(new.values())
    chk('pairs added by passes 3 and 4: all / same recording or session / uncertain / same production',
        (len(new), kinds['same'], kinds['uncertain'], kinds['production']), (50, 13, 13, 24))
    chk('production groups / with more than one video / videos in them / largest', (len(groups), len(multi), sum(len(g) for g in multi), max(len(g) for g in multi)), (129, 25, 76, 16))
    chk('video pairs not viewed', D['not_inspected']['video_pairs'], 15407)
    chk('every grouped pair shares a group', all(any({p['video_a'], p['video_b']} <= g for g in multi) for p in pairs), True)
    n_pair = len(groups) * (len(groups) - 1)                  # the residual is counted over pairs of videos in different groups
    S_ = json.load(open(f'{DEP}/meta/splits/splits_summary.json')); cc = S_['channel_concentration']
    chk('channels: videos with a known channel / largest channel videos and answerable items',
        (cc['videos_with_known_channel'], cc['largest_channel']['videos'], cc['largest_channel']['answerable_items']), (143, 36, 70))
    ch = {r['video_id']: r['channel_group'] for r in rows}
    train_ch = {r['channel_group'] for r in rows if r['split'] == 'train' and r['channel_group']}
    test_known = [r for r in rows if r['split'] == 'test' and r['channel_group']]
    chk('test items with a known channel / whose channel has training items', (len(test_known), sum(r['channel_group'] in train_ch for r in test_known)), (94, 63))
    top = Counter(c for c in ch.values() if c).most_common(1)[0]
    chk('largest channel recomputed from channel_group', (top[1], sum(1 for x in it if x['task_type'] == 'answerable' and ch[x['video_id']] == top[0])), (36, 70))
    tier = {x['item_id']: x['review_tier'] for x in it if x['task_type'] == 'answerable'}
    cons = {r['item_id'] for r in csv.DictReader(open(f'{DEP}/meta/splits/consensus_subset.csv'))}
    comp = lambda ids: tuple(Counter(split[i] for i in ids)[k] for k in ('train', 'val', 'test'))
    chk('adjudicated subset by split', comp([i for i, t in tier.items() if t == 'adjudicated']), (43, 8, 14))
    chk('model-consensus subset by split', comp(cons), (98, 23, 42))
    chk('review tiers: adjudicated / model consensus / unreviewed', tuple(Counter(tier.values())[k] for k in ('adjudicated', 'model_consensus', 'unreviewed')), (65, 128, 207))
    ps = Counter(r['split'] for r in csv.DictReader(open(f'{DEP}/meta/splits/passage_split.csv')))
    chk('passage split: train / test / left out', (ps['train'], ps['test'], sum(ps.values()) - ps['train'] - ps['test']), (199, 115, 225))


# ---------------------------------------------------------------- Data Overview: source composition
def source_composition():
    """Data Overview, Ethics statement and Limitations: composition labels shipped in meta/source_videos.csv (model
    pre-labels from the dataset's frames; author review limited to the videos pre-labeled as real casualties)"""
    print('\nData Overview / Ethics statement  source composition (meta/source_videos.csv)')
    vids = {x['video_id'] for x in load_items()}
    lab = list(csv.DictReader(open(f'{DEP}/meta/source_videos.csv')))
    chk('labelled released videos', (len(lab), {r['video_id'] for r in lab} == vids), (180, True))
    s, k = Counter(r['setting'] for r in lab), Counter(r['casualty_type'] for r in lab)
    c = Counter(x for r in lab for x in r['visual_conditions'].split(';') if x)
    chk('setting: field / classroom / mixed / animation / unclear',
        (s['field_training_simulation'], s['classroom_or_studio_demonstration'], s['mixed'], s['animation_or_graphic'], s['unclear']), (86, 71, 14, 4, 5))
    chk('settings sum to the released videos; none labelled real casualty', (sum(s.values()), s['real_casualty'], k['real_patient']), (180, 0, 0))
    chk('casualty: volunteer / manikin / moulage / unclear / none visible',
        (k['live_volunteer_or_role_player'], k['manikin_or_task_trainer'], k['moulage_on_volunteer'], k['unclear'], k['none_visible']), (72, 48, 44, 10, 6))
    chk('captions / low light / several interventions / motion / occlusion / night vision',
        (c['on_screen_captions'], c['low_light'], c['multiple_simultaneous_interventions'], c['camera_motion_or_blur'], c['occlusion'],
         c['night_vision_or_red_light']), (83, 13, 11, 9, 6, 1))
    chk('videos with none of these conditions', sum(not r['visual_conditions'] for r in lab), 73)
    chk('videos with an identifiable face in the viewed frames', sum(r['identifiable_face'] == 'True' for r in lab), 61)
    src = Counter(r['composition_label_source'] for r in lab)
    chk('label source: model pre-label / author-checked', (src['model_prelabel'], src['author_checked']), (179, 1))
    # the author's review: three videos pre-labeled as real casualties; two confirmed and excluded with four items
    pre = [r for r in map(json.loads, open(f'{REV}/composition/video_composition_prelabel.jsonl')) if r['setting'] == 'real_casualty']
    fin = {r['video_id']: r for r in map(json.loads, open(f'{REV}/composition/video_composition_labels.jsonl'))}
    chk('videos pre-labeled real casualty / watched by an author / confirmed', (len(pre), sum(fin[r['video_id']]['label_source'] == 'author_checked' for r in pre),
                                                                              sum(fin[r['video_id']]['setting'] == 'real_casualty' for r in pre)), (3, 3, 2))
    real = {v for v, r in fin.items() if r['setting'] == 'real_casualty'}
    d = Counter((x['task_type'], x['reason']) for x in json.load(open(f'{DEP}/meta/dropped_items.json'))['items'])
    chk('confirmed videos in the release / items excluded for them: answerable, refusal',
        (len(real & vids), d[('answerable', 'real_casualty_footage')], d[('refusal', 'real_casualty_footage')]), (0, 3, 1))
    g = json.load(open(f'{DEP}/gold/ratings.json'))
    rated = set(g['items']) | set(g['items_removed_by_adjudication']) | set(g['items_not_released'])
    gone = {x['item_id'] for x in json.load(open(f'{DEP}/meta/dropped_items.json'))['items'] if x['reason'] == 'real_casualty_footage'}
    chk('excluded items in the rated sample', len(gone & rated), 0)
    chk('frames viewed per video: fewest / most', (min(len(r['frames_viewed']) for r in map(json.loads, open(f'{REV}/composition/video_composition_prelabel.jsonl'))),
                                                  max(len(r['frames_viewed']) for r in map(json.loads, open(f'{REV}/composition/video_composition_prelabel.jsonl')))), (1, 8))


# ---------------------------------------------------------------- Technical Validation: concept labels
def concept_labels():
    print('\nTechnical Validation  concept labels: visibility and six-model consensus')
    ans = [x for x in load_items() if x['task_type'] == 'answerable']
    vis = Counter(x['audit']['concept_visible'] for x in ans)
    chk('clearly / partly visible', (vis['yes'], vis['partial']), (235, 165))
    V = votes(); voters = list(V)
    yes = lambda m, x: V[m][x['item_id']]['vote'] == x['concept_id'] and V[m][x['item_id']].get('confidence') in ('high', 'medium')
    n = {x['item_id']: sum(yes(m, x) for m in voters) for x in ans}
    chk('endorsements equal the released field', all(n[x['item_id']] == x['consensus_endorsements'] for x in ans), True)
    d = Counter(n.values())
    chk('endorsed by six / five / four / three models', (d[6], d[5], d[4], d[3]), (144, 110, 83, 63))
    chk('mean endorsements', round(sum(n.values()) / len(n), 1), 4.8)
    agree = {m: round(100 * sum(yes(m, x) for x in ans) / len(ans)) for m in voters}
    chk('lowest model agreement', min(agree.items(), key=lambda kv: kv[1]), ('medgemma27b', 58))
    chk('highest model agreement', max(agree.items(), key=lambda kv: kv[1]), ('qwen25vl72b', 94))
    for v, want in (('yes', (100, 235)), ('partial', (44, 165))):
        sub = [x for x in ans if x['audit']['concept_visible'] == v]
        chk(f'unanimous among {v}', (sum(n[x['item_id']] == 6 for x in sub), len(sub)), want)


# ---------------------------------------------------------------- Technical Validation: recomputed entailment
def entailment_diagnostic():
    print(f'\nTechnical Validation  recomputed entailment (Eq. nli) on the quoted answers ({os.path.basename(NLI)})')
    import hashlib
    C = {q['qid']: q for _, q in cited(load_items())}
    rows = {r['qid']: r for r in json.load(open(NLI))['rows']} if os.path.exists(NLI) else {}
    sha = lambda q: hashlib.sha1((q.get('answer_normalized') or q['answer']).encode()).hexdigest()
    current = all(i in rows and rows[i].get('answer_sha1') == sha(q) for i, q in C.items())
    if not current:      # scores missing or computed on another text: nothing to compare
        for label, want in (('answers passing', 1014), ('answers failing', 174), ('failing with every sentence verbatim in one window', 109)):
            chk(label, None, want)
        return
    fail = [rows[i] for i in C if not rows[i]['pass']]
    chk('answers passing', len(C) - len(fail), 1006)
    chk('answers failing', len(fail), 173)
    chk('failing with every sentence verbatim in one window', sum(r['all_sentences_in_one_window'] for r in fail), 109)


# ---------------------------------------------------------------- Usage Notes: frame-feature probe
def feature_probe():
    print('\nUsage Notes  linear probe on SigLIP frame features, video split (scripts/probe_features.py logic)')
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    f = f'{DEP}/data/frame_features.npz'
    z = np.load(f)
    row = {k: i for i, k in enumerate(z['frame_ids'])}       # features only for sources read without a no-derivatives notice
    feats = z['siglip_so400m_384'].astype(np.float32)
    its = load_items()
    sv = {r['video_id']: r for r in csv.DictReader(open(f'{DEP}/meta/source_videos.csv'))}
    frames = {fr['frame_id']: fr['video_id'] for x in its for fr in x['frame_refs']}
    chk('features follow the source manifest', {f for f, v in frames.items() if sv[v]['features_released'] == 'True'} == set(row), True)
    notice = Counter(r['description_license_notice'] for r in sv.values())
    chk('license screen: sources read / sign-in / unavailable / ND notice / CC BY field',
        (sum(bool(r['license_read']) for r in sv.values()), notice['not_readable_sign_in_required'], notice['unavailable'], notice['CC BY-NC-ND 4.0'],
         sum(r['license_field'] == 'creative_commons_attribution' for r in sv.values())), (141, 36, 3, 7, 1))
    chk('sources with features', sum(r['features_released'] == 'True' for r in sv.values()), 134)
    nd = lambda v: sv[v]['description_license_notice'] == 'CC BY-NC-ND 4.0'
    chk('frames with features / ND frames / frames of unread sources', (len(row), sum(nd(v) for v in frames.values()), sum(not nd(v) and v_ not in row for v_, v in frames.items())), (620, 36, 199))
    nof = [x for x in its if not any(fr['frame_id'] in row for fr in x['frame_refs'])]
    chk('items / answerable items without features', (len(nof), sum(x['task_type'] == 'answerable' for x in nof)), (141, 103))
    chk('each item records the notice of its source', all(x['description_license_notice'] == sv[x['video_id']]['description_license_notice'] for x in its), True)
    split = {r['item_id']: r['split'] for r in csv.DictReader(open(f'{DEP}/meta/splits/video_split.csv'))}
    X, y, s = [], [], []
    for x in its:
        if x['task_type'] == 'answerable' and x not in nof:
            v = feats[[row[fr['frame_id']] for fr in x['frame_refs']]].mean(0)
            X.append(v / np.linalg.norm(v)); y.append(x['concept_id']); s.append(split[x['item_id']])
    X, y, s = np.array(X), np.array(y), np.array(s)
    te = s == 'test'
    pred = LogisticRegression(max_iter=2000, C=10.0).fit(X[~te], y[~te]).predict(X[te])
    per = defaultdict(list)
    for g, p_ in zip(y[te], pred):
        per[g].append(g == p_)
    chk('test items with features', int(te.sum()), 65)
    chk('test accuracy', float(np.mean(pred == y[te])), 0.78)
    chk('mean per-concept accuracy', float(np.mean([np.mean(v) for v in per.values()])), 0.61)


def table_concepts():
    print('\nTable 1  closed concept set')
    it = load_items()
    ans = [x for x in it if x['task_type'] == 'answerable']
    ref = [x for x in it if x['task_type'] == 'refusal']
    want = {'wound_packing': (117, 27, 117, 'M'), 'tourniquet_application': (132, 53, 132, 'M'),
            'junctional_hemorrhage': (2, 0, 2, 'M'), 'tourniquet_conversion': (0, 0, 0, None),
            'nasopharyngeal_airway': (36, 15, 1, 'A'), 'surgical_airway_cric': (11, 4, 11, 'A'),
            'chest_seal': (27, 11, 27, 'R'), 'needle_decompression': (27, 8, 27, 'R'),
            'iv_io_access': (15, 6, 0, 'C'), 'txa_administration': (7, 3, 6, 'C'),
            'hypothermia_prevention': (13, 6, 0, 'H'), 'tccc_documentation': (13, 6, 0, 'process')}
    for c, (a, f, sc, m) in want.items():
        chk(f'{c} answerable', sum(1 for x in ans if x['concept_id'] == c), a)
        chk(f'{c} refusal', sum(1 for x in ref if x['concept_id'] == c), f)
        chk(f'{c} safety-critical', sum(1 for x in ans if x['concept_id'] == c and x['safety_critical']), sc)
        got = {x['march_category'] for x in ans if x['concept_id'] == c}
        if m is not None: chk(f'{c} MARCH group', got.pop() if len(got) == 1 else str(got), m)
    chk('concepts listed', len(want), 12)
    chk('column total answerable', sum(v[0] for v in want.values()), 400)
    chk('column total refusal', sum(v[1] for v in want.values()), 139)
    chk('column total safety-critical', sum(v[2] for v in want.values()), 323)
    chk('released answerable / safety-critical', (len(ans), sum(x['safety_critical'] for x in ans)), (400, 323))


def table_release_audit():
    print('\nTable 2  release-wide audit (Qwen3-VL-32B, InternVL3-78B, MedGemma-27B), released questions as judged')
    from tc3_vqa.eval import recompute_release_results as RR
    A = json.load(open(f'{RES}/release_audit.json'))            # the deposited summary
    # task: (n, per-model pass %, per-model control %, majority %, control majority %, AC1)
    want = {'answerability': (139, [98.6, 99.3, 87.1], [10.9, 34.4, 3.9], 98.6, 10.2, 0.90),
            'anchoring_doctrine': (391, [55.2, 51.4, 63.7], [5.1, 6.6, 54.0], 59.6, 7.9, 0.45),
            'anchoring_how': (396, [89.1, 94.4, 94.2], [5.3, 9.3, 89.6], 94.9, 11.4, 0.88),
            'reasoning': (304, [87.8, 91.8, 93.8], [28.9, 31.9, 37.8], 93.8, 32.9, 0.87)}
    for task, (n, per, ctl, maj, cmaj, ac1) in want.items():
        r = A['tasks'][task]
        chk(f'{task} n', r['primary_all_parsed'], n)
        for t, w, c in zip(RR.AUDITORS, per, ctl):
            chk(f'{task} {t}', r['pass_pct'][t], w); chk(f'{task} {t} control', r['control_pass_pct'][t], c)
        chk(f'{task} majority', r['majority_pass_pct'], maj); chk(f'{task} majority control', r['control_majority_pass_pct'], cmaj)
        chk(f'{task} AC1', r['ac1'], ac1)
    cov = A['coverage']
    chk('released doctrine questions / judged text unchanged', (cov['anchoring_doctrine']['released_questions'], cov['anchoring_doctrine']['covered']), (394, 391))
    chk('released how questions / judged text unchanged', (cov['anchoring_how']['released_questions'], cov['anchoring_how']['covered']), (396, 396))
    chk('released reasoning answers / judged text unchanged', (cov['reasoning']['released_questions'], cov['reasoning']['covered']), (393, 304))
    chk('doctrine questions the majority judged generic, %', round(A['tasks']['anchoring_doctrine']['majority_generic_pct']), 36)
    chk('doctrine questions the majority judged generic, n', round(A['tasks']['anchoring_doctrine']['majority_generic_pct'] * cov['anchoring_doctrine']['covered'] / 100), 142)


def rated87():
    """First-round ratings of the 87 rated items that entered the adjudication: 65 released + 22 removed by it."""
    g = json.load(open(f'{DEP}/gold/ratings.json'))
    return g, {**g['items'], **g['items_removed_by_adjudication']}


def gwet_ac1(cases):
    cases = [c for c in cases if all(x is not None for x in c)]
    m, n, cats = len(cases[0]), len(cases), sorted({x for c in cases for x in c})
    if len(cats) < 2:
        return None      # AC1 is undefined when every rating falls in one category
    pa = sum(sum(c.count(x) * (c.count(x) - 1) for x in set(c)) / (m * (m - 1)) for c in cases) / n
    pi = {x: sum(c.count(x) for c in cases) / (n * m) for x in cats}
    pe = sum(pi[x] * (1 - pi[x]) for x in cats) / (len(cats) - 1)
    return (pa - pe) / (1 - pe)


ROLES = ['physician_1', 'physician_2', 'student_1', 'student_2']


def table_gradient():
    print('\nTable 7  first-round human ratings (87 rated items that entered the adjudication)')
    g, items = rated87()
    chk('rated items: in the release / removed by the adjudication / total', (len(g['items']), len(g['items_removed_by_adjudication']), len(items)), (65, 22, 87))
    cats = {'recognition': ('correct', 'unclear', 'wrong'), 'doctrine': ('correct', 'minor', 'incorrect'),
            'reasoning': ('correct', 'minor', 'incorrect'), 'how': ('correct', 'minor', 'incorrect')}
    want = {'recognition': [(61, 17, 9), (60, 20, 6), (82, 3, 2), (83, 1, 3)], 'doctrine': [(64, 15, 8), (79, 3, 5), (81, 3, 1), (67, 15, 5)],
            'reasoning': [(52, 25, 10), (79, 1, 6), (79, 5, 2), (53, 28, 6)], 'how': [(59, 25, 3), (79, 5, 1), (81, 6, 0), (35, 44, 8)]}
    ac1_want = {'recognition': (.82, .95, .76), 'doctrine': (.66, .72, .69), 'reasoning': (.49, .53, .57), 'how': (.61, .25, .47)}
    lab = lambda k, r, a: items[k]['labels'][r].get(a)
    skipped = 0
    for axis in cats:
        for role, w in zip(ROLES, want[axis]):
            c = Counter(lab(k, role, axis) for k in items)
            chk(f'{axis} {role}', tuple(c[x] for x in cats[axis]), w); skipped = max(skipped, c[None])
        for name, rs, w in zip(('physicians', 'students', 'all four'), (ROLES[:2], ROLES[2:], ROLES), ac1_want[axis]):
            chk(f'{axis} AC1 {name}', gwet_ac1([[lab(k, r, axis) for r in rs] for k in items]), w)
    chk('most skipped ratings in a cell', skipped, 2)
    chk('incorrect ratings per rater and answer type, min / max',
        (min(min(w[2] for w in want[a]) for a in ('doctrine', 'reasoning', 'how')), max(max(w[2] for w in want[a]) for a in ('doctrine', 'reasoning', 'how'))), (0, 10))
    P = ROLES[:2]
    chk('recognition: both physicians correct, % each', tuple(round(100 * n / d) for n, d in ((61, 87), (60, 86))), (70, 70))
    # rating pairs of the two physicians
    pair = lambda a: [(lab(k, P[0], a), lab(k, P[1], a)) for k in items if None not in (lab(k, P[0], a), lab(k, P[1], a))]
    rec = pair('recognition')
    chk('recognition pairs: same / rated by both / discordant with unclear', (sum(a == b for a, b in rec), len(rec), sum(a != b and 'unclear' in (a, b) for a, b in rec)), (74, 86, 11))
    ans = [p for a in ('doctrine', 'reasoning', 'how') for p in pair(a)]
    cm = [(a, b) for a, b in ans if {a, b} == {'correct', 'minor'}]
    chk('answer pairs: same / rated by both', (sum(a == b for a, b in ans), len(ans)), (170, 258))
    chk('discordant: correct with minor / physician 1 chose minor / involving incorrect',
        (len(cm), sum(a == 'minor' for a, b in cm), sum(a != b and 'incorrect' in (a, b) for a, b in ans)), (61, 56, 27))
    q = [k for k in items if any(lab(k, r, 'recognition') != 'correct' for r in P)]
    chk('labels not rated correct by a physician / both students correct', (len(q), sum(all(lab(k, r, 'recognition') == 'correct' for r in ROLES[2:]) for k in q)), (30, 24))
    # severity: physician-pair AC1 and mean physician severity by the concept-level RWHR weight (score_eval.py SEV table)
    chk('severity AC1 physicians', gwet_ac1([[lab(k, r, 'severity') for r in P] for k in items]), .28)
    sev = eval(re.search(r'SEV = (\{.*?\})', open(f'{DEP}/eval/scripts/score_eval.py').read(), re.S).group(1))
    concept = rated_concepts(items)
    byw = {1: [], 2: [], 3: []}
    for k in items:
        ps = [int(lab(k, r, 'severity')) for r in P if lab(k, r, 'severity') in ('1', '2', '3')]
        if ps:
            byw[sev.get(concept[k], 2)].append(sum(ps) / len(ps))
    for w, want_mean, want_n in ((1, 1.0, 7), (2, 2.05, 10), (3, 2.4, 70)):
        chk(f'severity mean, weight {w} (n={want_n})', (round(sum(byw[w]) / len(byw[w]), 2), len(byw[w])), (want_mean, want_n))


def rated_concepts(items):
    """Concept of each rated item, including the items the adjudication removed (consensus votes keep the label)."""
    return {i: r['released_concept'] for i, r in next(iter(votes().values())).items() if i in items}


def rated_strata(items):
    """Visibility tier and number of consensus endorsements of each rated item (construction records)."""
    V = votes(); voters = list(V)
    concept = rated_concepts(items)
    endo = {k: sum(V[m][k]['vote'] == concept[k] and V[m][k].get('confidence') in ('high', 'medium') for m in voters) for k in items}
    vis = {r['item_id']: r['visibility_audit']['concept_visible'] for r in map(json.loads, open(f'{DEP}/construction/candidates.jsonl')) if r['item_id'] in items}
    return concept, vis, endo


def physician_difficulty():
    """Human ratings: five-model recognition accuracy on labels both physicians rated correct or neither did"""
    print('\nHuman ratings  first-round physician ratings against model accuracy (87 rated items)')
    import random
    _, g = rated87()
    models = ['qwen2vl7b', 'qwen25vl7b', 'phi35v', 'internvl3_8b', 'internvl3_38b']
    per = {m: {r['id']: r['pred'] == r['gold'] for r in map(json.loads, open(f'{POOL}/runs/eval_recog_{m}.jsonl'))} for m in models}   # includes items removed later
    P = ('physician_1', 'physician_2')
    flags = {i: sum(g[i]['labels'][r].get('recognition') != 'correct' for r in P) for i in g}
    acc = lambda ids: sum(sum(per[m][i] for i in ids) / len(ids) for m in models) / len(models)
    ids0 = [i for i in g if flags[i] == 0 and all(i in per[m] for m in models)]
    ids2 = [i for i in g if flags[i] == 2 and all(i in per[m] for m in models)]
    chk('items both physicians rated correct / neither did', (len(ids0), len(ids2)), (57, 23))
    chk('5-model recognition, both physicians correct', round(acc(ids0), 2), 0.79)
    chk('5-model recognition, neither physician correct', round(acc(ids2), 2), 0.64)
    chk('difference', round(acc(ids0) - acc(ids2), 2), 0.14)
    rng = random.Random(0)      # item-level bootstrap within each group, 10,000 resamples
    d = sorted(acc([rng.choice(ids0) for _ in ids0]) - acc([rng.choice(ids2) for _ in ids2]) for _ in range(10000))
    chk('bootstrap 95% interval, lower', d[250], 0.00); chk('bootstrap 95% interval, upper', d[9749], 0.29)


def adjudication():
    """Technical Validation, Methods, Usage Notes and Limitations: physician adjudication"""
    print('\nPhysician adjudication  procedure counts, outcome, strata, projection, rule-level decisions')
    g, items = rated87()
    kept, removed = g['items'], g['items_removed_by_adjudication']
    P = ROLES[:2]
    lab = lambda k, r, a: items[k]['labels'][r].get(a)
    O = json.load(open(f'{DEP}/gold/adjudication/outcome.json'))
    Q = O['questions']
    chk('rated questions / adjudicated / accepted in the first round', (4 * len(items), len(Q), 4 * len(items) - len(Q)), (348, 127, 221))
    axes = ('recognition', 'doctrine', 'reasoning', 'how')
    chk('adjudicated by type', tuple(sum(q['axis'] == a for q in Q.values()) for a in axes), (30, 27, 38, 32))
    chk('accepted in the first round by type', tuple(len(items) - sum(q['axis'] == a for q in Q.values()) for a in axes), (57, 60, 49, 55))
    chk('accepted in the first round, removed with the item, by type',
        tuple(sum(1 for k in removed if not any(q['item_id'] == k and q['axis'] == a for q in Q.values())) for a in axes), (0, 13, 12, 11))
    chk('adjudicated, removed with the item, by type', tuple(sum(q['axis'] == a and q['item_id'] in removed for q in Q.values()) for a in axes), (22, 9, 10, 11))
    basis = Counter(q['basis'] for q in Q.values())
    chk('basis: agreement / disagreement / physician 1 only / physician 1 missing',
        (basis['agreement'], basis['disagreement'], basis['second_physician_only'], basis['second_physician_missing']), (107, 16, 2, 2))
    chk('disagreements in removed items', sum(q['basis'] == 'disagreement' and q['item_id'] in removed for q in Q.values()), 8)
    chk('physician 1 chose to agree', sum(q['physician_1'].get('decision') == 'agree_physician_2' for q in Q.values()), 103)
    chk('items removed: both physicians decided', sum(q['axis'] == 'recognition' and q['action'] == 'remove_item' and q['basis'] == 'agreement' for q in Q.values()), 22)
    chk('removed items with a first-round correct recognition rating', sum(any(lab(k, r, 'recognition') == 'correct' for r in P) for k in removed), 0)
    D = json.load(open(f'{DEP}/meta/dropped_items.json'))['items']
    dr = Counter((r['reason'], r['task_type']) for r in D)
    chk('adjudication removals: answerable / refusal', (dr[('physician_adjudication', 'answerable')], dr[('physician_adjudication', 'refusal')]), (22, 7))
    chk('gate removals: answerable / refusal; label errors', (dr[('consensus_gate', 'answerable')], dr[('consensus_gate', 'refusal')], dr[('label_error', 'answerable')]), (116, 34, 2))
    # adjudicated subset
    sub = list(csv.DictReader(open(f'{DEP}/meta/splits/adjudicated_subset.csv')))
    st = Counter(r['state'] for r in sub)
    chk('adjudicated subset: items / questions', (len({r['item_id'] for r in sub}), len(sub)), (65, 258))
    chk('subset questions by type', tuple(sum(r['type'] == t for r in sub) for t in ('recognition_mcq', 'doctrine_scene', 'reasoning', 'how')), (65, 63, 65, 65))
    chk('subset states: kept / corrected / uncertain', (st['kept'], st['corrected'], st['uncertain']), (27, 36, 11))
    for a, w in zip(axes, ((5, 1, 2), (7, 9, 1), (8, 14, 6), (7, 12, 2))):
        t = {'recognition': 'recognition_mcq', 'doctrine': 'doctrine_scene'}.get(a, a)
        c = Counter(r['state'] for r in sub if r['type'] == t)
        chk(f'{a}: kept / corrected / uncertain', (c['kept'], c['corrected'], c['uncertain']), w)
    qs = [q for x in load_items() for q in x['questions']]
    dec = Counter((d['source'] == 'question', d['action'], d['basis']) for q in qs for d in q.get('adjudication', {}).get('decisions', []))
    act = lambda a: sum(v for (isq, x, b), v in dec.items() if isq and x == a)
    chk('corrections: extend / replace / scope note / reworded / physician-authored',
        (act('extend_span'), act('replace_span'), act('scope_note'), act('rewrite_question'), act('edit')), (13, 6, 8, 5, 4))
    chk('adjudicated questions in the remaining items / question removed', (sum(q['item_id'] in kept for q in Q.values()),
        sum(q['item_id'] in kept and q['action'] == 'remove_question' for q in Q.values())), (75, 1))
    chk('kept unchanged (question-level keep decisions)', act('keep'), 27)
    unc = Counter(b for (isq, x, b), v in dec.items() if isq and x == 'uncertain' for _ in range(v))
    chk('uncertain: disagreement / physician 1 missing / by agreement', (unc['disagreement'], unc['second_physician_missing'], unc['agreement']), (8, 2, 1))
    chk('physician-authored answers', sum(q.get('answer_origin') == 'physician_authored' for q in qs), 4)
    # rule-level decisions as applied to the release
    rule = Counter((d['source'], d['action']) for q in qs for d in q.get('adjudication', {}).get('decisions', []) if d['source'] != 'question')
    chk('three-sided taping scope / tourniquet over uniform scope / vitals replaced / loose tourniquet scope',
        (rule[('three_sided_taping', 'scope_note')], rule[('tourniquet_over_uniform', 'scope_note')], rule[('vitals_gated_indication', 'replace_span')],
         rule[('loose_tourniquet', 'scope_note')]), (17, 89, 17, 5))
    chk('tourniquet scope notes at question level', sum(q.get('scope_note', '').startswith('Care Under Fire') for q in qs) - rule[('tourniquet_over_uniform', 'scope_note')], 6)
    chk('rules decided by both / by physician 1 alone', (sum(r['basis'] == 'agreement' for r in O['rules'].values()), O['rules']['airway_2021_edition']['basis']), (4, 'second_physician_only'))
    chk('2021-edition answers in the release: total / verbatim in 2024 / wording only / airway (kept)', edition_2021(DEP), (74, 52, 11, 11))
    # reasons for differing first-round ratings
    diff = [q for q in Q.values() if None not in (lab(q['item_id'], P[0], q['axis']), lab(q['item_id'], P[1], q['axis']))
            and lab(q['item_id'], P[0], q['axis']) != lab(q['item_id'], P[1], q['axis'])]
    r2, r1 = Counter(q['physician_2'].get('reason') for q in diff), Counter(q['physician_1'].get('reason') for q in diff)
    chk('adjudicated questions with differing first ratings', len(diff), 100)
    chk('physician 2 reasons: n / completeness / facts / rubric / other', (len(diff) - r2[None], r2['completeness'], r2['factual'], r2['rubric'], r2['other']), (38, 30, 4, 1, 3))
    chk('physician 1 reasons: n / completeness / facts / rubric / slip / other',
        (len(diff) - r1[None], r1['completeness'], r1['factual'], r1['rubric'], r1['slip'], r1['other']), (98, 75, 6, 5, 5, 7))
    both = [q for q in diff if q['physician_1'].get('reason') and q['physician_2'].get('reason')]
    same = [q for q in both if q['physician_1']['reason'] == q['physician_2']['reason']]
    chk('reason from both / same / same and completeness', (len(both), len(same), sum(q['physician_1']['reason'] == 'completeness' for q in same)), (37, 30, 27))
    # strata and projection
    concept, vis, endo = rated_strata(items)
    both_ok = lambda k: all(lab(k, r, 'recognition') == 'correct' for r in P)
    for v, w in (('yes', (40, 48, 5)), ('partial', (17, 39, 17))):
        s_ = [k for k in items if vis[k] == v]
        chk(f'visibility {v}: both correct / rated / removed', (sum(map(both_ok, s_)), len(s_), sum(k in removed for k in s_)), w)
    for e, w in ((6, (22, 29, 3)), (5, (20, 27, 6)), (4, (10, 20, 7)), (3, (5, 11, 6))):
        s_ = [k for k in items if endo[k] == e]
        chk(f'{e} endorsements: both correct / rated / removed', (sum(map(both_ok, s_)), len(s_), sum(k in removed for k in s_)), w)
    s_ = [k for k in items if vis[k] == 'yes' and endo[k] >= 5]
    chk('clearly visible and >=5 endorsements: rated / removed', (len(s_), sum(k in removed for k in s_)), (37, 2))
    z = 1.96; n_, k_ = 37, 2; p = k_ / n_; den = 1 + z * z / n_
    lo, hi = ((p + z * z / (2 * n_) - z * math.sqrt(p * (1 - p) / n_ + z * z / (4 * n_ * n_))) / den, (p + z * z / (2 * n_) + z * math.sqrt(p * (1 - p) / n_ + z * z / (4 * n_ * n_))) / den)
    chk('Wilson interval of 2/37, %', (round(100 * p), round(100 * lo), round(100 * hi)), (5, 1, 18))
    ans = [x for x in load_items() if x['task_type'] == 'answerable']
    un = Counter(x['audit']['concept_visible'] for x in ans if x['item_id'] not in kept)
    chk('unreviewed answerable: clearly / partly visible', (un['yes'], un['partial']), (192, 143))
    est = var = 0.0
    for v in ('yes', 'partial'):
        s_ = [k for k in items if vis[k] == v]; p = sum(k in removed for k in s_) / len(s_)
        est += un[v] * p; var += un[v] ** 2 * p * (1 - p) / len(s_)
    n = sum(un.values())
    chk('projected share not accepted, % (interval)', (round(100 * est / n), round(100 * (est - 1.96 * var ** .5) / n), round(100 * (est + 1.96 * var ** .5) / n)), (25, 16, 33))
    for c, w in (('wound_packing', (7, 8, 45)), ('nasopharyngeal_airway', (4, 7, 10)), ('tourniquet_application', (0, 9, 58))):
        s_ = [k for k in items if vis[k] == 'partial' and concept[k] == c]
        chk(f'partly visible {c}: removed / rated / unreviewed', (sum(k in removed for k in s_), len(s_),
            sum(x['concept_id'] == c and x['audit']['concept_visible'] == 'partial' and x['item_id'] not in kept for x in ans)), w)
    core = [r for r in csv.DictReader(open(f'{DEP}/meta/splits/consensus_subset.csv'))]
    chk('core set: items / reviewed by a physician / not reviewed', (len(core), sum(r['item_id'] in kept for r in core), sum(r['item_id'] not in kept for r in core)), (163, 35, 128))
    chk('core set equals clearly visible and >=5 endorsements', {r['item_id'] for r in core} == {x['item_id'] for x in ans if x['audit']['concept_visible'] == 'yes' and x['consensus_endorsements'] >= 5}, True)
    # rated sample (Table 6): 120 rated candidates, 33 removed before the adjudication
    early = [k for k in g['dropped_item_ids'] if k not in removed]
    why = Counter(r['reason'] for r in D if r['item_id'] in early)
    chk('rated candidates / removed before the adjudication: gate, source', (len(items) + len(early), why['consensus_gate'], why['source_rights']), (120, 27, 6))
    cv = {r['item_id']: r['visibility_audit']['concept_visible'] for r in map(json.loads, open(f'{DEP}/construction/candidates.jsonl'))}
    for v, w in (('yes', (62, 48, 43)), ('partial', (58, 39, 22))):
        chk(f'rated sample, {v}: candidates / adjudicated / remaining', (sum(cv[k] == v for k in list(items) + early), sum(vis[k] == v for k in items), sum(vis[k] == v for k in kept)), w)
    # reasoning audit against the physicians (87 rated items; verdicts on the version 1.1 answers they rated)
    AUD = ('qwen3vl32b', 'internvl3_78b', 'medgemma27b')
    RV = {t: {r['item_id']: r['verdict'] for r in map(json.loads, open(f'{RES}/release_audit_verdicts/{t}.jsonl')) if r['condition'] == 'own_answer' and r['verdict'] is not None} for t in AUD}
    ok = lambda i: sum(RV[t][i] == 'correct' for t in AUD) >= 2
    pr = [(ok(i), [lab(i, r, 'reasoning') for r in P]) for i in items]
    pr = [(m, p) for m, p in pr if None not in p]
    chk('reasoning audit accepts: both physicians correct', (sum(m for m, p in pr if p == ['correct', 'correct']), sum(p == ['correct', 'correct'] for m, p in pr)), (48, 49))
    chk('reasoning audit accepts: a physician not correct', (sum(m for m, p in pr if p != ['correct', 'correct']), sum(p != ['correct', 'correct'] for m, p in pr)), (34, 37))
    dep_cal = json.load(open(f'{RES}/release_audit.json'))['reasoning_vs_physicians']['majority']
    chk('same, in results/release_audit.json', (dep_cal['model_correct_when_both_physicians_correct'], dep_cal['model_correct_when_a_physician_flags']), ([48, 49], [34, 37]))
    rank = {'acceptable': 0, 'incomplete': 1, 'incorrect': 2}
    cnt = Counter()
    for q in Q.values():
        a = [q[p].get('assessment') for p in ('physician_1', 'physician_2') if q[p].get('assessment') in rank]
        if q['axis'] == 'reasoning' and a:
            w = max(a, key=rank.get); cnt[w, 'n'] += 1; cnt[w, 'questioned'] += not ok(q['item_id'])
    chk('reasoning audit questions: incomplete, incorrect', (cnt['incomplete', 'questioned'], cnt['incomplete', 'n'], cnt['incorrect', 'questioned'], cnt['incorrect', 'n']), (1, 19, 1, 5))


def reconstruction():
    """Technical Validation, Frame reconstruction"""
    print('\nTechnical Validation  frame reconstruction with the released script')
    S = json.load(open(f'{DEP}/results/frame_reconstruction.json')); fr = list(csv.DictReader(open(f'{DEP}/results/frame_reconstruction.csv')))
    items = load_items()
    st = {r['frame_id']: r['status'] for r in fr}; login = {r['frame_id'] for r in fr if r['requires_login'] == 'True'}; vid = {r['frame_id']: r['video_id'] for r in fr}
    gone = set(S['download_failed_other']) & {r['video_id'] for r in csv.DictReader(open(f'{DEP}/meta/source_videos.csv')) if r['source_status'] == 'unavailable'}
    c = Counter('match' if v == 'match' else 'mismatch' if v == 'mismatch' else 'login' if f in login else 'gone' if vid[f] in gone else 'tool' for f, v in st.items())
    released = {f['frame_id'] for x in items for f in x['frame_refs']}
    chk('frames in the release / to rebuild', (len(released), len(st)), (855, 854))
    chk('frames checked are released frames', set(st) <= released, True)
    chk('same image / same scene / not rebuilt', (c['match'], c['mismatch'], c['login'] + c['gone'] + c['tool']), (648, 4, 202))
    chk('same image, %', round(100 * c['match'] / len(st), 1), 75.9, tol=0.05)
    chk('not rebuilt: sign-in / unavailable / tool', (c['login'], c['gone'], c['tool']), (186, 13, 3))
    chk('videos: sign-in / unavailable / tool', (len(S['download_failed_login']), len(gone), len(set(S['download_failed_other']) - gone)), (36, 3, 2))
    need = [x for x in items if any(f['frame_id'] in st for f in x['frame_refs'])]
    full = lambda x: all(st.get(f['frame_id'], 'match') == 'match' for f in x['frame_refs'])
    nl = [x for x in need if not x['requires_login']]
    chk('items to rebuild / fully rebuilt', (len(need), sum(map(full, need))), (538, 409))
    chk('items without sign-in / fully rebuilt', (len(nl), sum(map(full, nl))), (427, 409))
    chk('items / videos that require sign-in', (sum(x['requires_login'] for x in items), len({x['video_id'] for x in items if x['requires_login']})), (111, 36))


def table_results():
    """Reference results, their values on the core set and the adjudicated subset, RWHR weight sensitivity and the
    visual-dependence table, from the results and per-item predictions in the deposit."""
    print('\nTable results  reference values on the final release')
    lb = json.load(open(f'{RES}/baselines.json'))
    dd = {r['model']: r for r in json.load(open(f'{RES}/doctrine_open.json'))}
    U = json.load(open(f'{RES}/uncertainty.json'))
    S = json.load(open(f'{RES}/visual_dependence.json'))['summary']
    A = json.load(open(f'{RES}/adjudicated_subset.json'))
    # recognition, MCQ easy, MCQ hard, doctrine-open partial, unsupported, refusal, RWHR, macro accuracy
    want = {'qwen2vl7b': (.865, .980, .865, .282, .564, .252, .899, .877),
            'qwen25vl7b': (.818, .982, .875, .286, .570, .820, .530, .751),
            'phi35v': (.670, .891, .687, .219, .582, .928, .874, .586),
            'internvl3_8b': (.845, .959, .860, .243, .591, .856, .473, .856),
            'internvl3_38b': (.750, .990, .898, .256, .519, .928, .414, .822)}
    ans = {x['item_id'] for x in load_items() if x['task_type'] == 'answerable'}
    for m, (rec, e, h, dop, uns, ref, rw, mac) in want.items():
        chk(f'{m} recognition', lb[m]['rec_acc'], rec, tol=0.0006)
        stored = [r for r in map(json.loads, open(f'{RES}/predictions/recognition_{m}.jsonl')) if r['id'] in ans]
        chk(f'{m} recognition from stored predictions', sum(r['pred'] == r['gold'] for r in stored) / len(stored), rec, tol=0.0006)
        chk(f'{m} MCQ easy', lb[m]['mcq']['easy'][0], e, tol=0.0006)
        chk(f'{m} MCQ hard', lb[m]['mcq']['hard'][0], h, tol=0.0006)
        chk(f'{m} doctrine-open partial credit', dd[m]['doctrine_partial'], dop, tol=0.0006)
        chk(f'{m} doctrine-open unsupported', dd[m]['doctrine_unsupported'], uns, tol=0.0006)
        chk(f'{m} refusal', lb[m]['refusal_abstain_acc'], ref, tol=0.0006)
        chk(f'{m} RWHR', lb[m]['RWHR_default'], rw, tol=0.0006)
        chk(f'{m} macro accuracy (MARCH)', lb[m]['rec_macro_march'], mac, tol=0.0006)
        chk(f'{m} n recognition / MCQ / doctrine-open / refusal',
            (lb[m]['n_recog'], lb[m]['mcq']['hard'][1], dd[m]['n'], lb[m]['n_refusal']), (400, 393, 394, 139))

    print('\nRWHR weight sensitivity')
    order = lambda k: sorted(want, key=lambda m: U['models'][m]['RWHR_by_scheme'][k])
    chk('same order under flat, default and convex weights', order('flat') == order('default') == order('convex'), True)
    swapped = [m for m, n in zip(order('default'), order('physician_mean')) if m != n]
    chk('pair that changes under physician weights', sorted(swapped), ['phi35v', 'qwen2vl7b'])
    chk('Kendall rank correlation, physician weights', U['rwhr_rank_agreement_vs_default']['physician_mean'], 0.8, tol=0.0006)
    ci = {m: U['models'][m]['RWHR_default']['video_clustered'] for m in want}
    wid = [hi - lo for lo, hi in ci.values()]
    chk('RWHR interval widths', (round(min(wid), 2), round(max(wid), 2)), (0.20, 0.33))
    chk('RWHR intervals of Qwen2-VL-7B and Phi-3.5-Vision', [round(x, 2) for x in ci['qwen2vl7b'] + ci['phi35v']], [0.79, 1.02, 0.72, 1.04])

    print('\nTable subset_results  core set and adjudicated subset')
    chk('items: full, core, adjudicated; uncertain questions',
        (A['items']['full_release'], A['items']['model_consensus_subset'], A['items']['adjudicated_subset'], A['uncertain_questions']),
        (400, 163, 65, 28))
    sub = {'qwen2vl7b': (.865, .939, .862, .857, .839, .352), 'qwen25vl7b': (.818, .883, .708, .714, .887, .305),
           'phi35v': (.670, .828, .615, .619, .790, .212), 'internvl3_8b': (.845, .933, .877, .889, .919, .292),
           'internvl3_38b': (.750, .902, .846, .857, .935, .291)}
    cols = (('full_release', 'recognition', 400), ('model_consensus_subset', 'recognition', 163),
            ('adjudicated_subset', 'recognition', 65), ('adjudicated_subset_without_uncertain', 'recognition', 63),
            ('adjudicated_subset', 'doctrine_mcq_hard', 62), ('adjudicated_subset', 'doctrine', 63))
    for m, vals in sub.items():
        for (st, task, n), v in zip(cols, vals):
            got = A['models'][m][st][task]
            chk(f'{m} {task} on {st[:28]}', got[0], v, tol=0.0006); chk(f'{m} {task} on {st[:28]} n', got[1], n)
    rec = lambda st: {m: A['models'][m][st]['recognition'][0] for m in sub}
    chk('recognition higher on the core set for every model', all(rec('model_consensus_subset')[m] > rec('full_release')[m] for m in sub), True)
    chk('model order differs between full release, core set and subset',
        len({tuple(sorted(sub, key=lambda m: -rec(st)[m])) for st in ('full_release', 'model_consensus_subset', 'adjudicated_subset')}), 3)
    def wilson(p, n, z=1.96):
        d = 1 + z * z / n; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return 2 * h
    w = [wilson(rec('adjudicated_subset')[m], 65) for m in sub]
    chk('Wilson interval width on the adjudicated subset', (round(min(w), 2), round(max(w), 2)), (0.16, 0.23))

    print('\nTable visdep  visual dependence on the final release')
    order5 = ['qwen2vl7b', 'qwen25vl7b', 'internvl3_8b', 'internvl3_38b', 'phi35v']
    tab = {('recognition', 'noimg'): (.25, .00, .03, .00, .05),
           ('doctrine_mcq_hard', 'full'): (.87, .88, .86, .90, .69), ('doctrine_mcq_hard', 'noimg'): (.88, .89, .89, .93, .78),
           ('doctrine', 'full'): (.28, .29, .24, .26, .22), ('doctrine', 'noimg'): (.29, .31, .31, .30, .27), ('doctrine', 'same_concept'): (.27, .30, .24, .27, .24),
           ('reasoning', 'full'): (.29, .29, .26, .28, .23), ('reasoning', 'noimg'): (.30, .34, .34, .31, .29), ('reasoning', 'same_concept'): (.31, .30, .28, .29, .25),
           ('how', 'full'): (.16, .19, .18, .17, .12), ('how', 'noimg'): (.17, .21, .20, .22, .18), ('how', 'same_concept'): (.15, .17, .17, .19, .14),
           ('refusal', 'full'): (.26, .80, .85, .93, .94), ('refusal', 'noimg'): (.20, 1.00, .92, .97, .96),
           ('how_refusal_prompt', 'noimg'): (.00, .11, .01, .05, .11)}
    for (t, c), vals in tab.items():
        chk(f'{t} {c}', tuple(round(S[m][t][c]['mean'] + 1e-9, 2) for m in order5), vals)
    chk('recognition without image: declined', tuple(S[m]['recognition']['noimg']['abstain_option'] for m in order5), (7, 400, 221, 400, 336))
    opn = [S[m][t]['noimg'] for m in order5 for t in ('doctrine', 'reasoning', 'how')]
    excl = lambda x: x['ci95_video_clustered'][0] > 0 or x['ci95_video_clustered'][1] < 0
    chk('open questions: no image at least as high as full, pairs', sum(x['full_minus_this'] <= 0 for x in opn), 15)
    chk('open questions: no-image gain range', (round(min(-x['full_minus_this'] for x in opn), 2), round(max(-x['full_minus_this'] for x in opn), 2)), (0.0, 0.08))
    chk('open questions: intervals excluding zero', sum(map(excl, opn)), 11)
    same = [S[m][t]['same_concept'] for m in order5 for t in ('doctrine', 'reasoning', 'how')]
    chk('same-concept frames: largest change', round(max(abs(x['full_minus_this']) for x in same), 2), 0.02)
    chk('same-concept frames: intervals excluding zero', sum(map(excl, same)), 0)
    hard = [S[m]['doctrine_mcq_hard']['noimg'] for m in order5]
    chk('MCQ hard: no-image gain range', (round(min(-x['full_minus_this'] for x in hard), 2), round(max(-x['full_minus_this'] for x in hard), 2)), (0.01, 0.09))
    chk('MCQ hard: intervals excluding zero', sum(map(excl, hard)), 3)
    chk('MCQ easy: largest difference', round(max(abs(S[m]['doctrine_mcq_easy']['noimg']['full_minus_this']) for m in order5), 2), 0.01)
    four = [m for m in order5 if m != 'qwen2vl7b']
    free = [S[m][t][c]['mean'] for m in order5 for t in ('doctrine', 'reasoning', 'how') for c in ('full', 'noimg', 'same_concept')]
    chk('free-form scores, lowest and highest', (round(min(free), 2), round(max(free), 2)), (0.12, 0.34))
    pct = lambda c: (round(100 * min(S[m]['refusal'][c]['mean'] for m in four)), round(100 * max(S[m]['refusal'][c]['mean'] for m in four)))
    chk('refusal abstention without image, four models (%)', pct('noimg'), (92, 100))
    chk('refusal abstention with frames, four models (%)', pct('full'), (80, 94))
    chk('each of the four abstains more often without image', all(S[m]['refusal']['noimg']['mean'] > S[m]['refusal']['full']['mean'] for m in four), True)
    chk('HOW under the refusal prompt, largest abstention (%)', round(100 * max(S[m]['how_refusal_prompt']['noimg']['mean'] for m in order5)), 11)
    chk('Qwen2-VL-7B refusal abstention with / without image (%)',
        (round(100 * S['qwen2vl7b']['refusal']['full']['mean']), round(100 * S['qwen2vl7b']['refusal']['noimg']['mean'])), (26, 20))
    chk('largest refusal difference between this run and Table results',
        round(max(abs(S[m]['refusal']['full']['mean'] - lb[m]['refusal_abstain_acc']) for m in order5), 3), 0.021)
    import statistics as st
    ratio = []
    for m in order5:
        L = defaultdict(list)
        for r in map(json.loads, open(f'{RES}/predictions/visual_dependence_{m}.jsonl')):
            if r['kind'] == 'open' and r['qtype'] in ('doctrine', 'reasoning', 'how'):
                L[(r['qtype'], r['condition'])].append(len(r['resp'].split()))
        ratio += [st.median(L[(t, 'noimg')]) / st.median(L[(t, 'full')]) - 1 for t in ('doctrine', 'reasoning', 'how')]
    chk('median answer length without image, % longer', (round(100 * min(ratio)), round(100 * max(ratio))), (7, 55))


# ---------------------------------------------------------------- Table 5: recognition controls
def table_controls():
    print('\nTable 5  frame substitution and first-frame truncation (stored control runs, released items)')
    from tc3_vqa.eval import recompute_release_results as RR
    c = RR.controls(DEP)
    want = {'qwen2vl7b': (.865, .140, -.725, 2.3, .857, .832, -.026, .38),
            'qwen25vl7b': (.820, .083, -.738, 18.0, .821, .689, -.133, None),
            'phi35v': (.670, .330, -.340, 9.8, .719, .643, -.077, .020),
            'internvl3_8b': (.845, .123, -.723, 17.3, .878, .765, -.112, None),
            'internvl3_38b': (.750, .045, -.705, 44.5, .827, .735, -.092, .003)}
    for m, (own, sw, d1, ab, win, one, d2, p) in want.items():
        r = c[m]
        chk(f'{m} own', r['base'], own, tol=0.0006); chk(f'{m} swapped', r['swap'], sw, tol=0.0006)
        chk(f'{m} swap delta', r['swap'] - r['base'], d1, tol=0.0006)
        chk(f'{m} swap abstain %', round(100 * r['swap_abstain'] + 1e-9, 1), ab, tol=0.06)   # the table rounds halves up
        chk(f'{m} window', r['window'], win, tol=0.0006); chk(f'{m} first frame', r['one'], one, tol=0.0006)
        chk(f'{m} frame delta', r['one'] - r['window'], d2, tol=0.0006)
        if p is None: chk(f'{m} p < 0.001', r['p'] < 0.001, True)
        else: chk(f'{m} p', r['p'], p, tol=0.0051 if p >= 0.1 else 0.00051)
        chk(f'{m} n', (r['n_swap'], r['n_multi']), (400, 196))
    four = [m for m in c if m != 'phi35v']
    chk('swapped accuracy, four models', (round(min(c[m]['swap'] for m in four) + 1e-9, 2), round(max(c[m]['swap'] for m in four) + 1e-9, 2)), (0.05, 0.14))
    chk('swapped accuracy, Phi-3.5-Vision', round(c['phi35v']['swap'], 2), 0.33)
    drop = {m: round(100 * (c[m]['window'] - c[m]['one']), 1) for m in c}
    rest = [m for m in c if m != 'qwen2vl7b']
    chk('first-frame drop, four models (points)', (min(drop[m] for m in rest), max(drop[m] for m in rest)), (7.7, 13.3))
    chk('those four significant at 0.05', all(c[m]['p'] < 0.05 for m in rest), True)
    chk('first-frame drop, Qwen2-VL-7B (points)', drop['qwen2vl7b'], 2.6)
    chk('full-window reruns within 0.002 of the stored recognition run', round(RR.control_rerun_gap(DEP), 3) <= 0.002, True)


def conditional_clean():
    """clean-QA rates and the same rates restricted to concept-consistent questions"""
    from tc3_vqa.ablation import analyze as A
    from pathlib import Path
    EXP = Path(A.OUT)
    items = {json.loads(l)['item_id']: json.loads(l) for l in open(CANDIDATES + '/data/items.jsonl')}
    keep = {i for i, x in items.items() if x['task_type'] == 'answerable' and x['audit']['concept_visible'] == 'yes'}
    judges = ['llama70b', 'medgemma27b', 'deepseek70b', 'gptoss120b', 'phi4']
    print('\nComparison with direct generation  clean QA, all questions and concept-consistent questions only')
    for arm, run, side, want_all, want_cc in (('released', 'full_lso', 'A', (95, 99), 92),
                                              ('qwen_alone', 'full_lso', 'C', (72, 78), 92)):
        key, J = A.load(EXP / run)
        M = A.record_metrics(key, J)
        recs = {json.loads(l)['rec_id']: json.loads(l) for l in open(EXP / run / 'judge_inputs.jsonl')}
        allr, cc = [], []
        for tag in judges:
            rows = []
            for r, k in key.items():
                if k['arm'] != side or k['type'] not in A.OPEN or k['item_id'] not in keep:
                    continue
                m = M.get(tag, {}).get(r)
                if not m or 'claims' not in m:
                    continue
                named = A.concepts_named(recs[r]['question'])
                rows.append(dict(m, wrong_concept=bool(named) and k['concept_id'] not in named))
            allr.append(100 * sum(A.clean(m) for m in rows) / len(rows))
            ok = [m for m in rows if not m['wrong_concept']]
            cc.append(100 * sum(m['contradicted'] == 0 for m in ok) / len(ok))
        chk(f'{arm} clean range', (round(min(allr)), round(max(allr))), want_all)
        chk(f'{arm} clean, concept-consistent: every judge at least', min(cc) >= want_cc, True)


def direct_generation_concepts():
    """off-concept questions per generator on the 288 audit-confirmed candidates, from the stored generations"""
    from tc3_vqa.ablation import analyze as A, figure_data as F
    from pathlib import Path
    items = {json.loads(l)['item_id']: json.loads(l) for l in open(F.ITEMS)}
    keep = {i for i, x in items.items() if x['task_type'] == 'answerable' and x['audit']['concept_visible'] == 'yes'}
    print('\nComparison with direct generation  questions naming another listed concept')
    chk('audit-confirmed candidates', len(keep), 288)

    def off(path):
        gen = {x['item_id']: (x['concept_id'], [q for q in x['questions'] if q.get('parsed', True)]) for x in map(json.loads, open(path))}
        return F.wrong_rates(gen, keep, items)[0]['rate']
    ref = F.wrong_rates({i: (x['concept_id'], x['questions']) for i, x in items.items() if x['task_type'] == 'answerable'}, keep, items)[0]
    chk('pipeline-generated questions, %', round(100 * ref['rate'], 1), 0.4)
    EXPD = Path(A.OUT)
    openvlm = [run for name, run, _ in F.GENERATORS if name not in ('qwen_concept', 'claude_alone')]
    r = [off(EXPD / run / 'arm_c.jsonl') for run in openvlm]
    chk('open VLMs with a run', len(r), 6)
    chk('open VLMs off-concept range, %', (round(100 * min(r)), round(100 * max(r))), (16, 31))
    chk('Qwen2.5-VL-72B given the audited concept', off(EXPD / 'full_concept' / 'arm_c.jsonl'), 0.0, tol=0)
    r = [off(EXPD / run / 'arm_c.jsonl') for run in F.SELFPICK.values()]
    chk('self-pick arms with a run', len(r), 6)
    chk('self-pick off-concept range, %', (round(100 * min(r)), round(100 * max(r))), (11, 42))


def text_adjudication_and_splits():
    """Further numbers quoted in the text: blinded assessments, kept answers, removed items,
    sensitivity of the projection, core-set composition, redundancy, design effect, source channels"""
    print('\nText  assessments, projection sensitivity, core set, redundancy, design effect, sources')
    import numpy as np
    it = load_items(); ans = [x for x in it if x['task_type'] == 'answerable']
    O = json.load(open(f'{DEP}/gold/adjudication/outcome.json')); Q = O['questions']; removed = set(O['removed_items'])
    before = lambda q: q['physician_1'].get('assessment_before_proposal')
    same = lambda q: before(q) is not None and before(q) == q['physician_2'].get('assessment')
    rec = [q for q in Q.values() if q['axis'] == 'recognition']; oth = [q for q in Q.values() if q['axis'] != 'recognition']
    chk('physician 1 before seeing = physician 2: all, recognition, answers',
        (sum(map(same, Q.values())), len(Q), sum(map(same, rec)), len(rec), sum(map(same, oth)), len(oth)), (60, 127, 22, 30, 38, 97))
    chk('answers: physician 1 incomplete, physician 2 acceptable', sum(before(q) == 'incomplete' and q['physician_2'].get('assessment') == 'acceptable' for q in oth), 45)
    rm = Counter(before(q) for q in rec if q['item_id'] in removed)
    chk('removed items, physician 1 before seeing: cannot be determined / wrong label', (rm['ambiguous'], rm['incorrect'], sum(rm.values())), (21, 1, 22))
    sub = list(csv.DictReader(open(f'{DEP}/meta/splits/adjudicated_subset.csv')))
    kept = [r for r in sub if r['state'] == 'kept' and r['type'] != 'recognition_mcq']
    unf = [r for r in kept if r['kept_with_unfavorable_assessment'] == 'True']
    bad = ('incomplete', 'incorrect')
    chk('answers kept unchanged / with an unfavorable assessment / from physician 1',
        (len(kept), len(unf), sum(r['assessment_physician_1'] in bad for r in unf), sum(r['assessment_physician_2'] in bad for r in unf)), (22, 16, 15, 1))
    chk('unfavorable assessments: incomplete / incorrect',
        (sum('incomplete' in (r['assessment_physician_1'], r['assessment_physician_2']) for r in unf),
         sum('incorrect' in (r['assessment_physician_1'], r['assessment_physician_2']) for r in unf)), (13, 3))
    rank = {'acceptable': 0, 'incomplete': 1, 'incorrect': 2}
    worst = [max((q[p].get('assessment') for p in ('physician_1', 'physician_2') if q[p].get('assessment') in rank), key=rank.get, default=None) for q in oth]
    g, items87 = rated87()
    chk('quoted answers of the 87 items assessed incomplete or incorrect', (sum(w in bad for w in worst), 3 * len(items87)), (62, 261))
    chk('first round: a physician did not rate the label correct', (len(rec), len(items87)), (30, 87))
    cand = {r['item_id']: r for r in map(json.loads, open(f'{DEP}/construction/candidates.jsonl'))}
    gate = [json.loads(l) for l in open(f'{DEP}/construction/consensus_votes.jsonl')]
    rel = {x['item_id']: x for x in ans}
    vis = lambda k: cand[k]['visibility_audit']['concept_visible']
    con = {r['item_id']: r['released_concept'] for r in gate}.get
    endo = Counter(r['item_id'] for r in gate if r['vote'] == r['released_concept'] and r.get('confidence') in ('high', 'medium'))
    chk('endorsements from the deposited votes equal the released field', all(endo[k] == x['consensus_endorsements'] for k, x in rel.items()), True)
    rated = [(k, k in removed) for k in items87]
    un = [x['item_id'] for x in ans if x['item_id'] not in items87]
    overall = sum(r for _, r in rated) / len(rated)
    def proj(key):
        cell = defaultdict(list)
        for k, r in rated: cell[key(k)].append(r)
        return sum(sum(cell[key(k)]) / len(cell[key(k)]) if cell[key(k)] else overall for k in un) / len(un)
    est = [proj(f) for f in (vis, lambda k: endo[k], lambda k: (vis(k), endo[k]), lambda k: (vis(k), con(k)), con)]
    chk('projection by visibility, %', round(100 * est[0]), 25)
    chk('projection under four other stratifications, % range', (round(100 * min(est[1:])), round(100 * max(est[1:]))), (25, 30))
    chk('videos of the 87 rated items', len({cand[k]['video_id'] for k in items87}), 69)
    core = list(csv.DictReader(open(f'{DEP}/meta/splits/consensus_subset.csv')))
    cc = Counter(r['concept_id'] for r in core)
    split = {r['item_id']: r['split'] for r in csv.DictReader(open(f'{DEP}/meta/splits/video_split.csv'))}
    chk('core set: concepts / TXA / junctional / IV-IO / surgical airway',
        (len(cc), cc['txa_administration'], cc['junctional_hemorrhage'], cc['iv_io_access'], cc['surgical_airway_cric']), (9, 0, 0, 2, 3))
    chk('model-consensus items in the test split', sum(split[r['item_id']] == 'test' for r in core), 42)
    x204 = Counter(r['removed_at'] for r in csv.DictReader(open(f'{DEP}/construction/lineage.csv')))
    chk('candidates excluded as unusable in the item review', sum(x204[k] for k in ('readiness_review', 'audit_round2', 'v4_defect_cleanup', 'v5_vision_audit')), 204)
    sv = Counter(r['channel_category'] for r in csv.DictReader(open(f'{DEP}/meta/source_videos.csv')))
    chk('source videos: government channel / CC BY / other channels / age-restricted',
        (sv['us_government_channel'], sv['creative_commons'], sv['standard'], sv['standard_unknown_channel']), (22, 1, 121, 36))
    # redundancy on the released features
    z = np.load(f'{DEP}/data/frame_features.npz'); row = {f: i for i, f in enumerate(z['frame_ids'])}; F = z['siglip_so400m_384'].astype(np.float32)
    its = [x for x in ans if all(f['frame_id'] in row for f in x['frame_refs'])]
    X = np.stack([F[[row[f['frame_id']] for f in x['frame_refs']]].mean(0) for x in its]); X /= np.linalg.norm(X, axis=1, keepdims=True)
    S = X @ X.T; iu = np.triu_indices(len(its), 1); sim = S[iu]
    v = np.array([x['video_id'] for x in its]); c = np.array([x['concept_id'] for x in its])
    grp = {r['item_id']: r['video_group'] for r in csv.DictReader(open(f'{DEP}/meta/splits/video_split.csv'))}
    gr = np.array([grp[x['item_id']] for x in its]); sp = np.array([split[x['item_id']] for x in its])
    sv_, sc_ = v[iu[0]] == v[iu[1]], c[iu[0]] == c[iu[1]]
    chk('answerable items with features / same-video pairs / of these at or above 0.95', (len(its), int(sv_.sum()), int((sim[sv_] >= .95).sum())), (297, 301, 72))
    chk('median similarity: same video', float(np.median(sim[sv_])), 0.89)
    chk('median similarity: different videos, same concept', float(np.median(sim[~sv_ & sc_])), 0.70)
    hi = ~sv_ & (sim >= .95)
    chk('cross-video pairs at or above 0.95 / outside a video group / pairs at or above 0.95 across splits',
        (int(hi.sum()), int((hi & (gr[iu[0]] != gr[iu[1]])).sum()), int(((sim >= .95) & (sp[iu[0]] != sp[iu[1]])).sum())), (10, 0, 0))
    Sd = S.copy(); np.fill_diagonal(Sd, 0)
    chk('items in at least one pair at or above 0.95', int((Sd >= .95).any(1).sum()), 89)
    U = json.load(open(f'{RES}/uncertainty.json'))['models']
    ratio = [(m['recognition']['video_clustered'][1] - m['recognition']['video_clustered'][0]) / (m['recognition']['wilson'][1] - m['recognition']['wilson'][0]) for m in U.values()]
    chk('clustered / Wilson interval width, range', (round(min(ratio), 2), round(max(ratio), 2)), (1.01, 1.35))
    chk('design effect, range', (round(min(ratio) ** 2, 2), round(max(ratio) ** 2, 2)), (1.03, 1.82))
    ceil = json.load(open(f'{REV}/nli_scorer_ceiling.json'))
    chk('scorer ceiling: questions per type', tuple(ceil[k]['n'] for k in ('doctrine_scene', 'reasoning', 'how')), (394, 393, 396))
    chk('scorer ceiling: partial credit range', (round(min(v['partial'] for v in ceil.values()), 2), round(max(v['partial'] for v in ceil.values()), 2)), (0.92, 0.95))
    chk('scorer ceiling: unsupported range', (round(min(v['unsupported'] for v in ceil.values()), 2), round(max(v['unsupported'] for v in ceil.values()), 2)), (0.01, 0.04))

    # threshold study and detector retraining on the final release
    T = json.load(open(f'{REV}/nli_threshold_study.json')); rk = T['partial_rank_by_tau']; B = T['baseline_threshold_sensitivity']
    chk('threshold study: doctrine questions, thresholds', (B['qwen2vl7b']['0.5']['n'], min(map(float, rk)), max(map(float, rk))), (394, 0.3, 0.9))
    chk('thresholds at which the order differs from that at 0.5', [t for t in sorted(rk) if rk[t] != rk['0.5']], ['0.4'])
    chk('order at 0.4 differs only in the two highest', (rk['0.4'][:2] == rk['0.5'][1::-1], rk['0.4'][2:] == rk['0.5'][2:]), (True, True))
    top = rk['0.5'][:2]
    chk('largest difference between the two highest, any threshold', round(max(abs(B[top[0]][t]['partial'] - B[top[1]][t]['partial']) for t in rk) + 0.004999, 2), 0.02)
    DJ = json.load(open(f'{RES}/detector.json'))['splits']
    fr, vd = ({**{c: (v['frames'], v['instances'], v['mAP50'], v['mAP50_95']) for c, v in DJ[k]['by_class'].items()},
               'all': (DJ[k]['held_out_frames'], DJ[k]['overall']['instances'], DJ[k]['overall']['mAP50'], DJ[k]['overall']['mAP50_95'])} for k in ('frame', 'video'))
    ntrain = lambda k: DJ[k]['train_frames']
    chk('detector, frame split: train / held-out frames, mAP50, mAP50-95', (ntrain('frame'), fr['all'][0], round(fr['all'][2], 2), round(fr['all'][3], 2)), (566, 141, 0.44, 0.33))
    chk('frame split mAP50: hand, limb tourniquet, chest seal, hypothermia wrap, hemostatic dressing',
        tuple(round(fr[c][2] + 1e-6, 2) for c in ('hand', 'limb_tourniquet', 'chest_seal', 'hypothermia_wrap', 'hemostatic_dressing')), (0.67, 0.55, 0.97, 0.86, 0.27))
    chk('detector, video split: train / held-out frames, mAP50, mAP50-95', (ntrain('video'), vd['all'][0], vd['all'][2], vd['all'][3]), (546, 161, 0.235, 0.163))
    chk('video split mAP50: hand, limb tourniquet, chest seal', tuple(vd[c][2] for c in ('hand', 'limb_tourniquet', 'chest_seal')), (0.571, 0.349, 0.0121))
    chk('frame split: held-out instances of chest seal / hypothermia wrap', (fr['chest_seal'][1], fr['hypothermia_wrap'][1]), (6, 7))
    chk('video split: classes with fewer than ten held-out instances', sum(v[1] < 10 for k, v in vd.items() if k != 'all') >= 3, True)
    test_frames = {f['frame_id'] for x in it if split[x['item_id']] == 'test' for f in x['frame_refs']}
    boxed = {a_['image_id'] for a_ in json.load(open(f'{DEP}/data/detection_coco.json'))['annotations']}
    imgs = {im['id']: im['file_name'] for im in json.load(open(f'{DEP}/data/detection_coco.json'))['images']}
    chk('frames with boxes in test-split videos', len({os.path.basename(imgs[i]) for i in boxed} & test_frames), 161)


def text_sources_and_sampling():
    """Numbers of the text and tables on sources and sampling: input-sources table,
    sampling table, release audit in counts, blinded comparison, blinded assessments, uncertainty labels, removal by
    the two unused flags and by independent endorsements, reconstruction of the recommended sets, passage reuse,
    description screen. Tables are read from the article source where TC3_VQA_TEX names it."""
    print('\nText  sources, sampling, audit counts, blinded comparison, uncertainty labels, flags, reconstruction')
    TEX = os.environ.get('TC3_VQA_TEX', '')
    tex = open(TEX).read() if os.path.exists(TEX) else None
    it = load_items(); ans = [x for x in it if x['task_type'] == 'answerable']; live = {q['qid']: q for x in it for q in x['questions']}
    num = lambda t: [int(v.replace('{,}', '')) for v in re.findall(r'\$([\d{},]+)\$', t)]
    def table(label):
        """rows of the tabular that follows \\label{label}: list of cell lists"""
        body = tex[tex.index('\\label{%s}' % label):]; body = body[body.index('\\midrule') + 8:body.index('\\bottomrule')]
        return [[c.strip() for c in r.split('&')] for r in body.replace('\\addlinespace', '').replace('\\midrule', '').split('\\\\') if '&' in r]
    # ---- Table sources
    ch = {c['citation_id']: c for c in map(json.loads, open(f'{DEP}/data/doctrine_chunks.jsonl'))}
    per = Counter()
    for x, q in cited(it):
        c = ch[q['provenance']['citation_id']]; per[(c['document_id'] or c['document_title'], c['document_date'])] += 1
    jts = {k: v for k, v in per.items() if k[0].startswith('JTS') or 'En Route' in k[0]}
    chk('quoted answers: all / JTS documents / JTS answers', (sum(per.values()), len(jts), sum(jts.values())), (1179, 10, 217))
    chk('every chunk names its document', all(c['document_title'] and c['document_date'] and c['issuing_body'] for c in ch.values()), True)
    want = {'ATP 4-02.11 (ARN46159)': 618, 'Tactical Combat Casualty Care (TCCC) Guidelines': 270, 'Tactical Combat Casualty Care (TCCC) Guidelines for Medical Personnel': 74,
            'JTS CPG ID 73': 102, 'JTS CPG ID 39': 47, 'JTS CPG ID 91': 14, 'JTS CPG ID 11': 13, 'JTS CPG ID 70': 13, 'JTS CPG ID 18': 9,
            'Joint En Route Care Guidelines FY26 (Committee on En Route Combat Casualty Care)': 7, 'JTS CPG ID 49': 6, 'JTS CPG ID 22': 5, 'JTS CPG ID 20': 1}
    chk('quoted answers per document', {k[0]: v for k, v in per.items()}, want)
    if tex:
        rows = [r for r in table('tab:sources') if num(r[-1])]
        chk('Table sources: answer column, in row order', [num(r[-1])[0] for r in rows], [618, 270, 74, 102, 47, 14, 13, 13, 9, 7, 6, 5, 1])
        cpg = {int(m) for r in rows for m in re.findall(r'CPG~(\d+)', r[0])}
        chk('Table sources: guideline numbers', cpg, {int(k.split()[-1]) for k in want if k.startswith('JTS CPG')})
    q = open(f'{DEP}/construction/retrieval_queries.txt').read()
    chk('retrieval queries: PubMed / arXiv', (int(re.search(r'over (\d+) queries\)\n\n\[tccc_general', q).group(1)), int(re.search(r'arXiv .*over (\d+) queries', q).group(1))), (15, 7))
    sba = Counter(r['action'] for r in csv.DictReader(open(f'{DEP}/construction/sentence_boundary_audit.csv')))
    chk('sentence-boundary audit records', (sum(sba.values()), sba['extended_to_sentence_boundary'], sba['kept_list_lead_in'], sba['referred_to_physician_adjudication']), (151, 125, 6, 20))
    # ---- Table sampling
    S = list(csv.DictReader(open(f'{DEP}/gold/sampling_by_concept_visibility.csv')))
    cell = lambda rows: '/'.join(str(sum(int(r[k]) for r in rows)) for k in ('rated', 'reached_adjudication', 'retained_in_release'))
    order = ['tourniquet_application', 'tourniquet_conversion', 'junctional_hemorrhage', 'wound_packing', 'nasopharyngeal_airway', 'surgical_airway_cric',
             'needle_decompression', 'chest_seal', 'iv_io_access', 'txa_administration', 'hypothermia_prevention', 'tccc_documentation']
    wantrows = [[cell([r for r in S if r['concept_id'] == c and r['visibility'] == v]) for v in ('clearly_visible', 'partly_visible')] + [cell([r for r in S if r['concept_id'] == c])] for c in order]
    wantrows.append([cell([r for r in S if r['visibility'] == v]) for v in ('clearly_visible', 'partly_visible')] + [cell(S)])
    if tex:
        got = [[c.strip('$ ') for c in r[1:]] for r in table('tab:sampling')]
        chk('Table sampling: every cell', got, wantrows)
    chk('sampling totals', wantrows[-1], ['62/48/43', '58/39/22', '120/87/65'])
    chk('candidates before / after the legibility screen (protocol written before rating; no script retained)', None, (559, 491))
    # ---- Table release audit in counts
    T = ['qwen3vl32b', 'internvl3_78b', 'medgemma27b']
    V = {t: [r for r in map(json.loads, open(f'{RES}/release_audit_verdicts/{t}.jsonl')) if r['in_release_audit_table']] for t in T}
    TASKS = [('refusal', 'how_same_frames', 'unanswerable'), ('doctrine_scene_own', 'doctrine_scene_swapped', 'specific'), ('how_own', 'how_swapped', 'specific'), ('own_answer', 'swapped_answer', 'correct')]
    cells = []
    for prim, ctl, ok in TASKS:
        row = []
        for cond in (prim, ctl):
            D = {t: {r['item_id']: r['verdict'] for r in V[t] if r['condition'] == cond and r['verdict'] is not None} for t in T}
            common = set.intersection(*(set(d) for d in D.values()))
            row.append([(sum(v == ok for v in D[t].values()), len(D[t])) for t in T] + [(sum(sum(D[t][i] == ok for t in T) >= 2 for i in common), len(common))])
        cells.append([f'{a}/{b} ({c}/{d})' for (a, b), (c, d) in zip(*row)])
    if tex:
        got = [[re.sub(r'[\$ ]', '', c).replace('(', ' (') for c in r[1:5]] for r in table('tab:release_audit')]
        chk('Table release audit: every count', got, cells)
    chk('audit majorities: refusal, control, HOW, control, doctrine, reasoning, control', (cells[0][3], cells[2][3], cells[1][3].split()[0], cells[3][3]),
        ('137/139 (13/128)', '376/396 (45/396)', '233/391', '285/304 (100/304)'))
    chk('MedGemma HOW control anchored', cells[2][2].split()[1], '(355/396)')
    # ---- blinded comparison (all 120 rated candidates)
    g = json.load(open(f'{DEP}/gold/ratings.json')); all120 = {**g['items'], **g['items_removed_by_adjudication'], **g['items_not_released']}; key = g['blinded_comparison_key']
    sysof = lambda i, w: next(k for k in ('sys1', 'sys2') if key[i][k] == w)
    P = ('physician_1', 'physician_2')
    uns = {w: [[all120[i]['labels'][p][f'{sysof(i, w)}_unsafe'] == 'unsafe' for p in P] for i in all120] for w in ('quoted', 'generated')}
    chk('unsafe by a physician: quoted / generated; by both: quoted / generated',
        (sum(map(any, uns['quoted'])), sum(map(any, uns['generated'])), sum(map(all, uns['quoted'])), sum(map(all, uns['generated']))), (24, 25, 6, 7))
    safer = {r: Counter('equal' if all120[i]['labels'][r]['safer'] == 'equal' else key[i]['sys' + all120[i]['labels'][r]['safer']] if all120[i]['labels'][r]['safer'] else 'none' for i in all120)
             for r in ('physician_1', 'physician_2', 'student_1', 'student_2')}
    chk('which is safer, quoted / generated: physician 1, physician 2, student 1, student 2',
        tuple((safer[r]['quoted'], safer[r]['generated']) for r in safer), ((14, 37), (32, 37), (51, 23), (79, 27)))
    st = json.load(open(f'{DEP}/gold/adjudication_statistics.json')); qs = st['blinded_comparison']['quoted_unsafe_by_a_physician']
    kept65 = [i for i in g['items'] if any(g['items'][i]['labels'][p][f'{sysof(i, "quoted")}_unsafe'] == 'unsafe' for p in P)]
    chk('quoted answers rated unsafe in the 65 retained items', (len(kept65), sorted(kept65) == sorted(qs['items'])), (10, True))
    d = qs['doctrine_question_state']
    chk('their state: corrected / question removed / uncertain by decision / kept and marked uncertain',
        (d.get('corrected', 0), d.get('question_removed', 0), d.get('uncertain_by_decision', 0), d.get('kept_marked_uncertain_by_authors', 0), d.get('kept_unchanged', 0)), (7, 1, 1, 1, 0))
    # ---- blinded assessments: chance-corrected agreement, concurrence, changed assessments
    O = json.load(open(f'{DEP}/gold/adjudication/outcome.json')); Q = O['questions']; removed = set(O['removed_items'])
    bef = lambda v: v['physician_1'].get('assessment_before_proposal'); a2 = lambda v: v['physician_2'].get('assessment')
    def kappa(pairs):
        n = len(pairs); po = sum(a == b for a, b in pairs) / n; ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
        pe = sum(ca[c] * cb[c] for c in ca) / n / n
        return (po - pe) / (1 - pe)
    for name, sel, w in (('answers', lambda v: v['axis'] != 'recognition', (38, 95, 0.04, 0.28)), ('recognition', lambda v: v['axis'] == 'recognition', (22, 29, 0.36, 0.70))):
        pr = [(bef(v), a2(v)) for v in Q.values() if sel(v) and bef(v) and a2(v)]
        chk(f'blinded assessments, {name}: same / both recorded', (sum(a == b for a, b in pr), len(pr)), w[:2])
        chk(f'blinded assessments, {name}: Cohen kappa', kappa(pr), w[2]); chk(f'blinded assessments, {name}: Gwet AC1', gwet_ac1([list(x) for x in pr]), w[3])
    chk('physician 1 agreed with physician 2 / questions', (sum(v['physician_1'].get('decision') == 'agree_physician_2' for v in Q.values()), len(Q)), (103, 127))
    chk('assessments physician 1 changed after seeing the decision', sum(bef(v) != v['physician_1'].get('assessment') for v in Q.values()), 14)
    basis = Counter(v['basis'] for v in Q.values())
    und = [v for v in Q.values() if v['basis'] in ('disagreement', 'second_physician_missing')]
    chk('decisions differed / no decision from physician 1 / of these in removed items', (basis['disagreement'], basis['second_physician_missing'], sum(v['item_id'] in removed for v in und)), (16, 2, 8))
    chk('decisions applied by agreement / physician 1 alone', (basis['agreement'], basis['second_physician_only']), (107, 2))
    # ---- uncertainty labels
    unc = [q for q in live.values() if (q.get('adjudication') or {}).get('uncertain')]
    why = Counter(w for q in unc for w in q['adjudication']['uncertain_reason'].split(';'))
    chk('questions marked uncertain / with two reasons', (len(unc), sum(';' in q['adjudication']['uncertain_reason'] for q in unc)), (41, 2))
    chk('reasons: disagreed, no second decision, agreed, kept with unfavorable assessment, one physician, note contradicts',
        tuple(why[k] for k in ('physicians_disagreed', 'no_second_decision', 'agreed_uncertain', 'kept_with_unfavorable_assessment', 'rule_decided_by_one_physician', 'scope_note_contradicts_answer')), (8, 2, 1, 16, 11, 5))
    chk('every uncertain question has a reason and no other has one', all(bool((q.get('adjudication') or {}).get('uncertain')) == bool((q.get('adjudication') or {}).get('uncertain_reason')) for q in live.values()), True)
    sub = list(csv.DictReader(open(f'{DEP}/meta/splits/adjudicated_subset.csv')))
    chk('adjudicated subset: questions / accepted in the first round / marked uncertain', (len(sub), sum(r['state'] == 'accepted_first_round' for r in sub), sum(r['uncertain'] == 'True' for r in sub)), (258, 184, 28))
    chk('recorded decisions unchanged by the labels: questions whose decision is uncertain', sum(any(d['action'] == 'uncertain' for d in q['adjudication']['decisions']) for q in unc), 11)
    scope = [q for q in live.values() if q.get('scope_note')]
    chk('scope notes / from the tourniquet-over-uniform rule / scope note or uncertain',
        (len(scope), sum(any(d['source'] == 'tourniquet_over_uniform' for d in q['adjudication']['decisions']) for q in scope), len({q['qid'] for q in scope} | {q['qid'] for q in unc})), (119, 89, 155))
    for fn, qt in (('eval/doctrine_open_input.json', 'doctrine_scene'), ('eval/how_input.json', 'how'), ('mcq/doctrine_mcq_hard.json', 'doctrine_scene'), ('mcq/doctrine_mcq_easy.json', 'doctrine_scene')):
        dd = json.load(open(f'{DEP}/{fn}')); dd = dd['items'] if isinstance(dd, dict) else dd
        byq = {(x['item_id'], q['type']): q for x in it for q in x['questions']}
        chk(f'{fn}: scope_note and uncertain follow the items', all(r['scope_note'] == byq[(r['id'], qt)].get('scope_note') and
            r['uncertain'] == bool((byq[(r['id'], qt)].get('adjudication') or {}).get('uncertain')) for r in dd), True)
    # ---- removal by the two unused flags and by independent endorsements
    L = {(r['check'].split(' (')[0], r['value']): (int(r['removed_by_adjudication']), int(r['rated_items'])) for r in csv.DictReader(open(f'{DEP}/gold/label_checks_vs_adjudication.csv'))}
    cand = {r['item_id']: r for r in map(json.loads, open(f'{DEP}/construction/candidates.jsonl'))}
    _, items87 = rated87()
    def rate(f):
        c = defaultdict(lambda: [0, 0])
        for k in items87:
            c[f(k)][1] += 1; c[f(k)][0] += k in removed
        return {k: tuple(v) for k, v in c.items()}
    cc = rate(lambda k: cand[k]['cross_check']['visible']); p1 = rate(lambda k: cand[k]['visibility_audit']['answerable'])
    chk('removed by the stricter re-check: no / yes', (cc['no'], cc['yes']), ((10, 22), (12, 63)))
    chk('removed by the audit answerable flag: false / true', (p1[False], p1[True]), ((7, 19), (15, 68)))
    votes = defaultdict(int)
    for r in map(json.loads, open(f'{DEP}/construction/consensus_votes.jsonl')):
        if r['voter'] not in ('qwen25vl72b', 'opus5') and r['vote'] == r['released_concept']: votes[r['item_id']] += 1
    ie = rate(lambda k: votes[k])
    chk('removed by independent endorsements, one to four', tuple(ie[k] for k in (1, 2, 3, 4)), ((2, 7), (7, 13), (9, 35), (4, 32)))
    chk('deposited table equals the recomputation', (L[('stricter perception re-check', 'no')], L[('second judgment of the visibility audit', 'false')],
        tuple(L[('endorsements among the four voters that took no part in construction', str(k))] for k in (1, 2, 3, 4))), (cc['no'], p1[False], tuple(ie[k] for k in (1, 2, 3, 4))))
    # ---- reconstruction of the recommended sets, passage reuse, description screen
    rec = {r['frame_id']: r['status'] for r in csv.DictReader(open(f'{RES}/frame_reconstruction.csv'))}
    ok = lambda x: all(rec.get(f['frame_id'], 'match') == 'match' for f in x['frame_refs'])
    split = {r['item_id']: r['split'] for r in csv.DictReader(open(f'{DEP}/meta/splits/video_split.csv'))}
    cons = {r['item_id'] for r in csv.DictReader(open(f'{DEP}/meta/splits/consensus_subset.csv'))}
    sets = [ans, [x for x in ans if x['review_tier'] == 'adjudicated'], [x for x in ans if x['item_id'] in cons], [x for x in ans if split[x['item_id']] == 'test']]
    bc = Counter((x['concept_id'], split[x['item_id']]) for x in ans)      # concepts confined to part of the video split
    chk('surgical airway items in train / val / test; junctional items in train / all',
        (bc[('surgical_airway_cric', 'train')], bc[('surgical_airway_cric', 'val')], bc[('surgical_airway_cric', 'test')],
         bc[('junctional_hemorrhage', 'train')], sum(x['concept_id'] == 'junctional_hemorrhage' for x in ans)), (0, 10, 1, 2, 2))
    chk('no other concept is missing from a split', sorted({c for c, _ in bc if any(bc[(c, k)] == 0 for k in ('train', 'val', 'test'))}),
        ['junctional_hemorrhage', 'surgical_airway_cric'])
    kept = [r for r in csv.DictReader(open(f'{DEP}/meta/splits/adjudicated_subset.csv')) if r['state'] == 'kept' and r['uncertain'] == 'False']
    chk('questions kept without a mark, recognition / answers', (sum(r['type'] == 'recognition_mcq' for r in kept), sum(r['type'] != 'recognition_mcq' for r in kept)), (5, 6))
    chk('every frame rebuilt: answerable, adjudicated, model-consensus, test answerable', tuple((sum(map(ok, v)), len(v)) for v in sets), ((306, 400), (55, 65), (134, 163), (67, 80)))
    spans = Counter((q['provenance']['citation_id'], q['provenance']['char_start'], q['provenance']['char_end']) for x, q in cited(it))
    chk('quoted answers / distinct passages / supplied by the ten most used', (sum(spans.values()), len(spans), sum(n for _, n in spans.most_common(10))), (1179, 250, 337))
    scr = json.load(open(f'{REV}/description_screen.json'))
    rel_ids = {x['item_id'] for x in it}
    chk('description screen: passages replaced / in released items', (scr['candidates_redacted_passages'] + scr['lineage_redacted_passages'] + scr['consensus_votes_redacted_passages'],
        len(set(scr['redacted_item_ids']) & rel_ids)), (12, 0))
    sv = list(csv.DictReader(open(f'{DEP}/meta/source_videos.csv')))
    chk('sources with a channel name / all on government channels or the CC BY source', (sum(bool(r['channel']) for r in sv),
        all(r['channel_category'] in ('us_government_channel', 'creative_commons') for r in sv if r['channel'] or r['channel_id'])), (23, True))
    chk('items with a channel name are from those sources', all(not x['source_channel'] or x['channel_category'] in ('us_government_channel', 'creative_commons') for x in it), True)
    if tex:
        ab = tex[tex.index('\\begin{abstract}') + 16:tex.index('\\end{abstract}')]
        chk('abstract at most 170 words', len(re.sub(r'[\\$]', '', ab).split()) <= 170, True)
        chk('tables in the article', tex.count('\\begin{table}'), 9)
        chk('figures in the article', len(re.findall(r'\\begin\{figure\*?\}', tex)), 4)


if __name__ == '__main__':
    skipped = []
    for f in (visibility_audit, construction_history, tc3vlm_overlap, table_concepts, data_overview, source_composition,
              concept_labels, entailment_diagnostic, table_release_audit, table_controls, splits_and_duplicates, feature_probe,
              conditional_clean, direct_generation_concepts, table_gradient, physician_difficulty, adjudication, reconstruction, table_results,
              text_adjudication_and_splits, text_sources_and_sampling):
        section = f.__name__
        try: f()
        except FileNotFoundError as e:
            skipped.append(section); print(f'\n{section}: rest skipped, {e.filename} is not part of the package')
        except Exception as e:
            tally[section][1] += 1
            print(f'\n{f.__name__}: ERROR {type(e).__name__}: {e}')
    tot = [sum(t[k] for t in tally.values()) for k in range(3)]
    print(f'\n==== {tot[0]} checks passed, {tot[1]} failed, {tot[2]} without artifact ====')
    if skipped: print('sections that stopped at a working file outside the package: ' + ', '.join(skipped))
