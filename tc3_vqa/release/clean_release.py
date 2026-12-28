# Writes the public package layout: public record schema, per-record detection from the COCO file, the cited doctrine
# chunks, reference results, the source manifest, the shipped scripts and the field dictionary (meta/FIELDS.md).
# Usage: clean_release.py <built_release_dir> <deposit_dir>
from tc3_vqa.paths import CORPUS, EXPERIMENTS, WORK
import json, os, shutil, csv, subprocess, sys, collections
from tc3_vqa.release.answer_text import render, span_fixes
from tc3_vqa.adjudication import apply_outcome as adjudication_apply
from tc3_vqa.release.doctrine_documents import document_fields
from tc3_vqa.release.license_screen import screen as license_screen, READ_DATE as LICENSE_READ_DATE
from tc3_vqa.release.screen_descriptions import redact_obj, find as find_identifying

REL, DEP = sys.argv[1], sys.argv[2]
POOL = WORK          # source of the control inputs
CORPUS = CORPUS + '/index'
EXP = EXPERIMENTS
AVAILABILITY = f'{EXP}/source_availability.csv'
CHECK_DATE = '2026-09-17'
FIG = f'{EXP}/conventional_ablation/figure_data.json'
QA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'eval')
ENDORSE = json.load(open(WORK + '/revision/consensus_endorsements.json'))   # per answerable item, 0-6
VERSION = '1.2'
RECON = WORK + '/revision/frame_reconstruction_first'   # 2026-12-04 download test
RECON_DATE = '2026-12-04'
COMPOSITION = WORK + '/revision/composition/video_composition_labels.jsonl'
RECON_RELEASED = WORK + '/revision/frame_reconstruction'   # reconstruction test on the 1.2 frame list
# License screen of every released source (license_screen.py): description and license field read with yt-dlp on
# 2026-12-24. Filled in main() once the released videos are known.
LICENSE = {}
PUBLIC_CHANNEL_CATS = ('us_government_channel', 'creative_commons')   # channel names released for these only

ANS_FIELDS = [  # (public name, description) in output order
    ('item_id', 'stable item identifier (`ans_*` answerable, `ref_*` refusal)'),
    ('task_type', '`answerable` or `refusal`'),
    ('release_version', 'release tag this record belongs to'),
    ('concept_id', 'the TCCC concept the frame depicts (12-concept closed set; for refusal items, the concept of the scene)'),
    ('march_category', 'MARCH phase of the concept: M / A / R / C / H / process'),
    ('safety_critical', 'whether the cited doctrine passage is flagged safety-critical by the stakes rubric (answerable only); RWHR weights are per concept, see eval/scripts/score_eval.py'),
    ('review_priority', 'priority assigned during construction for a possible clinician review, from the full-pool audit: `primary` or `review` (answerable only); it does not say that the item was reviewed, see `review_tier`'),
    ('review_tier', 'how far the recognition label was reviewed (answerable only): `adjudicated` (rated by the physicians and retained after their adjudication; @N_TIER_ADJ@ items), `model_consensus` (not rated by a physician; the visibility audit rated the concept clearly visible and at least five of the six consensus models endorsed it; @N_TIER_CONS@ items) or `unreviewed` (the other @N_TIER_UNREV@ items). `model_consensus` is agreement among models, not a validation'),
    ('video_id', 'YouTube video identifier of the source'),
    ('source_url', 'public URL of the source video'),
    ('source_license', '`standard_youtube`, `age_restricted_standard`, or `creative_commons`'),
    ('source_channel', 'uploading channel, given only for sources on U.S. Government channels and for the Creative Commons Attribution source; empty for every other source (the URL identifies the video)'),
    ('channel_category', 'uploader type: `us_government_channel` (a U.S. Government channel uploaded the video; not a license statement), `creative_commons`, `standard`, or `standard_unknown_channel`'),
    ('description_license_notice', 'license notice in the description of the source video, as in `meta/source_videos.csv`: `CC BY-NC-ND 4.0`, `none found`, a disclaimer, `not_readable_sign_in_required` or `unavailable`'),
    ('requires_login', 'true for age-restricted sources, which can be downloaded only from a signed-in session'),
    ('pixels_released', 'true when the item\'s frames ship in `frames/`'),
    ('segment', 'exact source segment: `shot_idx`, `window_idx`, `t_start_s`, `t_end_s`, `source`'),
    ('frame_refs', 'frames of the item: `frame_id`, `video_id`, `timestamp_s`, shot/window/candidate index, `masked_in_release`, `mask_rects` (normalized x0,y0,x1,y1), `local_path` when shipped'),
    ('questions', 'question objects (see below)'),
    ('detection', 'reviewed equipment boxes on the item\'s frames, the same boxes as in `data/detection_coco.json` (which also holds the boxes on frames used only by refusal items): `frame_id`, `label` (17 classes), `bbox_norm` (x0,y0,x1,y1), `source` (`reviewed` / `recovered`) (answerable only)'),
    ('answer_region', 'normalized box of the evidence region (answerable only)'),
    ('observed_anatomy', '`region` and `confidence` of the body region visible in the frames (answerable only)'),
    ('audit', 'visibility audit of the frames by a model (Claude), made without the perception model\'s reasoning (answerable only): '
              '`concept_visible` (`yes` = clearly visible, `partial` = partly visible; candidates rated `no` were not released), '
              '`what_you_see` (the audit\'s description of the frames) and `answerable` (a second true/false judgment the same audit '
              'recorded for the candidate, before the released questions were written; the audit prompt was not logged, so its '
              'instruction cannot be quoted). `answerable` was not used as a release filter: it is `false` on @AUD_FALSE@ of the '
              '@N_ANS@ released answerable items (@AUD_FALSE_PARTIAL@ of them partly visible). Removal by the physicians among '
              'rated items, by this flag and by `cross_check_visible`, is in `gold/label_checks_vs_adjudication.csv`'),
    ('auto_checks', 'flags recorded during construction (answerable only): `citation_offset_ok`, `visible_evidence_present`, '
                    '`cross_check_visible` (whether the stricter perception re-check by Qwen2.5-VL-72B found the assigned concept '
                    'visible: `yes` / `partial` / `no`), and `audit_concept_visible` and `audit_answerable` (copies of the `audit` '
                    'values). `cross_check_visible` was not used as a release filter: it is `yes` on @CC_YES@, `partial` on '
                    '@CC_PARTIAL@ and `no` on @CC_NO@ of the @N_ANS@ released answerable items'),
    ('consensus_endorsements', 'number of the six consensus models (0-6) that named the released concept at high or medium confidence; votes per model are in `results/recognition_consensus.json` (answerable only)'),
    ('refusal_kind', 'refusal items: how the item was derived'),
    ('refusal_reason', 'refusal items: category of missing evidence (`vital_signs`, `elapsed_time`, `step_outcome_not_shown`, ...)'),
    ('derived_from', 'refusal items: the answerable candidate whose frames this refusal question reuses; for 10 refusal items this candidate was itself converted to refusal by the visual audit and later removed, so it is not in the release'),
]
Q_FIELDS = [
    ('qid', '`<item_id>#<k>`'),
    ('type', '`recognition_mcq`, `doctrine_scene`, `reasoning`, `how`, or `refusal`'),
    ('question', 'prompt text (scene-grounded for doctrine/reasoning/how)'),
    ('options', 'recognition_mcq only: four concept names, one correct'),
    ('answer', 'gold answer: the concept (MCQ); the verbatim corpus span (doctrine/reasoning/how); `REFUSE` (refusal)'),
    ('answer_normalized', 'doctrine/reasoning/how: readable rendering of `answer`: ligatures folded, list glyphs and running page headers/footers removed, whitespace collapsed, hyphens at line breaks kept'),
    ('provenance', 'doctrine/reasoning/how: `citation_id`, `source_id`, `char_start`, `char_end`, `source_quote`; `answer` equals `text[char_start:char_end]` of the chunk with that `citation_id` in `data/doctrine_chunks.jsonl`'),
    ('facet', 'doctrine_scene: `indication`, `technique`, `placement_or_site`, `sequence_or_next_step`, `effectiveness_or_verification`, `caution_or_contraindication`, or `other`'),
    ('reason_type', 'reasoning: free-text tag of the reasoning asked for (e.g. `next_step`, `indication`, `consequence`, `verification`)'),
    ('rationale', 'refusal: why the frames cannot support the question'),
    ('answer_origin', '`physician_authored` when the adjudicating physicians rewrote the answer; `answer` is then their text, not a corpus span, and `provenance` gives the passage it replaces (absent otherwise)'),
    ('scope_note', 'condition under which the cited answer applies, added by the physician adjudication (absent otherwise)'),
    ('adjudication', 'present on every question that was adjudicated or is covered by a rule-level decision (@N_ADJ@ questions): '
                     '`decisions`, a list of `{source, action, basis}`, `uncertain` and, when `uncertain` is true, `uncertain_reason`. `source` is `question` or a rule id '
                     '(`three_sided_taping`, `tourniquet_over_uniform`, `vitals_gated_indication`, `loose_tourniquet`, '
                     '`airway_2021_edition`). `action` is `keep`, `extend_span`, `replace_span`, `scope_note`, `rewrite_question`, '
                     '`edit` or `uncertain`. `basis` is `agreement` (both physicians chose decisions with the same effect), '
                     '`second_physician_only` (`physician_2` recorded no decision and `physician_1`, who decided second, decided '
                     'alone), `disagreement` (the decisions differed; the question is kept and marked uncertain) or '
                     '`second_physician_missing` (`physician_1` recorded no decision; kept and marked uncertain). The recorded '
                     'decisions are never altered. `uncertain` is true on @N_UNC@ questions, for the reason in `uncertain_reason` '
                     '(two reasons are joined with `;`): `physicians_disagreed` (@N_UNC_DIS@), `no_second_decision` (@N_UNC_MISS@) and '
                     '`agreed_uncertain` (@N_UNC_AGR@) follow the physicians\' decisions; the other three were set by the authors '
                     'without a new physician decision: `kept_with_unfavorable_assessment` (@N_UNC_KEPT@ answers kept unchanged '
                     'although at least one physician assessed them as incomplete or incorrect in the adjudication), '
                     '`rule_decided_by_one_physician` (the @N_AIRWAY@ answers quoted from the 2021 guidelines whose guidance the '
                     '2024 edition changed; `physician_1` alone decided to keep them) and `scope_note_contradicts_answer` '
                     '(the @N_LOOSE@ answers of the rule `loose_tourniquet`, where the physician\'s note says the opposite of the '
                     'quoted answer). See `gold/PROTOCOL.md` and `gold/adjudication/`'),
]
HEADERS = {  # first-line comments of the scripts shipped with the package
    'eval_vlm.py': '# Runs a baseline VLM on the recognition axis (4 concepts + "cannot be determined"; model-agnostic, vLLM chat API) and records predictions.',
    'eval_refusal.py': '# Runs a baseline VLM on the in-domain refusal axis: free-form answers with an explicit abstention phrase allowed; records whether the model abstained.',
    'eval_doctrine.py': '# Runs a baseline VLM on the doctrine axis (free-form answers); scoring is done by score_doctrine.py with NLI.',
    'score_eval.py': '# Scores recognition accuracy (+MARCH macro, Wilson CI), in-domain refusal abstention accuracy, and the graded Risk-Weighted Hallucination Rate (+weight sensitivity) from eval_vlm.py / eval_refusal.py outputs.',
}


def patch(path, pairs, header=None):
    s = open(path).read()
    if header:
        lines = s.split('\n')
        while lines and lines[0].startswith('#'): lines.pop(0)
        s = header + '\n' + '\n'.join(lines)
    for old, new, *rest in pairs:
        n = s.count(old)
        assert n >= 1 and (n == 1 or rest == ['all']), (path, n, old[:70])
        s = s.replace(old, new)
    open(path, 'w').write(s)


FACETS = ('indication', 'technique', 'placement_or_site', 'sequence_or_next_step', 'effectiveness_or_verification',
          'caution_or_contraindication')
FACET_WORDS = [  # free-text facet labels written during regeneration are folded into the six classes by keyword
    ('caution_or_contraindication', ('caution', 'precaution', 'contraindication', 'avoid')),
    ('effectiveness_or_verification', ('reassess', 'verification', 'effective', 'endpoint', 'hold time', 'duration', 'confirm')),
    ('sequence_or_next_step', ('timing', 'next_step', 'sequence', 'conversion')),
    ('placement_or_site', ('placement', 'site', 'location')),
    ('indication', ('indication', 'purpose', 'preferred', 'adjunct')),
    ('technique', ('technique', 'application', 'pressure', 'packing', 'dressing', 'closure', 'lubrication', 'sizing', 'measurement',
                   'locate', 'augment', 'airway', 'hemorrhage', 'extent', 'extends')),
]


def facet_class(v):
    v = (v or '').strip()
    if v in FACETS:
        return v
    low = v.lower()
    for cls, words in FACET_WORDS:
        if any(w in low for w in words):
            return cls
    return 'other'


SPAN_FIX = span_fixes()
RATED_RETAINED = set()      # rated items that remain after the adjudication; filled in main()


def clean_question(q):
    out = {}
    for k in ('qid', 'type', 'question', 'options', 'answer', 'answer_normalized'):
        if k in q: out[k] = q[k]
    if q.get('provenance'):
        p = q['provenance']
        out['provenance'] = {'citation_id': p.get('citation_id'), 'source_id': p.get('source_id') or q.get('source_id'),
                             **{k: v for k, v in p.items() if k not in ('citation_id', 'source_id')}}
    if q['qid'] in SPAN_FIX:                                  # v1.2: audited completion to the source sentence
        cs, ce, t = SPAN_FIX[q['qid']]
        out['answer'] = t
        out['provenance'].update(char_start=cs, char_end=ce, source_quote=t)
    if q.get('answer_origin') == 'physician_authored':        # the provenance is the passage the physicians replaced
        out['provenance'].pop('source_quote', None)
    if out.get('provenance'):
        out['answer_normalized'] = render(out['answer'])
    for k in ('facet', 'reason_type', 'rationale', 'answer_origin', 'scope_note', 'adjudication'):   # v1.2: `faithful` dropped
        if q.get(k) is not None: out[k] = q[k]
    if q['type'] != 'doctrine_scene': out.pop('facet', None)   # a facet is defined for doctrine questions only
    if out.get('facet'): out['facet'] = facet_class(out['facet'])
    internal = {k: v for k, v in q.items() if k not in out and k not in ('source', 'source_id', 'provenance', 'facet')}
    return out, internal


def clean_record(r, coco_boxes):
    ref = r['task_type'] == 'refusal'
    o = {'item_id': r['item_id'], 'task_type': r['task_type'], 'release_version': VERSION,
         'concept_id': r['scene_category'] if ref else r['matched_concept_id'], 'march_category': r['march_category']}
    if not ref: o['safety_critical'] = r['safety_critical']
    if not ref: o['review_priority'] = r['review_priority']
    if not ref: o['review_tier'] = None                        # set below, after the audit and endorsement fields
    for k in ('video_id', 'source_url', 'source_license', 'source_channel', 'channel_category', 'requires_login', 'pixels_released', 'segment', 'frame_refs'):
        o[k] = r[k]
        if k == 'channel_category': o['description_license_notice'] = LICENSE[r['video_id']]['notice']
    assert not o['source_channel'] or o['channel_category'] in PUBLIC_CHANNEL_CATS
    for f in o['frame_refs']:                                   # the flag means a mask rectangle is applied
        f['masked_in_release'] = bool(f.get('mask_rects'))
    qs, q_internal = [], {}
    for q in r['questions']:
        cq, internal = clean_question(q); qs.append(cq)
        if internal: q_internal[q['qid']] = internal
    o['questions'] = qs
    if not ref:
        o['detection'] = [b for f in r['frame_refs'] for b in coco_boxes.get(f['frame_id'], [])]
        o['answer_region'] = r.get('answer_region')
        o['observed_anatomy'] = {'region': r.get('anatomy'), 'confidence': r.get('anatomy_confidence')}
        o['audit'], n_red = redact_obj(r.get('independent_audit'))      # names from name tapes, handles (none in released items)
        assert n_red == 0 and not find_identifying(json.dumps(o['audit'], ensure_ascii=False)), r['item_id']
        o['auto_checks'] = r.get('checks')
        o['consensus_endorsements'] = ENDORSE[r['item_id']]
        o['review_tier'] = ('adjudicated' if r['item_id'] in RATED_RETAINED else
                            'model_consensus' if o['audit']['concept_visible'] == 'yes' and o['consensus_endorsements'] >= 5 else 'unreviewed')
    else:
        o['refusal_kind'] = r.get('refusal_kind'); o['refusal_reason'] = r.get('refusal_reason'); o['derived_from'] = r.get('src_item')
    consumed = {'item_id', 'task_type', 'release_version', 'matched_concept_id', 'scene_category', 'march_category', 'safety_critical', 'tier',
                'review_priority', 'video_id', 'source_url', 'source_license', 'source_channel', 'channel_category', 'requires_login',
                'pixels_released', 'segment', 'frame_refs', 'questions', 'answer_region', 'anatomy', 'anatomy_confidence', 'tier',
                'independent_audit', 'checks', 'refusal_kind', 'refusal_reason', 'src_item', 'gold_label'}
    if ref: consumed |= {'question', 'rationale'}          # pure duplicates of questions[0]
    hist = {('detection_raw' if k == 'detection' else k): v for k, v in r.items() if k not in consumed}
    if q_internal: hist['questions_internal'] = q_internal
    return o, hist


def sync_eval_inputs():
    """v1.2: the doctrine-open and how inputs take question and gold from the released item by id (span completions and
    adjudication change both); the doctrine MCQ is rebuilt from the released items with the shipped script, so the
    shipped files are reproducible from the package. Then every input is checked against its released question."""
    qs = {(r['item_id'], q['type']): q for r in map(json.loads, open(f'{DEP}/data/items.jsonl')) for q in r['questions']}
    for fn, qtype in (('eval/doctrine_open_input.json', 'doctrine_scene'), ('eval/how_input.json', 'how')):
        rows = []
        for x in json.load(open(f'{DEP}/{fn}')):
            q = qs.get((x['id'], qtype))
            if q is None:
                continue                                           # question removed by the adjudication
            x.update(question=q['question'], gold=q['answer'], gold_span=q['answer'])
            # not part of any prompt and not used by the scorers: lets a user exclude or condition on these questions
            x.update(scope_note=q.get('scope_note'), uncertain=bool((q.get('adjudication') or {}).get('uncertain')))
            rows.append(x)
        json.dump(rows, open(f'{DEP}/{fn}', 'w'), ensure_ascii=False, indent=1)
    subprocess.run([sys.executable, '-I', f'{DEP}/mcq/build_doctrine_mcq.py'], check=True, stdout=subprocess.DEVNULL)
    bad = 0
    for fn, qtype, field in (('eval/doctrine_open_input.json', 'doctrine_scene', 'answer'), ('eval/how_input.json', 'how', 'answer'),
                             ('mcq/doctrine_mcq_easy.json', 'doctrine_scene', 'answer_normalized'),
                             ('mcq/doctrine_mcq_hard.json', 'doctrine_scene', 'answer_normalized')):
        d = json.load(open(f'{DEP}/{fn}'))
        for x in (d['items'] if isinstance(d, dict) else d):
            q = qs.get((x['id'], qtype))
            bad += not (q and x['question'] == q['question'] and x['gold'] == q[field].strip() and x['gold'] in x.get('options', [x['gold']])
                        and x['scope_note'] == q.get('scope_note') and x['uncertain'] == bool((q.get('adjudication') or {}).get('uncertain')))
    assert bad == 0, f'{bad} evaluation inputs disagree with the released questions'
    print('evaluation inputs: doctrine-open and how synced by item id, MCQ rebuilt from the release; all agree with the items')


def main():
    if os.path.exists(DEP): shutil.rmtree(DEP)
    for d in ('data', 'meta', 'gold', 'frames', 'scripts', 'mcq', 'eval'): os.makedirs(f'{DEP}/{d}', exist_ok=True)
    # reviewed detection layer -> per-frame normalized boxes
    coco = json.load(open(f'{REL}/core/detection_coco.json'))
    cat = {c['id']: c['name'] for c in coco['categories']}; img = {i['id']: i for i in coco['images']}
    coco_boxes = {}
    for a in coco['annotations']:
        im = img[a['image_id']]; W, H = im['width'], im['height']; x, y, w, h = a['bbox']
        coco_boxes.setdefault(im['file_name'], []).append({'frame_id': im['file_name'], 'label': cat[a['category_id']],
                                                           'bbox_norm': [round(x / W, 4), round(y / H, 4), round((x + w) / W, 4), round((y + h) / H, 4)], 'source': a.get('source')})
    recs = [json.loads(l) for l in open(f'{REL}/core/tc3_vqa.jsonl')]
    LICENSE.update(license_screen({r['video_id'] for r in recs}))
    RATED_RETAINED.update(json.load(open(f'{REL}/gold/gold_adjudication.json'))['items'])
    for qid in adjudication_apply.apply(recs):            # v1.2: physician adjudication; a replaced answer
        SPAN_FIX.pop(qid, None)                               # supersedes the completion of the old one
    n_hist = n_box = 0
    with open(f'{DEP}/data/items.jsonl', 'w') as fo:
        for r in recs:
            o, h = clean_record(r, coco_boxes)
            n_box += len(o.get('detection') or [])
            fo.write(json.dumps(o, ensure_ascii=False) + '\n')
            n_hist += bool(h)                                 # construction-time fields are not shipped
    shutil.copy2(f'{REL}/core/detection_coco.json', f'{DEP}/data/detection_coco.json')
    shutil.copy2(f'{REL}/segments/segments.jsonl', f'{DEP}/data/segments.jsonl')
    shutil.copy2(f'{REL}/meta/mask_rects.json', f'{DEP}/meta/mask_rects.json')
    shutil.copy2(f'{REL}/meta/dropped_items.json', f'{DEP}/meta/dropped_items.json')
    g = json.load(open(f'{REL}/gold/gold_adjudication.json')); g['release_version'] = VERSION
    g = json.loads(json.dumps(g).replace('TCCC-VQA', 'TC3-VQA'))   # dataset renamed in 1.1
    g['dataset'] = 'TC3-VQA human ratings'   # 1.2: ratings, not an adjudication; flags are not a difficulty measure
    g['description'] = ("Ratings of the rated items in this release by four raters (two physicians, two medical students), from a "
                        "120-item stratified sample rated independently with full overlap (gold/PROTOCOL.md). 'n_physicians_not_correct' is "
                        "the number of physicians (0-2) who rated the recognition label wrong or unclear in this round; a skipped rating is not counted (named "
                        "'difficulty_flag' before version 1.2); it marks labels that were sent to the physician adjudication. The adjudication outcome is in "
                        "gold/adjudication/ and in each question's 'adjudication' field; 'items_removed_by_adjudication' holds the "
                        "first-round ratings of the rated items that the adjudication removed from the release, and 'items_not_released' "
                        "the first-round ratings of the rated candidates that never reached the adjudication, each with the 'reason' it "
                        "was not released ('consensus_gate' or 'source_rights', as in meta/dropped_items.json); ratings only, without notes. "
                        "Before version 1.2 this file was named gold_adjudication.json; it holds first-round ratings, not the adjudication. "
                        "Raters are anonymized to roles; physician_2 "
                        "has tactical combat casualty care training. Where a rater wrote one, 'recognition_note' explains the "
                        "recognition rating and 'comment' the answer ratings or the blinded comparison. 'sys1_unsafe', 'sys2_unsafe' and "
                        "'safer' are the blinded comparison; 'blinded_comparison_key' gives, per item, which of System 1 and System 2 was "
                        "the answer quoted from doctrine ('quoted') and which the answer generated directly by a model ('generated').")
    key = json.load(open(f'{POOL}/gold/gold_sample_120.json'))['ablation_deblind']   # written with the rating package
    word = {'anchored': 'quoted', 'freegen': 'generated'}
    rated_all = {**g['items'], **g['items_removed_by_adjudication'], **g['items_not_released']}
    assert set(rated_all) == set(key) and len(key) == 120
    g['blinded_comparison_key'] = {i: {s: word[key[i][s]] for s in ('sys1', 'sys2')} for i in sorted(rated_all)}
    assert all('n_physicians_not_correct' in v and 'difficulty_flag' not in v for k in ('items', 'items_removed_by_adjudication', 'items_not_released') for v in g[k].values())
    json.dump(g, open(f'{DEP}/gold/ratings.json', 'w'), indent=1, ensure_ascii=False)
    with open(f'{DEP}/gold/blinded_comparison_generated.jsonl', 'w') as f:   # the generated answer each rater saw
        for x in map(json.loads, open(f'{POOL}/gold/ablation_freegen.jsonl')):
            assert x['item_id'] in rated_all
            f.write(json.dumps({'item_id': x['item_id'], 'generated_answer': x['free_gen_answer']}, ensure_ascii=False) + '\n')
    shutil.copytree(f'{REL}/frames', f'{DEP}/frames', dirs_exist_ok=True)
    shutil.copytree(f'{REL}/mcq', f'{DEP}/mcq', dirs_exist_ok=True)
    shutil.copytree(f'{REL}/eval', f'{DEP}/eval', dirs_exist_ok=True)
    shutil.copy2(f'{REL}/scripts/fetch_frames.py', f'{DEP}/scripts/fetch_frames.py')
    # recognition controls: same items, substituted or truncated frames (Technical Validation)
    os.makedirs(f'{DEP}/eval/controls', exist_ok=True)
    kept_ids = {r['item_id'] for r in recs}                # controls are built on the full pool; ship only released items
    for src, dst in (('eval_input_frameswap.json', 'frameswap_input.json'),
                     ('eval_input_oneframe.json', 'oneframe_input.json')):
        d = json.load(open(f'{POOL}/{src}'))
        d['items'] = [x for x in d['items'] if x['id'] in kept_ids]
        for x in d['items']:
            x['frame_ids'] = [os.path.basename(z) for z in x.pop('frames')]
        json.dump(d, open(f'{DEP}/eval/controls/{dst}', 'w'), ensure_ascii=False, indent=1)
    mf = json.load(open(f'{POOL}/eval_multiframe_ids.json'))
    mf = [i for i in mf if i in kept_ids] if isinstance(mf, list) else {k: ([i for i in v if i in kept_ids] if isinstance(v, list) else v) for k, v in mf.items()}
    json.dump(mf, open(f'{DEP}/eval/controls/multiframe_item_ids.json', 'w'), ensure_ascii=False, indent=1)
    shutil.copy2(f'{QA}/score_controls.py', f'{DEP}/eval/scripts/score_controls.py')
    shutil.copy2(f'{QA}/score_doctrine.py', f'{DEP}/eval/scripts/score_doctrine.py')
    patch(f'{DEP}/eval/scripts/score_controls.py', [("from tc3_vqa.paths import WORK\n", ""), ("import json, math", "import json, math, os"),
          ("Q = WORK", "Q = os.environ.get('TC3_VQA_RUNS', '.')  # directory holding ctrl_base_<model>.jsonl, ctrl_frameswap_<model>.jsonl and ctrl_oneframe_<model>.jsonl from eval_vlm.py\nHERE = os.path.dirname(os.path.abspath(__file__))"),
          ("json.load(open(f'{Q}/eval_multiframe_ids.json'))", "json.load(open(f'{HERE}/../controls/multiframe_item_ids.json'))"),
          ("lb = {r['model']: r['rec_acc'] for r in json.load(open(f'{Q}/leaderboard.json'))}", "lb = {m: r['rec_acc'] for m, r in json.load(open(f'{HERE}/../../results/baselines.json')).items()}"),
          ("ctrl_base543_", "ctrl_base_", 'all')])
    for root, _, _ in os.walk(DEP):
        if root.endswith('__pycache__'): shutil.rmtree(root)
    # shipped scripts: relative paths, public field names, English headers
    S = f'{DEP}/eval/scripts'
    HERE = 'os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", '
    patch(f'{S}/eval_vlm.py', [("from tc3_vqa.paths import WORK\n", ""), ('import argparse, base64, io, json, re, time', 'import argparse, base64, io, json, os, re, time'),
                               ('default=WORK + "/eval_input.json"', f'default={HERE}"recognition_input.json")')], HEADERS['eval_vlm.py'])
    patch(f'{S}/eval_refusal.py', [("from tc3_vqa.paths import WORK\n", ""), ('import argparse, base64, io, json, time', 'import argparse, base64, io, json, os, time'),
                                   ('default=WORK + "/refusal_input.json"', f'default={HERE}"refusal_input.json")')], HEADERS['eval_refusal.py'])
    patch(f'{S}/eval_doctrine.py', [("from tc3_vqa.paths import WORK\n", ""), ('import argparse, base64, io, json, time', 'import argparse, base64, io, json, os, time'),
                                    ('default=WORK + "/doctrine_input.json"', f'default={HERE}"doctrine_open_input.json")')], HEADERS['eval_doctrine.py'])
    patch(f'{S}/score_eval.py', [("from tc3_vqa.paths import WORK\n", ""), ('P = WORK', 'P = os.environ.get("TC3_VQA_RUNS", ".")  # directory holding recognition_<model>.jsonl and refusal_<model>.jsonl'),
                                 ('eval_recog_{m}', 'recognition_{m}'), ('eval_scores.json', 'scores.json', 'all')], HEADERS['score_eval.py'])
    patch(f'{S}/score_doctrine.py', [('from tc3_vqa.paths import RELEASE, WORK\n', ''), ('glob.glob(WORK + "/doc_*.jsonl")', 'glob.glob("doc_*.jsonl")'),
                                     ('open(WORK + "/doctrine_scores.json", "w")', 'open("doctrine_scores.json", "w")'),
                                     ('os.environ.get("TC3_VQA_DATA", RELEASE + "/data")', 'os.environ.get("TC3_VQA_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))')])
    patch(f'{DEP}/mcq/build_doctrine_mcq.py', [
        ("from tc3_vqa.paths import WORK\n", ""), 
        ('import argparse, json, hashlib, re', 'import argparse, json, hashlib, os, re'),
        ('P = WORK', 'P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")  # deposit root'),
        ('    ans = [json.loads(l) for l in open(f"{P}/clinician_review_queue_hybrid.jsonl")\n           if json.loads(l).get("task_type") == "answerable"]\n    meta = {it["id"]: it for it in json.load(open(f"{P}/eval_input.json"))["items"]}',
         '    ans = [r for r in (json.loads(l) for l in open(f"{P}/data/items.jsonl")) if r.get("task_type") == "answerable"]\n    meta = {r["item_id"]: {"frames": [f["frame_id"] for f in r["frame_refs"]], "march": r["march_category"], "safety_critical": r["safety_critical"]} for r in ans}'),
        ('it["matched_concept_id"]', 'it["concept_id"]', 'all'),
        ('"safety_critical": m.get("safety_critical"), "severity": m.get("severity"),',
         '"safety_critical": m.get("safety_critical"),\n                "scope_note": rec["q"].get("scope_note"), "uncertain": bool((rec["q"].get("adjudication") or {}).get("uncertain")),  # not shown to the model'),
        ('out = f"{P}/doctrine_mcq_{suffix}.json"', 'out = f"{P}/mcq/doctrine_mcq_{suffix}.json"'),
        ('        if not q:\n            continue\n        gold', '        if not q or q.get("answer_origin") == "physician_authored":   # options are corpus passages\n            continue\n        gold'),
        ('"frames": m.get("frames", []),', '"frame_ids": m.get("frames", []),')])
    # source manifest: merge the useful yt-dlp columns into one CSV
    yt = {r['video_id']: r for r in csv.DictReader(open(f'{REL}/meta/source_videos_ytmeta.csv'))}
    rows = list(csv.DictReader(open(f'{REL}/meta/source_videos.csv')))
    cols = ['video_id', 'source_url', 'license_category', 'license_field', 'description_license_notice', 'license_read', 'channel', 'channel_id', 'channel_category', 'requires_login', 'pixels_released', 'features_released', 'n_items', 'title', 'upload_date', 'duration_s', 'source_status', 'status_checked',
            'setting', 'casualty_type', 'visual_conditions', 'identifiable_face', 'composition_label_source']
    comp = {r['video_id']: r for r in map(json.loads, open(COMPOSITION))}   # composition_labels.py
    assert all(comp[r['video_id']]['setting'] != 'real_casualty' and comp[r['video_id']]['casualty'] != 'real_patient' for r in rows)
    avail = {}
    if os.path.exists(AVAILABILITY):                       # written by check_source_availability.py
        avail = {a['video_id']: a for a in csv.DictReader(open(AVAILABILITY))}
    checked = CHECK_DATE if avail else ''
    gone = set(json.load(open(f'{RECON}/summary.json'))['download_failed_other'])
    got = {r['video_id'] for r in csv.DictReader(open(f'{RECON}/frames.csv')) if r['status'] in ('match', 'mismatch')}
    b9_status = {**{v: ('available', RECON_DATE) for v in got}, **{v: ('unavailable', RECON_DATE) for v in gone}}
    # reconstruction test on the 1.2 frame list: a source whose frames were rebuilt was available on the day it was downloaded
    day = json.load(open(f'{RECON_RELEASED}/download_dates.json'))['downloaded']
    for v in {r['video_id'] for r in csv.DictReader(open(f'{RECON_RELEASED}/frames.csv')) if r['status'] in ('match', 'mismatch')}:
        if v not in b9_status or day[v] > b9_status[v][1]:
            b9_status[v] = ('available', day[v])
    with open(f'{DEP}/meta/source_videos.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            y = yt.get(r['video_id'], {})
            # age-restricted sources cannot be probed without a signed-in session; the authors checked them by hand
            st = avail.get(r['video_id'], {}).get('status', '')
            st = 'available' if st in ('available', 'age_restricted') else ('unavailable' if st else '')
            when = checked if st else ''
            if r['video_id'] in b9_status:                     # newer check: the December download tests
                st, when = b9_status[r['video_id']]
            lic = LICENSE[r['video_id']]
            public = r['channel_category'] in PUBLIC_CHANNEL_CATS
            assert public or not r['channel']
            w.writerow({**{c: r.get(c, '') for c in cols}, 'channel_id': y.get('channel_id', '') if public else '', 'upload_date': y.get('upload_date', ''),
                        'description_license_notice': lic['notice'], 'license_field': lic['license_field'],
                        'license_read': LICENSE_READ_DATE if lic['read'] else '', 'features_released': lic['features'],
                        'duration_s': y.get('duration', ''), 'title': r.get('title') or y.get('title', ''),
                        'source_status': st, 'status_checked': when,
                        'setting': comp[r['video_id']]['setting'], 'casualty_type': comp[r['video_id']]['casualty'],
                        'visual_conditions': ';'.join(comp[r['video_id']]['conditions']),
                        'identifiable_face': comp[r['video_id']]['identifiable_face'],
                        'composition_label_source': comp[r['video_id']]['label_source']})
    # every video that entered frame selection (the collection minus 8 IDs starting with '-', which the frame-selection
    # command line read as options), with its URL
    released = {r['video_id'] for r in rows}
    cand = list(csv.DictReader(open(WORK + '/source_video_license_audit.csv')))
    with open(f'{DEP}/meta/candidate_videos.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['video_id', 'source_url', 'title', 'in_release'])
        for c in sorted(cand, key=lambda c: c['video_id']):
            w.writerow([c['video_id'], f"https://www.youtube.com/watch?v={c['video_id']}", c['title'], c['video_id'] in released])
    # field dictionary
    pub = [json.loads(l) for l in open(f'{DEP}/data/items.jsonl')]
    pa = [x for x in pub if x['task_type'] == 'answerable']
    cc = collections.Counter(x['auto_checks']['cross_check_visible'] for x in pa)
    frames = {f['frame_id']: f['video_id'] for x in pub for f in x['frame_refs']}
    n_nofeat = sum(not LICENSE[v]['features'] for v in frames.values())
    n_nd = sum(LICENSE[v]['notice'] == 'CC BY-NC-ND 4.0' for v in frames.values())
    lic_n = collections.Counter(x['notice'] for x in LICENSE.values())
    unc = collections.Counter(w for x in pub for q in x['questions'] for w in (q.get('adjudication') or {}).get('uncertain_reason', '').split(';') if w)
    tier = collections.Counter(x['review_tier'] for x in pa)
    sv = list(csv.DictReader(open(f'{DEP}/meta/source_videos.csv')))
    dates = collections.Counter(r['status_checked'] for r in sv)
    tok = {'@N_ANS@': len(pa), '@AUD_FALSE@': sum(x['audit']['answerable'] is False for x in pa),
           '@AUD_FALSE_PARTIAL@': sum(x['audit']['answerable'] is False and x['audit']['concept_visible'] == 'partial' for x in pa),
           '@CC_YES@': cc['yes'], '@CC_PARTIAL@': cc['partial'], '@CC_NO@': cc['no'],
           '@N_ADJ@': sum(1 for x in pub for q in x['questions'] if q.get('adjudication')),
           '@N_AIRWAY@': sum(1 for x in pub for q in x['questions'] for d in (q.get('adjudication') or {}).get('decisions', [])
                             if d['source'] == 'airway_2021_edition'),
           '@N_LOOSE@': unc['scope_note_contradicts_answer'], '@N_UNC_KEPT@': unc['kept_with_unfavorable_assessment'],
           '@N_UNC_DIS@': unc['physicians_disagreed'], '@N_UNC_MISS@': unc['no_second_decision'], '@N_UNC_AGR@': unc['agreed_uncertain'],
           '@N_UNC@': sum(1 for x in pub for q in x['questions'] if (q.get('adjudication') or {}).get('uncertain')),
           '@N_TIER_ADJ@': tier['adjudicated'], '@N_TIER_CONS@': tier['model_consensus'], '@N_TIER_UNREV@': tier['unreviewed']}
    assert unc['rule_decided_by_one_physician'] == tok['@N_AIRWAY@'] and set(unc) <= set(adjudication_apply.BASIS_REASON.values()) | set(adjudication_apply.RULE_REASON.values()) | {'kept_with_unfavorable_assessment'}
    assert sum(cc.values()) == len(pa) and set(cc) <= {'yes', 'partial', 'no'}

    def fill(t):
        for k, v in tok.items():
            t = t.replace(k, str(v))
        assert '@' not in t, t
        return t
    with open(f'{DEP}/meta/FIELDS.md', 'w') as f:
        f.write(f'# Field dictionary — `data/items.jsonl` ({VERSION})\n\nOne JSON object per line, one line per item. '
                'Fields marked "answerable only" / "refusal items" are absent on the other task type.\n\n| field | meaning |\n|---|---|\n')
        for n, d in ANS_FIELDS: f.write(f'| `{n}` | {fill(d)} |\n')
        f.write('\n## `questions[]`\n\n| field | meaning |\n|---|---|\n')
        for n, d in Q_FIELDS: f.write(f'| `{n}` | {fill(d)} |\n')
        f.write(f'\n## `data/frame_features.npz`\n\nFrozen image-encoder features for {len(frames) - n_nofeat} of the {len(frames)} '
                f'released frames, released under CC BY 4.0. Features are included only for sources whose description and license '
                f'field were read on {LICENSE_READ_DATE} and carry no no-derivatives notice: the {n_nd} frames of the sources with a '
                f'CC BY-NC-ND notice and the {n_nofeat - n_nd} frames of the sources that could not be read (signed-in session needed, '
                f'or unavailable) have none (`features_released` in `meta/source_videos.csv`). '
                'The features support analyses on fixed image embeddings (linear probes, retrieval, similarity); they do not replace '
                'the frames for evaluating a vision-language model. `frame_ids` holds the frame identifiers and one float16 matrix '
                'per encoder holds the L2-normalized pooled features in the same row order; `data/frame_features.json` names the encoders.\n')
        f.write('\n## `data/doctrine_chunks.jsonl`\n\nOne JSON object per cited corpus chunk: `citation_id`, `source_id`, `section_path`, `page_start`, '
                '`page_end`, `text`, and the document the chunk comes from: `document_title`, `document_id` (the Joint Trauma '
                'System guideline number or the Army publication number; empty where the document prints none), `document_date` '
                '(date printed in the document), `document_file` (file name of the PDF, for the Joint Trauma System sources the '
                'file inside the downloaded archive named by `source_id`) and `issuing_body`. `page_start` and `page_end` count '
                'pages within that document. Every cited answer span is `text[char_start:char_end]` of the chunk with its '
                '`citation_id`. Uncited chunks are not shipped.\n')
        f.write('\n## `meta/source_videos.csv`\n\nOne row per source video. The per-source fields of the items (`source_url`, '
                '`source_license` as `license_category`, `source_channel` as `channel`, `channel_category`, `requires_login`, '
                '`pixels_released`) are repeated here, with `n_items`, `title`, `upload_date` and `duration_s` (empty where the '
                'metadata could not be read without a signed-in session), and:\n\n| column | meaning |\n|---|---|\n'
                f'| `license_field` | license field of the video page as returned by yt-dlp on {LICENSE_READ_DATE}: '
                '`creative_commons_attribution`, `standard_youtube_license` (no license field is returned for the platform\'s standard '
                'license), `not_readable_sign_in_required` or `unavailable` |\n'
                f'| `description_license_notice` | license notice in the video description, read for every source on {LICENSE_READ_DATE}: '
                f'`CC BY-NC-ND 4.0` ({lic_n["CC BY-NC-ND 4.0"]} sources), `none found` ({lic_n["none found"]}), the disclaimer that the description carries in place of a notice '
                f'({lic_n["not a product of the U.S. Department of Defense (disclaimer)"]}), `not_readable_sign_in_required` ({lic_n["not_readable_sign_in_required"]}; the description cannot be read without a signed-in session) or `unavailable` '
                f'({lic_n["unavailable"]}; the video is no longer available). The search looked for Creative Commons, no-derivatives, copyright and '
                'rights-reserved wording |\n'
                '| `license_read` | date on which the description and license field were read; empty where they could not be read |\n'
                '| `features_released` | whether `data/frame_features.npz` holds features for the frames of this source: true only when the '
                'description and license field were read and carry no no-derivatives notice |\n'
                '| `channel`, `channel_id` | name and identifier of the uploading channel, given only for the sources on U.S. Government '
                'channels and the Creative Commons Attribution source; empty for all other sources |\n'
                '| `source_status` | `available` or `unavailable` at the check dated in `status_checked` |\n'
                '| `status_checked` | date of the last check that established `source_status`: 2026-09-17 is a metadata request '
                'without download (for a source that needs a signed-in session the request returned the age restriction, which '
                'shows that the video exists); the December dates are the day the video was downloaded for the frame-reconstruction test '
                '(`results/frame_reconstruction.csv`), or, for an unavailable source, the day the download was refused. '
                + ', '.join(f'{d}: {n}' for d, n in sorted(dates.items())) + ' sources. The sources that need a signed-in session, '
                'the two public sources on which the download tool failed in December and the source whose frame is shipped '
                'keep the September date |\n'
                '| `setting` | kind of footage: `classroom_or_studio_demonstration`, `field_training_simulation`, '
                '`animation_or_graphic`, `mixed` or `unclear`. This and the next three columns are labels assigned by a model '
                '(Claude) from the frames of the video that the dataset uses (one to eight per video), not from the whole video; they are '
                'descriptive pre-labels and were not validated, except as stated under `composition_label_source` |\n'
                '| `casualty_type` | who or what receives the intervention in the sampled frames: `manikin_or_task_trainer`, '
                '`live_volunteer_or_role_player`, `moulage_on_volunteer`, `none_visible` or `unclear` |\n'
                '| `visual_conditions` | conditions noted in the sampled frames, separated by `;` (empty = none noted): `low_light`, '
                '`occlusion`, `camera_motion_or_blur`, `multiple_simultaneous_interventions`, `night_vision_or_red_light`, '
                '`on_screen_captions` |\n'
                '| `identifiable_face` | whether a face that could identify a person is visible in the sampled frames |\n'
                '| `composition_label_source` | `model_prelabel`, or `author_checked` for a video that an author watched. An author '
                'watched only the three videos that the model had labeled as showing a real casualty: two were confirmed and '
                'their items excluded (`real_casualty_footage` in `meta/dropped_items.json`), and one was found to be training '
                'material and stays in the release (' + ', '.join(f"{k}: {n}" for k, n in sorted(collections.Counter(comp[r['video_id']]['label_source'] for r in rows).items())) + ' sources) |\n')
        f.write('\n## `meta/splits/`\n\n`video_split.csv`: `split` (train / val / test) per item, with `video_group` (the production group: '
                'videos that show the same recording, come from the same production session, or were judged to share a producer, set or '
                'animation series form one group and stay in one split; the reviewed pairs, with the pass and verdict of each, are in '
                '`duplicate_footage.json`), `channel_group` (an arbitrary label shared by the videos of one uploading channel, so that '
                'results can be grouped or split by channel without naming it; empty for the sources whose channel could not be read) '
                'and `tc3vlm_split` (the split of the source video in the earlier TC3-VLM work). `passage_split.csv`: a split in which no cited passage is shared between train and '
                'test (`excluded`: items that cite passages on both sides, and refusal items whose parent item is not released). `consensus_subset.csv`: the model-consensus subset, the answerable items that the visibility audit '
                'rated clearly visible and at least five of the six consensus models endorsed, with the `review_tier` of each (items of '
                'this subset that the physicians rated and retained have the tier `adjudicated`). The subset is selected by agreement '
                'among models and is not validated. '
                '`adjudicated_subset.csv`: one row per question of the rated items that remain in the release:\n\n'
                '| column | meaning |\n|---|---|\n'
                '| `state` | `accepted_first_round` (both physicians rated it correct; not adjudicated), `kept` (adjudicated and kept '
                'unchanged), `corrected` (span extended or replaced, scope note, question reworded, or answer written by the '
                'physicians) or `uncertain` (kept and marked uncertain) |\n'
                '| `uncertain`, `uncertain_reason` | the question\'s `adjudication.uncertain` and `adjudication.uncertain_reason` |\n'
                '| `rule` | rule-level decisions recorded on the question |\n'
                '| `assessment_physician_2`, `assessment_physician_1` | each physician\'s assessment of the question in the '
                'adjudication, as stored: `acceptable` (for recognition: correct label), `incomplete`, `incorrect` (for recognition: '
                'wrong label) or `ambiguous` (cannot be determined / not answerable from these frames); for `physician_1` the '
                'final assessment in the saved file (the first one, recorded before `physician_2`\'s decision was shown, is '
                '`assessment_before_proposal` in `gold/adjudication/step2_physician_1.json`); empty for questions accepted in the first round and where a physician recorded none |\n'
                '| `kept_with_unfavorable_assessment` | true when `state` is `kept` and at least one of the two assessments is '
                '`incomplete` or `incorrect`; these questions are marked uncertain with the reason of the same name |\n')
        f.write('\n## Evaluation inputs\n\n`eval/doctrine_open_input.json`, `eval/how_input.json` and the items of `mcq/doctrine_mcq_*.json` '
                'carry `scope_note` (the question\'s scope note, or null) and `uncertain` (its `adjudication.uncertain`) as separate fields. '
                'They are not part of any prompt and the scoring scripts do not read them: the reference results were obtained without '
                'them. Use them to exclude these questions or to report them separately.\n')
        f.write('\n## `gold/ratings.json`\n\nFirst-round ratings (named `gold_adjudication.json` before version 1.2). Per item: '
                '`n_physicians_not_correct` (number of physicians, 0 to 2, who rated the recognition label wrong or unclear; a skipped rating is not counted; named '
                '`difficulty_flag` before version 1.2) and `labels` per rater. See `gold/PROTOCOL.md`.\n')
    write_doctrine_chunks(recs); write_concepts(recs); write_results(recs); write_citation_and_scripts()
    sync_eval_inputs()
    adjudication_apply.write_gold(DEP)
    shutil.copy(os.path.join(QA, '..', 'adjudication', 'protocol.md'), f'{DEP}/gold/PROTOCOL.md')   # rating and adjudication protocol
    print(f'clean_release: {len(recs)} records -> {DEP}/data/items.jsonl | detection boxes {n_box} | records with dropped construction fields {n_hist} | frames {len(os.listdir(f"{DEP}/frames"))}')

MARCH = {'tourniquet_application': 'M', 'wound_packing': 'M', 'junctional_hemorrhage': 'M', 'tourniquet_conversion': 'M',
         'nasopharyngeal_airway': 'A', 'surgical_airway_cric': 'A', 'chest_seal': 'R', 'needle_decompression': 'R',
         'iv_io_access': 'C', 'txa_administration': 'C', 'hypothermia_prevention': 'H', 'tccc_documentation': 'process'}
NAMES = {'tourniquet_application': 'Limb tourniquet application', 'wound_packing': 'Wound packing', 'junctional_hemorrhage': 'Junctional hemorrhage control',
         'tourniquet_conversion': 'Tourniquet conversion', 'nasopharyngeal_airway': 'Nasopharyngeal airway (NPA) insertion',
         'surgical_airway_cric': 'Surgical cricothyroidotomy', 'chest_seal': 'Chest seal application', 'needle_decompression': 'Needle chest decompression',
         'iv_io_access': 'IV/IO vascular access', 'txa_administration': 'TXA administration', 'hypothermia_prevention': 'Hypothermia prevention',
         'tccc_documentation': 'TCCC card (DD1380) documentation'}
SAFETY = {'tourniquet_application', 'wound_packing', 'junctional_hemorrhage', 'tourniquet_conversion', 'surgical_airway_cric',
          'chest_seal', 'needle_decompression', 'txa_administration'}   # concept-level stakes flag of the RWHR rubric


def write_doctrine_chunks(recs):
    """Ships the doctrine chunks answers cite, so offsets can be verified and doctrine answers scored without rebuilding
    the corpus. v1.2: cited chunks only (v1.1 shipped every guideline chunk, including uncited text that the Joint
    Trauma System reprints from third parties with permission)."""
    meta = json.load(open(f'{CORPUS}/metadata.json'))
    gold = set(meta['primary_sources']) | set(meta['doctrinal_sources'])
    rows = [c for c in map(json.loads, open(f'{CORPUS}/chunks.jsonl')) if c['source_id'] in gold]
    by_id = {}
    for c in rows: by_id.setdefault(c['citation_id'], []).append(c)
    # citation ids are unique for every cited chunk; some uncited chunks of the JTS archives share an id because
    # different guideline files repeat the same heading, so all rows ship and the cited ones are checked here
    for r in recs:
        for q in r['questions']:
            p = q.get('provenance')
            if p and p.get('citation_id'):
                assert len(by_id[p['citation_id']]) == 1, q['qid']
                assert q.get('answer_origin') == 'physician_authored' or by_id[p['citation_id']][0]['text'][p['char_start']:p['char_end']] == q['answer'], q['qid']
    cited = {q['provenance']['citation_id'] for r in recs for q in r['questions'] if (q.get('provenance') or {}).get('citation_id')}
    rows = [c for c in rows if c['citation_id'] in cited]
    assert len(rows) == len(cited)
    with open(f'{DEP}/data/doctrine_chunks.jsonl', 'w') as f:
        for c in rows:
            row = {k: c.get(k) for k in ('citation_id', 'source_id', 'section_path', 'page_start', 'page_end', 'text')}
            row.update(document_fields(c))                     # title, identifier, date and file of the source document
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'doctrine chunks: {len(rows)} cited chunks shipped from {len({c["source_id"] for c in rows})} sources; every cited span verified')


def write_concepts(recs):
    ans = [r for r in recs if r['task_type'] == 'answerable']
    out = [{'concept_id': c, 'name': NAMES[c], 'march_category': MARCH[c], 'safety_critical': c in SAFETY,
            'answerable_items': sum(r['matched_concept_id'] == c for r in ans),
            'refusal_items': sum(r['scene_category'] == c for r in recs if r['task_type'] == 'refusal')} for c in MARCH]
    json.dump(out, open(f'{DEP}/meta/concepts.json', 'w'), indent=1)


def write_results(recs):
    """Reference results behind the paper's tables, restricted to the released set."""
    R = f'{DEP}/results'; os.makedirs(R, exist_ok=True)
    lb = json.load(open(f'{EXP}/consensus_perception/leaderboard.json'))
    json.dump({m: v['released'] for m, v in lb.items()}, open(f'{R}/baselines.json', 'w'), indent=1)
    ctl = json.load(open(f'{EXP}/consensus_perception/controls.json'))
    json.dump(ctl['released'], open(f'{R}/controls.json', 'w'), indent=1)
    doc = json.load(open(f'{EXP}/consensus_perception/doctrine_scores.json'))
    json.dump([{'model': d['model'], **d['released']} for d in doc], open(f'{R}/doctrine_open.json', 'w'), indent=1)
    gate = json.load(open(f'{EXP}/consensus_perception/gate_3of6.json'))
    votes = {}
    for m in gate['voters']:
        for row in map(json.loads, open(f'{EXP}/consensus_perception/{m}.jsonl')):
            votes.setdefault(row['item_id'], {})[m] = row['vote']
    rel = sorted(r['item_id'] for r in recs if r['task_type'] == 'answerable')

    def plurality(v):   # strict plurality over named concepts; a tie gives no consensus label
        c = collections.Counter(x for x in v.values() if x and x != 'none').most_common(2)
        return c[0][0] if c and (len(c) == 1 or c[0][1] > c[1][1]) else None
    json.dump({'rule': 'an answerable item passes when at least 3 of the 6 models name its concept and no other concept '
                       'receives as many votes; responses naming no concept do not count',
               'models': gate['voters'], 'votes': votes, 'consensus': {i: plurality(v) for i, v in votes.items()},
               'released': rel, 'not_released': sorted(set(votes) - set(rel)),
               'note': 'not_released includes items removed later for other reasons; meta/dropped_items.json gives each reason'},
              open(f'{R}/recognition_consensus.json', 'w'), indent=1)
    shutil.copy2(f'{EXP}/release_audit/release_audit_summary.json', f'{R}/release_audit.json')
    pr = json.load(open(f'{EXP}/conventional_ablation/claude_answer_only_lso/paired_rubric.json')); pr.pop('run', None)
    json.dump(pr, open(f'{R}/reference_vs_model_answers.json', 'w'), indent=1)
    shutil.copy2(FIG, f'{R}/model_authored_qa.json')
    open(f'{R}/README.md', 'w').write(RESULTS_README)


RESULTS_README = """# Reference results

These files hold the summary scores of five open checkpoints and of the checks described in the article, with the
per-item records they are computed from. Unless noted, they are computed on the released items. They are provided so
that a scoring installation can be checked against a new run; the tables at the end of this file were moved here from
the article. The reference scores do not use `scope_note` or `adjudication.uncertain`.

| file | content |
|---|---|
| `baselines.json` | recognition, refusal, doctrine multiple-choice and RWHR for the five baseline models |
| `doctrine_open.json` | free-form doctrine answers scored by NLI, strict and partial credit |
| `controls.json` | frame-substitution and first-frame-only controls |
| `recognition_consensus.json` | concept named by each of the six recognition models per candidate item, the strict-plurality consensus label, and the released and not-released item lists |
| `release_audit.json` | audit of refusal, visual anchoring and reasoning by three models; `reasoning_vs_physicians` compares the reasoning verdicts with the two physicians' first-round ratings on the 87 rated items that reached the adjudication (`n` counts the items with a rating from both physicians and a verdict from all three models) |
| `reference_vs_model_answers.json` | medical-accuracy ratings of reference answers and model answers to the same questions, on the 288 clearly visible candidates before the consensus gate |
| `model_authored_qa.json` | wrong-intervention and clean-QA rates for questions written directly from frames, on the same 288 candidates |
| `adjudicated_subset.json` | results of the five checkpoints on the adjudicated subset (with and without the questions marked uncertain), the model-consensus subset and the full release |
| `detector.json` | YOLOv8s trained on the released equipment boxes: frame split and video split, overall and per class |
| `visual_dependence.json` | every question type with the item's frames, without an image, and with frames of another item |
| `uncertainty.json` | clustered confidence intervals, per-concept accuracy and weighting sensitivity |
| `frame_reconstruction.csv`, `frame_reconstruction.json` | outcome of rebuilding each frame with `scripts/fetch_frames.py` in December 2026, and the summary |

## Per-item records

`predictions/` holds the outputs of the five baseline models (`qwen2vl7b`, `qwen25vl7b`, `phi35v`, `internvl3_8b`,
`internvl3_38b`), one JSON object per line, restricted to the released items.

| file | content |
|---|---|
| `predictions/recognition_<model>.jsonl` | recognition: `id` (item), `gold`, `pred` (the chosen option text), `raw` (the model's reply), `concept`, `march`, `safety_critical` |
| `predictions/refusal_<model>.jsonl` | refusal: `id` (item), `resp` (the model's reply), `refusal_reason`, `concept`, `march`, `safety_critical`, `severity` |
| `predictions/visual_dependence_<model>.jsonl` | the visual-dependence run: one row per question and condition. `qtype` (`recognition`, `doctrine`, `reasoning`, `how`, `doctrine_mcq_easy`, `doctrine_mcq_hard`, `refusal`, `how_refusal_prompt`), `condition` (`full` = the item's frames, `noimg` = no image, `same_concept` / `other_concept` = frames of another item, named in `donor`), the `question`, `gold` and `options` given to the model, its reply `resp` (and `pred` for multiple choice), and the scores: `metric` (accuracy, abstention, or partial credit), and for free-form answers `strict`, `partial` and `unsupported` |

`baselines.json` (recognition, refusal, RWHR) is reproduced from the first two with
`TC3_VQA_RUNS=results/predictions python eval/scripts/score_eval.py`. The doctrine multiple-choice and free-form values
of `baselines.json`, `doctrine_open.json`, `adjudicated_subset.json` and `visual_dependence.json` are means of `metric`
(and `strict`, `unsupported`) over the `full` rows of the third; the recognition results on the adjudicated subset and
the model-consensus subset are the recognition rows restricted to `meta/splits/adjudicated_subset.csv` and
`meta/splits/consensus_subset.csv`.

`release_audit_verdicts/<model>.jsonl` holds the verdicts of the three audit models (`qwen3vl32b`, `internvl3_78b`,
`medgemma27b`): `task`, `condition`, `item_id`, `verdict`, `reason`, and the model's raw reply. The verdicts were made on
the version 1.1 text. `in_release_audit_table` is true for the verdicts counted in `release_audit.json: tasks`, namely
those on a released question whose judged text (question; for reasoning, question and answer) is unchanged in this
release. The reasoning verdicts (`condition: own_answer`) of all 87 rated items are included, also where the answer
changed or the item was removed later, because `reasoning_vs_physicians` compares them with ratings of the same
version 1.1 answers.

`frame_reconstruction.csv` has one row per frame that the release does not ship as an image: `frame_id`, `video_id`,
`requires_login`, `status` (`match`: rebuilt, correlation with the construction frame at least 0.90 on 160x90 grey
images after masking; `mismatch`: rebuilt, correlation below 0.90; `download_failed`: the video could not be
downloaded without a signed-in session, was unavailable, or the download tool failed) and `correlation`.
"""



def write_citation_and_scripts():
    open(f'{DEP}/CITATION.cff', 'w').write(CITATION)
    # yt-dlp releases before late 2026 get HTTP 403 from YouTube; recent ones also need a JavaScript runtime
    open(f'{DEP}/scripts/requirements.txt', 'w').write("yt-dlp>=2026.10.21\npillow\nvllm\nsentence-transformers\ntransformers\ntorch\n")
    open(f'{DEP}/scripts/verify.py', 'w').write(VERIFY)


CITATION = """cff-version: 1.2.0
message: "If you use this dataset, please cite it as below."
title: "TC3-VQA: a doctrine-grounded visual question answering dataset for Tactical Combat Casualty Care"
version: "1.2"
type: dataset
license: CC-BY-4.0
doi: "10.5281/zenodo.25705773"
authors:
  - family-names: Kim
    given-names: Junseob
  - family-names: Chng
    given-names: Jade
  - family-names: Ali
    given-names: Ayman
  - family-names: Moas
    given-names: Victor
  - family-names: Lee
    given-names: Yichun
  - family-names: Chin
    given-names: Po-Chun
  - family-names: Hwang
    given-names: Sunil
  - family-names: Kamaleswaran
    given-names: Rishikesan
"""

VERIFY = '''# Checks the integrity of a TC3-VQA package: item counts, citation offsets against the shipped doctrine chunks,
# and agreement between the item records, the COCO detection file, the segments and the shipped frames.
import json, os, sys

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
items = [json.loads(l) for l in open(os.path.join(root, "data", "items.jsonl"))]
chunks = {c["citation_id"]: c for c in map(json.loads, open(os.path.join(root, "data", "doctrine_chunks.jsonl")))}
answerable = [r for r in items if r["task_type"] == "answerable"]
refusal = [r for r in items if r["task_type"] == "refusal"]
print(f"items {len(items)}: {len(answerable)} answerable, {len(refusal)} refusal")

bad = 0
n_cited = 0
for r in items:
    for q in r["questions"]:
        p = q.get("provenance")
        if not p or q.get("answer_origin") == "physician_authored":   # physicians' text, not a corpus span
            continue
        n_cited += 1
        chunk = chunks.get(p["citation_id"])
        if chunk is None or chunk["text"][p["char_start"]:p["char_end"]] != q["answer"]:
            bad += 1
            print("offset mismatch:", q["qid"])
print(f"cited answers {n_cited}, offset mismatches {bad}")

frames = {f["frame_id"] for r in items for f in r["frame_refs"]}
shipped = set(os.listdir(os.path.join(root, "frames")))
coco = json.load(open(os.path.join(root, "data", "detection_coco.json")))
coco_frames = {im["file_name"] for im in coco["images"]}
segments = [json.loads(l) for l in open(os.path.join(root, "data", "segments.jsonl"))]
seg_items = {i for s in segments for i in s["item_ids"]}
print(f"frames referenced {len(frames)}, shipped {len(shipped)} (all referenced: {shipped <= frames})")
print(f"detection frames {len(coco_frames)} (all referenced: {coco_frames <= frames}), boxes {len(coco['annotations'])}")
print(f"segments {len(segments)} covering {len(seg_items)} items (all items: {seg_items == {r['item_id'] for r in items}})")
tiers = {}
for r in answerable:
    tiers[r["review_tier"]] = tiers.get(r["review_tier"], 0) + 1
n_unc = sum(1 for r in items for q in r["questions"] if (q.get("adjudication") or {}).get("uncertain"))
print(f"review tiers {dict(sorted(tiers.items()))}, questions marked uncertain {n_unc}")
sys.exit(1 if bad else 0)
'''


if __name__ == '__main__':
    main()
