# Builds the public package in one run: exclusions, mask rectangles, raters' notes, detection file, public schema,
# frame features, Croissant metadata and checksums. The authored README, LICENSE and CHANGELOG are kept.
from tc3_vqa.paths import RELEASE, RELEASE_PARENT, WORK
import subprocess, shutil, os, json, sys
HERE=os.path.dirname(os.path.abspath(__file__)); EV=os.path.join(HERE,'..','eval'); P=WORK
REL=f'{P}/release'; ROOT=RELEASE_PARENT; DEP=RELEASE; PY=sys.executable
KEEP_DOCS=['README.md','LICENSE.md','CHANGELOG.md','DATASHEET.md']   # authored docs live in the deposit; preserved across rebuilds
saved={d:open(f'{DEP}/{d}').read() for d in KEEP_DOCS if os.path.exists(f'{DEP}/{d}')}
assert set(saved)==set(KEEP_DOCS), f'authored docs missing from the deposit: {set(KEEP_DOCS)-set(saved)}; restore them before rebuilding'
subprocess.run([PY,f'{HERE}/composition_labels.py'],check=True)        # footage labels with the author's review
subprocess.run([PY,f'{HERE}/apply_exclusions.py'],check=True)
subprocess.run([PY,f'{HERE}/add_mask_rects.py'],check=True)
subprocess.run([PY,os.path.join(HERE,'..','adjudication','gold_notes.py')],check=True)   # raters' notes into the adjudication file
# detection COCO filtered to shipped frame ids
recs=[json.loads(l) for l in open(f'{REL}/core/tc3_vqa.jsonl')]
kept_f={f['frame_id'] for r in recs for f in r['frame_refs']}
coco=json.load(open(f'{P}/release_full/core/detection_coco.json'))
def key(im): p=im['file_name'].split('/'); return (f"{p[-2]}__{p[-1]}" if len(p)>=2 else p[-1]).replace('masked_frames__','')
imgs=[dict(im,file_name=key(im)) for im in coco['images'] if key(im) in kept_f]; ids={im['id'] for im in imgs}
json.dump({'images':imgs,'annotations':[a for a in coco['annotations'] if a['image_id'] in ids],'categories':coco['categories']},open(f'{REL}/core/detection_coco.json','w'))
os.makedirs(f'{REL}/scripts',exist_ok=True); shutil.copy2(f'{HERE}/fetch_frames.py',f'{REL}/scripts/')
shutil.copy2(f'{P}/source_videos_ytmeta.csv',f'{REL}/meta/source_videos_ytmeta.csv')
# public deposit
subprocess.run([PY,f'{HERE}/clean_release.py',REL,DEP],check=True)
for d,txt in saved.items(): open(f'{DEP}/{d}','w').write(txt)
subprocess.run([PY,f'{HERE}/construction_records.py',DEP],check=True)   # per-unit construction records
# model_use.csv and prompts/ are authored files kept in revision/construction
shutil.rmtree(f'{DEP}/construction',ignore_errors=True); shutil.copytree(f'{P}/revision/construction',f'{DEP}/construction')
subprocess.run([PY,f'{HERE}/duplicate_footage.py'],check=True)        # reviewed pairs of the four passes -> production groups
subprocess.run([PY,f'{HERE}/build_splits.py',DEP,f'{DEP}/meta/splits'],check=True)   # video and passage split manifests
subprocess.run([PY,f'{HERE}/export_gold_tables.py',DEP],check=True)          # tables and records behind the adjudication statements
shutil.copy2(f'{HERE}/probe_features.py',f'{DEP}/scripts/probe_features.py')   # package-only example
# Results rescored on this release. Order: build -> build_visdep_inputs + visdep GPU run (TC3_VQA_VISDEP) ->
# rescore_release.py -> uncertainty.py (TC3_VQA_RESULTS) -> rerun this script, which then copies them in.
RES=os.environ.get('TC3_VQA_RESULTS',f'{P}/results'); VD=os.environ.get('TC3_VQA_VISDEP',f'{P}/visdep')
if os.path.exists(f'{VD}/scored_qwen2vl7b.jsonl'):      # subset results follow the subset manifests of this build (no GPU)
    subprocess.run([PY,f'{EV}/subset_results.py',DEP,VD,RES],check=True)
for src,dst in [(f'{RES}/baselines.json','baselines.json'),(f'{RES}/doctrine_open.json','doctrine_open.json'),
                (f'{VD}/visdep_summary.json','visual_dependence.json'),(f'{RES}/uncertainty.json','uncertainty.json'),
                (f'{RES}/controls.json','controls.json'),(f'{RES}/release_audit.json','release_audit.json'),
                (f'{RES}/adjudicated_subset.json','adjudicated_subset.json')]:   # recompute_release_results.py, subset_results.py
    if os.path.exists(src): shutil.copy2(src,f'{DEP}/results/{dst}')
    else: print(f'results: {src} missing; results/{dst} is not from this release')
subprocess.run([PY,f'{HERE}/subset_frame_reconstruction.py',DEP,f'{P}/revision/frame_reconstruction',f'{P}/revision/frame_reconstruction_released'],check=True)
FIRST_PASS=not os.path.exists(f'{VD}/visdep_summary.json')    # first build of a new item set: the model runs come after it
if FIRST_PASS:
    print('FIRST PASS: no results for this item set yet; results/ is incomplete and this build must not be published')
else:
    vdj=json.load(open(f'{DEP}/results/visual_dependence.json'))   # 'reproduction' compares the run with values that predate
    vdj.pop('reproduction',None)                                   # the adjudication; the per-item rows are deposited instead
    json.dump(vdj,open(f'{DEP}/results/visual_dependence.json','w'),indent=1)
    subprocess.run([PY,'-B',f'{HERE}/export_result_records.py',DEP,VD],check=True)   # per-item records behind the results
# internal review viewer only (all frames); the deposit ships no viewer
subprocess.run([PY,f'{HERE}/make_viewer.py',DEP,f'{ROOT}/review','--frames','all'],check=True)
ART=f'{ROOT}/artifacts'                                   # frame features, computed separately on a GPU node
if os.path.exists(f'{ART}/frame_features.npz'):
    import numpy as np                                    # released frames only (features were computed for v1.1)
    # features only for sources whose description and license field were read (2026-12-24) and carry no no-derivatives
    # notice: none for the ND sources and none for the sources that could not be read
    from tc3_vqa.release.license_screen import screen
    LIC=screen({r['video_id'] for r in recs})
    feat_f={f['frame_id'] for r in recs for f in r['frame_refs'] if LIC[f['video_id']]['features']}
    z=np.load(f'{ART}/frame_features.npz'); keep=np.array([f in feat_f for f in z['frame_ids']])
    assert set(z['frame_ids'][keep].tolist())==feat_f
    np.savez_compressed(f'{DEP}/data/frame_features.npz',**{k:z[k][keep] for k in z.files})
    meta=json.load(open(f'{ART}/frame_features.json')); meta['frames']=int(keep.sum())
    meta['frames_without_features']=len(kept_f-feat_f)
    meta['license']='CC BY 4.0'
    meta['note']=('features are included only for sources whose description and license field were read on 2026-12-24 and carry no '
                  'no-derivatives notice; frames of sources with a CC BY-NC-ND notice and of sources that could not be read '
                  '(signed-in session needed, or unavailable) have none (meta/source_videos.csv: features_released)')
    json.dump(meta,open(f'{DEP}/data/frame_features.json','w'),indent=1)
    print(f'frame features: {int(keep.sum())} of {len(keep)} artifact rows (released frames)')
    assert f'{int(keep.sum())} of the {len(kept_f)}' in open(f'{DEP}/meta/FIELDS.md').read(), 'FIELDS.md states other feature counts'
else:
    print('frame features: missing, run tc3_vqa/release/frame_features.py')
subprocess.run([PY,f'{HERE}/export_detector.py',DEP],check=True)             # results/detector.json from the detector runs
subprocess.run([PY,f'{HERE}/write_results_readme.py',DEP],check=True)        # reference-results tables moved from the article
subprocess.run([PY,f'{HERE}/make_croissant.py',DEP],check=True)
import hashlib
with open(f'{DEP}/SHA256SUMS','w') as f:
    for root,_,fs in os.walk(DEP):
        for name in sorted(fs):
            p=os.path.join(root,name); rel=os.path.relpath(p,DEP)
            if rel=='SHA256SUMS': continue
            f.write(f"{hashlib.sha256(open(p,'rb').read()).hexdigest()}  {rel}\n")
subprocess.run([PY,f'{HERE}/check_deposit_docs.py',DEP],check=True)          # counts stated in README, LICENSE, CHANGELOG, DATASHEET, PROTOCOL
subprocess.run([PY,f'{HERE}/check_deposit_text.py',DEP],check=True)          # no local paths, no channel names of individuals, no screened names
print(f"deposit synced: {DEP} | records {len(recs)} | pixels shipped {len(os.listdir(f'{DEP}/frames'))} | COCO {len(imgs)} imgs / {sum(1 for a in coco['annotations'] if a['image_id'] in ids)} boxes")
