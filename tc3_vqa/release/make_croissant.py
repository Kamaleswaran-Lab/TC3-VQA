# Writes croissant.json, the Croissant 1.0 metadata of the package, with a sha256 per file.
from tc3_vqa.paths import RELEASE
import json, os, hashlib
DEP=RELEASE; os.chdir(DEP)
ENC={'jsonl':'application/jsonlines','json':'application/json','csv':'text/csv','py':'text/x-python','md':'text/markdown','cff':'text/plain','txt':'text/plain','html':'text/html','js':'text/javascript'}
recs=[json.loads(l) for l in open('data/items.jsonl')]
N=len(recs); NA=sum(r['task_type']=='answerable' for r in recs); NR=N-NA
files=[]
for root,_,fs in os.walk('.'):
    for f in fs:
        p=os.path.join(root,f)[2:]; ext=p.rsplit('.',1)[-1]
        if ext not in ENC or p in ('croissant.json','SHA256SUMS'): continue   # every other file, the shipped frame included
        files.append(p)
dist=lambda p:{"@type":"cr:FileObject","@id":p,"name":p,"contentUrl":p,"encodingFormat":ENC[p.rsplit('.',1)[-1]],"sha256":hashlib.sha256(open(p,"rb").read()).hexdigest()}
fields=[("item_id","Text","stable item identifier"),("task_type","Text","answerable or refusal"),("release_version","Text","release tag"),
        ("concept_id","Text","one of 12 TCCC concepts (scene concept for refusal items)"),("march_category","Text","M/A/R/C/H/process"),("safety_critical","Boolean","RWHR stakes flag (answerable)"),
        ("review_priority","Text","construction-time priority for a possible clinician review: primary / review (answerable)"),
        ("review_tier","Text","how far the recognition label was reviewed: adjudicated / model_consensus / unreviewed (answerable)"),
        ("video_id","Text","YouTube video id"),("source_url","URL","public source video"),("source_license","Text","license category of the source"),
        ("source_channel","Text","uploading channel; given only for sources on U.S. Government channels and the Creative Commons Attribution source"),("channel_category","Text","uploader type: us_government_channel / creative_commons / standard / standard_unknown_channel (not a license statement)"),
        ("description_license_notice","Text","license notice in the description of the source video, read on 2026-12-24"),
        ("requires_login","Boolean","age-restricted source"),("pixels_released","Boolean","frame pixels included in frames/"),
        ("segment","Text","shot/window index and t_start_s/t_end_s of the source segment"),("frame_refs","Text","frame id, timestamp_s, mask_rects, optional local_path"),
        ("questions","Text","recognition_mcq / doctrine_scene / reasoning / how / refusal with verbatim answers and char-offset provenance"),
        ("detection","Text","reviewed equipment boxes (17 classes, bbox_norm), same as data/detection_coco.json (answerable)"),("answer_region","Text","normalized evidence box (answerable)"),
        ("observed_anatomy","Text","observed body region and confidence (answerable)"),("audit","Text","visibility audit of the frames by a model, made without the perception model's reasoning (answerable)"),
        ("auto_checks","Text","flags recorded during construction (answerable)"),("consensus_endorsements","Integer","number of the six consensus models (0-6) that named the released concept (answerable)"),("refusal_kind","Text","refusal derivation (refusal)"),("refusal_reason","Text","category of missing evidence (refusal)"),
        ("derived_from","Text","answerable item whose frames are reused (refusal)")]
cfields=[("citation_id","Text","chunk identifier cited by provenance.citation_id"),("source_id","Text","source document or archive"),("document_title","Text","title of the document the chunk comes from"),("document_id","Text","guideline or publication number"),("document_date","Text","date printed in the document"),("document_file","Text","file name of the document"),("issuing_body","Text","issuing body"),("section_path","Text","heading path within the document"),("page_start","Integer","first page"),("page_end","Integer","last page"),("text","Text","chunk text; cited answers are text[char_start:char_end]")]
rs={"@type":"cr:RecordSet","@id":"items","name":"items","description":f"One record per TC3-VQA item ({N}). Field dictionary: meta/FIELDS.md.",
    "field":[{"@type":"cr:Field","@id":f"items/{n}","name":n,"description":d,"dataType":f"sc:{t}","source":{"fileObject":{"@id":"data/items.jsonl"},"extract":{"column":n}}} for n,t,d in fields]}
cro={"@context":{"@language":"en","@vocab":"https://schema.org/","cr":"http://mlcommons.org/croissant/","sc":"https://schema.org/","dct":"http://purl.org/dc/terms/","citeAs":"cr:citeAs","conformsTo":"dct:conformsTo","data":{"@id":"cr:data","@type":"@json"},"dataType":{"@id":"cr:dataType","@type":"@vocab"},"extract":"cr:extract","field":"cr:field","fileObject":"cr:fileObject","recordSet":"cr:recordSet","source":"cr:source","column":"cr:column"},
     "@type":"sc:Dataset","conformsTo":"http://mlcommons.org/croissant/1.0","name":"TC3-VQA","version":"1.2",
     "description":f"Visual question answering dataset for Tactical Combat Casualty Care: {N} items ({NA} answerable, {NR} in-domain refusal) over 11 TCCC concepts, each pairing frames of a public video with questions about the intervention shown. Answerable items carry a recognition question and, in nearly all cases, a doctrine question, a reasoning question and a procedural question; doctrine, reasoning and procedural answers are verbatim spans of public TCCC documents cited by character offset, and the cited chunks are included. Only the recognition question measures use of the image. Reference labels are automatically curated; physicians adjudicated a rated sample, not the whole release, and each answerable item records its review tier. Frames are identified by source video and timestamp; one image file is included (frames/), from the one source with a verified Creative Commons Attribution license, and the others are regenerated with scripts/fetch_frames.py. License: annotations, metadata and image features are released under CC BY 4.0; the quoted doctrine text (reference answers that are document spans, and data/doctrine_chunks.jsonl) and the one frame image are not covered by that license and keep the terms of their sources (LICENSE.md).",
     "license":"https://creativecommons.org/licenses/by/4.0/","url":"https://doi.org/10.5281/zenodo.25705773","citeAs":"Kim, J. et al. TC3-VQA: a doctrine-grounded visual question answering dataset for Tactical Combat Casualty Care. Zenodo https://doi.org/10.5281/zenodo.25705773 (2026).",
     "keywords":["Tactical Combat Casualty Care","medical VQA","vision-language","refusal","doctrine grounding","benchmark"],
     "distribution":[dist(p) for p in sorted(files)],"recordSet":[rs,{"@type":"cr:RecordSet","@id":"doctrine_chunks","name":"doctrine_chunks","description":"Doctrine corpus chunks cited by the answers.","field":[{"@type":"cr:Field","@id":f"doctrine_chunks/{n}","name":n,"description":d,"dataType":f"sc:{t}","source":{"fileObject":{"@id":"data/doctrine_chunks.jsonl"},"extract":{"column":n}}} for n,t,d in cfields]}]}
json.dump(cro,open('croissant.json','w'),indent=1); print("croissant:",len(files),"file objects")
