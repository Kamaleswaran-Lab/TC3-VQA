# TC3-VQA

Code that built the TC3-VQA dataset and ran the evaluations in the accompanying paper. TC3-VQA is a visual
question answering dataset for Tactical Combat Casualty Care (TC3). Each item pairs frames from a public TC3 video with a
recognition question, a doctrine question, a procedural-reasoning question and a how-to question, or with a
question the frames cannot answer. Doctrine, reasoning and how-to answers are verbatim passages of public TC3
documents, cited by character offset, except four that physicians wrote. This code corresponds to version 1.2 of the
dataset.

The dataset is published separately at https://doi.org/10.5281/zenodo.25705773. This repository holds the scripts and prompts
that produced it and the scripts that scored the baseline models.

## Layout

    tc3_vqa/paths.py       working directories, read from environment variables
    tc3_vqa/frame_select   shot detection, frame sampling and filtering, window scoring
    tc3_vqa/corpus         doctrine corpus: sources, download, chunking, embeddings, index
    tc3_vqa/perception     concept assignment and its checks
    tc3_vqa/annotation     equipment boxes, answer regions, caption masks
    tc3_vqa/construction   passage selection, question assembly, regeneration
    tc3_vqa/verification   entailment check, audits of truncated quotations and of the 2021 guideline edition
    tc3_vqa/consensus      recognition consensus of six models
    tc3_vqa/release        release assembly, license screen, splits, construction records and the public package
    tc3_vqa/eval           baseline evaluation, visual-dependence controls, scorer checks, intervals, release-wide audit
    tc3_vqa/ablation       reference answers versus model-authored answers
    tc3_vqa/analysis       figures and table checks
    tc3_vqa/adjudication   the rating sample, the rating protocol and the physician adjudication
    prompts/                prompts of the steps run through a vision-language model with file access
    scripts/                run_prompt_batch.py, which replays those prompts through the Messages API
    configs/                SLURM examples for the GPU steps
    docs/pipeline.md        every script of the build, in order
    results/                model answers of the neutral-question control; outcome of the frame reconstruction

## Installation

Python 3.10 or later. The GPU steps were run with vLLM 0.15 on NVIDIA H200 GPUs. The entailment gate uses
MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli and retrieval uses BAAI/bge-large-en-v1.5.

    pip install -r requirements.txt
    pip install -e .

Set the working directories before running anything (see configs/README.md). Scripts run as modules, for example
`python -m tc3_vqa.frame_select.select_frames --help`.

## Rebuilding the frames

`tc3_vqa/release/fetch_frames.py` downloads the source videos and writes the frames. It is an updated version of the
script in the dataset package: it repeats failed downloads and corrects 50 frames found to be one video frame late. Videos
that are still skipped can often be downloaded by running it again.

    python tc3_vqa/release/fetch_frames.py --core <dataset>/data/items.jsonl --out <frames> --cookies cookies.txt

yt-dlp 2026.10.21 or later and ffmpeg are required. Without `--cookies` (a cookies.txt of a signed-in YouTube session), the
36 age-restricted videos are skipped. For these videos the test below also needed Node.js and
`--ytdlp-args "--js-runtimes node --extractor-args youtube:player_js_variant=tv"`. Leave the second option out for public
videos, whose downloads it can block; `--video <id>` runs one video at a time.

`results/frame_reconstruction.csv` lists the outcome for each of the 854 frames in December 2026, with a signed-in session
for the age-restricted videos: 834 matched the original at the recorded timestamp, 7 matched the video frame just before it,
and 13 belong to three videos that are no longer available. `correlation_previous_frame` is given where that frame was
compared. The file of the same name in version 1.2 of the dataset records an earlier run without a signed-in session.

## Pipeline

The dataset was built in six stages; `docs/pipeline.md` lists every script in the order it was run. Steps that
needed a model to read the frames were run through a vision-language model with file access (Claude Opus 4.8);
those prompts are in `prompts/` and can be replayed with
`python scripts/run_prompt_batch.py prompts/<step>.md manifest.jsonl --out-dir <dir> --frames-dir <frames>`.

1. **Doctrine corpus** (`tc3_vqa.corpus`) downloads the source documents, chunks them at headings, and builds the
   BGE-large embeddings and the FAISS index.
2. **Frames** (`tc3_vqa.frame_select`) splits each video into shots, samples and filters candidate frames, and keeps
   the windows that show an intervention.
3. **Perception** (`tc3_vqa.perception`) assigns one concept per window, re-checks it under a strict prompt, and
   sets review tiers from an independent audit of the frames.
4. **Annotation** (`tc3_vqa.annotation`) proposes, cross-checks and refines the equipment boxes, then adds answer
   regions, body regions and caption masks.
5. **Questions** (`tc3_vqa.construction`, `tc3_vqa.verification`) retrieves the doctrine passages of each scene,
   writes the four question types with every answer matched to its exact corpus span, gates them on claim-level
   entailment, and regenerates whatever the reviews flag.
6. **Release** (`tc3_vqa.consensus`, `tc3_vqa.adjudication`, `tc3_vqa.release`) runs the six-model recognition
   consensus, combines and applies the physicians' decisions, reads the license notice of every source video, builds
   the splits, computes the frame features, and writes the public package.

## Evaluation

    python -m tc3_vqa.eval.build_eval_inputs
    sbatch --export=ALL,MODEL=<hf id>,TAG=<tag> configs/baseline_eval.sbatch
    TC3_VQA_RUNS=<runs> python -m tc3_vqa.eval.score_eval <tag>
    python -m tc3_vqa.eval.score_doctrine <runs>/doctrine_<tag>.jsonl      # strict, partial and unsupported-claim rate; reads items and doctrine chunks from TC3_VQA_DATA
    python -m tc3_vqa.eval.build_doctrine_mcq --qtype easy
    python -m tc3_vqa.eval.build_control_inputs && python -m tc3_vqa.eval.score_controls
    python -m tc3_vqa.eval.release_audit --model <hf id> --tag <tag> && python -m tc3_vqa.eval.release_audit_analyze --models <tags>
    python -m tc3_vqa.eval.build_yolo_dataset <out dir> && yolo detect train model=yolov8s.pt data=<out dir>/data.yaml epochs=100 imgsz=640

The visual-dependence controls ask every question with its frames, without an image, and with frames of another item of
the same concept:

    python -m tc3_vqa.eval.build_visdep_inputs
    sbatch --export=ALL,MODEL=<hf id>,TAG=<tag> configs/visual_dependence.sbatch
    python -m tc3_vqa.eval.score_visdep
    python -m tc3_vqa.eval.rescore_release <package> <visdep dir> <results dir>      # reference values of the five models
    python -m tc3_vqa.eval.subset_results <package> <visdep dir> <results dir>       # adjudicated and model-consensus subsets
    TC3_VQA_VISDEP=<visdep dir> TC3_VQA_RESULTS=<results dir> python -m tc3_vqa.eval.uncertainty

The neutral-question control asks the doctrine multiple-choice items without naming the intervention:

    python -m tc3_vqa.eval.build_neutral_inputs
    TC3_VQA_VISDEP=$TC3_VQA_WORK/neutral_question sbatch --export=ALL,MODEL=<hf id>,TAG=<tag> configs/visual_dependence.sbatch
    python -m tc3_vqa.eval.score_neutral --collect

`results/neutral_question.csv` holds the answers of the five models. It was added after version 1.2 of the dataset and is
not in that package. Each row is one item under one frame condition; the letters follow the option order of
`mcq/doctrine_mcq_easy.json`, and `donor` is the item the substituted frames came from. Without `--collect`,
`score_neutral` recomputes the reported values from this file.

`uncertainty` resamples source videos in a fixed order, so a rerun gives the same intervals. The run behind the deposited
`results/uncertainty.json` did not fix this order; interval ends of a rerun differ from the deposited ones by at most
0.011, and all point values are equal.

The comparison with model-authored QA is in tc3_vqa/ablation: `gen_conventional` (open models) and `prep_answer_only`
with `collect_batches` (API-served model) produce the arms, `build_judge_inputs` builds blinded judge inputs,
`judge` runs the local judges, and `analyze`, `figure_data` and `paired_rubric` aggregate them. `gen_conventional`
takes `--concept-given` to state the audited concept in the prompt, or `--concept-from <tag>` to state the concept
the same model chose in the consensus run `<tag>`.

`python -m tc3_vqa.analysis.verify_tables` recomputes the tables and counts of the paper from the released package (set
`TC3_VQA_RELEASE` to its root). Checks that need working files of the construction are skipped when those are absent. `make_plots` draws Figures 4 and 5 and `ablation_panels` draws Figure 6 from
the same package (`ablation_examples` holds the three examples); they write to `TC3_VQA_FIGURES`.

## License

MIT. See LICENSE. The dataset carries its own license.

## Citation

The paper describing the dataset is available as a preprint, arXiv:2610.07339 (https://arxiv.org/abs/2610.07339).
The journal citation will be added here when it is published.

```bibtex
@misc{kim2026tc3vqa,
  title         = {A doctrine-grounded visual question answering dataset for Tactical Combat Casualty Care},
  author        = {Kim, Junseob and Chng, Jade and Ali, Ayman and Moas, Victor and Lee, Yichun and Chin, Po-Chun and
                   Hwang, Sunil and Kamaleswaran, Rishikesan},
  year          = {2026},
  eprint        = {2610.07339},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.07339}
}
```

Dataset: Kim, J. et al. TC3-VQA, version 1.2. Zenodo, https://doi.org/10.5281/zenodo.25705773 (2026).

Code: Kim, J. et al. TC3-VQA: construction and evaluation code, version 1.2.0. Zenodo,
https://doi.org/10.5281/zenodo.25707428 (2026).
