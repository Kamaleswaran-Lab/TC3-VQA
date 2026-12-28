# Appends the tables of reference results to results/README.md of a built package, generated from the result files in the
# package so that the two cannot differ.
# Usage: write_results_readme.py <deposit_dir>
import json, os, sys

MODELS = [("qwen2vl7b", "Qwen2-VL-7B"), ("qwen25vl7b", "Qwen2.5-VL-7B"), ("phi35v", "Phi-3.5-Vision"),
          ("internvl3_8b", "InternVL3-8B"), ("internvl3_38b", "InternVL3-38B")]
MARK = "\n## Reference values of the five checkpoints\n"
f3 = lambda v: f"{v + 1e-9:.3f}"


def cnt(pair):
    """[mean stored to four decimals, n] -> value rounded from the recovered count (accuracies only)"""
    v, n = pair
    return f3(round(v * n) / n)


def main(dep):
    R = f"{dep}/results"
    B = json.load(open(f"{R}/baselines.json")); D = {d["model"]: d for d in json.load(open(f"{R}/doctrine_open.json"))}
    C = json.load(open(f"{R}/controls.json")); S = json.load(open(f"{R}/adjudicated_subset.json")); U = json.load(open(f"{R}/uncertainty.json"))["models"]
    # free-form values are recomputed from the per-question rows: the stored means are rounded to four decimals, which
    # can round the wrong way at three (0.21247 is stored as 0.2125)
    import csv
    sub = list(csv.DictReader(open(f"{dep}/meta/splits/adjudicated_subset.csv")))
    adj_items = {r["item_id"] for r in sub}; unc = {r["qid"] for r in sub if r["uncertain"] == "True"}
    def doc(m, keep, key="metric"):
        v = [r[key] for r in map(json.loads, open(f"{R}/predictions/visual_dependence_{m}.jsonl"))
             if r["qtype"] == "doctrine" and r["condition"] == "full" and keep(r)]
        return sum(v) / len(v), len(v)
    for m, _ in MODELS:
        for st, keep in (("adjudicated_subset", lambda r: r["item_id"] in adj_items),
                         ("adjudicated_subset_without_uncertain", lambda r: r["item_id"] in adj_items and r["qid"] not in unc)):
            v, k = doc(m, keep)
            assert k == S["models"][m][st]["doctrine"][1] and abs(v - S["models"][m][st]["doctrine"][0]) < 6e-5, (m, st)
            S["models"][m][st]["doctrine"][0] = v
        for key, name in (("metric", "doctrine_partial"), ("unsupported", "doctrine_unsupported")):
            v, k = doc(m, lambda r: True, key)
            assert k == D[m]["n"] and abs(v - D[m][name]) < 6e-5
            D[m][name] = v
    f3x = lambda v: f"{v:.3f}"
    b0 = B[MODELS[0][0]]; n_rec, n_ref, n_mcq, n_doc = b0["n_recog"], b0["n_refusal"], b0["mcq"]["hard"][1], D[MODELS[0][0]]["n"]
    L = [MARK, "The checkpoints are Qwen2-VL-7B, Qwen2.5-VL-7B, Phi-3.5-Vision, InternVL3-8B and InternVL3-38B (revisions in",
         "`construction/model_use.csv`), run on the released inputs with greedy decoding and scored with the released scripts.",
         "Recognition is a five-option question whose fifth option is that none of the listed interventions can be determined.",
         "The values are reference points for checking a scoring installation, not a ranking of current models: the five",
         "models come from families that also took part in construction or in the consensus gate.", "",
         f"**Table A.** {n_rec} answerable and {n_ref} refusal items: recognition {n_rec} questions, doctrine multiple choice {n_mcq},",
         f"free-form doctrine {n_doc}, refusal {n_ref}. Macro is the mean accuracy over the six MARCH categories. Doctrine multiple",
         "choice uses distractors from other concepts (easy) or other facets of the same concept (hard). Free-form doctrine gives",
         "partial credit and the proportion of response sentences unsupported by the reference or the cited passage. RWHR is",
         "the risk-weighted hallucination rate with the default weights. Intervals clustered by source video and, for doctrine,",
         "by cited passage are in `uncertainty.json`.", "",
         "| Model | Recognition | Macro | MCQ easy | MCQ hard | Doctrine partial credit | Unsupported | Refusal | RWHR |", "|---|---|---|---|---|---|---|---|---|"]
    for m, name in MODELS:
        b, d = B[m], D[m]
        L.append(f"| {name} | {f3(b['rec_acc'])} | {f3(b['rec_macro_march'])} | {cnt(b['mcq']['easy'])} | {cnt(b['mcq']['hard'])} | "
                 f"{f3(d['doctrine_partial'])} | {f3(d['doctrine_unsupported'])} | {f3(b['refusal_abstain_acc'])} | {f3(b['RWHR_default'])} |")
    it = S["items"]; s0 = S["models"][MODELS[0][0]]
    n = lambda st, t: s0[st][t][1]
    L += ["", f"**Table B.** The same checkpoints on the model-consensus subset (`meta/splits/consensus_subset.csv`, {it['model_consensus_subset']} items)",
          f"and the adjudicated subset (`meta/splits/adjudicated_subset.csv`, {it['adjudicated_subset']} items), with the full release for comparison;",
          "the number of questions is given in each column head. Without uncertain omits the questions with",
          f"`adjudication.uncertain` ({S['uncertain_questions']} questions of the adjudicated subset). Doctrine multiple choice is the hard variant and free-form",
          "doctrine is partial credit, both on the adjudicated subset. A recognition accuracy on 65 items has a Wilson 95%",
          "interval about 0.2 wide.", "",
          f"| Model | Recognition, full ({n('full_release', 'recognition')}) | consensus subset ({n('model_consensus_subset', 'recognition')}) | adjudicated ({n('adjudicated_subset', 'recognition')}) | "
          f"without uncertain ({n('adjudicated_subset_without_uncertain', 'recognition')}) | MCQ hard, adjudicated ({n('adjudicated_subset', 'doctrine_mcq_hard')}) | "
          f"without uncertain ({n('adjudicated_subset_without_uncertain', 'doctrine_mcq_hard')}) | Doctrine, adjudicated ({n('adjudicated_subset', 'doctrine')}) | "
          f"without uncertain ({n('adjudicated_subset_without_uncertain', 'doctrine')}) |", "|---|---|---|---|---|---|---|---|---|"]
    for m, name in MODELS:
        s = S["models"][m]
        L.append(f"| {name} | " + " | ".join([cnt(s[st]["recognition"]) for st in ("full_release", "model_consensus_subset", "adjudicated_subset", "adjudicated_subset_without_uncertain")]
                                             + [cnt(s[st]["doctrine_mcq_hard"]) for st in ("adjudicated_subset", "adjudicated_subset_without_uncertain")]
                                             + [f3(s[st]["doctrine"][0]) for st in ("adjudicated_subset", "adjudicated_subset_without_uncertain")]) + " |")
    L += ["", f"Test split of `meta/splits/video_split.csv`: {it['test_split']} answerable items, of which {it['test_split_adjudicated']} are in the adjudicated subset and",
          f"{it['test_split_model_consensus_subset']} in the model-consensus subset; `adjudicated_subset.json` holds the scores on these sets.", "",
          f"**Table C.** Recognition under frame substitution and temporal truncation. Left: questions paired with frames of another",
          f"concept ({C[MODELS[0][0]]['n_swap']} items; uniform choice among five options is 0.20). Right: the full window against the first frame alone",
          f"({C[MODELS[0][0]]['n_multi']} items with more than one frame); p is a two-sided exact McNemar test. Inputs are in `eval/controls/`.",
          "Own frames is the base run of the control, a separate run from that of Table A, so a value can differ in the third decimal.", "",
          "| Model | Own frames | Substituted | Difference | Abstained | Window | First frame | Difference | p |", "|---|---|---|---|---|---|---|---|---|"]
    for m, name in MODELS:
        c = C[m]; p = "<0.001" if c["p"] < 0.001 else f"{c['p']:.3f}" if c["p"] < 0.1 else f"{c['p']:.2f}"
        away = lambda d: f"{d + (1e-9 if d > 0 else -1e-9):+.3f}"          # exact halves round away from zero, as in the article
        L.append(f"| {name} | {f3(c['base'])} | {f3(c['swap'])} | {away(c['swap'] - c['base'])} | {100 * c['swap_abstain'] + 1e-9:.1f}% | "
                 f"{f3(c['window'])} | {f3(c['one'])} | {away(c['one'] - c['window'])} | {p} |")
    ratio = [(U[m]["recognition"]["video_clustered"][1] - U[m]["recognition"]["video_clustered"][0]) / (U[m]["recognition"]["wilson"][1] - U[m]["recognition"]["wilson"][0]) for m, _ in MODELS]
    L += ["", f"For recognition accuracy, the video-clustered 95% intervals in `uncertainty.json` are {min(ratio):.2f} to {max(ratio):.2f} times as wide as",
          f"Wilson intervals (design effect {min(ratio) ** 2:.2f} to {max(ratio) ** 2:.2f})."]
    if os.path.exists(f"{R}/detector.json"):
        d = json.load(open(f"{R}/detector.json"))["splits"]
        L += ["", "**Table D.** YOLOv8s trained on the released equipment boxes (`detector.json`). The frame split has frames of one video",
              "on both sides and describes consistency of the annotations within the collection; the video split holds out the",
              "frames of the test-split videos. Neither measures localization accuracy: box positions were not compared with",
              "manually drawn boxes. Classes with fewer than ten held-out instances are imprecise.", "",
              "| Split | Training frames | Held-out frames | mAP50 | mAP50-95 | hand | limb tourniquet | chest seal | hemostatic dressing |", "|---|---|---|---|---|---|---|---|---|"]
        for k in ("frame", "video"):
            s = d[k]; c = s["by_class"]
            cell = lambda x: f"{c[x]['mAP50']:.3f} (n={c[x]['instances']})" if x in c else "n/a"
            L.append(f"| {k} | {s['train_frames']} | {s['held_out_frames']} | {s['overall']['mAP50']:.3f} | {s['overall']['mAP50_95']:.3f} | "
                     f"{cell('hand')} | {cell('limb_tourniquet')} | {cell('chest_seal')} | {cell('hemostatic_dressing')} |")
    p = f"{R}/README.md"; s = open(p).read()
    s = s[:s.index(MARK)] if MARK in s else s.rstrip("\n") + "\n"
    open(p, "w").write(s + "\n".join(L) + "\n")
    print("results/README.md: reference tables written")


if __name__ == "__main__":
    main(sys.argv[1])
