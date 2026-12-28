# Scores the neutral-question control from results/neutral_question.csv: accuracy per frame condition, and the difference
# from the item's own frames with a 95% interval from a bootstrap over source videos.
#   --collect   first rebuild the csv from the model outputs in TC3_VQA_NEUTRAL
from tc3_vqa.paths import WORK
from tc3_vqa.eval.score_visdep import MODELS, SEED, cluster_boot_diff
import csv, json, os, random, sys

RUNS = os.environ.get("TC3_VQA_NEUTRAL", WORK + "/neutral_question")
CSV = os.path.join(os.path.dirname(__file__), "../../results/neutral_question.csv")
KEYS = ["item_id", "video_id", "condition", "donor"]


def collect():
    table = {}
    for m in MODELS:
        for r in map(json.loads, open(f"{RUNS}/visdep_{m}.jsonl")):
            letter = lambda answer: "ABCD"[r["options"].index(answer)] if answer else ""
            row = table.setdefault(r["rid"], {**{k: r[k] or "" for k in KEYS}, "reference": letter(r["gold"])})
            row[m] = letter(r["pred"])
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, KEYS + ["reference"] + MODELS, lineterminator="\n")
        w.writeheader()
        w.writerows(table.values())


def main():
    if "--collect" in sys.argv:
        collect()
    rows = list(csv.DictReader(open(CSV)))
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    rng = random.Random(SEED)
    for m in MODELS:
        correct = {(r["item_id"], r["condition"]): float(r[m] == r["reference"]) for r in rows}
        print(m)
        for c in conditions:
            sub = [r for r in rows if r["condition"] == c]
            line = f"  {c:14s} {sum(correct[r['item_id'], c] for r in sub) / len(sub):.3f}  (n={len(sub)})"
            if c != "full":
                d, (lo, hi), _ = cluster_boot_diff(
                    [(r["video_id"], correct[r["item_id"], "full"], correct[r["item_id"], c]) for r in sub], rng)
                line += f"   own frames minus this: {d:.3f} [{lo:.3f}, {hi:.3f}]"
            print(line)


if __name__ == "__main__":
    main()
