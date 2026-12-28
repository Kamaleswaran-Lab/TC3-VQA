# Text checks on a built deposit: no local path, no name of a channel outside the U.S. Government channels and the
# Creative Commons source in the manifest or the items, no name of an individual's channel anywhere, and no text that the
# description screen (screen_descriptions.py) would replace. Usage: check_deposit_text.py <deposit_dir>
from tc3_vqa.paths import WORK
import csv, json, os, re, sys
from tc3_vqa.release.screen_descriptions import find

DEP = sys.argv[1]
YTMETA = WORK + "/source_videos_ytmeta.csv"
LOCAL = re.compile(re.escape(os.path.expanduser("~")) + r"|/home/|~/workspace")
PUBLIC = ("us_government_channel", "creative_commons")
# channels of the collection that carry a person's name or a personal handle (the authors' reading of the channel list); the
# list is kept with the licensing records, outside the code and the deposit
INDIVIDUAL = [l.strip() for l in open(WORK + "/revision/licensing/individual_channels.txt") if l.strip()]
TEXT = (".json", ".jsonl", ".csv", ".md", ".txt", ".py", ".cff")
DESCRIPTIONS = ("data/items.jsonl", "construction/candidates.jsonl", "construction/consensus_votes.jsonl", "construction/lineage.csv")


def main():
    bad = []
    sv = list(csv.DictReader(open(f"{DEP}/meta/source_videos.csv")))
    for r in sv:
        if r["channel_category"] not in PUBLIC and (r["channel"] or r["channel_id"]):
            bad.append(("manifest channel", r["video_id"]))
    for x in map(json.loads, open(f"{DEP}/data/items.jsonl")):
        if x["source_channel"] and x["channel_category"] not in PUBLIC:
            bad.append(("item channel", x["item_id"]))
    yt = list(csv.DictReader(open(YTMETA)))
    released = {r["video_id"] for r in sv}
    cat = {r["video_id"]: r["channel_category"] for r in sv}
    ids = {r["channel_id"] for r in yt if r["video_id"] in released and cat[r["video_id"]] not in PUBLIC and r.get("channel_id")}
    assert all(n in {r["channel"] for r in yt} for n in INDIVIDUAL), "INDIVIDUAL names a channel that is not in the collection"
    names = re.compile("|".join(r"(?<![A-Za-z])" + re.escape(n) + r"(?![A-Za-z])" for n in INDIVIDUAL), re.I)
    n_files = 0
    for root, _, fs in os.walk(DEP):
        for f in fs:
            if not f.endswith(TEXT):
                continue
            p = os.path.join(root, f); s = open(p, errors="replace").read(); n_files += 1
            rel = os.path.relpath(p, DEP)
            if LOCAL.search(s): bad.append(("local path", rel, LOCAL.search(s).group(0)))
            if names.search(s): bad.append(("individual channel name", rel, names.search(s).group(0)))
            if any(i in s for i in ids): bad.append(("channel id", rel))
            if rel in DESCRIPTIONS or rel.startswith(("results/predictions/", "results/release_audit_verdicts/", "gold/")) and not rel.endswith(".md"):
                hits = find(s)                                   # model-written descriptions, model replies, raters' notes
                if hits: bad.append(("name tape or handle", rel, hits[:3]))
    print(f"deposit text check: {n_files} text files, {len(bad)} problems")
    for b in bad[:40]:
        print("  ", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
