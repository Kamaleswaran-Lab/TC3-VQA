# License screen of the source videos: reads the yt-dlp metadata fetched for every released source on
# 2026-12-24 (description, license field, availability) and returns, per video, the license notice found in the
# description, the license field, and whether the source may have image features in the deposit. Features are released
# only for sources whose description and license field were read and carry no no-derivatives notice.
from tc3_vqa.paths import RELEASE, WORK
import json, os, re

META = WORK + "/revision/licensing/ytmeta_2026_12_24"
READ_DATE = "2026-12-24"
ND = re.compile(r"Attribution-NonCommercial-NoDerivatives 4\.0", re.I)
DISCLAIMER = re.compile(r"not a product of the U\.S\. Department of Defense", re.I)
OTHER = re.compile(r"creative ?commons|\bCC[ -]BY|no-?deriv|licensed under|all rights reserved|copyright|©", re.I)
SIGN_IN, GONE = "not_readable_sign_in_required", "unavailable"


def screen(video_ids):
    out = {}
    for v in sorted(video_ids):
        raw = open(f"{META}/{v}.json").read().strip()
        if not raw:
            err = open(f"{META}/{v}.err").read()
            why = SIGN_IN if "Sign in to confirm your age" in err else GONE if re.search(r"not available|no longer available", err) else None
            assert why, (v, err[-200:])
            out[v] = {"read": False, "notice": why, "license_field": why, "features": False}
            continue
        m = json.loads(raw)
        assert m["id"] == v
        d = m.get("description") or ""
        if ND.search(d):
            notice = "CC BY-NC-ND 4.0"
        elif DISCLAIMER.search(d):
            notice = "not a product of the U.S. Department of Defense (disclaimer)"
        else:
            assert not OTHER.search(d), (v, OTHER.search(d).group(0))      # any other license wording must be looked at
            notice = "none found"
        lic = m.get("license")
        if lic:
            assert lic == "Creative Commons Attribution license (reuse allowed)", (v, lic)
            lic = "creative_commons_attribution"
        else:
            lic = "standard_youtube_license"          # yt-dlp returns no license field for the platform's standard license
        out[v] = {"read": True, "notice": notice, "license_field": lic, "features": notice != "CC BY-NC-ND 4.0"}
    return out


if __name__ == "__main__":
    import csv, sys
    from collections import Counter
    dep = sys.argv[1] if len(sys.argv) > 1 else RELEASE
    s = screen(r["video_id"] for r in csv.DictReader(open(f"{dep}/meta/source_videos.csv")))
    print(len(s), Counter(x["notice"] for x in s.values()), Counter(x["license_field"] for x in s.values()),
          "features:", sum(x["features"] for x in s.values()))
