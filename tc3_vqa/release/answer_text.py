# v1.2 answer-text rules: verbatim span completions from the clipped-span audit and one documented readable renderer
# for answer_normalized (ligatures folded, list glyphs and running page headers/footers dropped, line-break hyphens kept).
from tc3_vqa.paths import WORK
import json, re

CLIP = WORK + "/revision/clipped_spans.json"
APPLY = ("apply", "apply_after_header_removal")
LIG = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}
GLYPH = "•▪●"
HEADER = re.compile(r"TCCC Guidelines 20\d\d|Guideline Only/Not a Substitute for Clinical Judgment|ATP 4-02\.11|Chapter \d+"
                    r"|\d{1,2} (January|February|March|April|May|June|July|August|September|October|November|December) 20\d\d")
PAGE_NO = re.compile(r"\d{1,3}")


def span_fixes():
    """qid -> (char_start, char_end, text) for audited completions not left to the physician adjudication"""
    return {r["qid"]: (r["char_start"], r["char_end"], r["proposed"])
            for r in json.load(open(CLIP))["rows"] if r["decision"] in APPLY}


def drop_headers(s):
    """remove running header/footer lines; a bare page number is dropped only next to such a line"""
    L = s.split("\n")
    hdr = [bool(HEADER.fullmatch(l.strip())) for l in L]
    for i, l in enumerate(L):                       # JTS running header: "<guideline title>" line, then "CPG ID: NN"
        if re.fullmatch(r"CPG ID: \d+", l.strip()):
            hdr[i] = True
            j = max((k for k in range(i) if L[k].strip()), default=None)
            if j is not None: hdr[j] = True
    near = lambda i: any(hdr[max(0, i - 3):i + 4])
    return "\n".join(l for i, l in enumerate(L) if not (hdr[i] or PAGE_NO.fullmatch(l.strip()) and near(i)))


def render(span):
    s = drop_headers(span)
    for k, v in LIG.items():
        s = s.replace(k, v)
    s = re.sub(r"(\w)-[ \t]*\n\s*(\w)", r"\1-\2", s)          # hyphen at a line break: compound word, keep the hyphen
    s = re.sub(f"[{GLYPH}]", " ", s)
    return re.sub(r"\s+", " ", s).strip()
