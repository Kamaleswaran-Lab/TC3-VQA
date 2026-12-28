# Audits cited answers in the release for spans clipped mid-sentence and proposes verbatim extensions to sentence bounds.
# Questions already in the physician adjudication are listed but left to that process.
from tc3_vqa.paths import RELEASE, WORK
import json, re, sys
from collections import Counter

DEP = RELEASE + "/data"
ADJ = WORK + "/adjudication"
OUT = WORK + "/revision/clipped_spans.json"
BULLETS = "\u2022\u25aa\u25cf\uf0a7\uf0b7\u2013\u2212"          # glyphs that open a list entry in the extracted PDF text
END = ".!?"
DECISION = {"punctuation_only": "apply", "adds_words": "apply",        # verbatim completion to the source sentence
            "crosses_page_header": "apply_after_header_removal",       # v1.2 strips running headers from chunk text
            "manual": "keep_as_is"}                                    # extension would only reach a list lead-in or connector


def starts_clipped(t, s):
    """the span starts inside a sentence: the preceding non-space text does not close a sentence or open a list entry"""
    pre = t[:s].rstrip(" ")
    if not pre or pre.endswith("\n\n"):
        return False
    c = pre[-1]
    if c in END + BULLETS + ":;" or re.search(r"(^|\s)\(?[a-z0-9]{1,2}\)$", pre) or c == "\n" and t[s].isupper():
        return False
    return t[s].islower() or c not in "\n"


def ends_clipped(t, e, span):
    """the span stops before the end of its sentence"""
    tail = span.rstrip()
    if tail and tail[-1] in END + ":;":
        return False
    nxt = t[e:].lstrip(" ")
    if nxt.startswith(":"):                              # lead-in to a bulleted or lettered list: complete as cited
        after = nxt[1:].lstrip(" \n")
        return not after or not (after[0] in BULLETS or re.match(r"([a-z0-9]{1,2}[.)]|\([a-z0-9]{1,2}\))\s", after))
    if not nxt or nxt.startswith("\n\n") or nxt[0] in BULLETS:
        return False
    return True


def is_end(t, i):
    """t[i] closes a sentence (a footnote number may follow); not the period of an abbreviation such as e.g."""
    if t[i] not in END:
        return False
    m = re.match(r"[.!?](\d+(?:[-,]\d+)*)?(?=\s|$)", t[i:])
    if not m:
        return False
    nxt = t[i + m.end():].lstrip(" \n")
    return not nxt or not (nxt[:1] in ",;" or nxt[:1].islower() and not re.match(r"[a-z][.)]\s", nxt))


def extend(t, s, e):
    """nearest sentence bounds around [s, e)"""
    ns = s
    while ns > 0 and not is_end(t, ns - 1) and t[ns - 1] not in BULLETS and t[ns - 2:ns] != "\n\n":
        ns -= 1
    while ns < s and (t[ns] in " \n\u201d" + BULLETS or re.match(r"\d+\s", t[ns:s])):   # list glyphs, footnote numbers
        ns += re.match(r"\d+\s", t[ns:s]).end() if re.match(r"\d+\s", t[ns:s]) else 1
    ne = e
    while ne < len(t) and not is_end(t, ne) and t[ne:ne + 2] != "\n\n" and t[ne] not in BULLETS:
        ne += 1
    if ne < len(t) and is_end(t, ne):
        ne += 1
    return ns, ne


def main():
    chunks = {c["citation_id"]: c["text"] for c in map(json.loads, open(f"{DEP}/doctrine_chunks.jsonl"))}
    cards = json.load(open(f"{ADJ}/cards.json"))
    in_adj = {q["qid"] for c in cards for q in c["questions"] if q["flagged"]}
    rows, cnt = [], Counter()
    for it in map(json.loads, open(f"{DEP}/items.jsonl")):
        for q in it["questions"]:
            p = q.get("provenance") or {}
            if "char_start" not in p:
                continue
            t, s, e = chunks[p["citation_id"]], p["char_start"], p["char_end"]
            assert t[s:e] == q["answer"], q["qid"]                        # offsets are exact in v1.1
            cs, ce = starts_clipped(t, s), ends_clipped(t, e, q["answer"])
            cnt["cited"] += 1
            if not (cs or ce):
                continue
            ns, ne = extend(t, s if cs else s, e if ce else e)
            ns, ne = (ns if cs else s), (ne if ce else e)
            added = len(t[ns:s].split()) + len(t[e:ne].split())
            extra = (t[ns:s] + t[e:ne]).strip()
            tail = t[e:ne].rstrip()
            kind = ("not_clipped" if ns == s and ne == e else
                    "punctuation_only" if not re.sub(r"[.!?\s]", "", extra) else
                    "manual" if re.search(r"(:|\u2014|\u2013|\b[Oo][Rr]|\band|\d\.|\b[a-z]\.)$", tail) else
                    "crosses_page_header" if re.search(r"Guidelines 20\d\d|^\s*\d+\s*$", t[ns:ne], re.M) else
                    "adds_words")
            if kind == "not_clipped":
                continue
            r = {"qid": q["qid"], "type": q["type"], "citation_id": p["citation_id"], "clipped_start": cs,
                 "clipped_end": ce, "answer": q["answer"], "proposed": t[ns:ne], "char_start": ns, "char_end": ne,
                 "added_words": added, "kind": kind, "in_adjudication": q["qid"] in in_adj,
                 "auto": kind == "punctuation_only" and q["qid"] not in in_adj}
            r["decision"] = ("adjudication" if r["in_adjudication"] else DECISION.get(kind))
            if kind == "manual" and "tachycardic or" in r["proposed"]:
                r["decision"] = "follow_rule_vitals_gated_indication"
            assert t[r["char_start"]:r["char_end"]] == r["proposed"]
            rows.append(r)
            cnt["clipped_start"] += cs; cnt["clipped_end"] += ce; cnt["clipped_any"] += 1
            cnt["in_adjudication"] += r["in_adjudication"]; cnt["auto_proposal"] += r["auto"]
            cnt["decision:" + r["decision"]] += 1
            cnt["kind:" + kind + (":adj" if r["in_adjudication"] else "")] += 1
    json.dump({"summary": cnt, "rows": rows}, open(OUT, "w"), indent=1, ensure_ascii=False)
    print(dict(cnt))
    if "-v" in sys.argv:
        for r in rows[:int(sys.argv[-1])]:
            print(f"\n{r['qid']} start={r['clipped_start']} end={r['clipped_end']} +{r['added_words']}w adj={r['in_adjudication']}"
                  f"\n  OLD: {r['answer']!r}\n  NEW: {r['proposed']!r}")


if __name__ == "__main__":
    main()
