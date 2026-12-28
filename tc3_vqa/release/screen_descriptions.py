# Screen of model-written frame descriptions for text that could identify a person: names read from
# name tapes or badges, and social-media handles in watermarks. Matching text is replaced by a marker; organization and
# product names are left. Script screen only (2026-12-24): no person read the descriptions.
# Use: redact(text) -> (text, number of replacements); find(text) -> list of remaining matches (must be empty after redact).
import re

NAME = r"[A-Z][A-Za-z'’-]{2,}"
RULES = [
    (re.compile(r"((?:name ?tape|name ?badge|name ?tag|name ?patch|name ?strip)\s*(?:reads|reading|:)?\s*[\"'“‘]?)(%s)([\"'”’]?)" % NAME, re.I), r"\1[name removed]\3"),
    (re.compile(r"(uniform marked\s*[\"'“‘])(%s)([\"'”’])" % NAME), r"\1[name removed]\3"),
    (re.compile(r"@[A-Za-z0-9_][A-Za-z0-9_.…]+"), "[handle removed]"),
]
MARKERS = ("[name removed]", "[handle removed]")
CHECK = re.compile(r"(?:name ?tape|name ?badge|name ?tag|name ?patch|name ?strip)[^.]{0,30}[A-Z]{3,}|uniform marked|@[A-Za-z0-9_][A-Za-z0-9_.…]+", re.I)


def redact(text):
    n = 0
    for pat, sub in RULES:
        text, k = pat.subn(sub, text)
        n += k
    return text, n


def find(text):
    """matches that are not already replaced by a marker"""
    return [m.group(0) for m in CHECK.finditer(text) if not any(k in text[m.start():m.end() + 20] for k in MARKERS)]


def redact_obj(o):
    """redacts every string inside a JSON-like object in place of the original; returns (object, replacements)"""
    if isinstance(o, str):
        return redact(o)
    if isinstance(o, list):
        out = [redact_obj(x) for x in o]
        return [x for x, _ in out], sum(k for _, k in out)
    if isinstance(o, dict):
        out = {k: redact_obj(v) for k, v in o.items()}
        return {k: v for k, (v, _) in out.items()}, sum(k for _, k in out.values())
    return o, 0
