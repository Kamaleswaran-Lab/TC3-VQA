# Names the document behind each shipped doctrine chunk (title, identifier, date, file), so that an answer quoted from
# a Joint Trauma System archive can be traced to one guideline and not only to the archive.
# How it is established: the corpus keeps one processed chunk file per source PDF; the file that holds a chunk with the
# same citation id and text names the PDF. Title, identifier and date of each PDF are listed below as printed in the
# document and are checked against the PDF text when this file is run as a script.
from tc3_vqa.paths import CORPUS, RELEASE
import glob, json, os, re

CORPUS = CORPUS
JTS_ISSUER = "Joint Trauma System"
# PDF file stem -> (title as printed, identifier, date as printed, ISO date)
DOCS = {
    "Airway_Management_in_Trauma_28_Jan_2026_ID39": ("Airway Management in Trauma", "JTS CPG ID 39", "28 Jan 2026", "2026-01-28"),
    "Damage_Control_Resuscitation_PFC_01_Oct_2018_ID73": ("Damage Control Resuscitation (DCR) in Prolonged Field Care (PFC)", "JTS CPG ID 73", "01 Oct 2018", "2018-10-01"),
    "Damage_Control_Resuscitation_12_Jul_2019_ID18": ("Damage Control Resuscitation", "JTS CPG ID 18", "12 Jul 2019", "2019-07-12"),
    "Documentation_Requirements_for_Combat_Casualty_Care_18_Sep_2020_ID11": ("Documentation Requirements for Combat Casualty Care", "JTS CPG ID 11", "18 Sep 2020", "2020-09-18"),
    "Emergent_Resuscitative_Thoracotomy_ERT_18_Jul_2018_ID20": ("Emergent Resuscitative Thoracotomy (ERT)", "JTS CPG ID 20", "18 Jul 2018", "2018-07-18"),
    "High_Bilateral_Amputations_Dismounted_Complex_Blast_Injury_05_Aug_2024_ID22_v1.2": ("High Bilateral Amputations and Dismounted Complex Blast Injury", "JTS CPG ID 22", "05 Aug 2024", "2024-08-05"),
    "High_Bilateral_Amputations_Dismounted _Complex_Blast_Injury_05_Aug_2024_ID22": ("High Bilateral Amputations and Dismounted Complex Blast Injury", "JTS CPG ID 22", "05 Aug 2024", "2024-08-05"),
    "Prolonged_Casualty_Care_Guidelines_21_Dec_2021_ID91": ("Prolonged Casualty Care Guidelines", "JTS CPG ID 91", "21 Dec 2021", "2021-12-21"),
    "Nursing_Interventions_PCC_08_July_2025_ID70_v1.1": ("Nursing Interventions, Wound Care, and Splint Management in Prolonged Casualty Care", "JTS CPG ID 70", "08 July 2025", "2025-07-08"),
    "NPWT CPG Final 26 Feb25": ("Critical Care Air Transport Clinical Practice Guideline: Negative Pressure Wound Therapy", "JTS CPG ID 49", "26 Feb 2025", "2025-02-26"),
    # no CPG identifier and no publication date are printed in this document; the title page gives the fiscal year
    "CoERCCC Guidelines FY26": ("Joint En Route Care Guidelines FY26 (Committee on En Route Combat Casualty Care)", "", "FY26", "FY2026"),
}
SINGLE = {   # sources that are one document
    "atp_4_02_11_casualty_response": ("ATP 4-02.11, Casualty Response, Tactical Combat Casualty Care, and First Aid", "ATP 4-02.11 (ARN46159)",
                                      "2026-03-23", "ARN46159-ATP_4-02.11-000-WEB-1.pdf", "Headquarters, Department of the Army"),
    "tccc_guidelines_2024_01_25": ("Tactical Combat Casualty Care (TCCC) Guidelines", "", "2024-01-25", "tccc_guidelines_2024_01_25.pdf",
                                   "Committee on Tactical Combat Casualty Care"),
    "tccc_guidelines_medical_personnel": ("Tactical Combat Casualty Care (TCCC) Guidelines for Medical Personnel", "", "2021-12-15",
                                          "tccc_guidelines_medical_personnel.pdf", "Committee on Tactical Combat Casualty Care"),
}
_cache = {}


def _processed(source_id):
    if source_id not in _cache:
        _cache[source_id] = {os.path.basename(f)[:-len(".chunks.json")]: json.load(open(f))
                             for f in glob.glob(f"{CORPUS}/processed/{source_id}/*.chunks.json")}
    return _cache[source_id]


def document_fields(chunk):
    s = chunk["source_id"]
    if s in SINGLE:
        t, i, d, f, who = SINGLE[s]
        return {"document_title": t, "document_id": i, "document_date": d, "document_file": f, "issuing_body": who}
    hits = [stem for stem, rows in _processed(s).items()
            if any(r["citation_id"] == chunk["citation_id"] and r["text"] == chunk["text"] for r in rows)]
    assert len(hits) == 1, (chunk["citation_id"], hits)          # exactly one PDF of the archive holds the chunk
    t, i, _, iso = DOCS[hits[0]]
    return {"document_title": t, "document_id": i, "document_date": iso, "document_file": hits[0] + ".pdf", "issuing_body": JTS_ISSUER}


def check_pdfs():
    """Title, identifier and date of every listed JTS document occur in the text of its PDF."""
    import fitz
    for stem, (title, cid, printed, _) in DOCS.items():
        fs = glob.glob(f"{CORPUS}/raw/jts_*/**/{glob.escape(stem)}.pdf", recursive=True)
        assert fs, stem
        text = re.sub(r"\s+", " ", " ".join(p.get_text() for p in fitz.open(fs[0])))
        flat = re.sub(r"[^a-z0-9]", "", text.lower())
        words = re.sub(r"[^a-z0-9]", "", re.sub(r"\(Committee.*\)|Critical Care Air Transport Clinical Practice Guideline:|\((DCR|PFC|ERT)\)", "", title).lower())
        ok_title = words in flat or all(re.sub(r"[^a-z0-9]", "", w.lower()) in flat for w in title.split())
        ok_id = (not cid) or re.search(r"CPG ID: ?%s\b" % cid.split()[-1], text)
        ok_date = printed in text
        print(f"{stem}: title {bool(ok_title)}, id {bool(ok_id)}, date {bool(ok_date)}")
        assert ok_title and ok_id and ok_date, stem


if __name__ == "__main__":
    check_pdfs()
    dep = RELEASE
    for c in map(json.loads, open(f"{dep}/data/doctrine_chunks.jsonl")):
        print(c["citation_id"][:60], "->", document_fields(c))
