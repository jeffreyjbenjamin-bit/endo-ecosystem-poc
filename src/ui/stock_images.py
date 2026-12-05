"""Free-licence topic photos for the Home page cards.

Key Developments and Recent search results use one of these photos instead of
the publisher's own preview picture. Each is public domain (US government
works: NCI, NIH, NHGRI, FDA, US Air Force) or CC0 on Wikimedia Commons, so no
licence fee or permission is needed; the credit shows when you hover a photo.

pick_images() matches each article's text to a topic by keywords, and never
uses the same photo twice in one section.
"""

from __future__ import annotations

import re
from typing import Dict, List

_THUMB = "https://upload.wikimedia.org/wikipedia/commons/thumb/"
_PAGE = "https://commons.wikimedia.org/wiki/File:"
WIDTH = 500  # Wikimedia serves thumbnails at standard widths only (e.g. 500)


def _img(key, path, credit, licence, pattern) -> Dict[str, object]:
    name = path.rsplit("/", 1)[-1]
    return {
        "key": key,
        "url": f"{_THUMB}{path}/{WIDTH}px-{name}",
        "page": _PAGE + name,
        "credit": f"{credit} · {licence} · Wikimedia Commons",
        "re": re.compile(pattern, re.I),
    }


IMAGES: List[Dict[str, object]] = [
    _img(
        "medication",
        "c/ca/Tamoxifen_Raloxifen_nci-vol-2738-300.jpg",
        "Bill Branson, National Cancer Institute",
        "Public domain",
        r"\b(drug|therap|hormon|gnrh|elagolix|relugolix|linzagolix|dienogest|"
        r"progest|contracept|pill|medicat|pharmac|dos(e|ing)|antagonist|agonist|"
        r"analgesic|nsaid|opioid)",
    ),
    _img(
        "imaging",
        "1/13/Medical_ultrasound_examination.JPG",
        "Christopher Hubenthal, U.S. Air Force",
        "Public domain",
        r"\b(imaging|ultrasound|sonograph|mri\b|magnetic resonance|scan|spect|"
        r"pet\b|radiolog|tracer|non-?invasive detect)",
    ),
    _img(
        "genetics",
        "1/13/DNA_Double_Helix_by_NHGRI.jpg",
        "National Human Genome Research Institute",
        "Public domain",
        r"\b(gene|genetic|genom|polygenic|gwas|heritab|variant|dna\b|epigen|"
        r"methylation|hereditar)",
    ),
    _img(
        "surgery",
        "c/c3/Laparoscopic_stomach_surgery.jpg",
        "Samuel Bendet, U.S. Air Force",
        "Public domain",
        r"\b(surg|laparoscop|excision|ablation|hysterectom|operat|resection|"
        r"robotic|cystectom)",
    ),
    _img(
        "fertility",
        "7/7f/Pregnant_woman_holds_white_babygrow_sleeper.jpg",
        "Petr Kratochvil",
        "CC0",
        r"\b(fertil|infertil|ivf|in vitro fertili|pregnan|concept|embryo|"
        r"ovarian reserve|amh\b|birth|obstetric|assisted reproduct)",
    ),
    _img(
        "biomarker",
        "e/e0/378th_EMDS_hosts_Walking_Blood_Bank_Pre-screening_%289006793%29.jpg",
        "Kevin Dunkleberger, U.S. Air Force",
        "Public domain",
        r"\b(blood|serum|plasma|biomarker|marker|assay|ca-?125|saliva|urine|"
        r"micro-?rna|mirna|diagnostic test)",
    ),
    _img(
        "cells",
        "6/6d/Stem_Cell_Research_%280469%29_%2813978780572%29.jpg",
        "U.S. Food and Drug Administration",
        "Public domain",
        r"\b(stem cell|cell|organoid|tissue|lesion|angiogen|immun|inflamm|"
        r"macrophage|menstrual|endometrial)",
    ),
    _img(
        "molecular",
        "6/6f/NHGRI_researcher_uses_a_pipette_to_remove_DNA_from_a_micro_test_tube.jpg",
        "Maggie Bartlett, NHGRI",
        "Public domain",
        r"\b(rna\b|sequenc|transcript|single-cell|omics|proteom|protein|molecular|"
        r"pathway|receptor)",
    ),
    _img(
        "lab",
        "0/07/Researcher_uses_pipettes.jpg",
        "Rhoda Baer, National Cancer Institute",
        "Public domain",
        r"\b(laborator|preclinical|mouse|mice|animal model|in vitro|experiment|"
        r"mechanism|research)",
    ),
    _img(
        "digital",
        "e/e4/Stethoscope_and_Laptop_Computer_-_Nci-vol-9713-300.jpg",
        "Daniel Sone, National Cancer Institute",
        "Public domain",
        r"\b(ai\b|artificial intelligence|machine learning|algorithm|digital|"
        r"\bapp\b|telehealth|online|software|predict|electronic health|wearable)",
    ),
    _img(
        "trials",
        "3/33/Data_Graphics%2C_Medical_Resarch_%26_Public_Health.jpg",
        "U.S. Food and Drug Administration",
        "Public domain",
        r"\b(trial|phase [1-4i]|fda|approv|regulat|policy|public health|"
        r"meta-analys|systematic review|cohort|data)",
    ),
    _img(
        "health_system",
        "6/6d/Corridor_on_the_second_level_-_N%C3%84L_hospital_1.jpg",
        "W.carter",
        "CC0",
        r"\b(hospital|health system|insurance|access|cost|econom|burden|payer|"
        r"reimburs|nhs\b|health service|spending)",
    ),
    _img(
        "diagnosis",
        "3/36/Woman_consults_with_doctor.jpg",
        "Rhoda Baer, National Cancer Institute",
        "Public domain",
        r"\b(diagnos|delay|referral|primary care|screen|misdiagnos|"
        r"gynecolog|gynaecolog)",
    ),
    _img(
        "patient_care",
        "0/0c/Doctor_talking_with_a_patient.jpg",
        "National Cancer Institute",
        "Public domain",
        r"\b(patient|clinic|physician|counsel|quality of life|symptom|pain|"
        r"management|care\b)",
    ),
    _img(
        "education",
        "8/8e/Nurse_educating_patient.jpg",
        "Bill Branson, National Cancer Institute",
        "Public domain",
        r"\b(educat|awareness|support|guideline|recommendation|self-manag|survey|"
        r"advocacy|questionnaire)",
    ),
]

# Used, in order, when an article matches no topic (or every match is taken)
_DEFAULT_ORDER = [
    "patient_care",
    "lab",
    "diagnosis",
    "trials",
    "education",
    "digital",
    "cells",
]
_BY_KEY = {i["key"]: i for i in IMAGES}


def _score(img: Dict[str, object], headline: str, body: str) -> int:
    rx = img["re"]
    return 3 * len(rx.findall(headline or "")) + len(rx.findall(body or ""))


def pick_images(items: List[Dict[str, str]]) -> List[Dict[str, object]]:
    """One photo per item ({"headline", "body"}), best topic match first,
    no photo repeated within the list."""
    used: set = set()
    out: List[Dict[str, object]] = []
    for it in items:
        ranked = sorted(
            (
                (_score(img, it.get("headline", ""), it.get("body", "")), n, img)
                for n, img in enumerate(IMAGES)
            ),
            key=lambda t: (-t[0], t[1]),
        )
        choice = next(
            (img for s, _, img in ranked if s > 0 and img["key"] not in used), None
        )
        if choice is None:
            choice = next(
                (_BY_KEY[k] for k in _DEFAULT_ORDER if k not in used),
                next((img for img in IMAGES if img["key"] not in used), IMAGES[0]),
            )
        used.add(choice["key"])
        out.append(choice)
    return out
