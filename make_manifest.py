"""Build data/manifest.csv: one row per PDF, with the facts we'll attach to every chunk.

    uv run make_manifest.py

Why a manifest? The chunks themselves don't know which policy they came from. When a user
asks "Does Optima Restore cover cataract?", we must filter to that plan's chunks BEFORE searching,
and every answer must cite insurer + plan + UIN + page. The UIN (Unique Identification Number,
given by IRDAI to every insurance product) is what proves which exact product version we read.

Insurer and plan come from the PLANS table below (file names are too messy to parse reliably).
The UIN is read from the PDF itself, so it can't be typed wrong.
"""

import csv
import re
from pathlib import Path

import pdfplumber

POLICY_DIR = Path("data/policies")
MANIFEST = Path("data/manifest.csv")

# file-name fragment (lowercase) -> (insurer, plan, product_type)
PLANS = {
    "hdfc_arogya-sanjeevani": ("HDFC ERGO", "Arogya Sanjeevani", "indemnity"),
    "hdfc_ergo_easyhealth": ("HDFC ERGO", "Easy Health", "indemnity"),
    "hdfc_ergo_optimarestore": ("HDFC ERGO", "Optima Restore", "indemnity"),
    "hdfc_ergo_my_health_women_suraksha": ("HDFC ERGO", "my:health Women Suraksha", "fixed_benefit"),
    "hdfc_ergo_myhealth-critical-suraksha-plus": ("HDFC ERGO", "my:health Critical Suraksha Plus", "fixed_benefit"),
    "star_health_accident_care": ("Star Health", "Accident Care Individual", "personal_accident"),
    "star_health_arogya_sanjeevani": ("Star Health", "Arogya Sanjeevani", "indemnity"),
    "star_health_assure": ("Star Health", "Assure", "indemnity"),
    "star_health_family_health_optima": ("Star Health", "Family Health Optima", "indemnity"),
    "star_health_medi_classic": ("Star Health", "Medi Classic (Individual)", "indemnity"),
    "tata_aig_arogya_sanjeevani": ("Tata AIG", "Arogya Sanjeevani", "indemnity"),
    "tata_aig_gcs_plus": ("Tata AIG", "Group Credit Secure Plus", "group_credit"),
    "tata_aig_group_credit_secure_plus": ("Tata AIG", "Group Credit Secure Plus", "group_credit"),
    "tata_aig_medicare_platinum": ("Tata AIG", "MediCare Platinum", "indemnity"),
    "tata_aig_medicare_premier": ("Tata AIG", "MediCare Premier", "indemnity"),
    "tata_aig_medicare_select": ("Tata AIG", "MediCare Select", "indemnity"),
}

# IRDAI UINs look like HDFHLIP20175V011920: insurer code + line of business + number + V + version.
UIN = re.compile(r"\b[A-Z]{3,}[A-Z0-9]{8,}V\d{6}\b")


def find_plan(name: str) -> tuple[str, str, str] | None:
    name = name.lower()
    for fragment, info in PLANS.items():
        if name.startswith(fragment):
            return info
    return None


def doc_type(name: str) -> str:
    name = name.lower()
    if "cis" in name or "customer_information" in name:
        return "cis"
    if "additional" in name:
        return "additional_wording"
    return "policy_wording"


def find_uin(path: Path) -> str:
    """Most frequent UIN in the first 5 pages (the product's own UIN is printed on every page;
    other UINs, e.g. of add-ons, appear only once or twice)."""
    with pdfplumber.open(path) as pdf:
        text = "\n".join(p.extract_text() or "" for p in pdf.pages[:5])
    found = UIN.findall(text)
    return max(set(found), key=found.count) if found else ""


if __name__ == "__main__":
    rows, unknown = [], []
    for pdf_path in sorted(POLICY_DIR.glob("*.pdf")):
        info = find_plan(pdf_path.name)
        if info is None:
            unknown.append(pdf_path.name)
            continue
        insurer, plan, product_type = info
        rows.append({"file": pdf_path.name, "insurer": insurer, "plan": plan, "uin": find_uin(pdf_path),
                     "doc_type": doc_type(pdf_path.name), "product_type": product_type})

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "insurer", "plan", "uin", "doc_type", "product_type"])
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(f"{r['uin'] or '!! NO UIN':22} {r['doc_type']:18} {r['product_type']:17} {r['insurer']} - {r['plan']}")
    if unknown:
        print("\nNot in PLANS (add them, or remove the file):", *unknown, sep="\n  ")
    print(f"\n{len(rows)} files -> {MANIFEST}")