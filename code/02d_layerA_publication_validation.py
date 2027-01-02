#!/usr/bin/env python3
"""
Layer A 50-Trial Publication Validation Script
Draws a seeded random subsample (seed=20261229, n=50) from verified oncology master protocols
with linked ClinicalTrials.gov RESULT or DERIVED PubMed IDs, queries NCBI PubMed abstracts
and open-access Europe PMC full-text XML bodies, and quantifies registry under-reporting of
Bayesian, hierarchical, EXNEX, adaptive/MAMS, and Simon two-stage designs.
"""
import csv
import gzip
import json
import random
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data_raw"
RES = BASE / "results"
UA = {"User-Agent": "PanCancer-MasterProtocol-Audit/1.0 (academic-research)"}

PATTERNS = {
    "exnex": re.compile(r"\bexnex\b|exchangeability[-\s]+nonexchangeability", re.I),
    "bhm_borrow": re.compile(
        r"bayesian\s+hierarchical|hierarchical\s+(?:bayesian\s+)?model|hierarchical\s+borrowing|"
        r"information\s+borrowing|borrow\w*\s+(?:information|strength)\s+across|commensurate\s+prior|"
        r"power\s+prior|bayesian\s+model\s+averaging|calibrated\s+bayesian", re.I
    ),
    "bayesian_other": re.compile(
        r"\bbayesian\b|\bboin\b|\bcrm\b|continual\s+reassessment|\bblrm\b|"
        r"bayesian\s+optimal\s+interval|posterior\s+probabilit", re.I
    ),
    "simon_2stage": re.compile(r"simon(?:'s|\s+two[-\s]+stage|\s+2[-\s]+stage|\s+optimal|\s+minimax)", re.I),
    "adaptive_mams": re.compile(
        r"\bmams\b|multi[-\s]+arm\s+multi[-\s]+stage|response[-\s]+adaptive|"
        r"adaptive\s+(?:randomiz|design|platform|enrichment|group\s+sequential|futility)", re.I
    ),
}


def fetch_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def classify_text(txt: str) -> dict:
    return {k: bool(p.search(txt)) for k, p in PATTERNS.items()}


def main():
    raw_ct = RAW / "ctgov_master_protocols_2010_2026.json.gz"
    layer_a_csv = RES / "layerA_master_protocols.csv"
    if not raw_ct.exists() or not layer_a_csv.exists():
        raise FileNotFoundError("Run 01_download_full_data.py and 02_analyze_master_protocols.py first.")

    with open(layer_a_csv, encoding="utf-8") as f:
        la_rows = {r["nct_id"]: r for r in csv.DictReader(f)}

    with gzip.open(raw_ct, "rt", encoding="utf-8") as f:
        raw_studies = json.load(f).get("studies", [])

    eligible = []
    for st in raw_studies:
        ps = st.get("protocolSection", {})
        nct = ps.get("identificationModule", {}).get("nctId", "")
        if nct not in la_rows:
            continue
        refs = ps.get("referencesModule", {}).get("references", []) or []
        pmids = [r.get("pmid") for r in refs if r.get("pmid") and r.get("type") in ("RESULT", "DERIVED")]
        if pmids:
            eligible.append((nct, pmids[:3]))

    eligible.sort(key=lambda x: x[0])
    rng = random.Random(20261229)
    sample = rng.sample(eligible, min(50, len(eligible)))
    print(f"Eligible trials with RESULT/DERIVED PMIDs: {len(eligible)} | Sampled: {len(sample)}")

    rows_out = []
    for nct, pmids in sample:
        reg_row = la_rows[nct]
        reg_hit = str(reg_row.get("any_adv_stat_expanded", "")).lower() == "true"
        pmid = pmids[0]
        abs_txt = ""
        full_txt = ""
        pmcid = ""
        try:
            xml_abs = fetch_text(
                f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={pmid}&retmode=xml"
            )
            root = ET.fromstring(xml_abs)
            abs_txt = " ".join("".join(el.itertext()) for el in root.findall(".//AbstractText"))
            for aid in root.findall(".//ArticleId"):
                if aid.attrib.get("IdType") == "pmc":
                    pmcid = (aid.text or "").strip()
            time.sleep(0.35)
        except Exception:
            pass

        if pmcid:
            try:
                ft_xml = fetch_text(
                    f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
                )
                ft_root = ET.fromstring(ft_xml)
                full_txt = " ".join("".join(el.itertext()) for el in ft_root.findall(".//body"))
                time.sleep(0.25)
            except Exception:
                full_txt = ""

        combined = f"{abs_txt}\n{full_txt}"
        flags = classify_text(combined)
        rows_out.append({
            "nct_id": nct,
            "pmid": pmid,
            "pmcid": pmcid,
            "has_fulltext": bool(full_txt.strip()),
            "registry_expanded_hit": reg_hit,
            "pub_any_adv_stat": any(flags.values()),
            "pub_exnex": flags["exnex"],
            "pub_bhm_borrow": flags["bhm_borrow"],
            "pub_bayesian_other": flags["bayesian_other"],
            "pub_simon_2stage": flags["simon_2stage"],
            "pub_adaptive_mams": flags["adaptive_mams"],
        })

    out_csv = RES / "layerA_50trial_publication_validation.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(f"Wrote {out_csv} ({len(rows_out)} trials)")


if __name__ == "__main__":
    main()
