#!/usr/bin/env python3
"""
Pan-Cancer Master Protocol Audit — Step 0 Live API Probe
Verifies exact live schemas, counts, molecular profiles, and FDA SPL Section 14 tables before locking protocol.
"""
import json
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "PanCancer-MasterProtocol-Audit/1.0 (academic-research)"}


def get_json(url, timeout=30):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    print("=== 1. ClinicalTrials.gov v2 Master Protocol Probe ===")
    queries = {
        "basket_agnostic": '("basket trial" OR "basket study" OR "tissue-agnostic" OR "tumor-agnostic" OR "tumour-agnostic" OR "histology-agnostic" OR "pan-tumor" OR "pan-cancer")',
        "umbrella_master": '("umbrella trial" OR "umbrella study" OR "master protocol" OR "platform trial" OR "NCI-MATCH" OR "TAPUR" OR "MyPathway" OR "KEYNOTE-158" OR "DESTINY-PanTumor")',
    }
    for name, q in queries.items():
        params = urllib.parse.urlencode({
            "query.cond": "cancer OR neoplasm OR tumor OR malignancy OR carcinoma OR leukemia OR lymphoma OR melanoma OR sarcoma",
            "query.term": q,
            "filter.advanced": "AREA[StudyType]INTERVENTIONAL AND AREA[StartDate]RANGE[2010-01-01,2026-12-31]",
            "countTotal": "true",
            "pageSize": 5,
        })
        d = get_json(f"https://clinicaltrials.gov/api/v2/studies?{params}")
        print(f"  CT.gov {name}: totalCount = {d.get('totalCount')}")
        time.sleep(0.3)

    print("\n=== 2. openFDA Tissue-Agnostic + Zenocutuzumab SPL Probe ===")
    drugs = [
        ("pembrolizumab", "KEYTRUDA"),
        ("larotrectinib", "VITRAKVI"),
        ("entrectinib", "ROZLYTREK"),
        ("repotrectinib", "AUGTYRO"),
        ("dabrafenib", "TAFINLAR"),
        ("trametinib", "MEKINIST"),
        ("selpercatinib", "RETEVMO"),
        ("dostarlimab", "JEMPERLI"),
        ("fam-trastuzumab deruxtecan", "ENHERTU"),
        ("zenocutuzumab", "BIZENGRI"),
    ]
    for gen, brand in drugs:
        q = urllib.parse.quote(f'openfda.brand_name:"{brand}"')
        try:
            d = get_json(f"https://api.fda.gov/drug/label.json?search={q}&limit=2")
            res = d.get("results", [])
            cs_len = len(" ".join(res[0].get("clinical_studies", []))) if res else 0
            tbl_n = len(res[0].get("clinical_studies_table", [])) if res else 0
            ind_len = len(" ".join(res[0].get("indications_and_usage", []))) if res else 0
            print(f"  FDA {brand:10s} ({gen:26s}): hits={len(res)}, ind_chars={ind_len}, cs_chars={cs_len}, cs_tables={tbl_n}")
        except Exception as e:
            print(f"  FDA {brand:10s} ERROR: {e}")
        time.sleep(0.25)

    print("\n=== 3. cBioPortal 5-Stratum Pan-Cancer Probe ===")
    studies = ["msk_impact_50k_2026", "pan_origimed_2020", "pancan_pcawg_2020", "pog570_bcgsc_2020"]
    for sid in studies:
        st = get_json(f"https://www.cbioportal.org/api/studies/{sid}")
        profs = get_json(f"https://www.cbioportal.org/api/studies/{sid}/molecular-profiles")
        attrs = get_json(f"https://www.cbioportal.org/api/studies/{sid}/clinical-attributes")
        attr_ids = [a["clinicalAttributeId"] for a in attrs if any(k in a["clinicalAttributeId"].upper() for k in ("CANCER", "ONCO", "MSI", "TMB", "SAMPLE_TYPE", "PURIT"))]
        prof_ids = [(p["molecularProfileId"], p["molecularAlterationType"]) for p in profs]
        print(f"  {sid:22s}: samples={st.get('allSampleCount')}, profiles={prof_ids}")
        print(f"     key attrs={attr_ids[:15]}")
        time.sleep(0.25)

    all_st = get_json("https://www.cbioportal.org/api/studies")
    tcga = [s for s in all_st if s["studyId"].endswith("_tcga_pan_can_atlas_2018")]
    print(f"  TCGA PanCanAtlas 2018: {len(tcga)} studies, total samples = {sum(s.get('allSampleCount', 0) for s in tcga)}")
    if tcga:
        sid0 = tcga[0]["studyId"]
        profs0 = get_json(f"https://www.cbioportal.org/api/studies/{sid0}/molecular-profiles")
        attrs0 = get_json(f"https://www.cbioportal.org/api/studies/{sid0}/clinical-attributes")
        attr_ids0 = [a["clinicalAttributeId"] for a in attrs0 if any(k in a["clinicalAttributeId"].upper() for k in ("CANCER", "ONCO", "MSI", "TMB", "SAMPLE_TYPE", "SUBTYPE"))]
        print(f"     sample TCGA ({sid0}) profiles={[(p['molecularProfileId'], p['molecularAlterationType']) for p in profs0]}")
        print(f"     sample TCGA attrs={attr_ids0[:15]}")


if __name__ == "__main__":
    main()
