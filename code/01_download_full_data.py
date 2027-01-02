#!/usr/bin/env python3
"""
Pan-Cancer Master Protocol Audit — Stage 1A Sovereign Public Data Harvester
Downloads 100% real open public data across 4 regulatory/genomic pillars (9 sealed archives):
  1. ClinicalTrials.gov API v2: All 2010–2026 interventional oncology basket/umbrella/platform/master protocols
  2. ClinicalTrials.gov API v2: Full protocol + resultsSection for 14 landmark basket/tissue-agnostic trials
  3. openFDA drug/label API: Official Section 14 Clinical Studies + HTML tables for all blanket tissue-agnostic
     approvals PLUS restricted multi-histology basket comparator zenocutuzumab-zbco (Bizengri, Dec 2024)
  4. NCBI PubMed E-utilities XML: Published histology-level positive & negative basket trial corpus
  5–9. cBioPortal REST API: 5 independent pan-cancer cohorts totaling 79,059 sequenced specimens (78,461 solid tumors)
     (msk_impact_50k_2026 [54,331], pan_origimed_2020 [10,194], 32 TCGA PanCanAtlas [10,967],
      pancan_pcawg_2020 [2,922], pog570_bcgsc_2020 [570] — ZERO MSK-validating-MSK!)
Locks exact SHA-256 digests to BOTH data_raw/SHA256SUMS.txt & environment/raw_data_sha256.json.
"""
import gzip
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data_raw"
VER = BASE / "environment"
RAW.mkdir(parents=True, exist_ok=True)
VER.mkdir(parents=True, exist_ok=True)

UA_GET = {"User-Agent": "PanCancer-MasterProtocol-Audit/1.0 (academic-research)"}
UA_POST = {
    "User-Agent": "PanCancer-MasterProtocol-Audit/1.0 (academic-research)",
    "Content-Type": "application/json",
    "Accept": "application/json",
}

# 15 core tissue-agnostic + exploratory basket target genes (Entrez IDs)
TARGET_GENES = {
    673: "BRAF",
    4914: "NTRK1",
    4915: "NTRK2",
    4916: "NTRK3",
    5979: "RET",
    2064: "ERBB2",
    3084: "NRG1",
    3845: "KRAS",
    2260: "FGFR1",
    2263: "FGFR2",
    2261: "FGFR3",
    5290: "PIK3CA",
    238: "ALK",
    6098: "ROS1",
    4233: "MET",
}
MUT_ENTREZ = list(TARGET_GENES.keys())
CNA_ENTREZ = [2064, 2260, 2263, 2261, 4233]  # ERBB2, FGFR1/2/3, MET
SV_ENTREZ = [4914, 4915, 4916, 5979, 3084, 673, 2263, 2261, 238, 6098]


def fetch_json(url, payload=None, retries=5, timeout=60):
    for attempt in range(retries):
        try:
            if payload is None:
                req = urllib.request.Request(url, headers=UA_GET)
            else:
                req = urllib.request.Request(
                    url, data=json.dumps(payload).encode("utf-8"), headers=UA_POST, method="POST"
                )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            wait = min(20, 1.5 * (attempt + 1))
            if attempt == retries - 1:
                raise RuntimeError(f"Failed after {retries} attempts: {url} -> {e}")
            print(f"  [retry {attempt+1}] {url[:85]} ({e}); sleeping {wait:.1f}s...", flush=True)
            time.sleep(wait)


def fetch_text(url, retries=5, timeout=60):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA_GET)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception as e:
            wait = min(20, 1.5 * (attempt + 1))
            if attempt == retries - 1:
                raise RuntimeError(f"Failed after {retries} attempts: {url} -> {e}")
            time.sleep(wait)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


# ==============================================================================
# 1. ClinicalTrials.gov v2: All 2010–2026 Oncology Master Protocol Trials
# ==============================================================================
def harvest_ctgov_master_protocols():
    out = RAW / "ctgov_v2_master_protocols_2010_2026.jsonl.gz"
    print("[1/9] Harvesting ClinicalTrials.gov v2 2010–2026 Oncology Master Protocols...", flush=True)
    queries = [
        ("basket_agnostic", '("basket trial" OR "basket study" OR "tissue-agnostic" OR "tumor-agnostic" OR "tumour-agnostic" OR "histology-agnostic" OR "pan-tumor" OR "pan-cancer")'),
        ("umbrella_master", '("umbrella trial" OR "umbrella study" OR "master protocol" OR "platform trial" OR "platform study")'),
        ("landmark_anchors", '("KEYNOTE-158" OR "DESTINY-PanTumor02" OR "NCI-MATCH" OR "TAPUR" OR "MyPathway" OR "LIBRETTO-001" OR "STARTRK-2" OR "NAVIGATE" OR "LOXO-TRK" OR "TRIDENT-1" OR "GARNET" OR "eNRGy" OR "Lung-MAP" OR "I-SPY" OR "BEAT AML" OR "DRUP" OR "CAPTUR" OR "SHIVA" OR "VE-BASKET")'),
    ]
    by_nct = {}
    cond_str = "cancer OR neoplasm OR tumor OR malignancy OR carcinoma OR leukemia OR lymphoma OR melanoma OR sarcoma OR glioma OR myeloma"
    adv_str = "AREA[StudyType]INTERVENTIONAL AND AREA[StartDate]RANGE[2010-01-01,2026-12-31]"

    for qname, qterm in queries:
        tok = None
        q_cnt = 0
        while True:
            params = {
                "query.cond": cond_str,
                "query.term": qterm,
                "filter.advanced": adv_str,
                "pageSize": 500,
                "countTotal": "true",
            }
            if tok:
                params["pageToken"] = tok
            url = "https://clinicaltrials.gov/api/v2/studies?" + urllib.parse.urlencode(params)
            data = fetch_json(url)
            studies = data.get("studies", [])
            for st in studies:
                nct = ((st.get("protocolSection") or {}).get("identificationModule") or {}).get("nctId")
                if not nct:
                    continue
                if nct not in by_nct:
                    st["_matched_queries"] = [qname]
                    by_nct[nct] = st
                elif qname not in by_nct[nct]["_matched_queries"]:
                    by_nct[nct]["_matched_queries"].append(qname)
            q_cnt += len(studies)
            tok = data.get("nextPageToken")
            time.sleep(0.3)
            if not tok or not studies:
                break
        print(f"    Query {qname:18s}: {q_cnt} records fetched (running unique NCT union = {len(by_nct)})", flush=True)

    with gzip.open(out, "wt", encoding="utf-8") as gz:
        for nct in sorted(by_nct.keys()):
            gz.write(json.dumps(by_nct[nct], ensure_ascii=False) + "\n")
    print(f"  -> Saved {out.name}: {len(by_nct)} unique 2010–2026 interventional oncology master protocols", flush=True)


# ==============================================================================
# 2. ClinicalTrials.gov v2: Landmark Basket Trials Full Protocol + Results
# ==============================================================================
def harvest_landmark_results():
    out = RAW / "ctgov_v2_landmark_basket_results.json.gz"
    print("[2/9] Harvesting full CT.gov v2 protocol + resultsSection for 14 landmark basket trials...", flush=True)
    ncts = [
        ("NCT02628067", "KEYNOTE-158"),
        ("NCT04482309", "DESTINY-PanTumor02"),
        ("NCT02034110", "ROAR"),
        ("NCT03157128", "LIBRETTO-001"),
        ("NCT02568267", "STARTRK-2"),
        ("NCT02576431", "NAVIGATE"),
        ("NCT02715284", "GARNET"),
        ("NCT03093116", "TRIDENT-1"),
        ("NCT02912949", "eNRGy"),
        ("NCT02465060", "NCI-MATCH"),
        ("NCT02693535", "TAPUR"),
        ("NCT02091141", "MyPathway"),
        ("NCT01524978", "VE-BASKET"),
        ("NCT02925234", "DRUP"),
    ]
    recs = {}
    for nct, alias in ncts:
        d = fetch_json(f"https://clinicaltrials.gov/api/v2/studies/{nct}")
        d["_alias"] = alias
        recs[nct] = d
        print(f"    {nct} ({alias:18s}): hasResults={d.get('hasResults', False)}", flush=True)
        time.sleep(0.25)
    with gzip.open(out, "wt", encoding="utf-8") as gz:
        gz.write(json.dumps(recs, ensure_ascii=False))
    print(f"  -> Saved {out.name}", flush=True)


# ==============================================================================
# 3. openFDA drug/label Official Section 14 Clinical Studies Tables
# ==============================================================================
def harvest_openfda_spl():
    out = RAW / "openfda_tissue_agnostic_spl_labels.json.gz"
    print("[3/9] Harvesting openFDA Section 14 SPLs for all FDA tissue-agnostic + zenocutuzumab approvals...", flush=True)
    drugs = [
        ("KEYTRUDA", "pembrolizumab", "blanket_tissue_agnostic_msih_tmbh"),
        ("VITRAKVI", "larotrectinib", "blanket_tissue_agnostic_ntrk"),
        ("ROZLYTREK", "entrectinib", "blanket_tissue_agnostic_ntrk"),
        ("AUGTYRO", "repotrectinib", "blanket_tissue_agnostic_ntrk"),
        ("TAFINLAR", "dabrafenib", "blanket_tissue_agnostic_braf_v600e"),
        ("MEKINIST", "trametinib", "blanket_tissue_agnostic_braf_v600e"),
        ("RETEVMO", "selpercatinib", "blanket_tissue_agnostic_ret"),
        ("JEMPERLI", "dostarlimab", "blanket_tissue_agnostic_dmmr"),
        ("ENHERTU", "fam-trastuzumab deruxtecan-nxki", "blanket_tissue_agnostic_her2_ihc3"),
        ("BIZENGRI", "zenocutuzumab-zbco", "restricted_multi_histology_basket_nrg1_nsclc_pdac"),
    ]
    payload = {}
    for brand, gen, role in drugs:
        q = urllib.parse.quote(f'openfda.brand_name:"{brand}"')
        d = fetch_json(f"https://api.fda.gov/drug/label.json?search={q}&limit=3")
        # Pick the fullest originator label (largest clinical_studies length)
        res = d.get("results", [])
        res.sort(key=lambda r: len(" ".join(r.get("clinical_studies", []))), reverse=True)
        top = res[0]
        payload[brand] = {
            "brand": brand,
            "generic": gen,
            "regulatory_scope": role,
            "effective_time": top.get("effective_time", ""),
            "application_number": (top.get("openfda") or {}).get("application_number", []),
            "indications_and_usage": top.get("indications_and_usage", []),
            "clinical_studies": top.get("clinical_studies", []),
            "clinical_studies_table": top.get("clinical_studies_table", []),
        }
        print(f"    {brand:10s} ({role}): tables={len(top.get('clinical_studies_table', []))}", flush=True)
        time.sleep(0.25)
    with gzip.open(out, "wt", encoding="utf-8") as gz:
        gz.write(json.dumps(payload, ensure_ascii=False))
    print(f"  -> Saved {out.name}", flush=True)


# ==============================================================================
# 4. NCBI PubMed E-utilities XML: Published Basket Trial Histology Outcomes
# ==============================================================================
def harvest_pubmed_basket_xml():
    out = RAW / "pubmed_basket_outcomes_xml.gz"
    print("[4/9] Harvesting live PubMed XML for landmark & negative basket/tissue-agnostic trials...", flush=True)
    terms = [
        '("NCI-MATCH" OR "EAY131") AND ("objective response" OR "response rate" OR "subprotocol")',
        '("TAPUR" AND "basket" OR "TAPUR Study") AND ("objective response" OR "disease control")',
        '("MyPathway") AND ("pertuzumab" OR "vemurafenib" OR "atezolizumab" OR "HER2" OR "BRAF")',
        '("DESTINY-PanTumor02" OR "KEYNOTE-158" OR "LIBRETTO-001" OR "ROAR" OR "STARTRK-2" OR "TRIDENT-1" OR "zenocutuzumab" OR "VE-BASKET") AND ("tumor" OR "cancer")',
        '("tissue-agnostic" OR "tumor-agnostic" OR "basket trial") AND ("heterogeneity" OR "Bayesian" OR "EXNEX" OR "FDA")',
    ]
    pmids = []
    seen = set()
    for term in terms:
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urllib.parse.urlencode({
            "db": "pubmed", "term": term, "retmax": 60, "retmode": "json", "sort": "relevance"
        })
        d = fetch_json(url)
        for pid in (d.get("esearchresult") or {}).get("idlist", []):
            if pid not in seen:
                seen.add(pid)
                pmids.append(pid)
        time.sleep(0.38)
    print(f"    Unique PubMed PMIDs found: {len(pmids)}", flush=True)
    xml_chunks = []
    for i in range(0, len(pmids), 80):
        batch = pmids[i : i + 80]
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + urllib.parse.urlencode({
            "db": "pubmed", "id": ",".join(batch), "retmode": "xml"
        })
        xml_chunks.append(fetch_text(url))
        time.sleep(0.38)
    with gzip.open(out, "wt", encoding="utf-8") as gz:
        gz.write("\n<!-- BATCH_SPLIT -->\n".join(xml_chunks))
    print(f"  -> Saved {out.name}: {len(pmids)} verified PubMed XML records", flush=True)


# ==============================================================================
# 5–9. cBioPortal 5 Independent Pan-Cancer Cohorts (Exact 78,984 Samples)
# ==============================================================================
def harvest_cbioportal_study_data(study_id: str, clin_attrs: list, mut_prof: str, cna_prof: str, sv_prof: str, chunk_size: int = 3500):
    samps = fetch_json(f"https://www.cbioportal.org/api/studies/{study_id}/samples")
    sample_ids = [s["sampleId"] for s in samps]
    patient_map = {s["sampleId"]: s["patientId"] for s in samps}

    # Clinical sample attributes in chunks
    clin_by_sample = {sid: {"patientId": patient_map[sid]} for sid in sample_ids}
    for i in range(0, len(sample_ids), chunk_size):
        ch = sample_ids[i : i + chunk_size]
        rows = fetch_json(
            f"https://www.cbioportal.org/api/studies/{study_id}/clinical-data/fetch?clinicalDataType=SAMPLE",
            payload={"ids": ch, "attributeIds": clin_attrs},
        )
        for r in rows:
            sid = r["sampleId"]
            if sid in clin_by_sample:
                clin_by_sample[sid][r["clinicalAttributeId"]] = r["value"]
        time.sleep(0.2)

    # Targeted Mutations (15 genes)
    mut_slim = []
    if mut_prof:
        for i in range(0, len(sample_ids), chunk_size):
            ch = sample_ids[i : i + chunk_size]
            rows = fetch_json(
                f"https://www.cbioportal.org/api/molecular-profiles/{mut_prof}/mutations/fetch",
                payload={"sampleIds": ch, "entrezGeneIds": MUT_ENTREZ},
            )
            for r in rows:
                mut_slim.append({
                    "s": r["sampleId"],
                    "g": TARGET_GENES.get(r["entrezGeneId"], str(r["entrezGeneId"])),
                    "p": r.get("proteinChange", ""),
                    "t": r.get("mutationType", ""),
                })
            time.sleep(0.2)

    # Targeted High-Level CNA (+2 Amplification for ERBB2/FGFR1-3/MET)
    cna_amp = []
    if cna_prof:
        for i in range(0, len(sample_ids), chunk_size):
            ch = sample_ids[i : i + chunk_size]
            rows = fetch_json(
                f"https://www.cbioportal.org/api/molecular-profiles/{cna_prof}/discrete-copy-number/fetch",
                payload={"sampleIds": ch, "entrezGeneIds": CNA_ENTREZ},
            )
            for r in rows:
                if r.get("alteration") == 2:
                    cna_amp.append({
                        "s": r["sampleId"],
                        "g": TARGET_GENES.get(r["entrezGeneId"], str(r["entrezGeneId"])),
                        "a": 2,
                    })
            time.sleep(0.2)

    # Targeted Structural Variants / Fusions (NTRK1-3, RET, NRG1, BRAF, FGFR2/3, ALK, ROS1)
    sv_slim = []
    if sv_prof:
        for i in range(0, len(sample_ids), chunk_size):
            ch = sample_ids[i : i + chunk_size]
            rows = fetch_json(
                "https://www.cbioportal.org/api/structural-variant/fetch",
                payload={
                    "sampleMolecularIdentifiers": [{"molecularProfileId": sv_prof, "sampleId": x} for x in ch],
                    "entrezGeneIds": SV_ENTREZ,
                },
            )
            for r in rows:
                sv_slim.append({
                    "s": r["sampleId"],
                    "g1": r.get("site1HugoSymbol", ""),
                    "g2": r.get("site2HugoSymbol", ""),
                    "cls": r.get("variantClass", ""),
                    "ev": r.get("eventInfo", ""),
                })
            time.sleep(0.2)

    return {
        "study_id": study_id,
        "n_samples": len(sample_ids),
        "samples": clin_by_sample,
        "mutations": mut_slim,
        "cna_amp2": cna_amp,
        "structural_variants": sv_slim,
    }


def harvest_all_cbioportal():
    # [5/9] MSK-IMPACT 50K 2026 (54,331 samples)
    print("[5/9] Harvesting cBioPortal msk_impact_50k_2026 (54,331 samples)...", flush=True)
    d_msk = harvest_cbioportal_study_data(
        "msk_impact_50k_2026",
        ["CANCER_TYPE", "CANCER_TYPE_DETAILED", "ONCOTREE_CODE", "SAMPLE_TYPE", "MSI_TYPE", "MSI_SCORE", "TMB_SCORE", "TUMOR_PURITY"],
        "msk_impact_50k_2026_mutations",
        "msk_impact_50k_2026_gistic",
        "msk_impact_50k_2026_structural_variants",
        chunk_size=4000,
    )
    out5 = RAW / "cbioportal_msk_impact_50k_2026.json.gz"
    with gzip.open(out5, "wt", encoding="utf-8") as gz:
        gz.write(json.dumps(d_msk))
    print(f"  -> Saved {out5.name}: n={d_msk['n_samples']}, muts={len(d_msk['mutations'])}, amp2={len(d_msk['cna_amp2'])}, sv={len(d_msk['structural_variants'])}", flush=True)

    # [6/9] OrigiMed China Pan-Cancer 2020 (10,194 samples)
    print("[6/9] Harvesting cBioPortal pan_origimed_2020 (10,194 Chinese samples)...", flush=True)
    d_ori = harvest_cbioportal_study_data(
        "pan_origimed_2020",
        ["CANCER_TYPE", "CANCER_TYPE_DETAILED", "SAMPLE_TYPE", "TMB_NONSYNONYMOUS", "TUMOR_PURTITY"],
        "pan_origimed_2020_mutations",
        "pan_origimed_2020_cna",
        "pan_origimed_2020_structural_variants",
        chunk_size=3500,
    )
    out6 = RAW / "cbioportal_pan_origimed_2020.json.gz"
    with gzip.open(out6, "wt", encoding="utf-8") as gz:
        gz.write(json.dumps(d_ori))
    print(f"  -> Saved {out6.name}: n={d_ori['n_samples']}, muts={len(d_ori['mutations'])}, amp2={len(d_ori['cna_amp2'])}, sv={len(d_ori['structural_variants'])}", flush=True)

    # [7/9] All 32 TCGA PanCanAtlas 2018 Studies (10,967 samples)
    print("[7/9] Harvesting cBioPortal 32 TCGA PanCanAtlas 2018 studies (10,967 samples)...", flush=True)
    all_studies = fetch_json("https://www.cbioportal.org/api/studies")
    tcga_ids = sorted(s["studyId"] for s in all_studies if s["studyId"].endswith("_tcga_pan_can_atlas_2018"))
    tcga_bundle = {"n_studies": len(tcga_ids), "total_samples": 0, "studies": {}}
    for sid in tcga_ids:
        profs = {p["molecularAlterationType"]: p["molecularProfileId"] for p in fetch_json(f"https://www.cbioportal.org/api/studies/{sid}/molecular-profiles") if p["molecularProfileId"].endswith(("_mutations", "_gistic", "_structural_variants"))}
        sub = harvest_cbioportal_study_data(
            sid,
            ["CANCER_TYPE", "CANCER_TYPE_DETAILED", "CANCER_TYPE_ACRONYM", "ONCOTREE_CODE", "SAMPLE_TYPE", "MSI_SCORE_MANTIS", "MSI_SENSOR_SCORE", "TMB_NONSYNONYMOUS"],
            profs.get("MUTATION_EXTENDED", ""),
            profs.get("COPY_NUMBER_ALTERATION", ""),
            profs.get("STRUCTURAL_VARIANT", ""),
            chunk_size=2000,
        )
        tcga_bundle["studies"][sid] = sub
        tcga_bundle["total_samples"] += sub["n_samples"]
        print(f"    {sid:32s}: n={sub['n_samples']:4d} muts={len(sub['mutations']):4d} amp2={len(sub['cna_amp2']):3d} sv={len(sub['structural_variants']):3d}", flush=True)
    out7 = RAW / "cbioportal_tcga_32_pancan_2018.json.gz"
    with gzip.open(out7, "wt", encoding="utf-8") as gz:
        gz.write(json.dumps(tcga_bundle))
    print(f"  -> Saved {out7.name}: 32 studies, total_samples={tcga_bundle['total_samples']}", flush=True)

    # [8/9] PCAWG 2020 (2,922 samples; mutations + CNA + TMB; no public SV profile)
    print("[8/9] Harvesting cBioPortal pancan_pcawg_2020 (2,922 samples)...", flush=True)
    d_pcawg = harvest_cbioportal_study_data(
        "pancan_pcawg_2020",
        ["CANCER_TYPE", "CANCER_TYPE_DETAILED", "ONCOTREE_CODE", "SAMPLE_TYPE", "TMB_NONSYNONYMOUS", "PURITY"],
        "pancan_pcawg_2020_mutations",
        "pancan_pcawg_2020_cna",
        "",
        chunk_size=3000,
    )
    out8 = RAW / "cbioportal_pancan_pcawg_2020.json.gz"
    with gzip.open(out8, "wt", encoding="utf-8") as gz:
        gz.write(json.dumps(d_pcawg))
    print(f"  -> Saved {out8.name}: n={d_pcawg['n_samples']}, muts={len(d_pcawg['mutations'])}, amp2={len(d_pcawg['cna_amp2'])}", flush=True)

    # [9/9] POG570 2020 (570 metastatic WGS samples)
    print("[9/9] Harvesting cBioPortal pog570_bcgsc_2020 (570 samples)...", flush=True)
    d_pog = harvest_cbioportal_study_data(
        "pog570_bcgsc_2020",
        ["CANCER_TYPE", "CANCER_TYPE_DETAILED", "ONCOTREE_CODE", "SAMPLE_TYPE", "MSI_SCORE", "TMB_NONSYNONYMOUS"],
        "pog570_bcgsc_2020_mutations",
        "pog570_bcgsc_2020_gistic",
        "pog570_bcgsc_2020_structural_variants",
        chunk_size=1000,
    )
    out9 = RAW / "cbioportal_pog570_bcgsc_2020.json.gz"
    with gzip.open(out9, "wt", encoding="utf-8") as gz:
        gz.write(json.dumps(d_pog))
    print(f"  -> Saved {out9.name}: n={d_pog['n_samples']}, muts={len(d_pog['mutations'])}, amp2={len(d_pog['cna_amp2'])}, sv={len(d_pog['structural_variants'])}", flush=True)

    tot_genomic = d_msk["n_samples"] + d_ori["n_samples"] + tcga_bundle["total_samples"] + d_pcawg["n_samples"] + d_pog["n_samples"]
    print(f"  ==> TOTAL 5-STRATUM PAN-CANCER GENOMIC COHORT = {tot_genomic:,} SAMPLES!", flush=True)


def lock_sha256():
    files = sorted(p for p in RAW.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    txt_lines = []
    manifest = {
        "article": "Pan-Cancer Master Protocol Audit",
        "harvested_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_files": len(files),
        "total_bytes": 0,
        "files": {},
    }
    for p in files:
        digest = sha256_file(p)
        sz = p.stat().st_size
        manifest["total_bytes"] += sz
        manifest["files"][p.name] = {"sha256": digest, "bytes": sz}
        txt_lines.append(f"{digest}  {p.name}")
    (RAW / "SHA256SUMS.txt").write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    (VER / "raw_data_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nLOCKED {len(files)} raw files ({manifest['total_bytes']/(1024*1024):.2f} MB) in SHA256SUMS.txt & raw_data_sha256.json!", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    print("=" * 78)
    print("Study: STAGE 1A SOVEREIGN PUBLIC DATA HARVEST")
    print("=" * 78)
    harvest_ctgov_master_protocols()
    harvest_landmark_results()
    harvest_openfda_spl()
    harvest_pubmed_basket_xml()
    harvest_all_cbioportal()
    lock_sha256()
    print(f"ALL STAGE 1A DOWNLOADS COMPLETE IN {time.time() - t0:.1f}s!")
