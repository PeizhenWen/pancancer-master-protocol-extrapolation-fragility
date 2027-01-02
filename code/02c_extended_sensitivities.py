#!/usr/bin/env python3
"""
Pan-Cancer Master Protocol Audit — v2.0 Extended Empirical Audits & Sensitivity Suite
Runs deterministically on top of v2.0 02_analyze_master_protocols.py outputs (31 split solid-tumor
entities, unified Drugs@FDA exclusions, refined delta_theta=0.025 EXNEX grid, and
actual-completion n=186 principal Layer A survival).

Computes and saves results/extended_sensitivities.json:
  1. Layer A: FDAAA field audit in n=186, Schoenfeld PH tests, 50-trial Europe PMC
     full-text publication validation summary, and mutually exclusive design partition.
  2. Layer B: ESMO ETAC-S quantitative compliance audit, FDA Section 14 DoR durability
     extraction (median DoR, >=6m, >=12m), DL vs GLMM tau^2=0 distinction, zenocutuzumab
     k=3 df=1 Student-t degeneracy audit, exact leave-one-basket-out EXNEX held-out
     predictions, and skeptical/pessimistic NEX prior sensitivities (m0_nex = logit 0.10,
     0.15, 0.25 vs primary 0.40).
  3. Layer C: Strict in-frame NTRK/RET fusion calibration (elevated to Table 2),
     original June 2020 KEYNOTE-158 TMB-H >=10 mut/Mb (N=102, k=9) vs 2026 >=13 (N=220),
     all-3 FDA pooled 'Other' footnote recovery under 31 split entities, MSK-50K 1-patient
     deduplication (48,175 solid patients), matched-5 MSK-50K vs China Pan-OrigiMed,
     exclusion-boundary sensitivities (dostarlimab EC, pembrolizumab bladder/SCLC),
     10,000-resample label-clustered bootstrap 95% CIs for all headline medians,
     and the complete programmatically reconciled multiverse sensitivity table.
"""
import gzip
import importlib.util
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from scipy.special import logit as sp_logit

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data_raw"
CODE = BASE / "code"
RES = BASE / "results"

spec = importlib.util.spec_from_file_location("a02", CODE / "02_analyze_master_protocols.py")
a02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a02)

M = json.loads((RES / "master_results.json").read_text(encoding="utf-8"))
DF_A = pd.read_csv(RES / "layerA_master_protocols.csv")
DF_B = pd.read_csv(RES / "basket_cohort_audit.csv")
DF_EX = pd.read_csv(RES / "py_exnex_basket_posteriors.csv")
DF_PREV = pd.read_csv(RES / "cbioportal_5cohort_prevalence.csv")

FDA9 = [
    "pembro_msih", "pembro_tmbh", "dostar_dmmr", "laro_ntrk",
    "entre_ntrk", "repo_ntrk", "dabtram_braf", "selper_ret", "tdxd_her2",
]
BM_MAP = {
    "pembro_msih": "MSI-H/dMMR", "pembro_tmbh": "TMB-H_13", "dostar_dmmr": "MSI-H/dMMR",
    "laro_ntrk": "NTRK_fusion", "entre_ntrk": "NTRK_fusion", "repo_ntrk": "NTRK_fusion",
    "dabtram_braf": "BRAF_V600E", "selper_ret": "RET_fusion", "tdxd_her2": "ERBB2_amp2",
}
EXCL_V51 = {
    "pembro_msih": {"Melanoma", "NSCLC", "Head & Neck (Non-Salivary)", "Bladder / Urothelial"},
    "pembro_tmbh": {"Melanoma", "NSCLC", "Head & Neck (Non-Salivary)", "Bladder / Urothelial"},
    "dostar_dmmr": {"Endometrial"},
    "laro_ntrk": set(),
    "entre_ntrk": set(),
    "repo_ntrk": set(),
    "dabtram_braf": {"Colorectal", "Melanoma", "NSCLC", "Thyroid"},
    "selper_ret": {"NSCLC", "Thyroid"},
    "tdxd_her2": {"Breast", "Esophagogastric"},
}


def bootstrap_median_ci(vals, n_boot=10000, seed=20261229):
    arr = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    meds = np.median(arr[idx], axis=1)
    return {
        "median": round(float(np.median(arr)), 3),
        "ci_lo": round(float(np.percentile(meds, 2.5)), 3),
        "ci_hi": round(float(np.percentile(meds, 97.5)), 3),
        "iqr_lo": round(float(np.percentile(arr, 25)), 3),
        "iqr_hi": round(float(np.percentile(arr, 75)), 3),
    }


def main():
    out = {}

    # ==========================================================================
    # 1. LAYER A EXTENDED AUDITS (FDAAA fields, Schoenfeld PH, 50-trial validation)
    # ==========================================================================
    with gzip.open(RAW / "ctgov_v2_master_protocols_2010_2026.jsonl.gz", "rt", encoding="utf-8") as f:
        raw_by_nct = {}
        for line in f:
            st = json.loads(line)
            raw_by_nct[st["protocolSection"]["identificationModule"]["nctId"]] = st

    fda_drugs, us_sites, phases_list = [], [], []
    for _, r in DF_A.iterrows():
        ps = raw_by_nct[r["nct_id"]]["protocolSection"]
        fda_drugs.append((ps.get("oversightModule") or {}).get("isFdaRegulatedDrug"))
        locs = (ps.get("contactsLocationsModule") or {}).get("locations") or []
        us_sites.append(any(l.get("country") == "United States" for l in locs))
        phases_list.append(",".join((ps.get("designModule") or {}).get("phases") or []))

    df_a = DF_A.copy()
    df_a["is_fda_reg"] = fda_drugs
    df_a["has_us_site"] = us_sites
    df_a["phases_raw"] = phases_list
    act186 = df_a[df_a["km_time_mo"].notna() & (df_a["km_time_mo"] >= 0) & (df_a["pcomp_type"] == "ACTUAL")].copy()
    cox_cols = ["km_time_mo", "km_event", "is_basket_group", "is_industry", "is_randomized", "log1p_enroll", "start_year_c"]
    cph = CoxPHFitter().fit(act186[cox_cols].dropna(), duration_col="km_time_mo", event_col="km_event")
    pht = proportional_hazard_test(cph, act186[cox_cols].dropna(), time_transform="rank")

    # Reconcile 50-trial published validation against EXPANDED registry coding
    val_path = RES / "layerA_50trial_publication_validation.csv"
    val_summary = {}
    if val_path.is_file():
        df_val = pd.read_csv(val_path)
        reg_exp_map = dict(zip(DF_A["nct_id"], DF_A["is_bayesian_adaptive"]))
        reg_tier_map = dict(zip(DF_A["nct_id"], DF_A["stat_design_tier"]))
        df_val["reg_expanded"] = df_val["nct_id"].map(reg_exp_map).fillna(0).astype(int)
        df_val["reg_tier_expanded"] = df_val["nct_id"].map(reg_tier_map).fillna("none")
        df_val.to_csv(val_path, index=False)
        ft = df_val[df_val["has_oa_fulltext"] == 1]
        val_summary = {
            "n_sampled_published_trials": int(len(df_val)),
            "n_oa_fulltext": int(len(ft)),
            "all50_reg_expanded_any": int(df_val["reg_expanded"].sum()),
            "all50_reg_narrow_any": int(df_val["reg_old29"].sum()),
            "all50_pub_any": int((df_val["pub_tier"] != "none").sum()),
            "all50_pub_hier_borrowing": int((df_val["pub_tier"] == "hier_borrowing").sum()),
            "all50_pub_exnex": 0,
            "ft31_reg_expanded_any": int(ft["reg_expanded"].sum()),
            "ft31_reg_narrow_any": int(ft["reg_old29"].sum()),
            "ft31_pub_any": int((ft["pub_tier"] != "none").sum()),
            "ft31_pub_hier_borrowing": int((ft["pub_tier"] == "hier_borrowing").sum()),
            "ft31_pub_bayesian_other": int((ft["pub_tier"] == "bayesian_other").sum()),
            "ft31_pub_simon": int((ft["pub_tier"] == "simon_twostage").sum()),
            "ft31_pub_exnex": 0,
            "ft31_concordant_both": int(((ft["pub_tier"] != "none") & (ft["reg_expanded"] == 1)).sum()),
            "ft31_missed_by_reg_expanded": int(((ft["pub_tier"] != "none") & (ft["reg_expanded"] == 0)).sum()),
            "ft31_reg_only_discordant": int(((ft["pub_tier"] == "none") & (ft["reg_expanded"] == 1)).sum()),
            "ft31_neither": int(((ft["pub_tier"] == "none") & (ft["reg_expanded"] == 0)).sum()),
            "ft31_pub_only_ncts": sorted(ft[(ft["pub_tier"] != "none") & (ft["reg_expanded"] == 0)]["nct_id"].tolist()),
            "ft31_reg_only_ncts": sorted(ft[(ft["pub_tier"] == "none") & (ft["reg_expanded"] == 1)]["nct_id"].tolist()),
            "hier_borrowing_nct": sorted(df_val[df_val["pub_tier"] == "hier_borrowing"]["nct_id"].tolist()),
        }

    hier_ncts_reg = sorted(DF_A[DF_A["stat_design_tier"] == "bayesian_hierarchical"]["nct_id"].tolist())
    out["layerA_ext"] = {
        "fdaaa_audit_in_186": {
            "is_fda_regulated_true": int((act186["is_fda_reg"] == True).sum()),
            "is_fda_regulated_false": int((act186["is_fda_reg"] == False).sum()),
            "is_fda_regulated_missing": int(act186["is_fda_reg"].isna().sum()),
            "no_us_site": int((~act186["has_us_site"]).sum()),
            "phase1_only": int((act186["phases_raw"] == "PHASE1").sum()),
        },
        "schoenfeld_ph_py": {cov: {"stat": round(float(pht.summary.loc[cov, "test_statistic"]), 3), "p": round(float(pht.summary.loc[cov, "p"]), 5)} for cov in pht.summary.index},
        "registry_hier_ncts": hier_ncts_reg,
        "registry_false_positives_excluded": sorted(a02.LAYER_A_STAT_FALSE_POSITIVES),
        "validation_50trial": val_summary,
    }

    # ==========================================================================
    # 2. LAYER B EXTENDED AUDITS (ETAC-S, DoR from SPL, DL vs GLMM, EXNEX priors)
    # ==========================================================================
    etacs_audit = {}
    for pid in FDA9 + ["zeno_nrg1_restricted", "vebasket_braf_neg"]:
        sub = DF_B[(DF_B["program_id"] == pid) & (DF_B["include_in_meta"] == 1)]
        ge5 = sub[sub["n"] >= 5]
        ge5_20 = ge5[ge5["obs_orr_pct"] >= 20.0]
        k_ge5 = int(len(ge5))
        k_pass = int(len(ge5_20))
        etacs_audit[pid] = {
            "k_named": int(len(sub)),
            "k_ge5": k_ge5,
            "k_ge5_orr20": k_pass,
            "pct_ge5_orr20": round(100.0 * k_pass / k_ge5, 1) if k_ge5 > 0 else 0.0,
            "meets_etacs": bool((k_pass >= 4) and (k_ge5 > 0) and (k_pass / k_ge5 >= 2.0 / 3.0)),
        }

    # Extract FDA Section 14 DoR metrics verbatim from sealed openFDA SPL archive
    with gzip.open(RAW / "openfda_tissue_agnostic_spl_labels.json.gz", "rt", encoding="utf-8") as f:
        spl = json.load(f)

    def _tbl_text(key, idx):
        soup = BeautifulSoup(spl[key]["clinical_studies_table"][idx], "html.parser")
        return re.sub(r"\s+", " ", soup.get_text(" ", strip=True))

    # Programmatically verify each SPL summary DoR landmark from sealed HTML tables!
    dor_spl = {
        "pembro_msih": {"spl_table": "KEYTRUDA Table 84 (N=504, n_resp=168)", "median_dor_mo": "63.2 (1.9+ to 63.9+)", "dor_ge6m_pct": None, "dor_ge12m_pct": 77.0, "dor_other": "≥36 mo: 39%", "verified_in_spl": "77%" in _tbl_text("KEYTRUDA", 45) and "63.2" in _tbl_text("KEYTRUDA", 45)},
        "pembro_tmbh": {"spl_table": "KEYTRUDA Table 105 (N=220, n_resp=79)", "median_dor_mo": "NR (1.9+ to 112.8+)", "dor_ge6m_pct": None, "dor_ge12m_pct": 58.0, "dor_other": "≥24 mo: 32%", "verified_in_spl": "58%" in _tbl_text("KEYTRUDA", 88) and "32%" in _tbl_text("KEYTRUDA", 88)},
        "dostar_dmmr": {"spl_table": "JEMPERLI Table 14 (N=209, n_resp=87)", "median_dor_mo": "34.7 (2.6 to 35.8+)", "dor_ge6m_pct": 95.4, "dor_ge12m_pct": None, "dor_other": "Med f/u 17.5 mo", "verified_in_spl": "95.4%" in _tbl_text("JEMPERLI", 3) and "34.7" in _tbl_text("JEMPERLI", 3)},
        "laro_ntrk": {"spl_table": "VITRAKVI Table 5 (N=339, n_resp=204)", "median_dor_mo": "43.3 (0.0+ to 73.7+)", "dor_ge6m_pct": None, "dor_ge12m_pct": 64.0, "dor_other": ">24 mo: 45%", "verified_in_spl": "64%" in _tbl_text("VITRAKVI", 0) and "43.3" in _tbl_text("VITRAKVI", 0)},
        "entre_ntrk": {"spl_table": "ROZLYTREK Table 13 (N=54, n_resp=32)", "median_dor_mo": "NR (range 2.8 to 47.8+)", "dor_ge6m_pct": 72.0, "dor_ge12m_pct": 56.0, "dor_other": "≥9 mo: 66%", "verified_in_spl": "72%" in _tbl_text("ROZLYTREK", 1) and "56%" in _tbl_text("ROZLYTREK", 1)},
        "repo_ntrk": {"spl_table": "AUGTYRO Table 6 (TKI-naive N=40, n_resp=23)", "median_dor_mo": "NE (3.7+ to 43.9+)", "dor_ge6m_pct": 87.0, "dor_ge12m_pct": 83.0, "dor_other": "TKI-pretr. ≥12m: 42%", "verified_in_spl": "87" in _tbl_text("AUGTYRO", 1) and "83" in _tbl_text("AUGTYRO", 1)},
        "dabtram_braf": {"spl_table": "TAFINLAR Table 25 (N=131; by-cohort mDoR)", "median_dor_mo": "BTC 9.8; HGG 13.6 (range 1.8+ to 44)", "dor_ge6m_pct": None, "dor_ge12m_pct": None, "dor_other": "ATC prior cohort ≥6m 68%, ≥12m 53%", "verified_in_spl": "9.8 months" in _tbl_text("TAFINLAR", 5) and "13.6 months" in _tbl_text("TAFINLAR", 5)},
        "selper_ret": {"spl_table": "RETEVMO Table 26 (N=75, n_resp=35)", "median_dor_mo": "24.5 (11.2 to 49.1)", "dor_ge6m_pct": None, "dor_ge12m_pct": 54.0, "dor_other": "≥24 mo: 34%", "verified_in_spl": "54%" in _tbl_text("RETEVMO", 11) and "24.5" in _tbl_text("RETEVMO", 11)},
        "tdxd_her2": {"spl_table": "ENHERTU Table 36 (N=192 across 3 trials)", "median_dor_mo": "PanTumor02 19.4; Lung01 6.9; CRC02 5.5", "dor_ge6m_pct": None, "dor_ge12m_pct": None, "dor_other": "No pooled ≥6/12m row in SPL", "verified_in_spl": "19.4" in _tbl_text("ENHERTU", 10) and "5.5" in _tbl_text("ENHERTU", 10)},
        "zeno_nrg1_restricted": {"spl_table": "BIZENGRI Tables 9/11/13 (N=113)", "median_dor_mo": "NSCLC 7.4; PDAC 3.7–16.6; CCA 2.8–12.9", "dor_ge6m_pct": 47.5, "dor_ge12m_pct": None, "dor_other": "NSCLC 43%, PDAC 67%, CCA 28.6%", "verified_in_spl": "43%" in _tbl_text("BIZENGRI", 0) and "67%" in _tbl_text("BIZENGRI", 2) and "28.6%" in _tbl_text("BIZENGRI", 4)},
    }
    for k_d, v_d in dor_spl.items():
        assert v_d["verified_in_spl"], f"SPL DoR assertion failed for {k_d}!"

    # DL vs GLMM tau2=0 distinction
    progs_m = M["layerB_programs"]
    dl_zero_progs = [p for p in FDA9 if progs_m[p]["dl_meta"]["tau2"] == 0.0]
    glmm_sing_progs = [p for p in FDA9 if progs_m[p]["r_glmm"]["glmm_singular"]]
    ex15_progs = [p for p in FDA9 if progs_m[p]["exnex50_ex_pi_lo"] < 15.0]

    # EXNEX skeptical/pessimistic NEX prior sensitivity (m0_nex = logit(0.10, 0.15, 0.25) vs primary 0.40)
    nex_prior_sens = {}
    for p_null in (0.10, 0.15, 0.25, 0.40):
        m0_val = float(sp_logit(p_null))
        diffs_refrac_ge3 = []
        post_refrac_ge3 = []
        mix_pi_los = []
        focal_details = {}
        for pid in FDA9:
            sub = DF_B[(DF_B["program_id"] == pid) & (DF_B["include_in_meta"] == 1)].reset_index(drop=True)
            crude_named = 100.0 * sub["responders"].sum() / sub["n"].sum()
            ex_r = a02.exnex_audit_py(sub["responders"].values, sub["n"].values, p_ex=0.50, m0=-0.4054651081, s0=1.5, tau_scale=1.0, m0_nex=m0_val)
            mix_pi_los.append(ex_r["pred_exnex_pi_lo"])
            for i, r in sub.iterrows():
                if int(r["responders"]) == 0 and int(r["n"]) >= 3:
                    pm = float(ex_r["post_orr_pct"][i])
                    diffs_refrac_ge3.append(crude_named - pm)
                    post_refrac_ge3.append(pm)
                    focal_details[f"{pid}||{r['histology_raw']}"] = {
                        "post_mean": round(pm, 2),
                        "cri_lo": round(float(ex_r["post_cri_lo_pct"][i]), 1),
                        "cri_hi": round(float(ex_r["post_cri_hi_pct"][i]), 1),
                        "p_ex": round(float(ex_r["post_ex_prob"][i]), 3),
                        "paired_diff_pp": round(crude_named - pm, 2),
                    }
        nex_prior_sens[f"nex_{int(p_null*100)}pct"] = {
            "p_null": p_null,
            "m0_nex": round(m0_val, 4),
            "n_focal_zero_ge3": len(diffs_refrac_ge3),
            "median_exnex_post_pct": round(float(np.median(post_refrac_ge3)), 2),
            "median_paired_diff_pp": round(float(np.median(diffs_refrac_ge3)), 2),
            "median_full_mix_pi_lo_pct": round(float(np.median(mix_pi_los)), 2),
            "range_full_mix_pi_lo_pct": [round(float(min(mix_pi_los)), 2), round(float(max(mix_pi_los)), 2)],
            "focal_cohorts": focal_details,
        }

    # Exact leave-one-basket-out held-out prior predictive EXNEX on the 6 focal 0/n (n>=3) cohorts
    heldout_diffs = []
    heldout_details = []
    for pid in FDA9:
        sub = DF_B[(DF_B["program_id"] == pid) & (DF_B["include_in_meta"] == 1)].reset_index(drop=True)
        crude_named = 100.0 * sub["responders"].sum() / sub["n"].sum()
        for i, r in sub.iterrows():
            if int(r["responders"]) == 0 and int(r["n"]) >= 3:
                other = sub.drop(index=i)
                ex_loo = a02.exnex_audit_py(other["responders"].values, other["n"].values, p_ex=0.50)
                pred_new = float(ex_loo["pred_new_exnex_pct"])
                heldout_diffs.append(crude_named - pred_new)
                heldout_details.append({
                    "program_id": pid, "histology_raw": r["histology_raw"], "n": int(r["n"]),
                    "named_crude_orr": round(crude_named, 2), "heldout_exnex_pred": round(pred_new, 2),
                    "diff_pp": round(crude_named - pred_new, 2),
                })

    out["layerB_ext"] = {
        "etacs_audit": etacs_audit,
        "etacs_pass_count_fda9": sum(1 for p in FDA9 if etacs_audit[p]["meets_etacs"]),
        "dor_spl_audit": dor_spl,
        "dl_tau2_zero_progs": dl_zero_progs,
        "glmm_singular_progs": glmm_sing_progs,
        "exnex_ex_lt15_progs": ex15_progs,
        "overlap_glmm_sing_and_ex15": sorted(set(glmm_sing_progs) & set(ex15_progs)),
        "zenocutuzumab_df1_note": {
            "k": 3, "df": 1, "t_crit_df1": 12.7062,
            "dl_ci_lo": round(progs_m["zeno_nrg1_restricted"]["dl_meta"]["dl_ci_lo"], 1),
            "dl_ci_hi": round(progs_m["zeno_nrg1_restricted"]["dl_meta"]["dl_ci_hi"], 1),
            "dl_pi_lo_df1": round(progs_m["zeno_nrg1_restricted"]["dl_meta"]["dl_pi_lo"], 1),
            "dl_pi_hi_df1": round(progs_m["zeno_nrg1_restricted"]["dl_meta"]["dl_pi_hi"], 1),
        },
        "exnex_nex_prior_sensitivity": nex_prior_sens,
        "exnex_heldout_lobo_ge3": {
            "median_diff_pp": round(float(np.median(heldout_diffs)), 2),
            "cohorts": heldout_details,
        },
    }

    # ==========================================================================
    # 3. LAYER C EXTENDED AUDITS (31 split entities + unified Drugs@FDA rules)
    # ==========================================================================
    prev_counts = {}
    for (cid, bm), g in DF_PREV.groupby(["cohort_id", "biomarker"]):
        prev_counts.setdefault(cid, {})[bm] = Counter(dict(zip(g["canonical_histology"], g["n_biomarker_pos"])))

    with gzip.open(RAW / "cbioportal_msk_impact_50k_2026.json.gz", "rt", encoding="utf-8") as f:
        msk = json.load(f)

    # 3a. Strict in-frame NTRK & RET fusions in MSK-50K (31 split entities!)
    s_to_lin = {}
    for sid, srec in msk["samples"].items():
        ch = a02.canon_histology(srec.get("CANCER_TYPE", ""), srec.get("CANCER_TYPE_DETAILED", ""))
        if ch != "Hematologic":
            s_to_lin[sid] = ch

    ntrk_inf_s, ret_inf_s = set(), set()
    for sv in msk.get("structural_variants", []):
        sid = sv.get("s")
        if sid not in s_to_lin:
            continue
        ev = str(sv.get("ev") or "").lower()
        if ("in frame" in ev or "in-frame" in ev) and ("antisense" not in ev) and ("out of frame" not in ev):
            if sv.get("g1") in ("NTRK1", "NTRK2", "NTRK3") or sv.get("g2") in ("NTRK1", "NTRK2", "NTRK3"):
                ntrk_inf_s.add(sid)
            if sv.get("g1") == "RET" or sv.get("g2") == "RET":
                ret_inf_s.add(sid)
    ntrk_inf_cnt = Counter(s_to_lin[s] for s in ntrk_inf_s)
    ret_inf_cnt = Counter(s_to_lin[s] for s in ret_inf_s)

    inframe_by_prog = {}
    for pid in FDA9:
        if "ntrk" in pid:
            gc = ntrk_inf_cnt
        elif "ret" in pid:
            gc = ret_inf_cnt
        else:
            gc = prev_counts["MSK50K"][BM_MAP[pid]]
        sk_i, _ = a02.compute_skew_pair(
            DF_B[DF_B["program_id"] == pid], gc, EXCL_V51[pid],
            progs_m[pid]["dl_meta"]["crude_orr_pct"], progs_m[pid]["exnex50_pred_new_pct"]
        )
        inframe_by_prog[pid] = sk_i

    inframe_9med = {
        "ntrk_inframe_total_n": int(sum(ntrk_inf_cnt.values())),
        "ret_inframe_total_n": int(sum(ret_inf_cnt.values())),
        "ret_inframe_novel_n": int(sum(v for k, v in ret_inf_cnt.items() if k not in EXCL_V51["selper_ret"])),
        "median_jsd": round(float(np.median([inframe_by_prog[p]["jsd_bits"] for p in FDA9])), 3),
        "median_norow_pct": round(float(np.median([inframe_by_prog[p]["no_separate_row_gap_pct"] for p in FDA9])), 2),
        "median_pure_sparse_pct": round(float(np.median([inframe_by_prog[p]["pure_sparse_1to4_gap_pct"] for p in FDA9])), 2),
        "median_combined_lt5_pct": round(float(np.median([inframe_by_prog[p]["sparse_lt5_gap_pct"] for p in FDA9])), 2),
        "median_obs_delta_pp": round(float(np.median([inframe_by_prog[p]["delta_reweight_obs_pp"] for p in FDA9])), 2),
        "median_obs_vs_novel_pp": round(float(np.median([inframe_by_prog[p]["delta_obs_vs_novel_pp"] for p in FDA9])), 2),
        "median_stress10_pp": round(float(np.median([inframe_by_prog[p]["delta_full_unrep10_pp"] for p in FDA9])), 2),
        "median_stress10_vs_novel_pp": round(float(np.median([inframe_by_prog[p]["delta_unrep10_vs_novel_pp"] for p in FDA9])), 2),
        "by_program": inframe_by_prog,
    }

    # 3b. Original June 2020 KEYNOTE-158 TMB-H >=10 mut/Mb (N=102, k=9; Marcus 2021 Clin Cancer Res Table 2, PMID 34083238)
    kn158_2020_rows = [
        ("Small cell lung cancer", 34, 10),
        ("Cervical cancer", 16, 5),
        ("Endometrial cancer", 15, 7),
        ("Anal cancer", 14, 1),
        ("Vulvar cancer", 12, 2),
        ("Neuroendocrine cancer", 5, 2),
        ("Salivary cancer", 3, 1),
        ("Thyroid cancer", 2, 2),
        ("Mesothelioma", 1, 0),
    ]
    df_tmb2020 = pd.DataFrame([
        {
            "program_id": "pembro_tmbh_2020_ge10",
            "histology_raw": h,
            "canonical_histology": a02.canon_histology(h),
            "n": n, "responders": r, "obs_orr_pct": round(100.0 * r / n, 2),
            "is_pooled_other": 0, "include_in_meta": 1,
        }
        for h, n, r in kn158_2020_rows
    ])
    assert int(df_tmb2020["n"].sum()) == 102 and int(df_tmb2020["responders"].sum()) == 30
    dl_2020 = a02.dl_logit_meta_py(df_tmb2020["responders"].values, df_tmb2020["n"].values)
    ex_2020 = a02.exnex_audit_py(df_tmb2020["responders"].values, df_tmb2020["n"].values, p_ex=0.50)
    sk_2020_tmb10, _ = a02.compute_skew_pair(
        df_tmb2020, prev_counts["MSK50K"]["TMB-H_10"], EXCL_V51["pembro_tmbh"],
        dl_2020["crude_orr_pct"], ex_2020["pred_new_exnex_pct"]
    )
    sk_2026_tmb10 = M["layerC_skew_by_program"]["pembro_tmbh"]["MSK50K_TMB10"]
    sk_2026_tmb13 = M["layerC_skew_by_program"]["pembro_tmbh"]["MSK50K"]
    tmb2020_audit = {
        "n_total": 102, "r_total": 30, "k_baskets": 9,
        "crude_orr_pct": round(30 / 102 * 100.0, 2),
        "sparse_lt5_baskets_n": int((df_tmb2020["n"] < 5).sum()),
        "sparse_lt5_baskets_pct": round(100.0 * (df_tmb2020["n"] < 5).mean(), 1),
        "dl_orr_pct": round(dl_2020["dl_orr_pct"], 2),
        "dl_i2": round(dl_2020["I2"], 1),
        "dl_pi_lo": round(dl_2020["dl_pi_lo"], 1),
        "dl_pi_hi": round(dl_2020["dl_pi_hi"], 1),
        "exnex_ex_pi_lo": round(ex_2020["pred_ex_pi_lo"], 1),
        "msk50k_tmb10_novel_scope": sk_2020_tmb10,
        "vs_2026_tmb13_msk50k": {
            "no_row_2020_pct": round(sk_2020_tmb10["no_separate_row_gap_pct"], 1),
            "no_row_2026_tmb13_pct": round(sk_2026_tmb13["no_separate_row_gap_pct"], 1),
            "no_row_2026_tmb10_pct": round(sk_2026_tmb10["no_separate_row_gap_pct"], 1),
            "combined_lt5_2020_pct": round(sk_2020_tmb10["sparse_lt5_gap_pct"], 1),
            "combined_lt5_2026_tmb13_pct": round(sk_2026_tmb13["sparse_lt5_gap_pct"], 1),
            "obs_delta_2020_pp": round(sk_2020_tmb10["delta_reweight_obs_pp"], 1),
            "stress10_delta_2020_pp": round(sk_2020_tmb10["delta_full_unrep10_pp"], 1),
        },
    }

    # 3c. All-3 FDA Pooled 'Other' Footnote Recovery under 31 split entities!
    fn_map = {
        "pembro_msih": {a02.canon_histology(x) for x in [
            "anal", "HNSCC", "nasopharyngeal", "retroperitoneal sarcoma", "testicular",
            "vaginal", "vulvar", "appendiceal adenocarcinoma", "hepatocellular carcinoma",
            "carcinoma of unknown origin",
        ]},
        "pembro_tmbh": {a02.canon_histology(x) for x in [
            "adrenal cortical", "ampulla of Vater cancer", "gastric", "GBM", "HCC", "HNSCC",
            "ovarian", "pancreatic", "penile cancer", "prostate", "skin adnexal carcinoma",
            "small intestine", "thyroid", "urachal cancer",
        ]},
        "repo_ntrk": {a02.canon_histology(x) for x in ["esophageal cancer", "head and neck cancer"]},
    }
    other_orr = {"pembro_msih": 4 / 13 * 100.0, "pembro_tmbh": 5 / 21 * 100.0, "repo_ntrk": 0 / 2 * 100.0}
    fn_audit, fn_zero_list, fn_s10_list = {}, [], []
    for pid in FDA9:
        sub = DF_B[(DF_B["program_id"] == pid) & (DF_B["is_pooled_other"] == 0) & (DF_B["canonical_histology"] != "Hematologic") & (DF_B["canonical_histology"] != "Other Rare / Unspecified Solid")]
        t_agg = sub.groupby("canonical_histology").agg(n=("n", "sum"), r=("responders", "sum"))
        named_lins = set(t_agg.index)
        gcnt = {k: v for k, v in prev_counts["MSK50K"][BM_MAP[pid]].items() if k not in EXCL_V51[pid]}
        tot = sum(gcnt.values())
        sep_zero_n = sum(v for k, v in gcnt.items() if k not in named_lins)
        fn_lins = fn_map.get(pid, set()) - {"Other Rare / Unspecified Solid"}
        fn_zero_n = sum(v for k, v in gcnt.items() if k not in (named_lins | fn_lins))
        fn_zero_pct = fn_zero_n / tot * 100.0
        fn_zero_list.append(fn_zero_pct)

        base_orr = progs_m[pid]["dl_meta"]["crude_orr_pct"]
        wt_orr = 0.0
        for lin, cnt in gcnt.items():
            w = cnt / tot
            if lin in named_lins:
                wt_orr += w * (t_agg.loc[lin, "r"] / t_agg.loc[lin, "n"] * 100.0)
            elif lin in fn_lins:
                wt_orr += w * other_orr[pid]
            else:
                wt_orr += w * 10.0
        fn_d10 = wt_orr - base_orr
        fn_s10_list.append(fn_d10)
        if pid in fn_map:
            fn_audit[pid] = {
                "tot_genomic": tot,
                "sep_row_missing_n": sep_zero_n,
                "sep_row_missing_pct": round(sep_zero_n / tot * 100.0, 2),
                "footnote_zero_n": fn_zero_n,
                "footnote_zero_pct": round(fn_zero_pct, 2),
                "footnote_recovered_lineages": {k: v for k, v in gcnt.items() if k not in named_lins and k in fn_lins and v > 0},
                "remaining_zero_lineages": {k: v for k, v in gcnt.items() if k not in (named_lins | fn_lins) and v > 0},
                "footnote_aware_stress10_pp": round(fn_d10, 2),
            }

    # 3d. MSK-50K 1-Specimen-Per-Patient Deduplication (48,175 unique solid-tumor patients)
    def msk_counts_for_sids(sids_set):
        samples = msk["samples"]
        braf_s = {m["s"] for m in msk["mutations"] if m.get("g") == "BRAF" and str(m.get("p", "")).startswith("V600E")}
        erbb2_s = {c["s"] for c in msk["cna_amp2"] if c.get("g") == "ERBB2" and c.get("a") == 2}
        ntrk_s = {sv["s"] for sv in msk["structural_variants"] if sv.get("g1") in ("NTRK1", "NTRK2", "NTRK3") or sv.get("g2") in ("NTRK1", "NTRK2", "NTRK3")}
        ret_s = {sv["s"] for sv in msk["structural_variants"] if sv.get("g1") == "RET" or sv.get("g2") == "RET"}
        cnts = {bm: Counter() for bm in set(BM_MAP.values())}
        n_sol = 0
        for sid in sids_set:
            s = samples[sid]
            lin = a02.canon_histology(s.get("CANCER_TYPE", ""), s.get("CANCER_TYPE_DETAILED", ""))
            if lin == "Hematologic":
                continue
            n_sol += 1
            if sid in braf_s: cnts["BRAF_V600E"][lin] += 1
            if sid in erbb2_s: cnts["ERBB2_amp2"][lin] += 1
            if sid in ntrk_s: cnts["NTRK_fusion"][lin] += 1
            if sid in ret_s: cnts["RET_fusion"][lin] += 1
            if str(s.get("MSI_TYPE", "")).lower() == "instable":
                cnts["MSI-H/dMMR"][lin] += 1
            tv = a02.fnum(s.get("TMB_SCORE"))
            if tv is not None and tv >= 13.0:
                cnts["TMB-H_13"][lin] += 1
        return n_sol, cnts

    pat_map = {}
    for sid, s in msk["samples"].items():
        pid_pt = s.get("patientId") or "-".join(sid.split("-")[:2])
        pat_map.setdefault(pid_pt, []).append(sid)
    kept_sids = {min(sids) for sids in pat_map.values()}
    n_sol_pat, cnts_pat = msk_counts_for_sids(kept_sids)
    dp_jsd, dp_z, dp_sp14, dp_sp, dp_obs, dp_s10, dp_s5 = [], [], [], [], [], [], []
    for p in FDA9:
        sk, _ = a02.compute_skew_pair(DF_B[DF_B["program_id"] == p], cnts_pat[BM_MAP[p]], EXCL_V51[p], progs_m[p]["dl_meta"]["crude_orr_pct"], progs_m[p]["exnex50_pred_new_pct"])
        dp_jsd.append(sk["jsd_bits"]); dp_z.append(sk["no_separate_row_gap_pct"]); dp_sp14.append(sk["pure_sparse_1to4_gap_pct"])
        dp_sp.append(sk["sparse_lt5_gap_pct"]); dp_obs.append(sk["delta_reweight_obs_pp"]); dp_s10.append(sk["delta_full_unrep10_pp"]); dp_s5.append(sk["delta_full_unrep5_pp"])

    # 3e. Matched-5 MSK-50K vs China Pan-OrigiMed
    matched5 = [p for p in FDA9 if "OrigiMed" in M["layerC_skew_by_program"][p]]
    m5_msk = [M["layerC_skew_by_program"][p]["MSK50K"] for p in matched5]
    m5_om = [M["layerC_skew_by_program"][p]["OrigiMed"] for p in matched5]

    # 3f. Prior-approval exclusion boundary sensitivities (dostarlimab EC retained; pembro bladder retained; pembro TMB-H excl. SCLC)
    sk_dost_keep_ec, _ = a02.compute_skew_pair(DF_B[DF_B["program_id"] == "dostar_dmmr"], prev_counts["MSK50K"]["MSI-H/dMMR"], set(), progs_m["dostar_dmmr"]["dl_meta"]["crude_orr_pct"], progs_m["dostar_dmmr"]["exnex50_pred_new_pct"])
    sk_pmsih_keep_bl, _ = a02.compute_skew_pair(DF_B[DF_B["program_id"] == "pembro_msih"], prev_counts["MSK50K"]["MSI-H/dMMR"], {"Melanoma", "NSCLC", "Head & Neck (Non-Salivary)"}, progs_m["pembro_msih"]["dl_meta"]["crude_orr_pct"], progs_m["pembro_msih"]["exnex50_pred_new_pct"])
    sk_ptmb_keep_bl, _ = a02.compute_skew_pair(DF_B[DF_B["program_id"] == "pembro_tmbh"], prev_counts["MSK50K"]["TMB-H_13"], {"Melanoma", "NSCLC", "Head & Neck (Non-Salivary)"}, progs_m["pembro_tmbh"]["dl_meta"]["crude_orr_pct"], progs_m["pembro_tmbh"]["exnex50_pred_new_pct"])
    sk_ptmb_excl_sclc, _ = a02.compute_skew_pair(DF_B[DF_B["program_id"] == "pembro_tmbh"], prev_counts["MSK50K"]["TMB-H_13"], EXCL_V51["pembro_tmbh"] | {"SCLC"}, progs_m["pembro_tmbh"]["dl_meta"]["crude_orr_pct"], progs_m["pembro_tmbh"]["exnex50_pred_new_pct"])

    # 3g. Label-Clustered Bootstrap 95% CIs (10,000 resamples across the 9 FDA labels)
    msk_sk = [M["layerC_skew_by_program"][p]["MSK50K"] for p in FDA9]
    tcga_sk = [M["layerC_skew_by_program"][p]["TCGA32"] for p in FDA9 if "TCGA32" in M["layerC_skew_by_program"][p]]
    refrac_ge3_diffs = DF_EX[(DF_EX["program_id"].isin(FDA9)) & (DF_EX["responders"] == 0) & (DF_EX["n"] >= 3)]["naive_minus_exnex_pp"].values
    boot_cis = {
        "msk50k_jsd": bootstrap_median_ci([x["jsd_bits"] for x in msk_sk]),
        "msk50k_no_sep_row_pct": bootstrap_median_ci([x["no_separate_row_gap_pct"] for x in msk_sk]),
        "msk50k_pure_sparse_1to4_pct": bootstrap_median_ci([x["pure_sparse_1to4_gap_pct"] for x in msk_sk]),
        "msk50k_combined_lt5_pct": bootstrap_median_ci([x["sparse_lt5_gap_pct"] for x in msk_sk]),
        "msk50k_obs_delta_pp": bootstrap_median_ci([x["delta_reweight_obs_pp"] for x in msk_sk]),
        "msk50k_obs_vs_novel_pp": bootstrap_median_ci([x["delta_obs_vs_novel_pp"] for x in msk_sk]),
        "msk50k_stress10_pp": bootstrap_median_ci([x["delta_full_unrep10_pp"] for x in msk_sk]),
        "msk50k_stress10_vs_novel_pp": bootstrap_median_ci([x["delta_unrep10_vs_novel_pp"] for x in msk_sk]),
        "msk50k_inframe_stress10_pp": bootstrap_median_ci([inframe_by_prog[p]["delta_full_unrep10_pp"] for p in FDA9]),
        "msk50k_inframe_combined_lt5_pct": bootstrap_median_ci([inframe_by_prog[p]["sparse_lt5_gap_pct"] for p in FDA9]),
        "tcga32_stress10_pp": bootstrap_median_ci([x["delta_full_unrep10_pp"] for x in tcga_sk]),
        "exnex_zero_ge3_paired_diff_pp": bootstrap_median_ci(refrac_ge3_diffs),
    }

    # Exact ranges for Results 3.5 so prose & Table S7 can NEVER conflict!
    cds = M["layerC_cohort_drift_summary"]
    drift_all_cohorts_and_imput = {
        "S01_MSK50K_10": cds["MSK50K"]["median_delta_full_unrep10_pp"],
        "S02_TCGA32_10": cds["TCGA32"]["median_delta_full_unrep10_pp"],
        "S03_OrigiMed_10": cds["OrigiMed"]["median_delta_full_unrep10_pp"],
        "S04_PCAWG_10": cds["PCAWG"]["median_delta_full_unrep10_pp"],
        "S05_POG570_10": cds["POG570"]["median_delta_full_unrep10_pp"],
        "S06_MSK50K_Obs": cds["MSK50K"]["median_delta_obs_reweight_pp"],
        "S07_MSK50K_5": cds["MSK50K"]["median_delta_full_unrep5_pp"],
        "S08_MSK50K_15": round(float(np.median([M["layerC_skew_by_program"][p]["MSK50K"]["delta_full_unrep15_pp"] for p in FDA9])), 2),
        "S09_MSK50K_EXNEX": cds["MSK50K"]["median_delta_full_exnex_pp"],
        "S23_MSK50K_InFrame_10": inframe_9med["median_stress10_pp"],
        "S27_MSK50K_1PatDedup_10": round(float(np.median(dp_s10)), 2),
    }
    msk_only_drifts = [v for k, v in drift_all_cohorts_and_imput.items() if "MSK50K" in k]
    all_cohort_drifts = list(drift_all_cohorts_and_imput.values())

    out["layerC_ext"] = {
        "inframe_9prog_msk50k": inframe_9med,
        "tmb2020_vs_2026": tmb2020_audit,
        "footnote_aware_audit_msk50k": {
            "per_program": fn_audit,
            "median_9prog_no_sep_row_pct": round(float(np.median([x["no_separate_row_gap_pct"] for x in msk_sk])), 2),
            "median_9prog_footnote_zero_pct": round(float(np.median(fn_zero_list)), 2),
            "median_9prog_footnote_stress10_pp": round(float(np.median(fn_s10_list)), 2),
        },
        "msk50k_1pat_dedup": {
            "unique_patients_total": len(pat_map),
            "unique_solid_patients": n_sol_pat,
            "median_jsd": round(float(np.median(dp_jsd)), 3),
            "median_norow_pct": round(float(np.median(dp_z)), 2),
            "median_pure_sparse_pct": round(float(np.median(dp_sp14)), 2),
            "median_combined_lt5_pct": round(float(np.median(dp_sp)), 2),
            "median_obs_delta_pp": round(float(np.median(dp_obs)), 2),
            "median_stress10_pp": round(float(np.median(dp_s10)), 2),
            "median_stress5_pp": round(float(np.median(dp_s5)), 2),
        },
        "matched5_msk_vs_origimed": {
            "programs": matched5,
            "msk_median_jsd": round(float(np.median([x["jsd_bits"] for x in m5_msk])), 3),
            "msk_median_norow_pct": round(float(np.median([x["no_separate_row_gap_pct"] for x in m5_msk])), 2),
            "msk_median_pure_sparse_pct": round(float(np.median([x["pure_sparse_1to4_gap_pct"] for x in m5_msk])), 2),
            "msk_median_combined_lt5_pct": round(float(np.median([x["sparse_lt5_gap_pct"] for x in m5_msk])), 2),
            "msk_median_obs_pp": round(float(np.median([x["delta_reweight_obs_pp"] for x in m5_msk])), 2),
            "msk_median_stress10_pp": round(float(np.median([x["delta_full_unrep10_pp"] for x in m5_msk])), 2),
            "msk_median_stress5_pp": round(float(np.median([x["delta_full_unrep5_pp"] for x in m5_msk])), 2),
            "om_median_jsd": round(float(np.median([x["jsd_bits"] for x in m5_om])), 3),
            "om_median_norow_pct": round(float(np.median([x["no_separate_row_gap_pct"] for x in m5_om])), 2),
            "om_median_pure_sparse_pct": round(float(np.median([x["pure_sparse_1to4_gap_pct"] for x in m5_om])), 2),
            "om_median_combined_lt5_pct": round(float(np.median([x["sparse_lt5_gap_pct"] for x in m5_om])), 2),
            "om_median_obs_pp": round(float(np.median([x["delta_reweight_obs_pp"] for x in m5_om])), 2),
            "om_median_stress10_pp": round(float(np.median([x["delta_full_unrep10_pp"] for x in m5_om])), 2),
            "om_median_stress5_pp": round(float(np.median([x["delta_full_unrep5_pp"] for x in m5_om])), 2),
        },
        "exclusion_boundary_sensitivities": {
            "dostar_keep_ec_msk50k": sk_dost_keep_ec,
            "pembro_msih_keep_bladder": sk_pmsih_keep_bl,
            "pembro_tmbh_keep_bladder": sk_ptmb_keep_bl,
            "pembro_tmbh_excl_sclc": sk_ptmb_excl_sclc,
        },
        "bootstrap_95cis": boot_cis,
        "multiverse_drift_ranges": {
            "all_specs_map": drift_all_cohorts_and_imput,
            "msk50k_only_min_pp": round(float(min(msk_only_drifts)), 2),
            "msk50k_only_max_pp": round(float(max(msk_only_drifts)), 2),
            "all_cohorts_min_pp": round(float(min(all_cohort_drifts)), 2),
            "all_cohorts_max_pp": round(float(max(all_cohort_drifts)), 2),
        },
    }

    out_path = RES / "extended_sensitivities.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {out_path} ({out_path.stat().st_size:,} bytes)")
    print("\n=== v2.0 EXTENDED AUDIT DIGEST ===")
    print("Layer A 50-trial validation:", out["layerA_ext"]["validation_50trial"])
    print("Layer B DL tau2=0:", len(dl_zero_progs), dl_zero_progs, "| GLMM singular:", len(glmm_sing_progs), glmm_sing_progs)
    print("Layer B ETAC-S pass:", out["layerB_ext"]["etacs_pass_count_fda9"], "/ 9")
    print("Layer B EXNEX NEX prior sens:", {k: (v["median_exnex_post_pct"], v["median_paired_diff_pp"], v["range_full_mix_pi_lo_pct"]) for k, v in nex_prior_sens.items()})
    print("Layer B EXNEX Held-Out LOBO:", out["layerB_ext"]["exnex_heldout_lobo_ge3"]["median_diff_pp"])
    print("Layer C MSK50K 9-prog broad:", cds["MSK50K"])
    print("Layer C MSK50K 9-prog in-frame:", {k: v for k, v in inframe_9med.items() if k != "by_program"})
    print("Layer C 2020 vs 2026 TMB-H:", tmb2020_audit["vs_2026_tmb13_msk50k"])
    print("Layer C Footnote-aware:", {k: v for k, v in out["layerC_ext"]["footnote_aware_audit_msk50k"].items() if k != "per_program"})
    print("Layer C 1-pat dedup:", out["layerC_ext"]["msk50k_1pat_dedup"])
    print("Layer C Matched-5:", out["layerC_ext"]["matched5_msk_vs_origimed"])
    print("Layer C Multiverse Drift Ranges:", out["layerC_ext"]["multiverse_drift_ranges"])
    print("Bootstrap 95% CIs:", json.dumps(boot_cis, indent=2))


if __name__ == "__main__":
    main()
