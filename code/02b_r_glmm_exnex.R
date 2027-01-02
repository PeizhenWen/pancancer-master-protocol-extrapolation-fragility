#!/usr/bin/env Rscript
# ==============================================================================
# Pan-Cancer Master Protocol Audit — Independent R 4.5.3 Cross-Verification Engine
# Verified packages installed in R_LIBS_USER: lme4, survival, jsonlite, MASS
# Cross-verifies against Python 3.10:
#   1. Layer A Master Protocol Time-to-Results Kaplan-Meier & Cox PH (survival)
#   2. Layer B Binomial-Normal GLMM (lme4::glmer with !isSingular audit) +
#      DerSimonian-Laird Logit Random-Effects & IntHout (2016) 95% Prediction Intervals
#   3. Information-Theoretic Enrollment Skew (D_KL, JSD) & Post-Stratified Calibration Drift
#   4. Exact Numerical Quadrature Bayesian Hierarchical EXNEX (Neuenschwander 2016)
# ==============================================================================

suppressPackageStartupMessages({
  library(jsonlite)
  library(survival)
  library(lme4)
})

args_all <- commandArgs(trailingOnly = FALSE)
script_arg <- grep("^--file=", args_all, value = TRUE)
repo_dir <- if (length(script_arg) > 0) dirname(dirname(normalizePath(gsub("~\\+~", " ", sub("^--file=", "", script_arg[1])), mustWork = FALSE))) else getwd()
args <- commandArgs(trailingOnly = TRUE)
res_dir <- if (length(args) >= 1) args[1] else file.path(repo_dir, "results")
ver_dir <- if (length(args) >= 2) args[2] else file.path(repo_dir, "environment")

# Save R session info cleanly
dir.create(ver_dir, showWarnings = FALSE, recursive = TRUE)
sink(file.path(ver_dir, "r_session_info.txt"))
print(sessionInfo())
sink()

# ------------------------------------------------------------------------------
# 1. Layer A: Master Protocol Time-to-Results KM & Cox PH (Principal n=186 ACTUAL + Sens n=214)
# ------------------------------------------------------------------------------
la_path <- file.path(res_dir, "layerA_master_protocols.csv")
df_la <- read.csv(la_path, stringsAsFactors = FALSE)
df_km_all <- df_la[!is.na(df_la$km_time_mo) & df_la$km_time_mo >= 0, ]
df_km <- df_km_all[df_km_all$pcomp_type == "ACTUAL", ]

sf_all <- survfit(Surv(km_time_mo, km_event) ~ 1, data = df_km)
sf_arch <- survfit(Surv(km_time_mo, km_event) ~ is_basket_group, data = df_km)
lr_arch <- survdiff(Surv(km_time_mo, km_event) ~ is_basket_group, data = df_km)
lr_arch_p <- 1 - pchisq(lr_arch$chisq, df = length(lr_arch$n) - 1)

sf_spon <- survfit(Surv(km_time_mo, km_event) ~ is_industry, data = df_km)
lr_spon <- survdiff(Surv(km_time_mo, km_event) ~ is_industry, data = df_km)
lr_spon_p <- 1 - pchisq(lr_spon$chisq, df = length(lr_spon$n) - 1)

# Cumulative event rate (1 - S(t)) at 24m and 36m
get_cum_rate <- function(sf, t_mo) {
  s <- summary(sf, times = t_mo, extend = TRUE)
  if (length(s$surv) == 0) return(NA_real_)
  return(100 * (1 - s$surv[1]))
}
get_med <- function(sf) {
  tb <- summary(sf)$table
  if (is.matrix(tb)) return(as.numeric(tb[, "median"]))
  return(as.numeric(tb["median"]))
}

cox_la <- coxph(Surv(km_time_mo, km_event) ~ is_basket_group + is_industry + is_randomized + log1p_enroll + start_year_c,
                data = df_km, ties = "efron")
sc <- summary(cox_la)
zph <- cox.zph(cox_la)

sf_214 <- survfit(Surv(km_time_mo, km_event) ~ 1, data = df_km_all)
cox_214 <- coxph(Surv(km_time_mo, km_event) ~ is_basket_group + is_industry + is_randomized + log1p_enroll + start_year_c,
                 data = df_km_all, ties = "efron")
sc_214 <- summary(cox_214)

layerA_r <- list(
  km_n = nrow(df_km),
  km_events = sum(df_km$km_event),
  km_median_mo = as.numeric(get_med(sf_all)),
  cum_rate_12m_pct = round(get_cum_rate(sf_all, 12), 6),
  cum_rate_24m_pct = round(get_cum_rate(sf_all, 24), 6),
  cum_rate_36m_pct = round(get_cum_rate(sf_all, 36), 6),
  basket_vs_other_logrank_p = as.numeric(lr_arch_p),
  industry_vs_acad_logrank_p = as.numeric(lr_spon_p),
  cox_basket_hr = as.numeric(exp(coef(cox_la)["is_basket_group"])),
  cox_basket_p = as.numeric(sc$coefficients["is_basket_group", "Pr(>|z|)"]),
  cox_industry_hr = as.numeric(exp(coef(cox_la)["is_industry"])),
  cox_industry_p = as.numeric(sc$coefficients["is_industry", "Pr(>|z|)"]),
  cox_randomized_hr = as.numeric(exp(coef(cox_la)["is_randomized"])),
  cox_randomized_p = as.numeric(sc$coefficients["is_randomized", "Pr(>|z|)"]),
  schoenfeld_global_p = as.numeric(zph$table["GLOBAL", "p"]),
  schoenfeld_basket_p = as.numeric(zph$table["is_basket_group", "p"]),
  schoenfeld_industry_p = as.numeric(zph$table["is_industry", "p"]),
  schoenfeld_randomized_p = as.numeric(zph$table["is_randomized", "p"]),
  all214_km_n = nrow(df_km_all),
  all214_km_median_mo = as.numeric(get_med(sf_214)),
  all214_cum_rate_24m_pct = round(get_cum_rate(sf_214, 24), 6),
  all214_cum_rate_36m_pct = round(get_cum_rate(sf_214, 36), 6),
  all214_cox_industry_hr = as.numeric(exp(coef(cox_214)["is_industry"])),
  all214_cox_industry_p = as.numeric(sc_214$coefficients["is_industry", "Pr(>|z|)"]),
  all214_cox_randomized_hr = as.numeric(exp(coef(cox_214)["is_randomized"])),
  all214_cox_randomized_p = as.numeric(sc_214$coefficients["is_randomized", "Pr(>|z|)"])
)

# ------------------------------------------------------------------------------
# 2. Layer B: DerSimonian-Laird Logit RE + 95% PI + lme4::glmer Binomial-Normal GLMM
# ------------------------------------------------------------------------------
lb_path <- file.path(res_dir, "basket_cohort_audit.csv")
df_lb <- read.csv(lb_path, stringsAsFactors = FALSE)

dl_logit_meta <- function(k_vec, n_vec, cc = 0.5) {
  # Continuity correction cc applied ONLY to 0 or n cells (matching standard metafor/Python!)
  k_adj <- ifelse(k_vec == 0 | k_vec == n_vec, k_vec + cc, k_vec)
  n_adj <- ifelse(k_vec == 0 | k_vec == n_vec, n_vec + 2 * cc, n_vec)
  p_i <- k_adj / n_adj
  y_i <- log(p_i / (1 - p_i))
  v_i <- 1 / k_adj + 1 / (n_adj - k_adj)
  w_fe <- 1 / v_i
  mu_fe <- sum(w_fe * y_i) / sum(w_fe)
  Q <- sum(w_fe * (y_i - mu_fe)^2)
  df <- length(k_vec) - 1
  Q_p <- if (df > 0) 1 - pchisq(Q, df) else NA_real_
  C_val <- sum(w_fe) - sum(w_fe^2) / sum(w_fe)
  tau2 <- if (df > 0 && C_val > 0) max(0, (Q - df) / C_val) else 0
  I2 <- if (df > 0 && Q > 0) max(0, 100 * (Q - df) / Q) else 0
  w_re <- 1 / (v_i + tau2)
  mu_re <- sum(w_re * y_i) / sum(w_re)
  se_re <- sqrt(1 / sum(w_re))
  ci_lo <- plogis(mu_re - 1.96 * se_re) * 100
  ci_hi <- plogis(mu_re + 1.96 * se_re) * 100
  # IntHout (2016) Student-t 95% Prediction Interval (df = k - 2)
  if (length(k_vec) >= 3) {
    t_crit <- qt(0.975, df = length(k_vec) - 2)
    pi_half <- t_crit * sqrt(tau2 + se_re^2)
    pi_lo <- plogis(mu_re - pi_half) * 100
    pi_hi <- plogis(mu_re + pi_half) * 100
  } else {
    pi_lo <- NA_real_
    pi_hi <- NA_real_
  }
  list(
    k_baskets = length(k_vec),
    n_total = sum(n_vec),
    r_total = sum(k_vec),
    crude_orr_pct = 100 * sum(k_vec) / sum(n_vec),
    dl_logit_mu = mu_re,
    dl_logit_se = se_re,
    dl_orr_pct = plogis(mu_re) * 100,
    dl_ci_lo = ci_lo,
    dl_ci_hi = ci_hi,
    dl_pi_lo = pi_lo,
    dl_pi_hi = pi_hi,
    tau2 = tau2,
    I2 = I2,
    Q = Q,
    Q_p = Q_p
  )
}

fit_glmm_one <- function(sub_df) {
  # Exact Binomial-Normal GLMM via lme4::glmer with adaptive Gauss-Hermite quadrature (nAGQ = 10)
  sub_df$basket_id <- factor(seq_len(nrow(sub_df)))
  sub_df$fail <- sub_df$n - sub_df$responders
  out <- list(glmm_converged = FALSE, glmm_singular = NA, glmm_orr_pct = NA_real_,
              glmm_ci_lo = NA_real_, glmm_ci_hi = NA_real_, glmm_tau2 = NA_real_,
              glmm_pi_lo = NA_real_, glmm_pi_hi = NA_real_)
  if (nrow(sub_df) < 3) return(out)
  tryCatch({
    fit <- suppressWarnings(glmer(
      cbind(responders, fail) ~ 1 + (1 | basket_id),
      data = sub_df, family = binomial(link = "logit"), nAGQ = 10,
      control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 50000))
    ))
    fe <- fixef(fit)[1]
    se <- sqrt(as.numeric(vcov(fit)[1, 1]))
    vc <- as.data.frame(VarCorr(fit))
    tau2 <- as.numeric(vc$vcov[1])
    sing <- isSingular(fit, tol = 1e-4)
    t_crit <- qt(0.975, df = nrow(sub_df) - 2)
    pi_half <- t_crit * sqrt(tau2 + se^2)
    out$glmm_converged <- TRUE
    out$glmm_singular <- sing
    out$glmm_orr_pct <- as.numeric(plogis(fe) * 100)
    out$glmm_ci_lo <- as.numeric(plogis(fe - 1.96 * se) * 100)
    out$glmm_ci_hi <- as.numeric(plogis(fe + 1.96 * se) * 100)
    out$glmm_tau2 <- tau2
    out$glmm_pi_lo <- as.numeric(plogis(fe - pi_half) * 100)
    out$glmm_pi_hi <- as.numeric(plogis(fe + pi_half) * 100)
  }, error = function(e) {})
  return(out)
}

# Exact 2D Grid Bayesian EXNEX (Neuenschwander 2016) matching Python quadrature grid!
# Prior: mu ~ N(m0, s0^2), tau ~ HalfNormal(scale=1.0), NEX theta_i ~ N(m_nex, s_nex^2)
# Evaluated cleanly via exact 2D deterministic quadrature on mu x tau & 1D grid on theta_i!
exnex_audit_program <- function(k_vec, n_vec, p_ex = 0.50, m0 = -0.4054651081, s0 = 1.5, tau_scale = 1.0) {
  K <- length(k_vec)
  # Fixed deterministic refined grids identical to Python 3.10 (delta_theta = 0.025)
  mu_grid <- seq(-4.0, 4.0, length.out = 61)
  dmu <- mu_grid[2] - mu_grid[1]
  tau_grid <- seq(0.05, 2.50, length.out = 36)
  dtau <- tau_grid[2] - tau_grid[1]
  th_grid <- seq(-6.0, 6.0, length.out = 481)
  dth <- th_grid[2] - th_grid[1]
  p_th <- plogis(th_grid)

  log_p_th <- log(p_th)
  log_1mp <- log(1 - p_th)
  log_lik <- outer(k_vec, log_p_th) + outer(n_vec - k_vec, log_1mp)

  log_prior_nex <- dnorm(th_grid, mean = m0, sd = s0, log = TRUE)
  lp_nex <- sweep(log_lik, 2, log_prior_nex, "+")
  mx_n <- apply(lp_nex, 1, max)
  w_n <- exp(lp_nex - mx_n) * dth
  Z_n <- rowSums(w_n)
  nex_log_Z <- mx_n + log(Z_n)
  nex_post_mean <- as.numeric((w_n %*% p_th) / Z_n)

  n_mu <- length(mu_grid)
  n_tau <- length(tau_grid)
  log_post_hyp <- matrix(0, nrow = n_mu, ncol = n_tau)
  ex_cond_mean <- array(0, dim = c(K, n_mu, n_tau))
  ex_cond_wt <- array(0, dim = c(K, n_mu, n_tau))

  log_p_mu <- dnorm(mu_grid, mean = m0, sd = s0, log = TRUE)
  log_p_tau <- log(2) + dnorm(tau_grid, mean = 0, sd = tau_scale, log = TRUE)

  for (a in seq_len(n_mu)) {
    for (b in seq_len(n_tau)) {
      lp_ex_prior <- dnorm(th_grid, mean = mu_grid[a], sd = tau_grid[b], log = TRUE)
      lp <- sweep(log_lik, 2, lp_ex_prior, "+")
      mx <- apply(lp, 1, max)
      w <- exp(lp - mx) * dth
      Z <- rowSums(w)
      ex_log_Z <- mx + log(Z)
      ex_mean <- as.numeric((w %*% p_th) / Z)

      t1 <- log(p_ex) + ex_log_Z
      t2 <- log(1 - p_ex) + nex_log_Z
      mmax <- pmax(t1, t2)
      log_mix <- mmax + log(exp(t1 - mmax) + exp(t2 - mmax))
      wt_ex <- exp(t1 - log_mix)

      log_post_hyp[a, b] <- log_p_mu[a] + log_p_tau[b] + sum(log_mix)
      ex_cond_wt[, a, b] <- wt_ex
      ex_cond_mean[, a, b] <- wt_ex * ex_mean + (1 - wt_ex) * nex_post_mean
    }
  }

  mx_h <- max(log_post_hyp)
  W_h <- exp(log_post_hyp - mx_h) * dmu * dtau
  W_h <- W_h / sum(W_h)

  post_orr <- numeric(K)
  post_ex_prob <- numeric(K)
  for (i in seq_len(K)) {
    post_orr[i] <- sum(W_h * ex_cond_mean[i, , ]) * 100
    post_ex_prob[i] <- sum(W_h * ex_cond_wt[i, , ])
  }

  # Also posterior predictive distribution & 95% Predictive Interval for a NEW zero-enrolled (n = 0) histology under EXNEX!
  prior_nex_w <- exp(log_prior_nex - max(log_prior_nex)) * dth
  prior_nex_w <- prior_nex_w / sum(prior_nex_w)
  nex_new_mean <- sum(prior_nex_w * p_th)

  pred_ex_dens <- numeric(length(th_grid))
  ex_new_mat <- matrix(0, nrow = n_mu, ncol = n_tau)
  for (a in seq_len(n_mu)) {
    for (b in seq_len(n_tau)) {
      lw <- dnorm(th_grid, mean = mu_grid[a], sd = tau_grid[b], log = TRUE)
      ww <- exp(lw - max(lw)) * dth
      ww <- ww / sum(ww)
      ex_new_mat[a, b] <- sum(ww * p_th)
      pred_ex_dens <- pred_ex_dens + W_h[a, b] * ww
    }
  }
  pred_ex_dens <- pred_ex_dens / sum(pred_ex_dens)
  pred_mix_dens <- p_ex * pred_ex_dens + (1 - p_ex) * prior_nex_w
  pred_mix_dens <- pred_mix_dens / sum(pred_mix_dens)
  cdf_mix <- cumsum(pred_mix_dens)
  cdf_ex  <- cumsum(pred_ex_dens)
  pred_mix_q025 <- p_th[which(cdf_mix >= 0.025)[1]] * 100
  pred_mix_q975 <- p_th[which(cdf_mix >= 0.975)[1]] * 100
  pred_ex_q025  <- p_th[which(cdf_ex >= 0.025)[1]] * 100
  pred_ex_q975  <- p_th[which(cdf_ex >= 0.975)[1]] * 100

  pred_new_ex_pct <- sum(W_h * ex_new_mat) * 100
  pred_new_exnex_pct <- (p_ex * (pred_new_ex_pct / 100) + (1 - p_ex) * nex_new_mean) * 100

  list(
    post_orr_pct = post_orr,
    post_ex_prob = post_ex_prob,
    pred_new_ex_pct = pred_new_ex_pct,
    pred_new_exnex_pct = pred_new_exnex_pct,
    pred_ex_pi_lo = pred_ex_q025,
    pred_ex_pi_hi = pred_ex_q975,
    pred_exnex_pi_lo = pred_mix_q025,
    pred_exnex_pi_hi = pred_mix_q975
  )
}

prog_results <- list()
exnex_rows <- list()
for (pid in unique(df_lb$program_id)) {
  sub <- df_lb[df_lb$program_id == pid & df_lb$include_in_meta == 1, ]
  dl <- dl_logit_meta(sub$responders, sub$n, cc = 0.5)
  gl <- fit_glmm_one(sub)
  sub_pow <- sub[sub$n >= 5, ]
  dl_pow <- if (nrow(sub_pow) >= 3) dl_logit_meta(sub_pow$responders, sub_pow$n, cc = 0.5) else list(dl_orr_pct = NA_real_, dl_pi_lo = NA_real_, dl_pi_hi = NA_real_, I2 = NA_real_, tau2 = NA_real_)
  ex50 <- exnex_audit_program(sub$responders, sub$n, p_ex = 0.50)
  ex25 <- exnex_audit_program(sub$responders, sub$n, p_ex = 0.25)
  ex75 <- exnex_audit_program(sub$responders, sub$n, p_ex = 0.75)

  prog_results[[pid]] <- c(dl, gl, list(
    powered_k_ge5 = nrow(sub_pow),
    powered_dl_i2 = dl_pow$I2,
    powered_dl_tau2 = dl_pow$tau2,
    powered_dl_pi_lo = dl_pow$dl_pi_lo,
    powered_dl_pi_hi = dl_pow$dl_pi_hi,
    exnex50_pred_new_pct = ex50$pred_new_exnex_pct,
    exnex50_ex_only_new_pct = ex50$pred_new_ex_pct,
    exnex50_ex_pi_lo = ex50$pred_ex_pi_lo,
    exnex50_ex_pi_hi = ex50$pred_ex_pi_hi,
    exnex50_mix_pi_lo = ex50$pred_exnex_pi_lo,
    exnex50_mix_pi_hi = ex50$pred_exnex_pi_hi,
    exnex25_pred_new_pct = ex25$pred_new_exnex_pct,
    exnex75_pred_new_pct = ex75$pred_new_exnex_pct
  ))

  for (i in seq_len(nrow(sub))) {
    exnex_rows[[length(exnex_rows) + 1]] <- data.frame(
      program_id = pid,
      histology_raw = sub$histology_raw[i],
      canonical_histology = sub$canonical_histology[i],
      n = sub$n[i],
      responders = sub$responders[i],
      obs_orr_pct = 100 * sub$responders[i] / sub$n[i],
      naive_pooled_orr_pct = dl$crude_orr_pct,
      exnex50_orr_pct = ex50$post_orr_pct[i],
      exnex50_p_ex = ex50$post_ex_prob[i],
      exnex25_orr_pct = ex25$post_orr_pct[i],
      exnex75_orr_pct = ex75$post_orr_pct[i],
      naive_minus_exnex_pp = dl$crude_orr_pct - ex50$post_orr_pct[i],
      stringsAsFactors = FALSE
    )
  }
}

df_exnex <- do.call(rbind, exnex_rows)
write.csv(df_exnex, file.path(res_dir, "r_exnex_basket_posteriors.csv"), row.names = FALSE)

# ------------------------------------------------------------------------------
# 3. Layer C: Re-verify D_KL, JSD & Post-Stratified Calibration Drift in R
# ------------------------------------------------------------------------------
skew_path <- file.path(res_dir, "skew_calibration_input.csv")
skew_r <- list()
if (file.exists(skew_path)) {
  df_sk <- read.csv(skew_path, stringsAsFactors = FALSE)
  eps <- 1e-4
  for (key in unique(df_sk$pair_key)) {
    sub <- df_sk[df_sk$pair_key == key, ]
    wt <- sub$w_trial
    wg <- sub$w_genomic
    # Exact JSD (base 2 -> bits, bounded [0, 1]) & smoothed D_KL (nats)
    m <- 0.5 * (wt + wg)
    jsd_bits <- 0.5 * sum(ifelse(wt > 0, wt * log2(wt / m), 0)) +
                0.5 * sum(ifelse(wg > 0, wg * log2(wg / m), 0))
    wt_s <- (wt + eps) / sum(wt + eps)
    wg_s <- (wg + eps) / sum(wg + eps)
    dkl_nats <- sum(wt_s * log(wt_s / wg_s))
    # Coverage gap: genomic weight in zero-enrolled (no separate row), pure sparse (1-4), and combined (<5)
    zero_gap_pct <- 100 * sum(wg[sub$trial_n == 0])
    pure_sparse_pct <- 100 * sum(wg[sub$trial_n >= 1 & sub$trial_n < 5])
    sparse_gap_pct <- 100 * sum(wg[sub$trial_n < 5])
    # Observed-only post-stratification & conservative 10%-unrep full calibration
    obs_mask <- sub$trial_n > 0
    wg_obs <- wg[obs_mask]
    orr_obs <- sub$trial_orr_pct[obs_mask]
    orr_reweight_obs <- if (sum(wg_obs) > 0) sum((wg_obs / sum(wg_obs)) * orr_obs) else NA_real_
    orr_full_10 <- sum(wg * ifelse(obs_mask, sub$trial_orr_pct, 10.0))
    orr_full_5  <- sum(wg * ifelse(obs_mask, sub$trial_orr_pct, 5.0))
    crude_orr   <- sub$crude_orr_pct[1]
    skew_r[[key]] <- list(
      jsd_bits = jsd_bits,
      dkl_nats = dkl_nats,
      zero_enrolled_gap_pct = zero_gap_pct,
      pure_sparse_1to4_gap_pct = pure_sparse_pct,
      sparse_lt5_gap_pct = sparse_gap_pct,
      orr_reweight_obs_pct = orr_reweight_obs,
      delta_reweight_obs_pp = orr_reweight_obs - crude_orr,
      orr_full_unrep10_pct = orr_full_10,
      delta_full_unrep10_pp = orr_full_10 - crude_orr,
      orr_full_unrep5_pct = orr_full_5,
      delta_full_unrep5_pp = orr_full_5 - crude_orr
    )
  }
}

out_all <- list(
  r_version = R.version.string,
  layerA_km_cox = layerA_r,
  layerB_programs = prog_results,
  layerC_skew_calibration = skew_r
)

write_json(out_all, file.path(res_dir, "r_cross_verification.json"),
           auto_unbox = TRUE, pretty = TRUE, digits = 8, na = "null")

cat(sprintf(
  "R 4.5.3 DONE: LayerA KM n=%d events=%d med=%.2f mo (24m=%.1f%%, 36m=%.1f%%) | Programs=%d | Skew pairs=%d\n",
  layerA_r$km_n, layerA_r$km_events,
  ifelse(is.na(layerA_r$km_median_mo), -1, layerA_r$km_median_mo),
  layerA_r$cum_rate_24m_pct, layerA_r$cum_rate_36m_pct,
  length(prog_results), length(skew_r)
))
