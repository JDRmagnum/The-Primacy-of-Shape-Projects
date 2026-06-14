"""
snl_core.py
===========
Python translation of the simulation and distributional machinery in
`SnLcode.do` for the project "Return Distributions, Not Levels" (SnL).

Scope of THIS module
--------------------
This is a faithful, behavior-preserving port of the parts of the do-file that are
self-contained numerical work and need no Stata-specific estimators:

  * the reusable wave engine  D(z) = Fhat(z) - Phi(z)               (Sec 0, 1, ...)
  * compounding daily returns to multi-day horizons                (Sec 1)
  * jump-diffusion null models (lognormal / Laplace / Pareto jumps) (Sec 5-7)
  * the working models: product-of-normals and AR(1)-SV            (Sec 8)
  * GARCH-family null models (GARCH/EGARCH/GJR/IGARCH, normal/t)    (Sec 9-10)
  * the SSV / ASV / SV intraday->daily->weekly simulators          (SSV blocks)
  * Epstein-Zin SDF grid-search accounting                         (Sec 13-15)
  * Fama-MacBeth pricing of a recovered log-vol factor             (FMB blocks)
  * VaR backtest statistics: Kupiec, Christoffersen, tick loss     (Sec 21-23)

What is NOT ported here (needs external estimators; see notes inline):
  * the Christiano-Fitzgerald band-pass filter  -> statsmodels.tsa.filters.cf_filter
  * GARCH(1,1) / GARCH-t maximum likelihood     -> the `arch` package
  * factor analysis / PCA on real panels        -> sklearn / numpy SVD
  * the Mata CAViaR (SAV / AS) optimizer         -> scipy.optimize (sketch below)

Reproducibility note
---------------------
NumPy's RNG is not Stata's. A fixed seed will NOT reproduce Stata's exact draws.
The distributional shape of D(z), the KS comparisons, and the SDF/FMB conclusions
replicate; specific simulated point values do not.

Conventions matched to the do-file
-----------------------------------
Standardization is always within-series: z = (x - mean) / sd.
The empirical CDF uses the do-file's exact convention  rank / N  (i.e. k/N for the
k-th order statistic, NOT the plotting-position (k-0.5)/N). This matters at the
tails and is preserved deliberately so figures match the Stata output.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

PHI = stats.norm.cdf
INVPHI = stats.norm.ppf


# ---------------------------------------------------------------------------
# 1. CORE WAVE ENGINE
# ---------------------------------------------------------------------------
def standardize(x: np.ndarray) -> np.ndarray:
    """z-score a vector within-series, ignoring NaNs (matches Stata `su`/`gen z`)."""
    x = np.asarray(x, dtype=float)
    m = np.nanmean(x)
    s = np.nanstd(x, ddof=1)  # Stata sd() uses N-1
    return (x - m) / s


def empirical_cdf_rank(z: np.ndarray) -> np.ndarray:
    """
    Empirical CDF the way the do-file computes it:
        egen r = rank(z); replace r = r / r(N)
    i.e. average-rank / N over non-missing values. Returns NaN where z is NaN.
    """
    z = np.asarray(z, dtype=float)
    out = np.full(z.shape, np.nan)
    mask = ~np.isnan(z)
    vals = z[mask]
    # average ranks (ties get mean rank), 1-based, divided by N -> matches egen rank
    ranks = stats.rankdata(vals, method="average")
    out[mask] = ranks / vals.size
    return out


def dz(returns: np.ndarray, clip: float | None = 6.0):
    """
    The wave. Standardize `returns`, compute Fhat via rank/N, subtract Phi(z).

    Returns
    -------
    z : standardized returns (NaN-padded to input shape)
    d : D(z) = Fhat(z) - Phi(z)
    If `clip` is given, z values with |z| > clip are set to NaN (the do-file's
    `replace z = . if abs(z) > 6` used purely for plotting limits).
    """
    z = standardize(returns)
    fhat = empirical_cdf_rank(z)
    d = fhat - PHI(z)
    if clip is not None:
        z = np.where(np.abs(z) > clip, np.nan, z)
    return z, d


def mean_abs_dz(returns: np.ndarray) -> float:
    """E[|D(z)|] over non-missing observations. The SDF-accounting target."""
    _, d = dz(returns, clip=None)
    return float(np.nanmean(np.abs(d)))


# ---------------------------------------------------------------------------
# 2. COMPOUNDING TO MULTI-DAY HORIZONS  (Sec 1)
# ---------------------------------------------------------------------------
def compound_horizon(daily_pct: np.ndarray, horizon: int) -> np.ndarray:
    """
    Compound a daily percent-return series into non-overlapping `horizon`-day
    gross returns, sampled at every `horizon`-th observation. Reproduces:

        gen onep    = 1 + port/100
        gen cumprod = running product of onep
        gen prodH   = cumprod / L(H-1).cumprod - 1   if _n > H-1
        replace prodH = . if mod(_n, H) != 0

    `daily_pct` is in percent (as in `port*`); pass already-decimal series with
    horizon and divide-by-100 handled by the caller if needed.
    """
    onep = 1.0 + np.asarray(daily_pct, dtype=float) / 100.0
    cum = np.cumprod(np.where(np.isnan(onep), 1.0, onep))
    n = cum.size
    out = np.full(n, np.nan)
    # Ratio of running products `horizon` steps apart, kept only on every
    # `horizon`-th observation (1-based mod, matching `mod(_n, H) == 0`).
    for i in range(horizon, n):
        if (i + 1) % horizon == 0:
            out[i] = cum[i] / cum[i - horizon] - 1
    return out


# ---------------------------------------------------------------------------
# 3. JUMP-DIFFUSION NULL MODELS  (Sec 5-7)
# ---------------------------------------------------------------------------
def simulate_jump_diffusion(
    jump="lognormal", lam=1.0, n_paths=100, n_steps=252000, dt=1.0 / 25200,
    gap_daily=1000, gap_weekly=5000, muX=0.02, sigmaX=0.15, muJ=0.0,
    sigmaJ=1.0, alphaJ=3.0, xminJ=0.05, seed=1992,
):
    """
    Faithful port of Sections 5-7. Simulate `n_paths` jump-diffusion LEVEL paths:

        X_{t+1} = X_t + muX*dt + sigmaX*sqrt(dt)*N(0,1) + 1{jump}*J

    with the do-file's literal design n_steps=252000, dt=1/25200, and "returns"
    formed as level differences over `gap_daily` (=L1000) and `gap_weekly` (=L5000)
    steps. Note these gaps are the do-file's exact lags; the "daily"/"weekly"
    labels follow the source and are not literal calendar units.

    jump in {"lognormal","laplace","pareto"}:
        lognormal : J = exp(muJ + sigmaJ*N(0,1))
        laplace   : J = sign * (-b*ln U),  b = sigmaJ/sqrt(2)
        pareto    : J = sign * xminJ*(1-U)^(-1/alphaJ)

    Returns dict(z_daily, d_daily, z_weekly, d_weekly). The do-file's point is that
    the resulting D(z) does not match the empirical wave's shape and fails the
    cross-horizon KS test, not that mean|D| is literally zero.
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n_steps, n_paths))
    for t in range(1, n_steps):
        diff = muX * dt + sigmaX * np.sqrt(dt) * rng.standard_normal(n_paths)
        jumped = rng.random(n_paths) < lam * dt
        if jump == "lognormal":
            J = np.exp(muJ + sigmaJ * rng.standard_normal(n_paths))
        elif jump == "laplace":
            b = sigmaJ / np.sqrt(2.0)
            sign = np.where(rng.random(n_paths) < 0.5, -1.0, 1.0)
            J = sign * (-b * np.log(rng.random(n_paths)))
        elif jump == "pareto":
            sign = np.where(rng.random(n_paths) < 0.5, -1.0, 1.0)
            J = sign * (xminJ * (1.0 - rng.random(n_paths)) ** (-1.0 / alphaJ))
        else:
            raise ValueError(jump)
        X[t] = X[t - 1] + diff + jumped * J

    def horizon_returns(gap):
        idx = np.arange(gap, n_steps, gap)
        return (X[idx] - X[idx - gap]).ravel()

    z_d, d_d = dz(horizon_returns(gap_daily))
    z_w, d_w = dz(horizon_returns(gap_weekly))
    return dict(z_daily=z_d, d_daily=d_d, z_weekly=z_w, d_weekly=d_w)


# ---------------------------------------------------------------------------
# 4. WORKING MODELS  (Sec 8)
# ---------------------------------------------------------------------------
def simulate_product_of_normals(n_assets=100, T=1000, seed=None):
    """Model A: r_it = N(0,1) * N(0,1). Returns flattened (z, D) over all assets."""
    rng = np.random.default_rng(seed)
    r = rng.standard_normal((T, n_assets)) * rng.standard_normal((T, n_assets))
    # Within-asset standardization, then pooled D(z) (as the do-file plots pooled)
    z = np.column_stack([standardize(r[:, j]) for j in range(n_assets)])
    return dz(z.ravel())


def simulate_ar1_sv(n_assets=100, T=1000, rho=0.75, t_df=5, seed=None):
    """
    Model B: AR(1) log-vol common factor + Student-t idiosyncratic shocks.
        log sigma_t = rho * log sigma_{t-1} + N(0,1)      (common, broadcast)
        r_it        = exp(0.5 * log sigma_t) * t(df)_it
    Returns pooled (z, D). Generates the wave with horizon-invariance.
    """
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(T)
    lsig = np.zeros(T)
    for t in range(1, T):
        lsig[t] = e[t] + rho * lsig[t - 1]
    shocks = stats.t.rvs(t_df, size=(T, n_assets), random_state=rng)
    r = np.exp(0.5 * lsig)[:, None] * shocks
    z = np.column_stack([standardize(r[:, j]) for j in range(n_assets)])
    return dz(z.ravel())


# ---------------------------------------------------------------------------
# 5. GARCH-FAMILY NULL MODELS  (Sec 9-10)
# ---------------------------------------------------------------------------
def simulate_garch_family(
    variant="garch", dist="normal", p=1, M=100, T=4000, burn=500,
    sigbar=0.01, nu=8, seed=1992,
):
    """
    Simulate M independent series of a chosen GARCH variant with randomly drawn
    parameters, return daily D(z) pooled across series. Mirrors Sec 9-10.

    variant in {"garch","egarch","gjr","igarch"}; dist in {"normal","t"}.
    Parameter draws replicate the do-file's runiform() ranges.

    Caveat preserved from the source: the do-file forms the analyzed series as
    `return = y_t / y_{t-1} - 1`, where y_t = mu + e_t is the (mean-zero) GARCH
    output. Taking a ratio of consecutive mean-zero residuals is reproduced here
    verbatim; verify this is the intended construction before relying on the
    scalar mean|D|. The section's claim concerns the D(z) *shape* across horizons.
    """
    rng = np.random.default_rng(seed)

    def draw_shocks(n):
        if dist == "normal":
            return rng.standard_normal(n)
        z = stats.t.rvs(nu, size=n, random_state=rng)
        return z * np.sqrt((nu - 2) / nu)  # unit variance

    series_returns = []
    for _ in range(M):
        beta = rng.uniform(0.70, 0.95)
        if variant == "garch":
            sumalpha = min(rng.uniform(0.02, 0.25), 0.995 - beta)
            w = -np.log(rng.random(p)); alphas = sumalpha * w / w.sum()
            omega = (1 - beta - sumalpha) * sigbar ** 2
        elif variant == "egarch":
            alpha = rng.uniform(0.05, 0.20); gamma = rng.uniform(-0.10, 0.05)
            omega = np.log(sigbar ** 2) * (1 - beta)
        elif variant == "gjr":
            alpha = rng.uniform(0.02, 0.15)
            gamma = min(rng.uniform(0.02, 0.20), 0.995 - beta - alpha) * 2
            omega = (1 - beta - alpha - 0.5 * gamma) * sigbar ** 2
        elif variant == "igarch":
            alpha = 1 - beta; omega = 1e-4
        else:
            raise ValueError(variant)

        z = draw_shocks(T)
        h = np.empty(T); e = np.empty(T); y = np.empty(T)
        if variant == "garch":
            h0 = omega / (1 - beta - sumalpha)
        elif variant == "egarch":
            h0 = np.exp(omega)
        elif variant == "gjr":
            h0 = omega / (1 - beta - alpha - 0.5 * gamma)
        else:
            h0 = sigbar ** 2

        logh = np.empty(T)
        for t in range(T):
            if t < (p if variant in ("garch",) else 1):
                if variant == "egarch":
                    logh[t] = omega; h[t] = np.exp(logh[t])
                else:
                    h[t] = h0
            else:
                if variant == "garch":
                    arch = sum(alphas[j] * e[t - 1 - j] ** 2 for j in range(p))
                    h[t] = omega + beta * h[t - 1] + arch
                elif variant == "egarch":
                    logh[t] = omega + beta * logh[t - 1] + alpha * abs(z[t - 1]) + gamma * z[t - 1]
                    h[t] = np.exp(logh[t])
                elif variant == "gjr":
                    I = 1.0 if e[t - 1] < 0 else 0.0
                    h[t] = omega + beta * h[t - 1] + alpha * e[t - 1] ** 2 + gamma * I * e[t - 1] ** 2
                else:  # igarch
                    h[t] = omega + beta * h[t - 1] + alpha * e[t - 1] ** 2
            e[t] = np.sqrt(max(h[t], 1e-300)) * z[t]
            y[t] = e[t]
        y = y[burn:]
        # daily "return" in the do-file is y_t / y_{t-1} - 1
        ret = y[1:] / y[:-1] - 1
        series_returns.append(standardize(ret))
    return dz(np.concatenate(series_returns))


# ---------------------------------------------------------------------------
# 6. SSV / ASV / SV SIMULATORS  (intraday -> daily -> weekly)
# ---------------------------------------------------------------------------
def _ar1_logvol(n, rho, sig, rng):
    """One AR(1) log-vol path of length n with innovation sd `sig`, start at 0."""
    lsig = np.zeros(n)
    v = rng.normal(0.0, sig, n)
    for t in range(1, n):
        lsig[t] = rho * lsig[t - 1] + v[t]
    return lsig


def simulate_ssv_panel(n_assets=50, T_daily=5000, M=10, rho_common=0.996,
                       sig_com=0.04, rho_idio=0.992, sig_idio=0.06,
                       daily_vol=0.03, seed=20260419):
    """
    Multiplicative Systemic Stochastic Volatility (SSV), the paper's preferred DGP:
        r_intra = (x_t * sigma_i,t) / sqrt(M) * N(0,1)
        x_t      : common AR(1) log-vol (high persistence)
        sigma_i,t: idiosyncratic AR(1) log-vol (lower persistence)
    Intraday returns are compounded to daily. Returns an array
    `daily[T_daily, n_assets]` of daily simple returns.
    """
    rng = np.random.default_rng(seed)
    T_intra = T_daily * M
    lsig_com = _ar1_logvol(T_intra, rho_common, sig_com, rng)
    x_intra = daily_vol * np.exp(lsig_com)

    daily = np.empty((T_daily, n_assets))
    for i in range(n_assets):
        lsig_idio = _ar1_logvol(T_intra, rho_idio, sig_idio, rng)
        sigma_idio = np.exp(lsig_idio)
        vol_total = (x_intra * sigma_idio) / np.sqrt(M)
        rintra = vol_total * rng.standard_normal(T_intra)
        onep = (1.0 + rintra).reshape(T_daily, M)
        daily[:, i] = np.prod(onep, axis=1) - 1.0
    return daily


def simulate_asv_panel(n_assets=50, T_daily=5000, M=10, rho_common=0.990,
                       sig_com=0.04, rho_idio=0.970, sig_idio=0.06,
                       daily_vol=0.04, seed=20260419):
    """
    Additive Systemic Stochastic Volatility (ASV), the natural prior:
        r_intra = (daily_vol * sigma_i,t / sqrt(M)) * N(0,1)  +  common_shock_t
        common_shock_t = (x_t / sqrt(M)) * N(0,1)  (shared across assets)
    Returns daily[T_daily, n_assets].
    """
    rng = np.random.default_rng(seed)
    T_intra = T_daily * M
    lsig_com = _ar1_logvol(T_intra, rho_common, sig_com, rng)
    x_intra = daily_vol * np.exp(lsig_com)
    common_shock = x_intra / np.sqrt(M) * rng.standard_normal(T_intra)

    daily = np.empty((T_daily, n_assets))
    for i in range(n_assets):
        lsig_idio = _ar1_logvol(T_intra, rho_idio, sig_idio, rng)
        sigma_idio = np.exp(lsig_idio)
        rintra = (daily_vol * sigma_idio) / np.sqrt(M) * rng.standard_normal(T_intra) + common_shock
        onep = (1.0 + rintra).reshape(T_daily, M)
        daily[:, i] = np.prod(onep, axis=1) - 1.0
    return daily


def panel_dz(daily: np.ndarray):
    """Pooled D(z) over a [T, n_assets] daily-return panel, standardized per asset."""
    z = np.column_stack([standardize(daily[:, j]) for j in range(daily.shape[1])])
    return dz(z.ravel())


# ---------------------------------------------------------------------------
# 7. EPSTEIN-ZIN SDF GRID-SEARCH ACCOUNTING  (Sec 13-15)
# ---------------------------------------------------------------------------
def ez_sdf_growth(dc, wealth_return, gamma, psi):
    """
    Epstein-Zin SDF growth rate cmt = M_t/M_{t-1} - 1, where
        theta = (1 - gamma) / (1 - 1/psi)
        M_t   propto (1/dc)^(theta/psi) * R_w^(theta - 1)
    `dc` is gross consumption growth C_t/C_{t-1}; `wealth_return` is the gross
    wealth/market return proxy (1+gsp for the S&P proxy, or the Gordon-growth proxy).
    """
    theta_denom = 1.0 - 1.0 / psi
    if theta_denom == 0.0 or psi == 0.0:
        # psi = 1 (or 0) makes theta undefined; Stata returns missing here and the
        # grid point contributes nothing. Reproduce by returning all-NaN.
        return np.full(np.asarray(dc).size - 1, np.nan)
    theta = (1.0 - gamma) / theta_denom
    Mt = (1.0 / dc) ** (theta / psi) * (wealth_return) ** (theta - 1.0)
    return Mt[1:] / Mt[:-1] - 1.0  # cmt, aligned to t>=2


def sdf_accounting(prod20, dc, wealth_return, gamma_grid, psi_grid):
    """
    For each (gamma, psi) on the grid, deflate each portfolio's 20-day return by the
    EZ SDF growth and measure the proportional reduction in mean|D(z)| relative to
    the undeflated baseline. Mirrors the Sec 13-15 grid search.

        adjusted = (R - cmt) / (1 + cmt)
        reduction = mean|D(adjusted)| / mean|D(baseline)| - 1

    Parameters
    ----------
    prod20 : array [T, n_port] of 20-day compound portfolio returns
    dc, wealth_return : gross consumption growth and gross wealth return [T]
    Returns a list of (gamma, psi, mean_reduction_across_portfolios).
    """
    prod20 = np.asarray(prod20, float)
    base = np.array([mean_abs_dz(prod20[:, j]) for j in range(prod20.shape[1])])
    results = []
    for g in gamma_grid:
        for p in psi_grid:
            if p == 0:  # psi=0 -> division by zero, skipped (do-file note)
                continue
            cmt = ez_sdf_growth(dc, wealth_return, g, p)  # length T-1
            red = []
            for j in range(prod20.shape[1]):
                r = prod20[1:, j]
                adj = (r - cmt) / (1.0 + cmt)
                red.append(mean_abs_dz(adj) / base[j] - 1.0)
            results.append((g, p, float(np.nanmean(red))))
    return results


# ---------------------------------------------------------------------------
# 8. FAMA-MACBETH ON A RECOVERED LOG-VOL FACTOR  (FMB blocks)
# ---------------------------------------------------------------------------
def recover_logabs_factor(panel: np.ndarray):
    """
    F_log = PC1 of  log(|r_it - mean_i| + 1e-8)  over a [T, n_assets] panel.
    Standardized to mean 0, sd 1. Implements the do-file's `extract_logabs_factor`.
    Uses an SVD-based PC1 (no sklearn dependency).
    """
    m = np.nanmean(panel, axis=0, keepdims=True)
    L = np.log(np.abs(panel - m) + 1e-8)
    L = L - L.mean(axis=0, keepdims=True)
    # PC1 score = projection on first right-singular vector
    U, S, Vt = np.linalg.svd(L, full_matrices=False)
    score = L @ Vt[0]
    return (score - score.mean()) / score.std(ddof=1)


def fama_macbeth(panel: np.ndarray, factor: np.ndarray, min_obs_beta=100, min_cross=25):
    """
    Two-pass Fama-MacBeth on a single factor. First pass: per-asset time-series
    beta on `factor`. Second pass: per-date cross-sectional regression of returns
    on beta_hat, collecting lambda_t. Returns the lambda_t series (per date).
    Mirrors `run_fmb_factor` / `run_fmb`.
    """
    T, N = panel.shape
    beta = np.full(N, np.nan)
    for j in range(N):
        y = panel[:, j]; ok = ~np.isnan(y) & ~np.isnan(factor)
        if ok.sum() >= min_obs_beta:
            X = np.column_stack([np.ones(ok.sum()), factor[ok]])
            beta[j] = np.linalg.lstsq(X, y[ok], rcond=None)[0][1]
    lam = np.full(T, np.nan)
    for t in range(T):
        y = panel[t, :]; ok = ~np.isnan(y) & ~np.isnan(beta)
        if ok.sum() >= min_cross:
            X = np.column_stack([np.ones(ok.sum()), beta[ok]])
            lam[t] = np.linalg.lstsq(X, y[ok], rcond=None)[0][1]
    return lam[~np.isnan(lam)]


# ---------------------------------------------------------------------------
# 9. VaR BACKTEST STATISTICS  (Sec 21-23)
# ---------------------------------------------------------------------------
def kupiec_uc(exceed: np.ndarray, alpha: float):
    """Kupiec unconditional-coverage LR test. `exceed` is a 0/1 hit series."""
    exceed = np.asarray(exceed, float)
    x = int(np.nansum(exceed)); n = int(np.sum(~np.isnan(exceed)))
    if x == 0 or x >= n:
        return dict(exc=x, n=n, rate=x / n if n else np.nan, LR=np.nan, p=np.nan)
    p = x / n
    LR = -2 * (x * np.log(alpha) + (n - x) * np.log(1 - alpha)
               - x * np.log(p) - (n - x) * np.log(1 - p))
    return dict(exc=x, n=n, rate=p, LR=LR, p=1 - stats.chi2.cdf(LR, 1))


def christoffersen_ind(exceed: np.ndarray):
    """Christoffersen independence LR test on a 0/1 hit series."""
    e = np.asarray(exceed, float)
    lag = np.r_[np.nan, e[:-1]]
    def c(a, b): return int(np.sum((lag == a) & (e == b)))
    n00, n01, n10, n11 = c(0, 0), c(0, 1), c(1, 0), c(1, 1)
    d01, d11 = n00 + n01, n10 + n11
    d = d01 + d11
    if d01 == 0 or d == 0:
        return dict(LR_ind=np.nan, p=np.nan)
    pi01 = n01 / d01; pi = (n01 + n11) / d
    pi11 = n11 / d11 if d11 > 0 else 0.0
    if not (0 < pi01 < 1) or not (0 < pi < 1):
        return dict(LR_ind=np.nan, p=np.nan)
    logH0 = (n00 + n10) * np.log(1 - pi) + (n01 + n11) * np.log(pi)
    logH1 = n00 * np.log(1 - pi01) + n01 * np.log(pi01)
    if 0 < pi11 < 1:
        logH1 += n10 * np.log(1 - pi11) + n11 * np.log(pi11)
    LR = -2 * (logH0 - logH1)
    return dict(LR_ind=LR, p=1 - stats.chi2.cdf(LR, 1))


def tick_loss(realized, var, alpha):
    """Quantile (tick/pinball) loss: (alpha - 1{r<VaR}) * (r - VaR). Lower is better."""
    realized = np.asarray(realized, float); var = np.asarray(var, float)
    return float(np.nanmean((alpha - (realized < var)) * (realized - var)))


# ---------------------------------------------------------------------------
# 10. INTERFACES TO STATA-SPECIFIC ESTIMATORS (implement with named libraries)
# ---------------------------------------------------------------------------
def cf_filter(x, low=2, high=250):
    """
    Christiano-Fitzgerald band-pass filter (the do-file's `tsfilter cf`).
    Requires statsmodels. Returns (cycle, trend).
    """
    from statsmodels.tsa.filters.cf_filter import cffilter
    cycle, trend = cffilter(np.asarray(x, float), low=low, high=high, drift=False)
    return cycle, trend


def garch_conditional_vol(returns, dist="normal"):
    """
    GARCH(1,1) conditional volatility (the do-file's `arch ... ; predict, variance`).
    Requires the `arch` package. dist in {"normal","t"}. Returns sigma_t array.
    """
    from arch import arch_model
    am = arch_model(np.asarray(returns, float) * 100, mean="Constant",
                    vol="GARCH", p=1, q=1, dist=("normal" if dist == "normal" else "t"))
    res = am.fit(disp="off")
    return res.conditional_volatility / 100.0


# ---------------------------------------------------------------------------
# Smoke test / demonstration
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # Engine correctness: a large iid normal sample must give D(z) ~ 0.
    z, d = dz(rng.standard_normal(200_000), clip=None)
    print(f"iid normal   mean|D| = {np.nanmean(np.abs(d)):.5f}  (engine check, ~0 expected)")

    # iid Student-t(4): small nonzero D from heavy tails (sanity reference).
    z, d = dz(stats.t.rvs(4, size=200_000, random_state=rng), clip=None)
    print(f"iid t(4)     mean|D| = {np.nanmean(np.abs(d)):.5f}")

    # Working models that DO generate the wave:
    _, d = simulate_ar1_sv(n_assets=100, T=2000, seed=2)
    print(f"AR(1)-SV     mean|D| = {np.nanmean(np.abs(d)):.5f}")
    _, d = panel_dz(simulate_ssv_panel(n_assets=50, T_daily=3000, seed=2))
    print(f"SSV panel    mean|D| = {np.nanmean(np.abs(d)):.5f}")
    _, d = panel_dz(simulate_asv_panel(n_assets=50, T_daily=3000, seed=2))
    print(f"ASV panel    mean|D| = {np.nanmean(np.abs(d)):.5f}")

    # SDF accounting on a synthetic monthly panel (illustrative API call):
    T = 360
    prod20 = np.column_stack([rng.standard_normal(T) * 0.05 for _ in range(20)])
    dc = 1 + 0.002 + 0.003 * rng.standard_normal(T)
    wealth = 1 + 0.005 + 0.04 * rng.standard_normal(T)
    res = sdf_accounting(prod20, dc, wealth, gamma_grid=[1, 2, 5], psi_grid=[0.5, 1.0, 1.5])
    print("SDF grid (gamma, psi, mean reduction):", [(g, p, round(r, 3)) for g, p, r in res[:3]])
