# Replication code — "Return Distributions, Not Levels" (SnL)

Ramos-Mercado & Alonso-Díaz. This repository documents the wave object
`D(z) = Fhat(z) - Phi(z)` (the within-series deviation of standardized return
CDFs from the normal benchmark) and all of the simulations, SDF accounting,
factor analysis, and out-of-sample VaR exercises in the paper.

## Layout

```
.
├── 00_DATA_AND_PROGRAMS.md   # every input the code reads, every file it writes,
│                             #   the raw-data build programs still to be added,
│                             #   and known caveats/bugs
├── stata/
│   ├── 00_master.do          # run-order backbone: section-to-file map and the
│   │                         #   data dependencies for every stage
│   ├── 00_build_panels.do    # cleaned, parameterized builder for the intraday
│   │                         #   index panel and the US/UK stock panels
│   ├── 01_var_backtest_helpers.do  # kupiec_uc, christoffersen_ind, dq_test_em
│   │                         #   (de-duplicated; were copied into 4 sections)
│   ├── 02_caviar_mata.do     # SAV/AS CAViaR Mata optimizer, fully commented
│   └── 03_ssv_factor_fmb.do  # SSV common factor + two-pass Fama-MacBeth that
│                             #   produces the daily price of SSV risk, lambda_t
└── python/
    ├── snl_core.py           # reusable D(z) engine + faithful ports of the
    │                         #   simulation sections (no Stata dependency)
    └── snl_caviar.py         # CAViaR (SAV/AS) port to scipy.optimize
```

The original monolithic `SnLcode.do` runs top to bottom in Stata and is the
authoritative source for the published numbers. The Python module is a clean,
shareable reimplementation of the parts that are pure numerical work.

## Run order (Stata)

`stata/00_master.do` is the navigational backbone: it lists the run order, maps
every paper section to the file that produces it, and documents the dataset each
stage reads and writes. In brief:

1. Build the raw inputs listed in `00_DATA_AND_PROGRAMS.md` (FF portfolios,
   Stooq indices/FX/crypto, FRED macro and spread series, options, etc.) and the
   three panels via `stata/00_build_panels.do`.
2. Load the factored-out modules where needed: `01_var_backtest_helpers.do` at
   the top of each VaR section, `02_caviar_mata.do` before the CAViaR block, and
   `03_ssv_factor_fmb.do` before Section 13.
3. Run `SnLcode.do`. The one ordering dependency: the SSV-factor block in module
   03 saves `commoner.dta`, which Section 13 consumes, so module 03 runs first.

## Python environment

```
python >= 3.10
numpy, scipy                 # required for snl_core.py
statsmodels                  # only for cf_filter()  (Christiano-Fitzgerald)
arch                         # only for garch_conditional_vol()  (GARCH MLE)
```

`python python/snl_core.py` runs a self-check: an iid-normal sample returns
mean|D| ≈ 0.0004 (engine validation), iid t(4) ≈ 0.033, and the SSV / AR(1)-SV
models produce the wave.

## What the Python module covers, and what it defers

Ported and runnable with numpy/scipy alone: the wave engine (`dz`), multi-day
compounding, jump-diffusion nulls, the product-of-normals and AR(1)-SV working
models, the GARCH/EGARCH/GJR/IGARCH nulls, the SSV/ASV/SV intraday→daily→weekly
simulators, the Epstein-Zin SDF grid accounting, Fama-MacBeth on a recovered
log-vol factor, and the VaR backtest statistics (Kupiec, Christoffersen, tick
loss).

Deferred to named libraries (thin wrappers provided, with the import inside the
function): the Christiano-Fitzgerald band-pass filter (`statsmodels`), GARCH /
GARCH-t maximum likelihood (`arch`), and panel factor analysis / PCA (numpy SVD
or `sklearn`). The Mata CAViaR (SAV / AS) optimizer is ported in
`python/snl_caviar.py` using `scipy.optimize` Nelder-Mead.

## Caveats carried over from the source (see the inventory for detail)

- Stata and NumPy RNGs differ; a fixed seed does not reproduce identical draws
  across languages. Distributional conclusions replicate; specific simulated
  values do not.
- `index4` / `index5` store month in the variable named `day` and vice versa;
  the code corrects this with `dmy(month, day, year)`. Better fixed at build time.
- The GARCH-family simulators form the analyzed series as `y_t / y_{t-1} - 1` on
  a mean-zero series; this is reproduced verbatim and flagged for verification.
- Several Fama-MacBeth loops use hardcoded index bounds that skip dates failing
  estimation; the UK `/2/` import and the intraday `42/62` import re-run
  overlapping ranges and double-count instruments. `00_build_panels.do` preserves
  the original coverage by default and exposes a `DEDUPE` switch to remove the
  overlaps.

## Status

Delivered so far: the data/program inventory; the Python core engine with all
simulation-section ports and the CAViaR port; the cleaned data-panel builder;
the de-duplicated VaR backtest helpers; the commented CAViaR Mata optimizer; the
SSV-factor / Fama-MacBeth module; and the master runner that ties the run order
together. Sections 0-19 of `SnLcode.do` already carry clean headers and inline
comments and are kept as the authoritative empirical file.

Still open: writing the raw-data build programs named in the inventory (the user
generates these from the raw downloads); reproducing the exploratory 8-factor
Fama-MacBeth variant is intentionally out of scope until the case-mismatch line
flagged in the inventory is resolved by the authors; and porting the empirical
Python paths that depend on `arch` / factor analysis / the CF filter beyond the
provided wrappers.
