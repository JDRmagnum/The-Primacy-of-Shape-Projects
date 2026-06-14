/*******************************************************************************
* FILE:    00_master.do
* PROJECT: Death of Lévy / "Return Distributions, Not Levels"
* AUTHORS: Jorge D. Ramos-Mercado and Santiago Alonso-Díaz
*
* WHAT THIS FILE IS
*   The navigational backbone for the replication code. It sets the project
*   root, lists the run order, and documents which datasets each stage needs
*   and produces. The bulk of the empirical analysis lives in the single
*   annotated file SnLcode.do (Sections 0-23). The pieces that were factored
*   out for legibility are the four modules listed under STAGE 1 below.
*
* HOW TO RUN
*   1. Set $ROOT to the folder that holds the raw data and the built .dta files.
*   2. Build the input datasets once (see 00_DATA_AND_PROGRAMS.md for the list
*      of build programs you generate from the raw downloads).
*   3. Either `do SnLcode.do` straight through, or step section by section.
*   This file is documentation-first: the `do` lines are commented out so that
*   sourcing it does not kick off a multi-hour run by accident. Uncomment the
*   stages you want.
*
* GLOBALS
*   $ROOT  base path for raw inputs and built datasets. Replace the hardcoded
*          /Users/jorgedavidramosmercado/Dropbox/... paths in the build
*          programs with this global (00_build_panels.do already does so).
*******************************************************************************/

global ROOT "/Users/jorgedavidramosmercado/Dropbox"   // <-- edit for your machine
cd "$ROOT"

* version pin for reproducibility (edit to your installed version)
* version 18


/*=============================================================================
* STAGE 0: BUILD INPUT DATASETS (run once)
*
* These programs turn raw downloads into the .dta files the analysis consumes.
* They are listed and specified in 00_DATA_AND_PROGRAMS.md. The panel builder
* is already cleaned and parameterized on $ROOT.
*=============================================================================*/

* do stata/00_build_panels.do        // -> intra_index.dta, large.dta, Large.dta
* do build_french100.do              // -> french100.dta   (100 FF portfolios)
* do build_ff_factors.do             // -> fama.dta, fama5.dta
* do build_fred_macro.do             // -> rf, m2, cpi_monthly, industrial_monthly, fedrevrepo
* do build_sdf_crra.do               // -> sdf, sdf_data, sdf_data_refined
* do build_options.do                // -> options.dta, risk_neutral_sim, heston/bates sims
* do build_static_dists.do           // -> staticdists.dta, Empirical.dta


/*=============================================================================
* STAGE 1: FACTORED-OUT MODULES (load before the sections that use them)
*
* These are the messy blocks that were pulled out of the monolith, cleaned, and
* documented. Each is behavior-preserving relative to the original.
*=============================================================================*/

* do stata/01_var_backtest_helpers.do   // kupiec_uc, christoffersen_ind, dq_test_em
                                          //   used by Sections 21-23 and CAViaR
* do stata/02_caviar_mata.do             // SAV/AS CAViaR Mata optimizer
                                          //   load before the CAViaR backtest
* do stata/03_ssv_factor_fmb.do          // SSV factor + Fama-MacBeth lambda_t
                                          //   PRODUCES commoner.dta; must run
                                          //   before Section 13 (SDF accounting)


/*=============================================================================
* STAGE 2: MAIN ANALYSIS (SnLcode.do, Sections 0-23)
*
* Section map and the datasets each section touches. The wave object throughout
* is D(z) = Fhat(z) - Phi(z), the within-series deviation of the standardized
* empirical CDF from the standard normal, with Fhat computed as rank/N.
*
*   S0   Baseline distributional comparison        in: staticdists, Empirical
*   S1   Empirical wave, 100 FF x 100yr, 5 horizons in: french100
*                                                  out: monthly_portfolios,
*                                                       daily_portfolios, lags
*   S2   Temporal stability across sub-periods     in: french100
*   S3   Universality, indices/FX/crypto (CF)      in: index*, forex, coinbase...
*   S4   Universality, raw cross-asset scatter     in: same as S3
*   S5-7 Jump-diffusion nulls (LN / Laplace / Pareto jumps)        simulated
*   S8   Working models: product-of-normals, AR(1)-SV             simulated
*   S9-10 GARCH family nulls (normal / t shocks)                  simulated
*   S11  Credit spreads + VIX common factor        in: BofA_spreads, vixes
*   S12  Exploratory SDF (correlation)             in: sdf
*   S13  SDF accounting, headline PCE              in: sdf_data, commoner(!)
*   S14  SDF accounting, NIPA ND+S (refined)       in: sdf_data_refined
*                                                  HEADLINE: EZ+S&P 79%, EZ+GG 70%
*   S15  Post-2016 subsample robustness
*   S16  Risk-neutral returns: options vs BS/Heston/Bates  in: options, *_sim
*   S17  Options-implied pricing kernel            in: options, risk_neutral_sim
*   S18  PC1 monthly factor identification
*   S19  PC1 daily factor identification           in: pc1_daily_factors
*   S20  Placebo SDF (VIX/spread/CPI/industrial as fake deflators)
*   S21  OOS VaR backtest, S&P      uses STAGE 1 helpers   in: index4
*   S22  OOS VaR backtest, Nasdaq   uses STAGE 1 helpers   in: index5
*   S23  OOS VaR backtest, Bitcoin  uses STAGE 1 helpers   in: gbit
*   ---  CAViaR comparison block    uses STAGE 1 helpers + 02_caviar_mata
*
* NOTE on Section 13 / commoner.dta ordering:
*   Section 13 reads ssvfactor from commoner.dta, which is produced by
*   03_ssv_factor_fmb.do (STAGE 1). Run STAGE 1's module 03 before STAGE 2's
*   Section 13. The original monolith assumed commoner.dta already existed on
*   disk from a previous run.
*=============================================================================*/

* do SnLcode.do


/*=============================================================================
* STAGE 3: SIMULATORS (SSV / ASV / SV) AND THE LAMBDA-WAVE
*
* The intraday -> daily -> weekly simulators for the multiplicative (SSV),
* additive (ASV), and plain stochastic-volatility models live in the tail of
* SnLcode.do. They are also available as a clean, validated Python engine in
* python/snl_core.py (functions simulate_ssv_panel, simulate_asv_panel,
* simulate_ar1_sv, plus panel_dz and fama_macbeth). Use whichever is convenient;
* both implement the same design (common AR(1) log-vol x asset-specific AR(1)
* log-vol, same seeds and parameters across SSV and ASV).
*=============================================================================*/

* (run within SnLcode.do tail, or reproduce via python/snl_core.py)
