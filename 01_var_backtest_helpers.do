/*******************************************************************************
* FILE:    01_var_backtest_helpers.do
* PROJECT: Death of Lévy / "Return Distributions, Not Levels"
* PURPOSE: Define the three Value-at-Risk backtest programs used by the
*          out-of-sample VaR exercises (Sections 21-23, S&P / Nasdaq / Bitcoin)
*          and by the CAViaR comparison block.
*
* WHY THIS FILE EXISTS
*   In the original monolithic do-file these three programs were copied
*   verbatim into each of the four backtest sections. The definitions were
*   byte-identical across S&P, Nasdaq, and Bitcoin (verified by hash), and the
*   CAViaR block added dq_test_em on top of the same two. Defining them once
*   here and "run"-ing this file at the top of each section is behavior-
*   identical: each program opens with `capture program drop`, so re-running is
*   idempotent and overwrites any earlier copy with the same code.
*
* USAGE
*   At the top of any backtest section:
*       do 01_var_backtest_helpers.do
*   then call the programs as before, e.g.
*       kupiec_uc exc_g1 0.01 "Gaussian GARCH"
*       christoffersen_ind exc_g1 "Gaussian GARCH"
*       dq_test_em hit_g1 q_g1 0.01 "Gaussian GARCH"
*
* CONVENTIONS USED BY ALL THREE
*   - An "exceedance" indicator exc_* equals 1 on a day when the realized
*     return falls below the model's VaR cutoff, 0 otherwise.
*   - alpha_dec is the target tail probability in decimal form (0.01 or 0.05).
*   - mname is a label string printed alongside the result.
*   - Tick (quantile) loss is NOT a program; it is computed inline in each
*     section as  tick = (alpha - 1{u<0}) * u  with u = realized - VaR, then
*     summarized with `su`. See the section files for that one-liner.
*******************************************************************************/

/*-----------------------------------------------------------------------------
* KUPIEC UNCONDITIONAL COVERAGE TEST (LR_uc)
*
* H0: the true exceedance probability equals the target alpha.
* The statistic is the standard likelihood ratio of a Bernoulli model with
* the observed exceedance frequency p against one fixed at alpha:
*       LR_uc = -2 [ x ln(alpha) + (n-x) ln(1-alpha)
*                    - x ln(p)    - (n-x) ln(1-p) ]   ~  chi2(1) under H0
* where x = number of exceedances, n = number of observations, p = x/n.
*
* Boundary handling (kept exactly as in the original):
*   - x == 0  : LR is undefined (log(0)); report "too conservative" and exit.
*   - x >= n  : every observation is an exceedance; report "misspecified".
*----------------------------------------------------------------------------*/
capture program drop kupiec_uc
program define kupiec_uc
    args exc_var alpha_dec mname

    qui su `exc_var'
    local x = r(sum)        // exceedance count
    local p = r(mean)       // observed exceedance rate
    local n = r(N)          // sample size

    if `x' == 0 {
        di "  `mname': 0 exceedances (0.000%)" ///
           "  LR: undefined — model too conservative"
        exit
    }
    if `x' >= `n' {
        di "  `mname': all obs are exceedances — model misspecified"
        exit
    }

    local LR = -2*(                                                ///
          `x'     *log(`alpha_dec')   +(`n'-`x')*log(1-`alpha_dec') ///
        - `x'     *log(`p')           -(`n'-`x')*log(1-`p')         ///
    )
    local pval = 1 - chi2(1, `LR')

    di "  `mname': exc=" `x' "/" `n'                              ///
       "  rate=" %5.3f `p'*100 "%"                                ///
       "  LR=" %6.3f `LR'                                         ///
       "  p=" %5.3f `pval'
end

/*-----------------------------------------------------------------------------
* CHRISTOFFERSEN INDEPENDENCE TEST (LR_ind)
*
* H0: exceedances are serially independent (no clustering of tail breaches).
* Builds the 2x2 transition count matrix of the exceedance indicator:
*       n00 = #{no exceedance -> no exceedance}
*       n01 = #{no exceedance -> exceedance}
*       n10 = #{exceedance    -> no exceedance}
*       n11 = #{exceedance    -> exceedance}
* and compares a first-order Markov chain (state-dependent transition
* probabilities pi01, pi11) against an i.i.d. chain (common pi):
*       LR_ind = -2 ( logL_iid - logL_markov )  ~  chi2(1) under H0.
*
* The cascade of boundary cases (pi/pi01/pi11 at 0 or 1, or missing
* transitions) is preserved exactly: each degenerate configuration either
* drops the corresponding term from logH1 or exits with a diagnostic message.
*----------------------------------------------------------------------------*/
capture program drop christoffersen_ind
program define christoffersen_ind
    args exc_var mname

    tempvar lag
    quietly gen `lag' = `exc_var'[_n-1]

    quietly count if `lag'==0 & `exc_var'==0
    local n00 = r(N)
    quietly count if `lag'==0 & `exc_var'==1
    local n01 = r(N)
    quietly count if `lag'==1 & `exc_var'==0
    local n10 = r(N)
    quietly count if `lag'==1 & `exc_var'==1
    local n11 = r(N)

    local d01 = `n00'+`n01'     // transitions out of state 0
    local d11 = `n10'+`n11'     // transitions out of state 1
    local d   = `d01'+`d11'     // total usable transitions

    if `d01'==0 | `d'==0 {
        di "  `mname': insufficient transitions — test undefined"
        exit
    }

    local pi01 = `n01'/`d01'              // P(exc | prev no-exc)
    local pi   = (`n01'+`n11')/`d'        // pooled P(exc)

    if `d11' > 0 {
        local pi11 = `n11'/`d11'          // P(exc | prev exc)
    }
    else {
        local pi11 = 0
    }

    if `pi01'<=0 | `pi01'>=1 | `pi'<=0 | `pi'>=1 {
        di "  `mname': boundary pi — LR_ind undefined"
        exit
    }

    * Restricted (i.i.d.) log-likelihood
    local logH0 = (`n00'+`n10')*log(1-`pi') + (`n01'+`n11')*log(`pi')

    * Unrestricted (Markov) log-likelihood, built term by term so that
    * degenerate pi11 values do not produce log(0).
    local logH1 = `n00'*log(1-`pi01') + `n01'*log(`pi01')

    if `pi11'>0 & `pi11'<1 {
        local logH1 = `logH1' +                                    ///
            `n10'*log(1-`pi11') + `n11'*log(`pi11')
    }
    else if `pi11'==0 & `n11'==0 {
        local logH1 = `logH1' + `n10'*log(1-`pi11')
    }
    else if `pi11'==1 & `n10'==0 {
        local logH1 = `logH1' + `n11'*log(`pi11')
    }
    else {
        di "  `mname': boundary pi11 inconsistent — undefined"
        exit
    }

    local LR_ind = -2*(`logH0'-`logH1')
    local pval   = 1-chi2(1,`LR_ind')

    di "  `mname': pi01=" %5.3f `pi01'                            ///
       "  pi11=" %5.3f `pi11'                                     ///
       "  LR_ind=" %6.3f `LR_ind'                                 ///
       "  p=" %5.3f `pval'
end

/*-----------------------------------------------------------------------------
* ENGLE-MANGANELLI DYNAMIC QUANTILE TEST (DQ)
*
* H0: the hit sequence is unpredictable from its own past and from the
*     contemporaneous VaR level. Regress the de-meaned hit indicator on four
*     of its lags plus the VaR series and form
*       DQ = T * MSS / [ alpha (1-alpha) ]  ~  chi2(K)
*     with K = (number of regressors) + 1. MSS is the model sum of squares.
*
* Only the CAViaR comparison block uses this test. hit_dm_var is the de-meaned
* hit variable (hit - alpha); var_var is the fitted VaR series.
*----------------------------------------------------------------------------*/
capture program drop dq_test_em
program define dq_test_em
    args hit_dm_var var_var alpha_dec mname
    tempvar l1 l2 l3 l4
    gen `l1' = `hit_dm_var'[_n-1]
    gen `l2' = `hit_dm_var'[_n-2]
    gen `l3' = `hit_dm_var'[_n-3]
    gen `l4' = `hit_dm_var'[_n-4]
    quietly reg `hit_dm_var' `l1' `l2' `l3' `l4' `var_var' if `l4'!=.
    local K    = e(df_m) + 1
    local T_dq = e(N)
    local DQ   = `T_dq'*e(mss)/(`alpha_dec'*(1-`alpha_dec'))
    di "  `mname': DQ=" %7.3f `DQ' "  df=" `K' ///
       "  p=" %5.3f 1-chi2(`K',`DQ')
end
