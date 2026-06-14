/*******************************************************************************
* FILE:    03_ssv_factor_fmb.do
* PROJECT: Death of Lévy / "Return Distributions, Not Levels"
* PURPOSE: Construct the Systemic Stochastic Volatility (SSV) common factor and
*          run the two-pass Fama-MacBeth procedure that produces the daily price
*          of SSV risk, lambda_t^SSV. The new empirical finding is that this
*          lambda_t series itself exhibits the wave.
*
* PIPELINE
*   PART A  Build the SSV common log-volatility factor from the 100 FF
*           portfolios, year by year, and save it (with macro/credit controls)
*           as commoner.dta.
*   PART B  Identification regressions of the SSV factor on observable
*           macro/credit factors (produces the coefplots in the paper).
*   PART C  Two-pass Fama-MacBeth on the US single-stock panel (large.dta):
*             pass 1 -> beta_i^SSV per stock (time-series loading on ssvfactor)
*             pass 2 -> lambda_t^SSV per day (cross-sectional price of beta).
*
* INPUTS   french100, pc1_daily_factors, BofA_spreads, cleveland, rf,
*          large (US single-stock panel; built by 00_build_panels.do)
* OUTPUTS  commoner.dta (the SSV factor + controls, keyed by day month year)
*          price_factor.dta (panel with fmb* betas and lambda* by day)
*
* ORDERING DEPENDENCY
*   commoner.dta is produced here in PART A but is also CONSUMED upstream by
*   Section 13 (SDF accounting, which reads ssvfactor). In a clean run, PART A
*   must execute before Section 13. The original monolith relied on a prior
*   run having left commoner.dta on disk. The master runner enforces the order.
*
* IMPORTANT NOTE ON SCOPE
*   The original file also contains an EXPLORATORY 8-factor variant of the
*   Fama-MacBeth pass (lambda0..lambda7 plus volatility/funding/rrpontsyd/SPR
*   loadings) that is not the published specification. That block carries
*   leftover scaffolding: three parallel case variants of the same regressor
*   (fmb_*, Fmb_*, FMB_*) and a coefficient-name mismatch on the FMB_ branch
*   (it runs `reg ret FMB_`i'` but extracts `_b[Fmb_`i']`, a different,
*   nonexistent coefficient name; Stata names are case-sensitive). That line is
*   behavior-bearing, so it is left for the authors to decide on rather than
*   silently changed. This file reproduces only the published two-factor path
*   (lambda0 = SSV alone, lambda1 = SSV controlling for the junk spread SPR).
*   See 00_DATA_AND_PROGRAMS.md, "Known issues", for the exact line.
*******************************************************************************/


/*=============================================================================
* PART A: BUILD THE SSV COMMON LOG-VOLATILITY FACTOR
*
* The SSV factor is the first principal factor of the cross-section of
* log absolute demeaned daily returns, re-extracted within each calendar year
* so the loading structure can drift across a century of data. Using the log
* of the absolute demeaned return makes the factor a common log-volatility
* component, which is what the multiplicative SSV model implies.
*=============================================================================*/

u french100, clear

* Per portfolio: z`x' = log absolute demeaned return = log-volatility proxy.
forv x=1/100 {
    su port`x'
    g z`x'=ln(abs(port`x'-r(mean)))
}

* Missing-data bookkeeping. The z* series go missing whenever a portfolio
* return is missing; the missing_* indicators carry that pattern into the
* factor model, and the missing z* are set to the indicator value so the
* factor routine has a complete matrix to work with.
for num 1/100: g missing_X=zX==.
for num 1/100: replace zX=(1-missing_X) if zX==.
g ssvfactor=.
for num 1/100: g Missing_X=portX==.
for num 1/100: replace portX=(1-missing_X) if zX==.
g market=.

* Year-by-year principal-factor extraction (4 factors, eigenvalue>=1, PF method).
* The first predicted factor is taken as the SSV (log-vol) common component;
* the analogous extraction on raw returns gives a "market" comparison factor.
forvalues x=1926/2025 {
    factor missing_* z*, factors(4) mineigen(1) pf
    predict f
    replace ssvfactor=f if year==`x'
    drop f
    factor Missing_* port*, factors(4) mineigen(1) pf
    predict f
    replace market=f if year==`x'
    drop f
}

* Bring in the daily PC1 factor, credit spreads, and Cleveland Fed series.
merge 1:1 day month year using pc1_daily_factors
drop _merge
merge 1:1 day month year using BofA_spreads
drop _merge

* Convert cumulative rating spreads into adjacent-rating differences
* (AA-A, A-BBB, BBB-BB, BB-B, B-Junk); SPR is the residual junk spread.
replace aa=aa-a
replace a=a-bbb
replace bbb=bbb-bb
replace bb=bb-b
replace b=b-junk
merge 1:1 day month year using cleveland
drop _merge


/*=============================================================================
* PART B: IDENTIFICATION REGRESSIONS (what does the SSV factor load on?)
*
* Standardize every candidate observable, replace missings with zero, and carry
* a missing indicator so the regression sample is held fixed. Then regress the
* SSV factor (and, for comparison, PC1) on progressively richer sets of
* macro/credit controls. model1..model6 feed the coefplots in the paper.
*=============================================================================*/

foreach x in ssvfactor market MKT VIX SPR bbb junk bb a b aa tcurve credmkt liqspread interliq borrcost eqmkt covspread finbeta {
    su `x'
    g z`x'=(`x'-r(mean))/r(sd)
    g missing_`x'=z`x'==.
    replace z`x'=0 if z`x'==.
}

reg zssvfactor zMKT zVIX zSPR missing_MKT missing_VIX missing_SPR
est sto model1

reg zssvfactor zMKT zVIX zaa za zbbb zbb zb zSPR missing_MKT missing_VIX missing_SPR missing_aa missing_a missing_bbb missing_bb missing_b if year>=1996
est sto model2

reg PC1 zMKT zVIX zSPR missing_MKT missing_VIX missing_SPR if year>=1996
est sto model3

reg PC1 zMKT zVIX zaa za zbbb zbb zb zSPR missing_MKT missing_VIX missing_SPR missing_aa missing_a missing_bbb missing_bb missing_b if year>=1996
est sto model4

reg zssvfactor zMKT zVIX zaa za zbbb zbb zb zSPR zcredmkt zliqspread zeqmkt missing_MKT missing_VIX missing_SPR missing_credmkt
est sto model5
reg PC1 zMKT zVIX zaa za zbbb zbb zb zSPR zcredmkt zliqspread zeqmkt missing_MKT missing_VIX missing_SPR missing_credmkt
est sto model6

la var zMKT "MKT"
la var zVIX "VIX"
la var zaa "AA-A"
la var za "A-BBB"
la var zbbb "BBB-BB"
la var zbb "BB-B"
la var zb "B-Junk"
la var zSPR "Junk"
la var zcredmkt "Credit MkT"
la var zliqspread "Liquidty Spread"
la var zeqmkt "Equity Mkt"

coefplot ///
    (model2 , label("Disaggregate") col(navy) msymbol(circle)) ///
    (model1 , label("Aggregate") col(cranberry) msymbol(circle)) ///
    , drop(mMKT mVIX mSPR mDC _cons missing_*) ///
    xline(0, lcolor(black) lpattern(dash)) ///
    xtitle("Coefficient (standardized)") ytitle("") legend(off) ///
    graphregion(color(white)) ///
    title("PC1 Factor Identification: Daily with Risk Spread Info.") ///
    note("95% confidence intervals. Red=Aggregated Spread, Blue=Disaggregated, PC of log of Z-scores")

coefplot ///
    (model2 , label("Disaggregate") col(navy) msymbol(circle)) ///
    (model1 , label("Aggregate") col(cranberry) msymbol(circle)) ///
    (model5 , label("very Disaggregated") col(purple) msymbol(circle)) ///
    , drop(mMKT mVIX mSPR mDC _cons missing_*) ///
    xline(0, lcolor(black) lpattern(dash)) ///
    xtitle("Coefficient (standardized)") ytitle("") legend(off) ///
    graphregion(color(white)) ///
    title("PC1 Factor Identification: Daily with Risk Spread Info.") ///
    note("95% confidence intervals. Red=Aggregated Spread, Blue=Disaggregated, PC of log of Z-scores")

coefplot ///
    (model3 , label("Disaggregate") col(navy) msymbol(circle)) ///
    (model4 , label("Aggregate") col(cranberry) msymbol(circle)) ///
    , drop(mMKT mVIX mSPR mDC _cons missing_*) ///
    xline(0, lcolor(black) lpattern(dash)) ///
    xtitle("Coefficient (standardized)") ytitle("") legend(off) ///
    graphregion(color(white)) ///
    title("PC1 Factor Identification: Daily with Risk Spread Info.") ///
    note("95% confidence intervals. Red=Aggregated Spread, Blue=Disaggregated, PC of Z-scores")

* Persist only the SSV factor and the controls needed downstream.
preserve
keep day month year ssvfactor MKT VIX aa a bbb bb b SPR missing_MKT missing_VIX missing_SPR
sa commoner, replace
restore


/*=============================================================================
* PART C: TWO-PASS FAMA-MACBETH ON THE US SINGLE-STOCK PANEL
*
* Pass 1 (per stock): regress excess returns on the SSV factor to get the
*   stock's SSV beta (fmb0 = univariate, fmb1 = controlling for SPR).
* Pass 2 (per day): regress the cross-section of returns on the estimated
*   betas to get the daily price of SSV risk (lambda0, lambda1).
*
* The new finding: the lambda_t^SSV time series itself exhibits the wave.
*=============================================================================*/

* Build the >=250-trading-day survivor screen used for the LARGE.dta variant.
u Large, clear
keep if year>2014
g day=date-year*10000-month*100
g a=1
bys stock_num: egen b=count(a)
bys day month year: egen c=count(a)
keep if b>249
drop a b c
sa LARGE, replace

* Main panel: merge risk-free rate and the SSV factor, fill gaps, screen.
u large, clear
g day=date-year*10000-month*100
merge m:1 month day year using rf, nogen
merge m:1 day month year using commoner
replace _merge=1 if close==.
bys year: egen R=mean(rf)
replace rf=R if rf==.          // fill missing daily rf with the year mean
drop R

* Keep only stocks that ever matched the SSV factor on a valid trading day.
gen counter=_merge==3
bys stock_num: egen alpha=total(counter)
drop if alpha==0
egen ID=group(stock_num)

for num 0/1 : gen fmbX=.        // fmb0, fmb1 hold pass-1 SSV betas
for num 0/1 : gen consX=.       // cons0, cons1 hold pass-1 intercepts

su ID, d
so ID date
bys ID: g t=_n
xtset ID t
gen ret=ln(close/L.close)-rf    // daily log excess return
drop if abs(ret)>0.2            // drop |ret|>20% as data errors

* ---- PASS 1: time-series SSV beta for each stock -------------------------
* ID==1 is run on its own because cons0/cons1 are only stored from ID==3 on
* in the original; this is preserved verbatim. The forvalues blocks skip the
* IDs that fail estimation in the panel (2, 25, 145, 249, 273, 289): a bare
* `reg` on those would error and abort the loop, so the original steps over
* them by splitting the range. Skipping is behavior-bearing and preserved.
qui {
    reg ret ssvfactor if ID==1
    replace fmb0= _b[ssvfactor] if ID==1
    reg ret ssvfactor SPR if ID==1
    replace fmb1= _b[ssvfactor] if ID==1
}

forvalues x=3/24 {
    qui {
        reg ret ssvfactor if ID==`x'
        replace fmb0= _b[ssvfactor] if ID==`x'
        replace cons0= _b[_cons] if ID==`x'
        reg ret ssvfactor SPR if ID==`x'
        replace fmb1= _b[ssvfactor] if ID==`x'
        replace cons1= _b[_cons] if ID==`x'
    }
    disp "`x'"
}
forvalues x=26/144 {
    qui {
        reg ret ssvfactor if ID==`x'
        replace fmb0= _b[ssvfactor] if ID==`x'
        reg ret ssvfactor SPR if ID==`x'
        replace fmb1= _b[ssvfactor] if ID==`x'
    }
    disp "`x'"
}
forvalues x=146/248 {
    qui {
        reg ret ssvfactor if ID==`x'
        replace fmb0= _b[ssvfactor] if ID==`x'
        reg ret ssvfactor SPR if ID==`x'
        replace fmb1= _b[ssvfactor] if ID==`x'
    }
    disp "`x'"
}
forvalues x=250/272 {
    qui {
        reg ret ssvfactor if ID==`x'
        replace fmb0= _b[ssvfactor] if ID==`x'
        reg ret ssvfactor SPR if ID==`x'
        replace fmb1= _b[ssvfactor] if ID==`x'
    }
    disp "`x'"
}
forvalues x=274/288 {
    qui {
        reg ret ssvfactor if ID==`x'
        replace fmb0= _b[ssvfactor] if ID==`x'
        reg ret ssvfactor SPR if ID==`x'
        replace fmb1= _b[ssvfactor] if ID==`x'
    }
    disp "`x'"
}

hist fmb0, col(blue) leg(off) xtitle("Distribution of {&beta}{sub:it}{sup:SSV}") percent

* ---- PASS 2: cross-sectional price of SSV risk each day ------------------
* Rebuild a contiguous daily index, require at least 3 stocks per day, then
* require e(N)>=50 inside the loop before storing lambda (the >=3 screen keeps
* the loop from running on near-empty days; the >=50 screen sets the estimation
* floor for a stored price).
drop date
for num 0/1: gen lambdaX=.
g gamma=1
egen date=group(day month year)
bys date: egen sample=count(gamma)
drop if sample<3
drop date
egen date=group(day month year)

forvalues x=1/6821 {
    qui {
        reg ret fmb0 if date==`x'
        replace lambda0=_b[fmb0] if date==`x' & e(N)>=50
        reg ret fmb1 if date==`x'
        replace lambda1=_b[fmb1] if date==`x' & e(N)>=50
    }
    disp "t=`x'"
}

drop date
gen date=dmy(day,month,year)
sa price_factor, replace

* Significance of the average price of SSV risk and equality across specs.
su lambda*
for num 0/1: ttest lambdaX==0
ttest lambda0==lambda1

* Daily aggregate return series for autocorrelation diagnostics.
bys date: egen Ret=mean(ret)
collapse Ret ssvfactor MKT VIX SPR bbb bb a b aa missing_MKT missing_VIX missing_SPR, by(date)
tsset date

corrgram Ret, lags(20)
reg Ret ssvfactor
predict r_factor, residual
corrgram r_factor, lags(20)
reg Ret ssvfactor MKT VIX SPR bbb bb a b aa missing_MKT missing_VIX missing_SPR
predict r_t, residual
corrgram r_t, lags(20)
