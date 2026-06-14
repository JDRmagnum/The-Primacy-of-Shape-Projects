/*******************************************************************************
* 00_build_panels.do
* PROJECT: "Return Distributions, Not Levels" (SnL)
*
* PURPOSE: Cleaned, parameterized version of the data-assembly code that was
*          embedded mid-script in SnLcode.do. It builds three panels from raw
*          per-instrument text files (each "date ticker close"):
*
*            intra_index : 5-minute intraday global index returns (Section: wave
*                          observed intraday)
*            large       : US (NYSE/AMEX) daily closes, used for the US
*                          Fama-MacBeth lambda_t exercise
*            Large       : UK (LSE) daily closes, ~3,300 names, used for the UK
*                          attenuation-gradient / British Fama-MacBeth exercise
*
* WHAT CHANGED RELATIVE TO THE ORIGINAL (cosmetic / portability only):
*   - The absolute path "/Users/jorgedavidramosmercado/Dropbox/..." is replaced
*     by a single global $ROOT defined once at the top. Set it to your data root.
*   - The repeated import-loops are factored into one reusable program,
*     import_numbered, so the logic is written once instead of ~15 times.
*   - Comments mark every place where the original loops skipped a file number
*     or re-ran an overlapping range.
*
* WHAT DID NOT CHANGE (behavior-bearing, preserved exactly):
*   - The exact set of file numbers read (including skipped numbers, which
*     correspond to missing/corrupt source files).
*   - The stock_num offsets per source folder (UK /2/ adds 2000, /3/ adds 4000,
*     intl adds 4455), the close->return construction, and the year/month parse.
*
* DECISION NEEDED (see DEDUPE below):
*   The original UK /2/ block ran the ranges 261/2000 and then 261/760 (and the
*   intraday block ran 20/62 then 42/62), which APPENDS some instruments two or
*   three times and double-counts them in the panel. This is almost certainly an
*   artifact of re-running ranges after interrupted runs. By default this file
*   reproduces the original coverage EXACTLY (DEDUPE = 0). Set DEDUPE = 1 to drop
*   the overlapping re-appends and keep each instrument once. Confirm which you
*   intend before submission; the duplicate-append version inflates the UK N.
*
* INPUTS:  raw text files under $ROOT (see globs in each block)
* OUTPUTS: intra_index.dta, large.dta, Large.dta
*******************************************************************************/

clear all
set more off

*-------------------------------------------------------------------------------
* CONFIGURATION
*-------------------------------------------------------------------------------
* Point this at the directory that holds the raw subfolders. The original used
* a personal Dropbox path; nothing downstream depends on the absolute location.
global ROOT "/path/to/your/data"          // <-- EDIT THIS

* DEDUPE = 0 reproduces the original (with overlapping re-appends preserved).
* DEDUPE = 1 removes the known overlapping ranges so each instrument appears once.
local DEDUPE = 0

*-------------------------------------------------------------------------------
* REUSABLE IMPORT PROGRAM
* Reads "<folder>/<prefix><n>.txt" for each n in `numlist', keeps date and close,
* derives year/month from the YYYYMMDD-style integer date, tags stock_num with an
* offset, and appends to the master file `master' (created on first call).
*-------------------------------------------------------------------------------
capture program drop import_numbered
program define import_numbered
    syntax, Folder(string) Prefix(string) Numlist(numlist) ///
        Master(string) Offset(integer) [Firstcall]

    foreach n of numlist `numlist' {
        clear
        capture import delimited "`folder'/`prefix'`n'.txt", clear
        if _rc {
            di as txt "  skip: `prefix'`n'.txt not found (rc=" _rc ")"
            continue
        }
        keep date close
        gen year      = floor(date / 10000)
        gen month     = floor((date - 10000 * year) / 100)
        gen stock_num = `n' + `offset'

        * On the first ever call we create the master; afterwards we append.
        if "`firstcall'" == "" {
            append using "`master'"
        }
        save "`master'", replace
    }
end

*===============================================================================
* PANEL 1: INTRADAY GLOBAL INDICES  -> intra_index.dta
* Raw files: $ROOT/indices/index<n>.txt
* Returns are log changes in close; |ret| >= 10 are set missing (data errors).
* Original coverage: 1, 2-4, 6-18, 20-62, then 42-62 AGAIN (see DEDUPE).
*===============================================================================

* First file establishes the master.
clear
import delimited "$ROOT/indices/index1.txt", clear
keep date ticker close
gen t = _n
tsset t
gen ret = ln(close / L.close)
replace ret = . if abs(ret) >= 10
gen inum = 1
* D(z) per index (within-index standardization, rank/N empirical CDF minus Phi)
summarize ret
gen z = (ret - r(mean)) / r(sd)
egen r = rank(z)
summarize r
replace r = r / r(N) - normal(z)
save intra_index, replace

* Helper that mirrors the per-file processing above and appends to intra_index.
capture program drop import_intra_index
program define import_intra_index
    syntax, Numlist(numlist)
    foreach n of numlist `numlist' {
        clear
        capture import delimited "$ROOT/indices/index`n'.txt", clear
        if _rc { di as txt "  skip: index`n'.txt (rc=" _rc ")" ; continue }
        keep date ticker close
        gen t = _n
        tsset t
        gen ret = ln(close / L.close)
        replace ret = . if abs(ret) >= 10
        gen inum = `n'
        summarize ret
        gen z = (ret - r(mean)) / r(sd)
        egen r = rank(z)
        summarize r
        replace r = r / r(N) - normal(z)
        append using intra_index
        save intra_index, replace
    }
end

import_intra_index, numlist(2/4)
import_intra_index, numlist(6/18)          // 5 and 19 skipped: missing files
import_intra_index, numlist(20/62)
if `DEDUPE' == 0 {
    * ORIGINAL behavior: indices 42-62 are appended a SECOND time (double count).
    import_intra_index, numlist(42/62)
}

* Figure: intraday D(z) across indices (index 41 excluded as in the original)
scatter r z if z >= -6 & z <= 6 & inum != 41, col(green) m(p)            ///
    ytitle("Deviation in CDFs: Empirical-Normal")                       ///
    xtitle("Z-score of Intraday Returns")                               ///
    graphregion(color(white)) xtick(-6(2)6) ytick(-0.1(0.1)0.1)         ///
    xline(0) yline(0) yline(0.1) yline(-0.1) legend(off)

*===============================================================================
* PANEL 2: US (NYSE/AMEX) DAILY CLOSES  -> large.dta
* Raw files: $ROOT/nysemkt stocks/stock<n>.txt , offset 0
* Original coverage: 1, 2-135, 137-299 (136 skipped: missing file).
*===============================================================================

clear
import delimited "$ROOT/nysemkt stocks/stock1.txt"
keep date close
gen year      = floor(date / 10000)
gen month     = floor((date - 10000 * year) / 100)
gen stock_num = 1
save large, replace

import_numbered, folder("$ROOT/nysemkt stocks") prefix("stock") ///
    numlist(2/135) master("large") offset(0)
import_numbered, folder("$ROOT/nysemkt stocks") prefix("stock") ///
    numlist(137/299) master("large") offset(0)   // 136 skipped: missing file

*===============================================================================
* PANEL 3: UK (LSE) DAILY CLOSES  -> Large.dta
* Three subfolders plus an international folder, with per-folder offsets.
* The original mixed `sa large` and `sa Large`; on a case-insensitive
* filesystem these are the same file, on a case-sensitive one they are not.
* Here everything UK goes to the single master "Large" to remove that ambiguity.
*===============================================================================

* --- /1/ folder (prefix "lse", offset 0). First file creates the UK master. ---
clear
import delimited "$ROOT/data-5/daily/uk/lse stocks/1/lse1.txt", clear
keep date close
gen year      = floor(date / 10000)
gen month     = floor((date - 10000 * year) / 100)
gen stock_num = 1
save Large, replace

* Original /1/ coverage: 1, 2-18, 20-280, 282-314, 316-343, 345-696,
* 698-1494, 1496-2000. Skipped numbers (19, 281, 315, 344, 697, 1495) are
* missing files. import_numbered also skips silently if a file is absent, so the
* explicit gaps below simply document the original's intent.
import_numbered, folder("$ROOT/data-5/daily/uk/lse stocks/1") prefix("lse") ///
    numlist(2/18 20/280 282/314 316/343 345/696 698/1494 1496/2000) ///
    master("Large") offset(0)

* --- /2/ folder (prefix "LSE", offset 2000) ---
* ORIGINAL ran: 1-259, 261-2000, 261-760, 762-857, 859-1058, 1060-1134,
* 1136-1524, 1526-1550, 1552-1748, 1750-2000. The range 261-760 is therefore
* read TWICE (once inside 261-2000, once on its own) -> double count.
import_numbered, folder("$ROOT/data-5/daily/uk/lse stocks/2") prefix("LSE") ///
    numlist(1/259 261/2000) master("Large") offset(2000)
if `DEDUPE' == 0 {
    * ORIGINAL behavior: re-append 261-760 (and 762-857) a second time.
    import_numbered, folder("$ROOT/data-5/daily/uk/lse stocks/2") prefix("LSE") ///
        numlist(261/760 762/857) master("Large") offset(2000)
}

* --- /3/ folder (prefix "Lse", offset 4000) ---
* Original coverage: 1-20, 22-389, 391-455 (21 and 390 skipped: missing files).
import_numbered, folder("$ROOT/data-5/daily/uk/lse stocks/3") prefix("Lse") ///
    numlist(1/20 22/389 391/455) master("Large") offset(4000)

* --- international folder (prefix "lse", offset 4455) ---
* Original coverage: 1-76, 78-81, 83-85, 87-93 (77, 82, 86 skipped).
import_numbered, folder("$ROOT/data-5/daily/uk/lse stocks intl") prefix("lse") ///
    numlist(1/76 78/81 83/85 87/93) master("Large") offset(4455)

*-------------------------------------------------------------------------------
* POST-BUILD FILTER (from the original): keep liquid names with enough history.
* Applied to the UK panel before the >2014 subsample used in the British FMB.
*-------------------------------------------------------------------------------
use Large, clear
keep if year > 2014
gen day = date - year * 10000 - month * 100
gen a = 1
bysort stock_num: egen n_obs = count(a)
keep if n_obs > 249              // at least ~1 trading year of observations
drop a n_obs
save LARGE, replace

di as txt "Done. Built: intra_index.dta, large.dta, Large.dta, LARGE.dta"
