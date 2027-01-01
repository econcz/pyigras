# Imputation-Initialized Generalized RAS

## 2.3.0 — Dynamic estimation and the value of an additional observation

`igras_dynamic` learns from earlier tables, pools changes across related cells and allows individual links to appear, disappear or change sign. It ranks proposed measurements by the expected reduction in weighted absolute percentage error (WAPE) per unit of cost. It requires complete past tables and exact current margins.

**Which method to use.** Use Huber (the default) if the accuracy of the
subtotals is uncertain. Use GLS if their stated standard errors are reliable,
and bounded weights if large reporting errors are likely. Use the Bayesian
method for prior information or dependent reports. Use the dynamic method to
compare plausible changes over time or to select a further measurement, given
complete past tables and exact current totals.

[Dynamic estimation](DYNAMIC.md) · [Bayesian estimation and reduced models](BAYES.md). Existing calls to `igras` are unchanged.

**Imputation-Initialized Generalized RAS (iGRAS)** completes and balances tables with known row and column totals, such as input–output tables, supply and use tables, social accounting matrices and transaction matrices. It works in two stages: [pytmpinvi](https://pypi.org/project/pytmpinvi/ "Interactive Tabular Matrix Problems via Pseudoinverse Estimation") first estimates the missing cells of a table (the *seed*), and the Generalized RAS method (GRAS) of Temurshoev, Miller and Bouwmeester (2013) then rescales the whole seed so that it meets the totals exactly within a tolerance, keeping its zeros and the signs of its cells.

The second stage can be used on its own ("pure GRAS"): a complete table, e.g. last year's accounts, is rebalanced to new totals without the imputation (`gras()` or `igras(..., impute=False)`).

Version 2.0 also works with uncertain data. The new totals may have standard errors and may disagree, sums of some cells (*subtotals*) may be known, and tables of earlier years show how much such tables change. iGRAS reconciles this information, updates the table and, if earlier tables are given, returns a standard error and an interval for every cell, total and subtotal ([Uncertain Totals, Subtotals and Standard Errors](#uncertain-totals-subtotals-and-standard-errors)). Version 2.1 adds the option `doubt` for subtotals that may be wrong. Calls written for version 1.0 return the same tables as before, up to rounding.

GRAS is described in Temurshoev, Miller and Bouwmeester (2013) and the first-stage estimator in Bolotov (2025), see [Bibliography](#bibliography). Changes between versions are listed in [CHANGELOG.md](https://github.com/econcz/pyigras/blob/main/CHANGELOG.md).

The same estimator is available in R ([rigras](https://github.com/econcz/rigras)), Julia ([ImputedGRAS.jl](https://github.com/econcz/ImputedGRAS.jl)), MATLAB and GNU Octave ([migras](https://github.com/econcz/migras)) and Stata ([`igras`](https://github.com/econcz/stata-igras)). They follow the same methodology and return the same tables up to rounding, and their READMEs and help files contain similar examples with their output.

The files `tests/reconciliation.csv`, `tests/corrections.csv` and `tests/doubt.csv` contain the inputs and expected results of 233 calls used to check all five implementations.

## Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [How iGRAS Works](#how-igras-works): [In Plain Terms](#in-plain-terms), [A Worked Example](#a-worked-example), [The Two Stages](#the-two-stages), [Formal Statement](#formal-statement), [Stopping and Precision](#stopping-and-precision), [Zeros, Signs, Fixed Cells and Bounds](#zeros-signs-fixed-cells-and-bounds), [Rounding Safeguards](#rounding-safeguards), [Pure GRAS](#pure-gras), [Fitted Table and Completed Data](#fitted-table-and-completed-data-update), [Relation to RAS and IPF](#relation-to-ras-and-iterative-proportional-fitting), [Applications](#applications)
- [Uncertain Totals, Subtotals and Standard Errors](#uncertain-totals-subtotals-and-standard-errors): [In Plain Terms](#what-is-new-in-plain-terms), [The Four Steps](#the-four-steps), [Standard Errors and Intervals](#standard-errors-and-intervals), [Doubtful Subtotals](#doubtful-subtotals), [Which Setting to Use](#which-setting-to-use), [Rules in Detail](#rules-in-detail), [Monte Carlo Comparison](#monte-carlo-comparison), [Relation to Other Methods](#relation-to-other-methods)
- [Examples](#examples):
  [1. Pure GRAS](#1-pure-gras-rebalancing-a-complete-table),
  [2. Fixed Cells, Zero Diagonal and Bounds](#2-fixed-cells-an-exact-zero-diagonal-and-bounds),
  [3. Precision](#3-precision-small-totals-of-large-cells),
  [4. Convergence](#4-convergence-and-the-sweep-limit),
  [5. `update`](#5-update-restoring-the-observed-cells),
  [6. Hooks](#6-hooks-and-callable-bounds),
  [7. Diagnostics](#7-reading-the-diagnostics),
  [8. A Larger Table](#8-a-larger-table-occupational-mobility),
  [9. Uncertain Totals and a Subtotal](#9-uncertain-totals-that-disagree-and-one-subtotal)
- [User Reference](#user-reference): [igras()](#igras), [gras()](#gras), [igras_dynamic(), igras_bayes() and igras_reduced()](#igras_dynamic-igras_bayes-and-igras_reduced), [Returns](#returns)
- [Warnings and Troubleshooting](#warnings-and-troubleshooting)
- [Limitations](#limitations)
- [What's New in 2.3.0](#whats-new-in-230)
- [What's New in 2.2.0](#whats-new-in-220)
- [What's New in 2.1.0](#whats-new-in-210)
- [What's New in 2.0.2](#whats-new-in-202)
- [What's New in 2.0.0](#whats-new-in-200)
- [Citing](#citing)
- [Acknowledgments](#acknowledgments) · [Bibliography](#bibliography) · [License](#license)

## Installation

```bash
python -m pip install pyigras==2.3.0
```

or, from the conda channel `ilyabolotov`,

```bash
conda install -c ilyabolotov -c conda-forge pyigras
```

The package requires Python ≥ 3.11 (tested on Python 3.11, 3.12 and 3.13). The module is imported as `igras`.

- **Dependencies.** SciPy ≥ 1.13, NumPy ≥ 2.0 and [pytmpinvi](https://pypi.org/project/pytmpinvi/) ≥ 5.1.2 (imported as `tmpinvi`), which pip installs together with pytmpinv and pyclsp. The GRAS stage (`gras()`) uses NumPy only.
- **From a clone.** Install with `python -m pip install .` and run the tests with `python -m unittest discover -s tests -v`.

## Quick Start

A 2 × 3 table with two unknown cells is completed by TMPinvi and balanced by GRAS:

```python
import numpy as np
from igras import igras

# a 2 x 3 table: two cells unknown (NaN), the others observed
v = [[2.59, -2.53, 3.59],
     [np.nan, -4.91, np.nan]]
b_row = [8.9, -6.2]      # row totals
b_col = [5.4, -6, 3.3]   # column totals
f = igras(b_row, b_col, v, r=1, alpha=1, gras_tolerance=1e-12)

print("seed from TMPinvi (x_seed):")
print(np.round(f.x_seed, 4))
print("balanced table (x):")
print(np.round(f.x, 4))
print("row sums:   ", np.round(f.x.sum(axis=1), 4))
print("column sums:", np.round(f.x.sum(axis=0), 4))
print("GRAS sweeps:", f.gras.iterations, " converged:", f.gras.converged)
```

Output:

```text
seed from TMPinvi (x_seed):
[[ 4.   -1.21  5.  ]
 [ 1.1  -5.   -2.  ]]
balanced table (x):
[[ 4.4 -1.   5.5]
 [ 1.  -5.  -2.2]]
row sums:    [ 8.9 -6.2]
column sums: [ 5.4 -6.   3.3]
GRAS sweeps: 22  converged: True
```

Look first at `x`, the balanced table, and at `gras.converged`. The seed `x_seed` is the TMPinvi estimate: it fills the two unknown cells and moves the observed ones (observations are soft in TMPinvi), but its totals are only approximately met. GRAS then rescales it until every row and column total holds.

- **The totals hold within the tolerance.** The row and column sums of `x` are the targets; `gras.row_error` and `gras.col_error` give the largest absolute gaps.
- **The structure of the seed is kept.** Zeros stay zero, positive cells stay positive and negative cells negative.
- **Failure is explicit.** A table that cannot be balanced raises an error; it is never returned silently.

## How iGRAS Works

### In Plain Terms

- You have a table whose row and column totals are known, but some cells are missing or out of date.
- **Stage 1 (imputation)** guesses the missing cells from the totals and the cells you know: TMPinvi finds the table that comes closest to the totals and to your known cells at the same time. The result, the *seed*, is a complete table, but its totals are usually not exactly right.
- **Stage 2 (GRAS)** makes the totals exact. It goes through the rows one by one and stretches or shrinks each row so that it adds up to its total: the positive cells are multiplied by one factor and the negative cells are divided by the same factor. Then it does the same for the columns. Fixing the columns spoils the rows a little, so it repeats rows and columns (one round is a *sweep*) until every row and column is within the tolerance.

Three properties matter most in practice:

- **The pattern of the seed is preserved.** GRAS only rescales cells: an empty cell stays empty, and no cell changes its sign. Large cells absorb larger changes than small ones.
- **Every cell moves in proportion.** The balanced table can be written as a row factor times a column factor times the seed cell (divided by them for negative cells), so the relative structure within each row and column is kept as far as the totals allow.
- **The totals are met, the seed is not reproduced.** If the seed and the totals disagree a lot, the balanced cells may be far from the seed; GRAS does not say which of them is right.

### A Worked Example

Take the complete seed and new totals of [Example 1](#1-pure-gras-rebalancing-a-complete-table):

| | col 1 | col 2 | col 3 | row sum | target |
|---|---:|---:|---:|---:|---:|
| row 1 | 4 | −1 | 3 | 6 | 13.75 |
| row 2 | 1 | −5 | −2 | −6 | −8.5 |
| column sum | 5 | −6 | 1 | | |
| target | 8.5 | −5.25 | 2 | | |

1. **Row pass.** Row 1 has positive mass *p* = 4 + 3 = 7 and negative mass *n* = 1. GRAS looks for a factor *z* with *p*·*z* − *n*/*z* = 13.75, i.e. *z* = 2.0345: the positive cells are multiplied by 2.0345 and the negative cell is divided by it, giving 8.138, −0.4915 and 6.1035, which add up to 13.75. Row 2 (*p* = 1, *n* = 7, target −8.5) gives *z* = 0.7562 and the cells 0.7562, −6.6116 and −2.6446.
2. **Column pass.** The columns now add up to 8.8943, −7.1031 and 3.4589. The same rule gives the column factors 0.9557, 1.353 and 0.8422, and the table becomes

   ```text
   [[ 7.7773 -0.3633  5.1402]
    [ 0.7227 -4.8867 -3.1402]]
   ```

   whose columns are right, but whose rows add up to 12.5542 and −7.3042.
3. **Repeat.** Each further sweep reduces the gaps. After 28 sweeps all gaps are below the default tolerance and the result is

   ```text
   [[ 8.   -0.25  6.  ]
    [ 0.5  -5.   -4.  ]]
   ```

   It equals the seed with the row factors *r* = (4, 1) and the column factors *s* = (0.5, 1, 0.5) applied: positive cells are *r*ᵢ·*s*ⱼ·*a*ᵢⱼ (4·0.5·4 = 8, 4·0.5·3 = 6, 1·0.5·1 = 0.5) and negative cells *a*ᵢⱼ/(*r*ᵢ·*s*ⱼ) (−1/4 = −0.25, −5/1 = −5, −2/0.5 = −4).

With imputation, the same balancing is applied to the seed estimated by TMPinvi (the [Quick Start](#quick-start)).

### The Two Stages

1. **Imputation.** `igras()` calls `tmpinvi()` of pytmpinvi exactly once, with the totals, the prior `ival` (*np.nan* for missing cells) and all solver options passed through unchanged (`alpha`, `r`, `reduced`, bounds, hooks, …). Its fitted table becomes the seed `x_seed`; its diagnostics are kept in `fit`, `model`, `check`, `sweeps` and `converged`.
2. **Balancing.** The whole fitted table, observed and imputed cells alike, is balanced by `gras()` to the same totals. The result is `x`, and the balancing diagnostics are in `gras`.

The first stage requires ungrouped equality totals: grouped totals (`i`, `j` > 1), `Z` and `symmetric` are rejected, and a fit with replaced cells (cells that TMPinvi set to `replace_value`) cannot be balanced.

### Formal Statement

**Notation.** Let **A** = (*a*ᵢⱼ) ∈ ℝᵐˣⁿ be the seed, **u** ∈ ℝᵐ the row totals and **v** ∈ ℝⁿ the column totals, with Σᵢ *u*ᵢ = Σⱼ *v*ⱼ. A cell is *fixed* if its lower and upper bounds coincide, *l*ᵢⱼ = *h*ᵢⱼ = *c*ᵢⱼ (an exact zero diagonal sets *c*ᵢᵢ = 0); the remaining cells form the free set 𝓕. Split the free cells into their positive and negative parts, *p*ᵢⱼ = max(*a*ᵢⱼ, 0) and *n*ᵢⱼ = max(−*a*ᵢⱼ, 0), and write the residual targets as *ũ*ᵢ = *u*ᵢ − Σⱼ∉𝓕 *c*ᵢⱼ and *ṽ*ⱼ = *v*ⱼ − Σᵢ∉𝓕 *c*ᵢⱼ.

**Problem.** GRAS (Temurshoev, Miller and Bouwmeester, 2013) seeks row multipliers **r** > 0 and column multipliers **s** > 0 such that the table

*x*ᵢⱼ = *r*ᵢ *s*ⱼ *p*ᵢⱼ − *n*ᵢⱼ / (*r*ᵢ *s*ⱼ) for (*i*, *j*) ∈ 𝓕, *x*ᵢⱼ = *c*ᵢⱼ otherwise,

satisfies Σⱼ *x*ᵢⱼ = *u*ᵢ for every row and Σᵢ *x*ᵢⱼ = *v*ⱼ for every column. Its solution minimizes the information loss Σ |*a*ᵢⱼ| *z*ᵢⱼ ln(*z*ᵢⱼ / e) over the ratios *z*ᵢⱼ = *x*ᵢⱼ / *a*ᵢⱼ subject to the totals; consequently *x*ᵢⱼ = 0 whenever *a*ᵢⱼ = 0 and sign(*x*ᵢⱼ) = sign(*a*ᵢⱼ) for every free cell.

**Algorithm.** Starting from *P*⁽⁰⁾ = (*p*ᵢⱼ) and *N*⁽⁰⁾ = (*n*ᵢⱼ), sweep *k* = 1, 2, … consists of

1. a **row step**: for each row *i*, with *P*ᵢ = Σⱼ *p*ᵢⱼ and *N*ᵢ = Σⱼ *n*ᵢⱼ, the factor ρᵢ > 0 is the positive root of *P*ᵢ ρ − *N*ᵢ / ρ = *ũ*ᵢ,

   ρᵢ = (*ũ*ᵢ + √(*ũ*ᵢ² + 4 *P*ᵢ *N*ᵢ)) / (2 *P*ᵢ) if *P*ᵢ > 0, and ρᵢ = −*N*ᵢ / *ũ*ᵢ if *P*ᵢ = 0,

   and the cells are updated as *p*ᵢⱼ ← ρᵢ *p*ᵢⱼ and *n*ᵢⱼ ← *n*ᵢⱼ / ρᵢ;
2. a **column step**: the same with the column sums of the updated cells, the targets *ṽ*ⱼ and the factors σⱼ.

A row (column) is feasible only if its free cells can reach the residual target with their signs: *ũ*ᵢ > 0 requires *P*ᵢ > 0, *ũ*ᵢ < 0 requires *N*ᵢ > 0, and a line without free nonzero cells requires a zero residual target. Otherwise the problem is rejected before the first sweep.

**Stopping rule.** For each row define the gap *e*ᵢ = |Σⱼ *x*ᵢⱼ − *u*ᵢ| and the scale ωᵢ = max(1, |*u*ᵢ|, maxⱼ∈𝓕 |*x*ᵢⱼ|), and likewise for each column. The iterate is accepted when *e* ≤ τ ω holds for every row and every column, where τ is the tolerance. The test is made on the seed (sweep 0) and after every completed sweep, in unrounded double precision; the reported error is maxᵢ,ⱼ *e*/ω, and a run that has not met the test after the sweep limit *K* is an error. The returned table therefore satisfies |Σⱼ *x*ᵢⱼ − *u*ᵢ| ≤ τ ωᵢ and |Σᵢ *x*ᵢⱼ − *v*ⱼ| ≤ τ ωⱼ, not exact equality.

**Imputation.** With imputation, **A** is the fitted table **X̂** of one TMPinvi estimation: the allocation problem with the row and column totals as constraint rows and the observed cells of the prior as model rows, solved by the two-step CLSP estimator of Bolotov (2025). GRAS is then applied to the whole of **X̂**, observed and imputed cells alike.

### Stopping and Precision

The test is made at the start (sweep 0) and after every completed sweep, on unrounded values. A row or column is accepted when its absolute gap is at most `tolerance` times its *scale*: the largest of 1, the absolute target and the largest absolute free cell of that row or column (fixed cells do not count). The tolerance is therefore relative to the size of the data, whatever their units.

**A small net total of large cells can be missed completely or have the opposite sign, even when the supplied table is returned unchanged.** With cells near 1e6 and a target near 0, the gap can reach about 1e-4 at the default `1e-10` and about 1 at `1e-6` ([Example 3](#3-precision-small-totals-of-large-cells)). A *RuntimeWarning* is issued when a nonzero target is missed by at least its own size. Check `row_error` and `col_error`, the largest absolute gaps, against the precision you need in your units, and tighten the tolerance if necessary.

- **Looser tolerances.** A tolerance such as `1e-6` needs fewer sweeps and suits tables in which such gaps are immaterial.
- **Tighter tolerances.** Double precision holds 15–16 significant digits, so tolerances below about `1e-14` may be unattainable and end in a convergence error.
- **Slow tables.** Nearly decomposable tables (blocks joined by a few small cells) converge slowly and may need a looser tolerance or a higher sweep limit ([Example 4](#4-convergence-and-the-sweep-limit)).
- **Reported errors.** `error` is the maximum of the individually scaled gaps of the result and `seed_error` the same for the supplied seed (before fixed values are installed); `row_error` and `col_error` are absolute.

### Zeros, Signs, Fixed Cells and Bounds

- **Zeros are structural.** A zero cell of the seed stays zero; a line without nonzero free cells can only meet a total equal to its fixed cells.
- **Signs are kept.** Positive free cells stay positive and negative ones negative.
- **Fixed cells.** A cell whose lower and upper bounds are equal is fixed at that value and excluded from the balancing; `zero_diagonal="exact"` fixes the diagonal at zero.
- **Bounds are checked, not imposed.** GRAS cannot enforce general bounds while rescaling: a result that violates them raises an error ([Example 2](#2-fixed-cells-an-exact-zero-diagonal-and-bounds)). With the arguments of version 2.0 they are imposed in [step 4](#the-four-steps).

### Rounding Safeguards

An exactly balanced line keeps the factor one. A sole free nonzero cell receives the residual target directly, and two opposite cells at zero net share one scaled geometric mean. Negative targets use the reciprocal factor so that opposite totals are treated alike. For subnormal cells or a stalled table, GRAS can resolve successive single-cell lines directly; this shortcut is accepted only if all signs and both sets of totals match exactly. Large sums and ratios use scaled arithmetic. Values of the first stage of at most `1e-12` times its largest cell are rounding noise and are set to zero before the second stage, because their sign could otherwise decide whether a call is solved. A known cell that is itself that small is kept.

### Pure GRAS

`gras(seed, b_row, b_col)` balances a complete table without the first stage. `igras(b_row, b_col, ival, impute=False)` does the same and returns an `IGRASResult`: `ival` must then be complete and finite (its zeros are structural), bounds, `ibounds` and an exact zero diagonal still apply, while solver options, hooks, `update` and a soft zero diagonal (`zero_diagonal=True`) are errors; `fit` and the other first-stage attributes are *None*.

### Fitted Table and Completed Data (`update`)

`x` is the balanced table and meets the totals. By default `data` is a copy of `x`. With `update=True`, `data` takes the observed (non-*nan*) cells of the prior and the imputed cells of `x`; its totals then generally no longer hold ([Example 5](#5-update-restoring-the-observed-cells)). The table passed to GRAS is always the full fit.

### Relation to RAS and Iterative Proportional Fitting

For a nonnegative seed, GRAS reduces to the classical RAS method of input–output analysis (Stone, 1961; Bacharach, 1970), which is the same algorithm as iterative proportional fitting (IPF) in statistics (Deming and Stephan, 1940) and as the Sinkhorn–Knopp scaling of matrices. Each row step then multiplies a row by the ratio of its target to its current sum, each column step does the same for a column, and the solution is the biproportional table **X** = diag(**r**) **A** diag(**s**). This solution is unique, and the iteration reaches it if and only if the grand totals agree and no block of zero cells makes the totals unattainable (Bacharach, 1965). It minimizes the Kullback–Leibler divergence from the seed subject to the totals, and it preserves every cross-product (odds) ratio *x*ᵢⱼ *x*ₖₗ / (*x*ᵢₗ *x*ₖⱼ) of the seed: the totals are imposed, while the interaction structure of the seed is retained ([Example 8](#8-a-larger-table-occupational-mobility)).

Classical RAS fails for tables with negative entries, which occur in practice as changes in inventories, net taxes on products, subsidies, net exports and the balancing items of social accounting matrices. Junius and Oosterhaven (2003) generalized the method by treating the positive and negative parts of the table separately, and Temurshoev, Miller and Bouwmeester (2013) gave the closed-form multipliers and the information-loss objective used here. The algorithm is therefore applicable to signed tables, preserves the sign of every cell and coincides with RAS when no cell is negative.

iGRAS adds a first stage to this scheme. Classical RAS and GRAS require a complete seed; a missing cell is either set to zero, in which case it remains zero, or filled in by an ad hoc rule. iGRAS estimates the missing cells by TMPinvi from the totals and the observed cells, so that the seed is consistent with the available information before it is balanced.

### Applications

Typical applications are the following:

- **Updating input–output tables and social accounting matrices.** A table for a base year is rebalanced to the row and column totals of a later year (pure GRAS), with the base-year structure serving as the seed. This is the standard use of RAS and GRAS in national accounting.
- **Completing partially observed tables.** Supply and use tables, regional input–output tables and bilateral trade matrices are often observed only in part. iGRAS imputes the unobserved cells from the totals and the observed cells and then balances the complete table.
- **Regionalization and disaggregation.** A national table, or a table at a coarser level of detail, provides the seed for a regional or more detailed table whose totals are known from other sources.
- **Contingency tables.** Two-way frequency tables are adjusted to known marginal distributions (raking, post-stratification), as in survey weighting; this is the IPF case without negative cells.

Pure GRAS is appropriate when a complete and trusted seed is available and only the totals have changed. The imputation stage is appropriate when cells are missing, or when a seed must be constructed from the totals and partial observations alone. In either case, the balanced table reproduces the totals; it is not a substitute for direct observation of the cells, and its quality depends on the quality of the seed.

## Uncertain Totals, Subtotals and Standard Errors

This section describes the additions of versions 2.0 and 2.1. They start only if one of the arguments `a_row`, `a_col`, `se_row`, `se_col`, `b_sub`, `se_sub`, `sub` or `history` is given, or with `conflict="rescale"`; `reports`, `level` and `doubt` alone do not start them. All other calls run the code of version 1.0 and return the same tables up to rounding.

### What Is New in Plain Terms

- You have a table of an older year and want the table of a new year. The new row and column totals are themselves estimates: they contain errors, and the two sets of totals may not even have the same sum. You may also know the sum of a few cells (a *subtotal*), for example from a survey, and you may have tables of the years before.
- Version 1.0 needs exact totals. Version 2.0 takes totals and subtotals with their standard errors and finds one table that takes all of them into account: a figure with a small standard error counts for more than a figure with a large one.
- It works in four steps: it completes the older table, reconciles the new totals, updates the table by GRAS and combines the result with the subtotals.
- A subtotal that is far from all other information loses weight, so that a wrong figure does less harm.
- If a subtotal and the updated table are far apart, the numbers alone cannot show which of the two is wrong. The option `doubt` (version 2.1) then makes the standard errors larger and returns the probabilities of both explanations.
- The earlier tables show how much such tables change from one year to the next. With them, each cell, total and subtotal gets a standard error and an interval.
- Use the new arguments if your totals are uncertain or disagree, if you know subtotals, or if you want to know how uncertain the cells are. If your totals are exact and you know nothing else, leave them out.

[Example 9](#9-uncertain-totals-that-disagree-and-one-subtotal) shows all of this for a small table.

### The Four Steps

**Notation.** Tables are written as vectors of their cells, row by row: **a** is the older table (`ival`) and **x** the unknown new one. The matrix **B** adds up the cells to the row and column totals, the matrix **L** (`sub`) adds them up to the subtotals. A cell with a negative older value enters with its absolute value and with the opposite sign in **B** and **L**; a zero cell stays zero and takes no part. ′ is the transpose, ⁺ the pseudoinverse, diag(·) a diagonal matrix and |·| the absolute value of each cell. The symbols are independent of those in the [Formal Statement](#formal-statement).

**Step 1: complete the older table.** If cells of the older table are missing, they are estimated first, so that the table meets its own totals (`a_row`, `a_col`). GRAS updates the last earlier table to these totals; its cells are the start values *q*ₑ. The estimates of the missing cells minimize Σₑ (*z*ₑ − *q*ₑ)² / |*q*ₑ| subject to the older totals, while the known cells and the signs of the last earlier table are kept. A missing cell that is alone in its row or column follows directly from the total. Without earlier tables or without older totals, TMPinvi fills in the missing cells as in version 1.0. The result is the complete older table **z** (`x_seed`).

**Step 2: reconcile the new totals.** **b** holds the reported totals (`b_row`, then `b_col`), *s*ₖ is the standard error of total *k* (`se_row`, `se_col`; 0 means exact) and **S** = diag(*s*ₖ²).

- *Check.* *d* is the sum of the row totals minus the sum of the column totals. If *d*² / Σₖ *s*ₖ² is larger than 3.84 (= 1.96²), the stated errors are too small for this gap. All *s*ₖ² are then multiplied by this ratio (`factor`), and a note says so.
- *What the last two tables show.* τ₁² and τ₂² are the variances of the logarithmic growth of the row totals and of the column totals from the last earlier table to the older one, weighted by size (`tau` holds τ₁ and τ₂); only totals that are positive in both years count. φ = Σₑ (*a*ₑ − *f*ₑ)² / Σₑ |*f*ₑ| (`phi`) is the size of the update errors: **f** is the GRAS update of the last earlier table to the older totals, and the sums run over the known cells.
- *Estimate.* **w** is |**z**| scaled to the mean of the two new grand totals, **m** = **B** **w**, **H** = **B** diag(**w**) **B**′, **T** is the diagonal matrix with τ₁² for rows and τ₂² for columns, **V**₀ = **H** **T** **H** + φ **H** and **Q** = (**V**₀ + **S**)⁺. The common growth *g* and the reconciled totals **b̂** are

  *g* = **m**′ **Q** **b** / (**m**′ **Q** **m**),  **b̂** = *g* **m** + **V**₀ **Q** (**b** − *g* **m**).

  In words: the new totals are expected to be the older ones times a common growth factor, with deviations as large as those seen before. The estimate lies between this expectation and the reported totals; the smaller the standard error of a total, the closer it stays to its reported value.
- *Special cases.* Exact totals that agree are not changed. Exact totals that disagree are an error, unless `conflict="rescale"` moves both grand totals to their mean. Without earlier tables nothing is known about growth (τ → ∞): the estimate then only closes the gap and spreads it over the totals in proportion to their variances.

**Step 3: update the table.** **y** = GRAS(**z**, **b̂**), with the balancing algorithm and the safeguards of version 1.0. Without subtotals and violated bounds this is the result.

**Step 4: combine the table with the subtotals.** **c** holds the reported subtotals (`b_sub`), *u*ₘ is the standard error of subtotal *m* (`se_sub`) and **U** = diag(*u*ₘ²). **V** is the covariance matrix of the errors of **y**, if a cell of size |*y*ₑ| changes with the variance φ |*y*ₑ|, the totals have the errors of step 2 and GRAS is replaced by its linear approximation. The final table is

**x** = **y** + **K** (**c** − **L** **y**),  **K** = **V** **L**′ (**L** **V** **L**′ + **U**)⁺.

- *Limits.* Every cell keeps its sign: |*x*ₑ| ≥ 10⁻⁴ |*y*ₑ|. Bounds given by the user are further limits. They are imposed here, while version 1.0 only checks them. If a limit is violated, the result is the closest table within all limits, with distances measured by the covariance matrix.
- `reports="huber"` (default). *e*ₘ = *c*ₘ − (**L** **x**)ₘ is the distance of subtotal *m* from the final table. Its variance *u*ₘ² is replaced by *u*ₘ² max(1, |*e*ₘ| / (1.345 *u*ₘ)), the weights of Huber (1964). A subtotal within 1.345 standard errors counts as stated; one that is farther away loses weight, and its pull on the table no longer grows with the distance. The errors of the subtotals must be independent. Exact subtotals are met exactly.
- `reports="gls"`. The stated standard errors are taken literally (generalized least squares).
- `reports="bounded"` (version 2.1). As with `reports="huber"`, but a subtotal that is more precise than the updated table has a smaller constant than 1.345: *k*ₘ = min(1.345, 1.96 *u*ₘ √(*p*ₘ)), where *p*ₘ is its diagonal element of **P** = (**L** **V** **L**′ + **U**)⁺. The pull of a single subtotal then grows only up to a distance of 1.96 joint standard errors of the report and the updated table. This limits the harm of a wrong figure with a very small standard error; a right one that shows a real change of the cells loses weight in the same way.
- *Subtotals that do not fit.* If **d**′ **P** **d** is larger than 3.84 *r*, with **d** = **c** − **L** **y** and *r* independent subtotals, the subtotals contradict the updated table more than all standard errors allow. A note then names the subtotal with the largest distance in standard errors, given all other subtotals. It cannot tell whether a subtotal or a total is wrong, whether standard errors are too small, or whether the cells have really changed.

### Standard Errors and Intervals

- **Variance of a cell.** The error of an updated cell of size |*y*| has the variance *a* |*y*| + *b* |*y*|²: large cells have larger errors, but smaller ones relative to their size. One pair *a*, *b* ≥ 0 holds for all cells. It is fitted to up to three earlier updates: each known table is updated from the one before by GRAS with its true totals and compared with the truth.
- **Sources of error.** The variance of an estimate contains the error of this update, the error of the cells completed in step 1, and the errors of the totals and of the common growth. The subtotals then reduce it by the formulas of step 4.
- **Intervals.** `lower` and `upper` are the estimate ± 1.96 standard errors for `level` = 0.95. The interval of a cell ends at zero or at a bound if it would cross it, because the sign of the cell is known. The intervals of totals and subtotals are not cut.
- **No standard error.** A cell held at a limit has none (*nan*). Without earlier tables, or if no earlier update can be judged, there are no standard errors at all; with fewer than three earlier updates a note says so. Structural zeros, fixed cells, exact totals and all cells and sums that exact figures determine have the standard error 0.
- **Two variance laws.** Step 4 takes its weights from φ |*y*|, the standard errors use *a* |*y*| + *b* |*y*|². More information never increases a standard error under `reports="gls"` if both laws agree; otherwise small increases are possible. With `doubt` a subtotal that does not fit enlarges them on purpose.

### Doubtful Subtotals

If a subtotal is far from the updated table, one of the two figures is probably wrong, and one report alone does not show which one. The standard errors of step 4 do not cover this doubt. The option `doubt` (version 2.1) adds it to them. It is off by default.

- **Three explanations** are weighed for every sum with a subtotal: both figures are as good as their standard errors say; the report is wrong; the updated table is wrong there, because the cells have really changed. A wrong figure has one more error with the variance 99 (*v* + *u*²), where *v* is the variance of the updated sum in step 4 and *u*² the variance of the report; a distance of ten standard errors between the two figures is then a usual one. The prior probability is 0.02 for a wrong report and 0.02 for a wrong sum of the table, as in a model of Taplin and Raftery (1994). You can set other values, for example if your reports are wrong more often. A report and its sum of the table are never taken as wrong at the same time; the stated values are the probabilities before this case is left out.
- **Gross errors.** If the two figures are more than ten standard errors apart, the possible error of the wrong one is as large as their distance. A subtotal in a wrong unit can still affect the assessment of other reports of the same sum.
- **Subtotals that say little.** If the standard error of a report is more than ten times that of the updated sum, the report can hardly show that the table is wrong. The prior odds of a wrong sum of the table are then smaller, and a subtotal that says almost nothing changes almost nothing. If such a subtotal is far from the table, it is more probably the wrong one of the two figures. A table also counts as that precise if the earlier tables hardly changed.
- **All subtotals together.** The explanations of all sums are judged together. Two reports of one sum can therefore support each other. Sums that exact totals and exact subtotals tie together count as one sum. At most 10 reports of one sum are allowed.
- **A gross error beside other reports of the same sum.** If a report has a gross error, its sum of the table counts as right, because the two are never taken as wrong at the same time. Other reports of this sum that are far from the table are then called wrong, too, even if they agree with each other. Correct or leave out the report with the gross error, and repeat the call.
- **Many subtotals.** Up to 1,594,323 combinations of explanations are all calculated; 13 sums with one report each have as many. Of more combinations the most probable ones are searched for. If they do not hold practically all of the probability, a note says that the probabilities are approximate. Such calls can take a minute or longer.
- **The table does not change.** It stays that of `reports`. The new variance of a cell or a sum is the variance of the average of all explanations plus the squared distance of this average from the table.
- **Two probabilities.** `p_report` is the probability that the report is wrong, `p_table` the probability that the updated table is wrong in this sum. A note names the subtotals for which the two add up to more than 50%.

**Example.** In the updated table a block of cells adds up to 400; the standard error of this sum in step 4 is 8.5. The reports of the sum have a stated standard error of 4. The table shows the results with `reports="huber"`; `doubt` changes the standard error, but not the estimate.

| Report | Estimate | Standard error | With `doubt` | Report wrong | Table wrong |
|:---|---:|---:|---:|---:|---:|
| 410 | 408.2 | 3.9 | 4.0 | 0% | 0% |
| 420 | 416.4 | 3.9 | 4.7 | 2% | 2% |
| 430 | 424.2 | 4.0 | 12.5 | 20% | 20% |
| 440 | 424.2 | 6.1 | 21.7 | 49% | 49% |
| 500 | 424.2 | 9.4 | 56.6 | 50% | 50% |
| 440 and 440 | 436.0 | 2.8 | 5.0 | 0% and 0% | 97% |
| 440 and 400 | 404.4 | 3.6 | 5.8 | 100% and 0% | 0% |
| 440 and 360 | 400.0 | 6.7 | 14.5 | 96% and 96% | 0% |

- **Near the updated table** (410 and 420) the option changes little.
- **One report far from the table** (440 and 500). Both explanations are about equally probable, and the interval now contains both figures. Without `doubt` it goes from 412 to 436 for the report 440 and contains neither 400 nor 440.
- **A second report decides.** If both reports are 440, the table is wrong there with a probability of 97%. If the second report is 400, the first one is wrong. If the two are far from the table on opposite sides, both are probably wrong.

In a simulation with subtotals wrong by 50%, the 95% intervals of these sums contained the true sum in 83% of the cases (46% without `doubt`). If the cells had really changed by 50%, it was 82% (39%), and if nothing was unusual, 96% (94%). The option does not make the table more exact: it is a warning, and a person should look at the report.

### Which Setting to Use

| Situation | Setting |
|---|---|
| Standard errors of the totals are known, at least roughly | Give `se_row` and `se_col` (one number for all rows or columns is enough) and, if you have earlier tables, `history`. |
| Only past revisions of a figure are known | The 90% quantile of the absolute revisions divided by 1.645 is a usable standard error. A revision is the distance between two editions and not from the truth, so this is a lower limit, and with few revisions it is uncertain. |
| A new total is not known | Give a rough value with a very large standard error. The total then follows from the other totals and, with `history`, from their common growth. |
| Some subtotals are doubtful | Keep `reports="huber"`, the default. The final `weight` and the notes show which subtotals do not fit; `doubt` also corrects the standard errors. `reports="bounded"` is a choice for precise subtotals if wrong reports are more likely than real changes of the cells. |
| All subtotals and their standard errors can be trusted | `reports="gls"` takes them literally. If every subtotal lies within 1.345 standard errors of the table, both settings give the same result. |
| The totals disagree and no standard errors are known | `conflict="rescale"` moves both grand totals to their mean. This is a convention, not an estimate. If one set of totals is better than the other, rough standard errors say so. |
| There are no earlier tables | Totals with standard errors are still reconciled, but there are no standard errors of the results. Subtotals with standard errors need at least one earlier table; without it they are an error. |
| Cells of the older table are missing | Give its own totals (`a_row`, `a_col`) and `history`. The missing cells are then completed by least squares, and their error is part of the standard errors. Otherwise TMPinvi fills them in as in version 1.0, without standard errors. |
| The totals are exact, agree, and nothing else is known | Leave the new arguments out: this is version 1.0. With a complete older table, `history` alone adds standard errors to the result of pure GRAS. |

### Rules in Detail

The four steps leave some details open. All five packages follow the same rules:

- **Growth of the totals.** The growth of a row or column is the logarithm of a ratio: its older total divided by its total in the last earlier table. Only rows and columns whose two totals are positive count. τ₁² is the variance of the growth of the rows and τ₂² that of the columns, both weighted by the totals of the last earlier table.
- **Smallest update errors.** φ is at least `1e-8` times the mean size of the nonzero cells of **f**. This limit matters only if the last earlier table predicts the older one almost without error; a note then says so.
- **Older table without known cells.** If only the totals of the older table are known, φ comes from the latest update between two earlier tables. With only one earlier table it is unknown. Then subtotals with standard errors stop the call with an error, and so do subtotals or bounds that change cells if the totals are uncertain.
- **Fit of the variance law.** The errors of each update are measured in units of the mean size of its nonzero cells. ρₑ is the size of the updated cell in these units, and *h*ₑ is its leverage: the share of its error variance that the true totals remove. The variance of an error is taken as σ² [(1 − κ) ρₑ + κ ρₑ²] (1 − *h*ₑ). For each κ = 0, 0.05, 0.1, …, 1, σ² is the mean of the squared standardized errors. The κ with the largest normal likelihood is used, and the smallest one if several are equally good. This is a working likelihood: it treats the errors of the cells as independent, although the totals connect them. Then *a* is σ² (1 − κ) times the mean size of the nonzero cells of **y**, and *b* is σ² κ.
- **Cells that do not count in this fit.** Cells that were completed in step 1 are left out, and so are cells that fill their row and their column almost alone (1 − *h*ₑ below `1e-8`), because the totals determine them. An earlier table that GRAS cannot update to the next one is left out, too; a note says so.
- **Missing cells that were zero.** A missing cell that is zero in the last earlier table counts as positive. Its start value *q*ₑ is small: `1e-4` times its row total times its column total, divided by the grand total (absolute values of the older totals). If you know that the cell is negative, supply an estimate of it.
- **Separate parts of the table.** Zeros can divide a table into parts that share no row and no column. In each part, the row totals and the column totals must have the same sum. The gap is therefore closed in every part on its own, in proportion to the variances *s*ₖ² of its totals. The ratio that is compared with 3.84 uses all totals.
- **Smallest size of a cell.** A positive cell of **x** is at least 10⁻⁴ |*y*ₑ| or 1% of its upper bound, whichever is smaller. For a negative cell, the lower bound takes the place of the upper one.
- **Cells at a limit.** A cell counts as held at a limit if its distance from the limit is at most `1e-6` of its size.
- **Bounds and exact figures.** Exact totals and subtotals can leave a cell only one value. If this value misses a bound by no more than the rounding of the totals (ten times the tolerance of GRAS), the cell is set to the bound; otherwise the call stops with an error.
- **Subtotals that do not fit.** The number *r* in the limit 3.84 *r* of step 4 is the rank of **P**; exact subtotals count, too. The note names the subtotal with the largest |(**P** **d**)ₘ| / √(*p*ₘ): its distance, in standard errors, from what the updated table and the other subtotals say about it. If φ is unknown, there is no such note.
- **Doubt.** Subtotals with standard errors that add up the same cells, or sums that the exact figures tie together, are reports of one sum. *u*² is then the harmonic mean of their variances, and at most 10 such reports are possible. A report and the sum of the table are not taken as wrong at the same time. If the exact figures determine a sum, only its reports can be wrong. If the squared distance *d*ₘ² of a report from the updated sum is larger than 100 (*v* + *u*ₘ²), the excess is added to the variance of its additional error; for the sum of the table, the largest excess of its reports counts. If *u*² is larger than 100 *v*, the prior odds of a wrong sum of the table are multiplied by (100 *v* / *u*²)². A standard error counts in this calculation as at least one millionth of the standard error of the updated sum and one millionth of the distance.
- **Combinations of explanations.** Up to 1,594,323 combinations are all weighed. If there are more than 177,147, the averages usually include at most the 177,147 most probable ones. Combinations with less than about `2e-9` of the largest probability are then left out. Ties at the largest probability are kept, even if they exceed the limit. If there are more than 1,594,323 combinations and at most 50 figures can be wrong, a search starts from the combination without a wrong figure and follows good combinations, again up to 1,594,323 of them. If more than 50 figures can be wrong, or if the search loses more than 0.001 of the probability, the sums are divided into groups with at most 1,594,323 combinations each. Sums that influence each other stay in one group if there is room. A note says that the probabilities are approximate if more than 0.001 is still lost or if sums of different groups influence each other.
- **Units and stated standard errors.** Give the table, the totals, the subtotals and their standard errors in the same unit. A standard error is 0 (exact) or between `1e-100` and `1e100`, because its square is needed. The absolute value of a reported subtotal cannot exceed `1e200`.
- **Rounding.** Whether a very small number is only rounding noise is judged by the size of its own cell, row or column, not by the largest number of the table. Errors that differ by many orders of size are kept apart in the calculation, so that very precise figures keep their weight. A standard error below about one millionth of its cell or total can be reported as 0.

### Monte Carlo Comparison

#### Monte Carlo comparison of iGRAS 1.0 to 2.3

Further comparisons are on the page [MONTECARLO.md](https://github.com/econcz/stata-igras/blob/v2.3.0/MONTECARLO.md) of the Stata package: published OECD use tables of Czechia and 46 other countries, and tables of 26 countries with negative cells.

The comparison covers 10,240 simulated tables, with 11 sets of reports on each table. For draw *j* the seed in R was 62000000 + *j*. The results for 1.0 and 2.0 come from the original run. The later methods were run on the same inputs in R. The 2.1 and 2.2 rows use the corresponding calculations from those versions.

The first three tables are complete. In the fourth, 10% or 30% of the cells are missing. The fifth table is estimated from these four tables and its reported totals and subtotals. The tables have 12 or 30 rows and 12 columns. Half of the draws allow negative cells. Zeros and signs do not change. The random disturbances in the reports are independent. The subtotals cover 25% or 60% of the blocks of 3 × 3 cells. The stated standard errors of the totals are 0.2% or 2% for small errors and 1% or 10% for large errors. Those of the subtotals are 5%. Each percentage refers to the reported sum of absolute cell values, so a figure that is too low can look too precise. In cases 3 and 5 the standard deviation of the log error is three times the stated rate. Case 4 adds 50% to one reported gross total. Case 6 raises or lowers about 30% of the reported gross subtotals by 50%, with at least one such change per table. In a signed table the error in the gross sum is added to the true net amount. Thus a 50% error in the gross amount need not correspond to a 50% error in the net amount.

- **1.0 (CLSP-PI + pure GRAS).** In one call the missing cells are filled in from the new totals, rescaled to a common sum. This version cannot use the older totals in the same call and does not use subtotals.
- **2.0 and 2.1.** Both use the totals of the fourth table in completing it. The Huber and GLS estimates of 2.0 are the original benchmarks. The bounded option of 2.1 limits the influence of a discrepant subtotal more strongly. All three options remain available in `igras` in version 2.3. Huber is the default. Use `gls` for the GLS calculation of 2.0 and `bounded` for the bounded calculation of 2.1.
- **2.2.** The scalable Bayesian calculation uses a single historical regime and takes the stated standard errors as given. The prior probabilities of a structural change and of an additional source error are both zero. This specification avoids estimating a separate error state for each of the many independent reports.
- **2.3.** Steps 1 to 3 of iGRAS complete the fourth table and give working totals for the fifth. The dynamic calculation treats the imputed cells as observed and the working totals as exact. Based on these figures, the first three tables and the reported subtotals, it minimizes posterior expected WAPE. Exact totals are used as reported. No subtotal enters the calculation of the working totals.

**Which method to use.** Use Huber (the default) if the accuracy of the subtotals is uncertain. Use GLS if their stated standard errors are reliable, and bounded weights if large reporting errors are likely. Use the Bayesian method for prior information or dependent reports. Use the dynamic method to compare plausible changes over time or to select a further measurement, given complete past tables and exact current totals.

Of 112,640 Bayesian fits in version 2.2, 26 stopped. A separate check of these 26 inputs in version 2.3 gave 20 estimates. In six cases the bounds left too little probability for the approximation. The figures below retain the original results.

**Mean WAPE in percent (lower is better)**

| Case | 1.0 (CLSP-PI + pure GRAS) | 2.0 Huber | 2.0 GLS | 2.1 Huber | 2.1 bounded | 2.2 Bayes | 2.3 dynamic |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 1. Small errors as stated | 32.59 | 8.63 | 8.60 | 8.63 | 8.64 | 9.75 | 9.41 |
| 2. Large errors as stated | 34.80 | 9.96 | 9.95 | 9.96 | 9.97 | 12.51 | 11.06 |
| 3. Threefold error scale for totals | 39.99 | 11.18 | 11.10 | 11.18 | 11.20 | 11.97 | 12.62 |
| 4. One total raised by 50% | 36.59 | 10.96 | 10.94 | 10.96 | 10.97 | 12.72 | 12.10 |
| 5. Threefold error scale for subtotals | 33.70 | 10.00 | 10.28 | 10.00 | 9.93 | 11.73 | 10.55 |
| 6. 30% of subtotals shifted by 50% | 33.69 | 10.50 | 12.86 | 10.50 | 9.93 | 13.53 | 10.30 |
| 7. Exact totals | 32.48 | 8.45 | 8.41 | 8.45 | 8.46 | 8.54 | 9.24 |

Weighted absolute percentage error (WAPE) is the sum of the absolute cell errors in percent of the sum of the absolute true cell values. Each draw has the same weight within its setting, and each of the 64 settings has the same weight. Cases 3 to 6 average the two error levels within a draw and require both fits. Mean WAPE is calculated on the draws solved by all the methods in each case. The numbers of common draws in cases 1 to 7 are 10,239, 10,239, 10,239, 10,230, 10,239, 10,234, 10,239.

GLS gave the lowest mean WAPE in cases 1 to 4 and 7. The bounded method gave the lowest mean in cases 5 and 6, where the errors in the subtotals were larger than stated. In case 6 the reduction relative to 2.0 Huber was 0.569 percentage points for the bounded method and 0.197 for the dynamic method. In the other six cases the dynamic estimate had a higher mean WAPE than 2.0 Huber. The Huber estimates of 2.0 and 2.1 agreed to rounding. The nominal 95% intervals of the dynamic method covered 11.4% to 13.7% of the nonzero true values. They describe uncertainty among the candidate tables with the working totals held fixed.

**Difference from 2.0 Huber in percentage points (Monte Carlo standard error in parentheses)**

| Case | 1.0 (CLSP-PI + pure GRAS) | 2.0 GLS | 2.1 Huber | 2.1 bounded | 2.2 Bayes | 2.3 dynamic |
|:---|---:|---:|---:|---:|---:|---:|
| 1. Small errors as stated | +23.956 (0.108) | -0.030 (0.001) | 0.000 (0.000) | +0.006 (0.001) | +1.116 (0.016) | +0.782 (0.011) |
| 2. Large errors as stated | +24.837 (0.109) | -0.019 (0.001) | 0.000 (0.000) | +0.006 (0.001) | +2.549 (0.026) | +1.094 (0.014) |
| 3. Threefold error scale for totals | +28.804 (0.116) | -0.082 (0.002) | 0.000 (0.000) | +0.025 (0.001) | +0.790 (0.021) | +1.441 (0.014) |
| 4. One total raised by 50% | +25.637 (0.118) | -0.026 (0.003) | 0.000 (0.000) | +0.004 (0.001) | +1.753 (0.024) | +1.138 (0.015) |
| 5. Threefold error scale for subtotals | +23.696 (0.108) | +0.286 (0.005) | 0.000 (0.000) | -0.071 (0.002) | +1.732 (0.020) | +0.550 (0.016) |
| 6. 30% of subtotals shifted by 50% | +23.192 (0.109) | +2.358 (0.022) | 0.000 (0.000) | -0.569 (0.007) | +3.031 (0.024) | -0.197 (0.016) |
| 7. Exact totals | +24.031 (0.108) | -0.035 (0.001) | 0.000 (0.000) | +0.006 (0.001) | +0.089 (0.005) | +0.789 (0.011) |

Each difference uses the draws solved by both methods. A negative value favors the method in the heading. A difference within two Monte Carlo standard errors of zero counts as a tie, using the unrounded values. Rounding can hide small differences. The paired and common samples can differ.

**Solved draws, signs and computing time**

| iGRAS | Solved, % | Wrong signs | 12 × 12, s | 30 × 12, s |
|:---|---:|---:|---:|---:|
| 1.0 | 100 | 14.27 | 0.0775 | 0.819 |
| 2.0 Huber | 100 | 0.00 | 0.0469 | 0.0915 |
| 2.0 GLS | 100 | 0.00 | 0.0481 | 0.0897 |
| 2.1 Huber | 100 | 0.00 | 0.0183 | 0.0312 |
| 2.1 bounded | 100 | 0.00 | 0.0177 | 0.031 |
| 2.2 Bayes | 99.90 | 0.00 | 0.0219 | 0.0403 |
| 2.3 dynamic | 100 | 0.00 | 0.037 | 0.0475 |

Solved draws: lowest percentage in the seven cases. Wrong signs: mean number per table over the seven cases in draws with negative cells. Seconds: median per table on one core over the first 64 draws, including the preparation of the inputs for the dynamic estimate. The times for 1.0 and 2.0 are from the original run. Computer load can differ between runs.

**Coverage and width of the intervals, in percent**

| Case | 2.0 Huber | 2.0 GLS | 2.1 Huber | 2.1 bounded | 2.2 Bayes | 2.3 dynamic |
|:---|---:|---:|---:|---:|---:|---:|
| 1. Small errors as stated | 95.4 / 47.4 | 95.4 / 47.3 | 95.4 / 47.1 | 95.4 / 47.1 | 86.5 / 37.9 | 11.9 / 2.7 |
| 2. Large errors as stated | 95.3 / 53.8 | 95.3 / 53.8 | 95.3 / 53.5 | 95.3 / 53.5 | 84.6 / 40.2 | 11.6 / 2.8 |
| 3. Threefold error scale for totals | 93.2 / 53.5 | 93.2 / 53.4 | 93.2 / 53.2 | 93.2 / 53.2 | 84.3 / 38.9 | 11.4 / 3.0 |
| 4. One total raised by 50% | 94.1 / 54.1 | 94.0 / 54.0 | 94.1 / 53.7 | 94.1 / 53.8 | 83.5 / 39.0 | 11.6 / 3.0 |
| 5. Threefold error scale for subtotals | 94.5 / 50.8 | 94.0 / 50.5 | 94.5 / 50.5 | 94.7 / 50.6 | 84.7 / 39.0 | 13.7 / 3.6 |
| 6. 30% of subtotals shifted by 50% | 93.4 / 51.0 | 89.8 / 50.5 | 93.4 / 50.6 | 94.6 / 50.8 | 81.9 / 38.8 | 12.9 / 3.2 |
| 7. Exact totals | 95.3 / 46.4 | 95.3 / 46.4 | 95.3 / 46.1 | 95.3 / 46.1 | 88.0 / 38.0 | 11.9 / 2.7 |

The first figure is the percentage of nonzero true cells covered by the available nominal 95% intervals. The second is the sum of their widths in percent of the sum of the absolute true values. Each method uses its solved draws. The largest mean percentage of nonzero cells without an interval was 0.107%. Version 1.0 gives no intervals. The original 2.0 results use uncut normal intervals. In the dynamic method the limits are quantiles over at most three candidate tables. The limits coincided for 36.4%, 35.9%, 35.1%, 36.0%, 32.6%, 33.2%, 36.8% of the available intervals in cases 1 to 7, respectively. These intervals of zero width count as available.

**Comparison with entropy and other methods. Mean WAPE in percent**

The seven cases are the same as above. Each case now includes only the draws solved by all 14 methods. This accounts for small differences from the preceding means. The last seven methods start from the older table completed by iGRAS 2.0. Generalized cross-entropy and MKRAS do not use the subtotals. MR-GRAS takes them as exact. Entropy with a weight estimated from the last update was devised for this comparison.

| Method | (1) | (2) | (3) | (4) | (5) | (6) | (7) | Mean |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| iGRAS 1.0 | 32.585 | 34.798 | 39.972 | 36.582 | 33.688 | 33.689 | 32.481 | 34.828 |
| iGRAS 2.0 Huber | 8.632 | 9.965 | 11.181 | 10.965 | 9.999 | 10.500 | 8.450 | 9.956 |
| iGRAS 2.0 GLS | 8.602 | 9.946 | 11.099 | 10.939 | 10.285 | 12.856 | 8.416 | 10.306 |
| iGRAS 2.1 Huber | 8.632 | 9.965 | 11.181 | 10.965 | 9.999 | 10.500 | 8.450 | 9.956 |
| iGRAS 2.1 bounded | 8.639 | 9.971 | 11.206 | 10.969 | 9.927 | 9.932 | 8.457 | 9.871 |
| iGRAS 2.2 Bayes | 9.747 | 12.511 | 11.969 | 12.717 | 11.730 | 13.529 | 8.540 | 11.535 |
| iGRAS 2.3 dynamic | 9.414 | 11.058 | 12.621 | 12.101 | 10.548 | 10.304 | 9.240 | 10.755 |
| GLS balancing | 9.369 | 11.824 | 11.724 | 12.338 | 11.235 | 13.130 | 8.645 | 11.181 |
| Entropy, three points | 9.899 | 13.337 | 18.879 | 15.384 | 17.062 | 23.727 | 9.667 | 15.422 |
| Entropy, learned weight | 9.221 | 11.772 | 11.609 | 12.263 | 11.135 | 13.016 | 8.428 | 11.063 |
| Generalized cross-entropy | 11.060 | 14.694 | 20.525 | 16.024 | 12.877 | 12.877 | 10.811 | 14.124 |
| KRAS | 9.843 | 13.779 | 19.715 | 15.666 | 17.079 | 23.873 | 9.556 | 15.644 |
| MKRAS | 9.027 | 12.197 | 17.381 | 13.310 | 10.611 | 10.610 | 8.815 | 11.707 |
| MR-GRAS | 9.477 | 12.618 | 17.911 | 13.787 | 12.282 | 15.074 | 9.280 | 12.918 |
| Draws | 10,235 | 10,227 | 10,210 | 10,220 | 10,223 | 10,213 | 10,229 |  |

The last column gives the seven cases equal weight. The lowest mean was 9.871% for iGRAS with the bounded option. Among the seven methods outside iGRAS the lowest mean was 11.063% for entropy with the estimated weight. The relative frequency of errors in the subtotals matters for this ranking.

As a check, we used only the 10,160 draws solved by all 14 methods in all seven cases. Relative to entropy with the estimated weight, the reduction in mean WAPE was 1.191 percentage points for the bounded option and 0.308 for the dynamic method. The paired Monte Carlo standard errors were 0.015 and 0.017 percentage points, respectively.

In cases 2, 4, 5 and 6 the dynamic estimate had a lower mean WAPE than each of the seven methods outside iGRAS. In cases 1, 3 and 7 entropy with the estimated weight was more accurate than the dynamic estimate. With exact totals, its mean WAPE was 8.428%, compared with 8.416% for iGRAS 2.0 GLS.

**Choice of weights for subtotals.** With correctly stated subtotal errors (cases 1 to 4 and 7), GLS gave the lowest mean WAPE. On the 10,160 common draws its average advantage over Huber in those five cases was 0.038 percentage points. In cases 5 and 6 its mean WAPE exceeded that of Huber by 1.32 percentage points on average. Use GLS when the reported precision of the subtotals is reliable. Consider the bounded option if large reporting errors are likely.

The results concern these simulated tables. The design does not test changes in the signs of cells, overlapping reports or errors shared by several sources.

#### Original comparison of iGRAS 2.0 with other methods

How far are the estimated tables from the true ones if iGRAS 2.0, iGRAS 1.0 (CLSP-PI + pure GRAS) and other methods get the same information? The following simulation is a test for users, not a proof: its tables are simulated, and the results need not hold for a given real table. The design, the cases and the rule for ties were fixed before the final run; the number of draws was fixed during it, before any mean or difference was looked at.

- **Tables.** Every draw has five tables that follow each other in time: three earlier ones, the older one, in which 10% or 30% of the cells are missing, and the new one, which is to be estimated. They have 12 × 12 or 30 × 12 cells. About 15% of the cells are zero, and in half of the draws about 15% of the others are negative. From one table to the next every cell grows by 5%, times a random factor of its row and one of its column. The spread of these factors ranges from none to large, so that the mean growth is 5% to 12%. The cells also change at random: in half of the draws with a variance proportional to the cell, as iGRAS assumes in steps 2 and 4, in the other half with heavier tails.
- **Reported figures.** The totals of the new table and the sums of 25% or 60% of its blocks of 3 × 3 cells (the subtotals) are reported with random errors. The size of a figure is the sum of the absolute values of its cells. The stated standard errors of the totals are 0.2% or 2% (small errors) or 1% or 10% (large errors) of the reported size, those of the subtotals 5%. The reported size contains the error, as if an office states the error in percent of its own figure; a figure that is too low therefore looks more precise than it is.
- **Cases.** (1) The errors are as stated and small; (2) they are as stated and large; (3) the errors of all totals are 3 times larger than stated; (4) one total is too high by 50% of its size; (5) the errors of the subtotals are 3 times larger than stated; (6) 30% of the subtotals are too high or too low by 50% of their size; (7) the totals are exact. Cases 3 to 6 are the mean of small and large errors.
- **Measure.** WAPE, the sum of the absolute errors of all cells in percent of the sum of the absolute true values. Lower is better.
- **iGRAS 1.0 (CLSP-PI + pure GRAS).** Convex least squares programming with prior information (CLSP-PI) fills in the missing cells, and pure GRAS balances the completed table. It is used in one call: the missing cells are filled in from the new totals, because version 1.0 has no argument for the totals of the older table; their signs are taken from the last earlier table. Its use in two calls, first to complete the older table to its own totals and then to update it by pure GRAS, is not in the tables.
- **Other methods.** GLS balancing (Stone, Champernowne and Meade, 1942; Byron, 1978; van der Ploeg, 1984); entropy with errors in the totals and three support points (Golan, Judge and Robinson, 1994; Robinson, Cattaneo and El-Said, 2001), applied to the cells instead of the column coefficients; entropy with a quadratic cost of the errors and a weight learned from the last update, which is a variant made for this comparison and not a published method; generalized cross-entropy (Fernandez-Vazquez, 2026); KRAS (Lenzen, Gallego and Wood, 2009); MKRAS (de la Torre Cuevas, Pereira López and López Iglesias, 2024); MR-GRAS (Temursho, Oosterhaven and Cardenete, 2021).
- **Information.** Every method gets the same figures, as far as it can use them. iGRAS 1.0, generalized cross-entropy and MKRAS do not use subtotals, and MR-GRAS takes them as exact; these four methods need totals with equal sums and get them rescaled to their mean. The papers of the other methods do not say how to fill in missing cells, so these methods start from the older table completed by step 1 of iGRAS 2.0; the comparison with them is one of steps 2 to 4 only. GLS balancing and entropy with a learned weight also get the φ of step 2, but not the variances of the growth. Choices that were open for another method were made by a pilot in its favor. iGRAS runs with its defaults, with two exceptions: GRAS may use up to 20,000 sweeps, and the first stage of iGRAS 1.0 uses the solver CLARABEL, which gives the same tables as the default solver in much less time.
- **What the design leaves out.** Zeros and signs stay the same, the earlier tables are complete and equally spaced, cells are missing at random, and the reporting errors are independent of each other. There are no overlapping subtotals, no bounds, no revisions that concern several figures at once, and no tables larger than 30 × 12 or with very many zeros. For such data the results say nothing.

**Table 1. Mean WAPE in percent (lower is better)**

| Case | iGRAS 2.0, huber | iGRAS 2.0, gls | iGRAS 1.0 (CLSP-PI + pure GRAS) | GLS balancing | Entropy, three points | Entropy, learned weight | Generalized cross-entropy | KRAS | MKRAS | MR-GRAS |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Errors as stated, small | 8.63 | **8.60** | 32.58 | 9.37 | 9.90 | 9.22 | 11.06 | 9.84 | 9.03 | 9.48 |
| 2. Errors as stated, large | 9.96 | **9.95** | 34.80 | 11.82 | 13.34 | 11.77 | 14.69 | 13.78 | 12.20 | 12.62 |
| 3. All totals 3 times worse than stated | 11.18 | **11.10** | 39.97 | 11.72 | 18.88 | 11.61 | 20.52 | 19.72 | 17.38 | 17.91 |
| 4. One total 50% too high | 10.97 | **10.94** | 36.60 | 12.35 | 15.41 | 12.27 | 16.04 | 15.69 | 13.32 | 13.80 |
| 5. Subtotals 3 times worse than stated | 10.00 | 10.29 | 33.69 | 11.23 | 17.06 | 11.13 | 12.88 | 17.08 | 10.61 | 12.28 |
| 6. 30% of subtotals wrong by 50% | 10.50 | 12.86 | 33.69 | 13.13 | 23.73 | 13.02 | 12.88 | 23.87 | 10.61 | 15.08 |
| 7. Exact totals | 8.45 | **8.42** | 32.48 | 8.65 | 9.67 | **8.43** | 10.81 | 9.56 | 8.82 | 9.28 |
| Draws solved, % (lowest of the cases) | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 99.9 | 100 | 99.7 |
| Cells with a wrong sign, per table | 0 | 0 | 14.27 | 0.16 | 0 | 0 | 0.04 | 0 | 0 | 0 |
| Seconds per table, 12 × 12 | 0.047 | 0.048 | 0.078 | 0.00021 | 0.00084 | 0.00062 | 0.00061 | 0.0026 | 0.00056 | 0.0064 |
| Seconds per table, 30 × 12 | 0.092 | 0.090 | 0.82 | 0.00052 | 0.0022 | 0.0016 | 0.0014 | 0.0027 | 0.00059 | 0.010 |

*Note.* Mean WAPE over the draws that all methods solved; lower is better. `=` marks a tie (the difference from iGRAS 2.0 with `reports="huber"` is within 2 Monte Carlo standard errors), **bold type** a method that is more accurate than iGRAS 2.0 with `reports="huber"`. Wrong signs are counted in the tables with negative cells. Seconds: median on one core (Apple M5 Max); for iGRAS 2.0 they include the completion of the older table and the learning from the earlier ones, for the methods after iGRAS 1.0 they do not. Design: a new table is estimated from an older table with missing cells, three earlier tables, and totals and subtotals with errors; 10,240 draws, seed 62000000, December 26, 2026, rigras 2.0.0 on R 4.5.3. Results on simulated tables need not hold for a given real table.

**Table 2. Difference in WAPE from iGRAS 2.0, huber (standard error)**

| Case | iGRAS 2.0, gls | iGRAS 1.0 (CLSP-PI + pure GRAS) | GLS balancing | Entropy, three points | Entropy, learned weight | Generalized cross-entropy | KRAS | MKRAS | MR-GRAS |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Errors as stated, small | −0.030 (0.001) | 23.96 (0.11) | 0.74 (0.01) | 1.27 (0.02) | 0.59 (0.01) | 2.43 (0.02) | 1.21 (0.02) | 0.394 (0.005) | 0.85 (0.01) |
| 2. Errors as stated, large | −0.019 (0.001) | 24.84 (0.11) | 1.86 (0.02) | 3.37 (0.03) | 1.81 (0.02) | 4.73 (0.03) | 3.82 (0.04) | 2.23 (0.02) | 2.65 (0.02) |
| 3. All totals 3 times worse than stated | −0.082 (0.002) | 28.80 (0.12) | 0.54 (0.02) | 7.70 (0.05) | 0.43 (0.02) | 9.35 (0.05) | 8.54 (0.06) | 6.21 (0.04) | 6.73 (0.04) |
| 4. One total 50% too high | −0.026 (0.003) | 25.64 (0.12) | 1.38 (0.02) | 4.44 (0.05) | 1.31 (0.02) | 5.07 (0.04) | 4.72 (0.06) | 2.35 (0.03) | 2.83 (0.03) |
| 5. Subtotals 3 times worse than stated | 0.286 (0.005) | 23.70 (0.11) | 1.24 (0.02) | 7.07 (0.06) | 1.14 (0.02) | 2.88 (0.02) | 7.08 (0.06) | 0.61 (0.01) | 2.28 (0.02) |
| 6. 30% of subtotals wrong by 50% | 2.36 (0.02) | 23.19 (0.11) | 2.63 (0.02) | 13.22 (0.11) | 2.52 (0.02) | 2.38 (0.02) | 13.37 (0.11) | 0.11 (0.01) | 4.57 (0.03) |
| 7. Exact totals | −0.035 (0.001) | 24.03 (0.11) | 0.195 (0.010) | 1.22 (0.02) | −0.022 (0.009) | 2.36 (0.02) | 1.11 (0.02) | 0.365 (0.005) | 0.83 (0.01) |

*Note.* Percentage points. A positive value means that iGRAS 2.0 with `reports="huber"` is more accurate. The differences are paired: they use the draws that both methods solved, so they can deviate slightly from the differences of the means in Table 1. In parentheses: the Monte Carlo standard error.

**Table 3. Coverage of the nominal 95% intervals in percent (width)**

| Case | iGRAS 2.0, huber | iGRAS 2.0, gls | GLS balancing | Generalized cross-entropy |
|:---|---:|---:|---:|---:|
| 1. Errors as stated, small | 95.4 (47.4) | 95.4 (47.3) | 90.3 (41.2) | 98.5 (4329) |
| 2. Errors as stated, large | 95.3 (53.8) | 95.3 (53.8) | 88.5 (43.4) | 98.5 (4337) |
| 3. All totals 3 times worse than stated | 93.2 (53.5) | 93.2 (53.4) | 88.0 (42.3) | 98.4 (4442) |
| 4. One total 50% too high | 94.1 (54.1) | 94.0 (54.0) | 87.5 (42.7) | 98.4 (4494) |
| 5. Subtotals 3 times worse than stated | 94.5 (50.8) | 94.0 (50.5) | 88.6 (42.3) | 98.5 (4333) |
| 6. 30% of subtotals wrong by 50% | 93.4 (51.0) | 89.8 (50.5) | 85.8 (42.3) | 98.5 (4333) |
| 7. Exact totals | 95.3 (46.4) | 95.3 (46.4) | 90.8 (40.4) | 98.5 (4329) |

*Note.* Coverage: share of the cells that lie inside their interval, among the cells that are not zero and have an interval. In parentheses: the sum of the widths in percent of the sum of the absolute true values. The intervals of generalized cross-entropy follow from Chebyshev's inequality, as in its paper, and become wider with the range of its support points. This range was chosen in every draw as the one that predicts the older table best; in 21% of the draws it was the widest one, 25 times the value of the cell on both sides, as in the application of that paper. These draws make the mean width so large.

What the tables show:

- **Accuracy.** In this simulation iGRAS 2.0 with `reports="huber"` has the lower WAPE in 55 of the 56 comparisons with other methods (8 methods, 7 cases). The other method is more accurate in 1 of them, and there are no ties.
- **Where another method is more accurate** (difference in percentage points). In case 7 entropy with a learned weight (by 0.022).
- **Parts of the design.** The means can hide losses. If the draws are split by one setting at a time (growth rates, number of rows, negative cells, share of missing cells, kind of change, share of blocks with a subtotal: 14 parts), another method is more accurate than iGRAS 2.0 with `reports="huber"` in 17 of the 784 comparisons, and 11 are ties. The largest difference of each method in each case: if all rows and columns grow at the same rate, in case 1 GLS balancing (by 0.030) and entropy with a learned weight (by 0.046), in case 7 GLS balancing (by 0.075), entropy with a learned weight (by 0.096) and generalized cross-entropy (by 0.05); if the growth rates differ little, in case 3 entropy with a learned weight (by 0.08); if the growth rates differ most, in case 6 MKRAS (by 0.57). If cases 3 to 6 are split into small and large errors of the totals, another method is more accurate in 2 of the 64 comparisons: with small errors, in case 5 MKRAS (by 0.069), in case 6 MKRAS (by 0.39). MKRAS does not use the subtotals, which are worse than stated in cases 5 and 6.
- **Choices for other methods.** For GLS balancing and for entropy with a learned weight the pilot chose between two estimates of φ by the mean WAPE over the seven cases. In the final run the chosen estimate has the lower mean, too, but the other one is more accurate in cases 1, 2 and 4 (by up to 1.3 and 1.4). With the other estimate both methods are less accurate than iGRAS 2.0 with `reports="huber"` in all seven cases.
- **The two settings of iGRAS 2.0.** With `reports="gls"` the WAPE is lower in case 1 (by 0.030), case 2 (by 0.019), case 3 (by 0.082), case 4 (by 0.026) and case 7 (by 0.035). With `reports="huber"` the WAPE is lower in case 5 (by 0.286) and case 6 (by 2.36).
- **iGRAS 1.0 (CLSP-PI + pure GRAS).** Its WAPE is high because of the missing cells: in one call they are filled in from the new totals, and the first stage also changes the known cells (by 10% of their sum). A check made after the run, with its first 640 draws in case 1, gives a mean WAPE of 32.8 in one call, 14.3 in two calls (the older table is completed to its own totals and then updated by pure GRAS) and 8.9 if no cell is missing; the standard errors are at most 0.45. In one call 16.5 cells per table get a wrong sign, in the other two uses none.
- **Intervals.** The nominal 95% intervals of iGRAS 2.0 contain 95.3 to 95.4% of the true cells with `reports="huber"` and 95.3 to 95.4% with `reports="gls"` if the errors are as stated or the totals exact (cases 1, 2 and 7), and 93.2 to 94.5% and 89.8 to 94.0% if some errors are larger than stated (cases 3 to 6).

The simulation was run in R. The packages for Python, Julia, MATLAB/Octave and Stata reproduce the results of iGRAS 2.0 for three of the draws up to rounding.

### Relation to Other Methods

Adjusting accounts by the reliability of their entries goes back to Stone, Champernowne and Meade (1942) and was extended to large systems by Byron (1978) and van der Ploeg (1984); McNeil and Hendrickson (1985) obtained intervals for the cells of a table from such a regression. Steps 2 and 4 of iGRAS belong to this family, with GRAS between them. Other methods for the same problem are entropy methods with errors in the totals (Golan, Judge and Robinson, 1994; Robinson, Cattaneo and El-Said, 2001) and their extension to signed tables with intervals (Fernandez-Vazquez, 2026), KRAS for conflicting information (Lenzen, Gallego and Wood, 2009) and its modification MKRAS (de la Torre Cuevas, Pereira López and López Iglesias, 2024), GRAS with exact subtotals (MR-GRAS; Temursho, Oosterhaven and Cardenete, 2021), and CRAS, which corrects RAS by the errors of past updates, cell by cell (Mínguez, Oosterhaven and Escobedo, 2009).

The option `doubt` weighs a wrong figure against a real change. Models with both explanations exist in forecasting (Harrison and Stevens, 1976) and for field trials (Taplin and Raftery, 1994).

To the author's knowledge, one variance law *a* |*x*| + *b* |*x*|² for all cells, estimated from the errors of earlier updates, with the coverage of the intervals checked over many cells and tables, has not been used before for this purpose.

The name was used earlier: IGRAS of Huang, Kobayashi and Tanji (2008) means "Improved GRAS" and is a different method.

## Examples

Each example below (and the Quick Start) is self-contained; the output shown was produced by running it with pyigras 2.1.0 and pytmpinvi 5.1.2 on Python 3.12.

### 1. Pure GRAS: Rebalancing a Complete Table

A complete signed table is rebalanced to new totals, with and without `igras()`.

```python
import numpy as np
from igras import gras, igras

# pure GRAS: rebalance a complete signed table to new totals
seed = [[4, -1, 3],
        [1, -5, -2]]
b_row = [13.75, -8.5]
b_col = [8.5, -5.25, 2]

g = gras(seed, b_row, b_col)  # balancing only
h = igras(b_row, b_col, seed, impute=False)  # the same through igras()

print("balanced table:")
print(np.round(g.x, 4))
print("sweeps:", g.iterations, " converged:", g.converged)
print("same table from igras(impute=False):",
      np.array_equal(g.x, h.x), " fit:", h.fit)

# the result is r_i * s_j * a_ij for positive and a_ij / (r_i * s_j) for
# negative cells, with row factors r = (4, 1) and column factors
# s = (0.5, 1, 0.5)
a = np.array(seed, float)
k = np.outer([4, 1], [0.5, 1, 0.5])
print("check of the factors:",
      np.allclose(g.x, np.where(a > 0, a * k, a / k)))
```

Output:

```text
balanced table:
[[ 8.   -0.25  6.  ]
 [ 0.5  -5.   -4.  ]]
sweeps: 28  converged: True
same table from igras(impute=False): True  fit: None
check of the factors: True
```

- The worked example in [In Plain Terms](#a-worked-example) follows the first sweep of this table.
- `igras(..., impute=False)` returns the same table; its `fit` is *None* because TMPinvi is not called.

### 2. Fixed Cells, an Exact Zero Diagonal and Bounds

A 3 × 3 table is balanced with all cells free, with one fixed cell, with an exact zero diagonal and with bounds that the result violates.

```python
import numpy as np
from igras import gras

# a 3 x 3 table with new totals: free cells, a fixed cell, an exact zero
# diagonal and bounds checked on the result
seed = [[1, 2, 3],
        [4, 1, 1],
        [2, 5, 1]]
b_row = [7, 6, 9]
b_col = [8, 9, 5]

free = gras(seed, b_row, b_col)
fixed = [(None, None)] * 9
fixed[2] = (3, 3)  # x[0, 2] = 3 (row-major position 2)
held = gras(seed, b_row, b_col, bounds=fixed)
zero = gras(seed, b_row, b_col, zero_diagonal="exact")

print("all cells free:")
print(np.round(free.x, 4))
print("x[0, 2] fixed at 3:")
print(np.round(held.x, 4))
print("exact zero diagonal:")
print(np.round(zero.x, 4))

try:
    gras(seed, b_row, b_col, bounds=(0, 5))  # every cell in [0, 5]
except Exception as e:
    print(type(e).__name__ + ":", e)
```

Output:

```text
all cells free:
[[1.3458 2.4565 3.1978]
 [4.207  0.9599 0.8331]
 [2.4472 5.5836 0.9692]]
x[0, 2] fixed at 3:
[[1.4252 2.5748 3.    ]
 [4.1439 0.9358 0.9203]
 [2.4309 5.4894 1.0797]]
exact zero diagonal:
[[0.     2.9491 4.0509]
 [5.0509 0.     0.9491]
 [2.9491 6.0509 0.    ]]
IGRASInputError: balanced table violates bounds
```

- Bounds are given as one `(low, high)` pair for all cells or one pair per cell in row-major order, with *None* for an open end; equal ends fix a cell.
- The bounds `(0, 5)` are not imposed during balancing: the balanced cell x[2, 1] = 5.58 exceeds 5, so an error is raised instead of a table.

### 3. Precision: Small Totals of Large Cells

Row 1 nets two cells of about 1e6 to a total of 1. The tolerance is relative to the cells, so a loose tolerance accepts the seed, whose row total is 0.

```python
import warnings
import numpy as np
from igras import gras

# row 1 nets two large cells to a small total of 1: the tolerance is
# relative to the size of the cells (about 1e6), not of the total
seed = [[1e6, -1e6],
        [2, 3]]
b_row = [1, 5]
b_col = [1000003, -999997]

for tol in (1e-10, 1e-4):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        g = gras(seed, b_row, b_col, tolerance=tol)
    print(f"tolerance {tol:g}: sweeps {g.iterations}, "
          f"row sums {np.round(g.x.sum(axis=1), 6)}, "
          f"row_error {g.row_error:.3g}")
    for item in w:
        print("  warning:", item.message)
```

Output:

```text
tolerance 1e-10: sweeps 2, row sums [1. 5.], row_error 4.88e-14
tolerance 0.0001: sweeps 0, row sums [0. 5.], row_error 1
  warning: GRAS: row 1 misses its target 1 by 1 (nonzero targets missed by at least their own size: 1); tighten the tolerance if such totals matter
```

- At `1e-4`, a gap of 1 is within 1e-4 × 1e6 = 100, so the seed is accepted at sweep 0 and the *RuntimeWarning* reports the missed total.
- At the default tolerance the total is met. Always compare `row_error` and `col_error` with the precision your totals need.

### 4. Convergence and the Sweep Limit

Too few sweeps for a tight tolerance raise an error; a looser tolerance or more sweeps succeed.

```python
from igras import gras

seed = [[4, -1, 3], [1, -5, -2]]
b_row = [13.75, -8.5]
b_col = [8.5, -5.25, 2]

# too few sweeps for a tight tolerance: an error, never a silent result
try:
    gras(seed, b_row, b_col, tolerance=1e-12, iterations=5)
except RuntimeError as e:
    print("RuntimeError:", e)

# a looser tolerance or more sweeps
for tol, its in ((1e-4, 1000), (1e-12, 1000)):
    g = gras(seed, b_row, b_col, tolerance=tol, iterations=its)
    print(f"tolerance {tol:g}: {g.iterations} sweeps, "
          f"error {g.error:.2e}")
```

Output:

```text
RuntimeError: GRAS did not converge in 5 sweeps at tolerance 1e-12 (error 0.00624029); allow more sweeps or a looser tolerance
tolerance 0.0001: 11 sweeps, error 5.52e-05
tolerance 1e-12: 34 sweeps, error 7.38e-13
```

- The error message gives the scaled error reached; if it keeps shrinking with more sweeps, the table converges slowly rather than not at all.

### 5. `update`: Restoring the Observed Cells

```python
import numpy as np
from igras import igras

# observed cells (ival) are soft in TMPinvi: x_seed and x move them, while
# update=True restores them in data (whose totals then no longer hold)
v = [[2.59, -2.53, 3.59],
     [np.nan, -4.91, np.nan]]
b_row = [8.9, -6.2]
b_col = [5.4, -6, 3.3]
f = igras(b_row, b_col, v, r=1, alpha=1, gras_tolerance=1e-12,
          update=True)

print("x (balanced):")
print(np.round(f.x, 4))
print("data (observed cells restored, imputed cells from x):")
print(np.round(f.data, 4))
print("row sums of x:   ", np.round(f.x.sum(axis=1), 4))
print("row sums of data:", np.round(f.data.sum(axis=1), 4))
```

Output:

```text
x (balanced):
[[ 4.4 -1.   5.5]
 [ 1.  -5.  -2.2]]
data (observed cells restored, imputed cells from x):
[[ 2.59 -2.53  3.59]
 [ 1.   -4.91 -2.2 ]]
row sums of x:    [ 8.9 -6.2]
row sums of data: [ 3.65 -6.11]
```

- Use `x` when the totals matter and `data` when the observed cells must be kept as reported.

### 6. Hooks and Callable Bounds

`preestimation()` completes the prior from outside information, a callable `ibounds` derives sign restrictions from it, and `postestimation()` reports the TMPinvi fit.

```python
import numpy as np
from igras import igras

# hooks: preestimation() completes the prior from outside information,
# a callable ibounds derives sign restrictions from it, postestimation()
# reports the TMPinvi fit
def prior(v):
    v[1, 0], v[1, 2] = 1.0, -2.0  # in place

def signs(v):
    return [(0, None) if c > 0 else (None, 0) for c in v.ravel()]

def report(model):
    print("TMPinvi fit:", model.status["step1"],
          f"residual {model.residual:.1e}")

v = np.array([[2.59, -2.53, 3.59],
              [np.nan, -4.91, np.nan]])
f = igras([8.9, -6.2], [5.4, -6, 3.3], v, r=1, alpha=1,
          preestimation=prior, ibounds=signs, postestimation=report)
print("x_seed:")
print(np.round(f.x_seed, 4))
print("x:")
print(np.round(f.x, 4))
print("signs kept:", bool(np.all(np.sign(f.x) == np.sign(v))))
```

Output:

```text
TMPinvi fit: converged residual 2.7e+00
x_seed:
[[ 4.0236 -1.2197  4.9903]
 [ 1.0486 -4.9847 -1.9847]]
x:
[[ 4.4384 -1.0142  5.4758]
 [ 0.9616 -4.9858 -2.1758]]
signs kept: True
```

- The hooks are those of pytmpinvi and run once, around the single TMPinvi fit; `ibounds` replaces `bounds` in both stages.

### 7. Reading the Diagnostics

```python
import numpy as np
from igras import igras

v = [[2.59, -2.53, 3.59],
     [np.nan, -4.91, np.nan]]
f = igras([8.9, -6.2], [5.4, -6, 3.3], v, r=1, alpha=1)

# the last line of summary() describes the balancing step
print(f.summary().splitlines()[-1])
g = f.gras
print("converged:", g.converged, " sweeps:", g.iterations)
print(f"scaled error: seed {g.seed_error:.3g}, result {g.error:.3g}")
print(f"largest absolute gaps: rows {g.row_error:.1e}, "
      f"columns {g.col_error:.1e}")
print("TMPinvi: full", f.full, " replaced cells", int(np.sum(f.replaced)))
```

Output:

```text
GRAS: 18 sweeps; scaled error 0.124719 -> 6.43227e-11; absolute row/column gaps 3.98801e-10, 6.66134e-16
converged: True  sweeps: 18
scaled error: seed 0.125, result 6.43e-11
largest absolute gaps: rows 4.0e-10, columns 6.7e-16
TMPinvi: full True  replaced cells 0
```

- `summary()` returns the TMPinvi summary followed by this GRAS line (`summary(display=True)` also prints it); for a reduced model use `summary(i)` for block `i`.
- At the default tolerance the largest row gap is 4e-10, against a tolerance of 1e-10 × 5.5 (the largest cell of row 1).

### 8. A Larger Table: Occupational Mobility

The 8 × 8 table of father's (origin) by son's (destination) occupational status in a British sample (Glass, 1954; Goodman, 1979), entered from R's `occupationalStatus` dataset, is used in two ways. In (a), the table is standardized to uniform margins (Mosteller, 1968): every row and column is rescaled to the same total, so that the result displays the association between origin and destination free of the marginal distributions. Since no cell is negative, GRAS coincides here with classical RAS (iterative proportional fitting). In (b), the four cells of classes 1 and 2 on the diagonal block are treated as unknown and estimated from the totals and the remaining cells, with nonnegativity bounds.

```python
import numpy as np
from igras import gras, igras

# intergenerational occupational mobility in Britain: father's status
# (origin, rows) by son's status (destination, columns), 8 classes
# (Glass, 1954; Goodman, 1979); R's occupationalStatus
a = np.array([[50, 19,  26,   8,  7,  11,   6,   2],
              [16, 40,  34,  18, 11,  20,   8,   3],
              [12, 35,  65,  66, 35,  88,  23,  21],
              [11, 20,  58, 110, 40, 183,  64,  32],
              [ 2,  8,  12,  23, 25,  46,  28,  12],
              [12, 28, 102, 162, 90, 554, 230, 177],
              [ 0,  6,  19,  40, 21, 158, 143,  71],
              [ 0,  3,  14,  32, 15, 126,  91, 106]], float)

# (a) pure GRAS (here classical RAS): standardize the table to uniform
# margins (Mosteller, 1968), so that only its association structure
# remains
u = np.full(8, a.sum() / 8)
g = gras(a, u, u)
print("table standardized to uniform margins:")
print(np.round(g.x, 1))
print("sweeps:", g.iterations)

# RAS keeps every odds ratio of the seed
def odds(x):
    return x[1, 1] * x[6, 6] / (x[1, 6] * x[6, 1])
print(f"odds ratio of classes 2 and 7: seed {odds(a):.4f}"
      f"  standardized {odds(g.x):.4f}")

# (b) imputation: the cells of classes 1 and 2 on the diagonal block
# are unknown; the counts are bounded below by zero
v = a.copy()
v[:2, :2] = np.nan
f = igras(a.sum(axis=1), a.sum(axis=0), v, r=1, alpha=1,
          bounds=(0, None))
print("unknown cells, estimated vs. observed:")
print(np.column_stack([np.round(f.x[np.isnan(v)], 2), a[np.isnan(v)]]))
print("GRAS sweeps:", f.gras.iterations)
```

Output:

```text
table standardized to uniform margins:
[[253.7  69.6  57.8  14.2  21.2   8.4   8.3   4. ]
 [ 88.5 159.8  82.4  34.9  36.3  16.7  12.    6.6]
 [ 38.1  80.3  90.5  73.6  66.3  42.3  19.8  26.3]
 [ 28.1  36.9  65.   98.7  61.   70.7  44.4  32.3]
 [ 15.8  45.7  41.6  63.8 117.9  55.   60.   37.5]
 [ 13.   21.9  48.4  61.6  58.2  90.7  67.6  75.7]
 [  0.   14.6  28.   47.2  42.1  80.4 130.5  94.4]
 [  0.    8.3  23.5  43.1  34.3  73.   94.6 160.5]]
sweeps: 28
odds ratio of classes 2 and 7: seed 119.1667  standardized 119.1667
unknown cells, estimated vs. observed:
[[36.25 50.  ]
 [32.75 19.  ]
 [29.75 16.  ]
 [26.25 40.  ]]
GRAS sweeps: 0
```

- The standardized table has uniform totals and the odds ratios of the original table: the odds ratio of classes 2 and 7 is 119.1667 in both. RAS imposes the totals and retains the association structure of the seed ([Relation to RAS and Iterative Proportional Fitting](#relation-to-ras-and-iterative-proportional-fitting)); the two zero cells of the seed remain zero.
- In (b), the TMPinvi seed already meets the totals, so GRAS stops at sweep 0. The estimates reproduce the totals of the block but not its strong diagonal (36.25 and 26.25 against the observed 50 and 40): the totals alone do not identify the interaction within the block, and the seed spreads it evenly.

### 9. Uncertain Totals That Disagree, and One Subtotal

A small use table (inputs in rows, sectors in columns) is updated to a new year. The tables of four earlier years are known. The new totals come from different sources: the rows add up to 411 and the columns to 405, and each total has a standard error. A survey also reports the labor costs of farming and industry together: 70, with a standard error of 1. The numbers are invented.

```python
import numpy as np
from igras import igras

# rows: materials, labor, taxes; columns: farming, industry, services
year1 = [[20.0, 90.0, 40.0], [10.0, 45.0, 100.0], [-4.0, 12.0, 15.0]]
year2 = [[21.3, 93.0, 41.0], [11.7, 50.3, 102.7], [-4.3, 12.3, 16.3]]
year3 = [[23.0, 97.8, 43.0], [11.6, 52.4, 110.5], [-4.6, 13.2, 18.2]]
year4 = [[23.8, 100.2, 48.1], [13.0, 56.1, 114.0], [-5.3, 15.0, 19.4]]

# the table of year 5 from its totals, their standard errors and the
# survey figure for labor in farming and industry
def year5(survey, reports="huber"):
    return igras(b_row=[191, 189, 31], se_row=[4, 3, 1],   # sum 411
                 b_col=[34, 179, 192], se_col=[1, 2, 2],   # sum 405
                 ival=year4, history=[year1, year2, year3],
                 b_sub=[survey], se_sub=1,
                 sub=[[0, 0, 0,  1, 1, 0,  0, 0, 0]], reports=reports)

# (a) the survey reports 70
f = year5(70)
print(f.summary())
print("\ntable of year 5:")
print(np.round(f.x, 2))
print("\n95% intervals of the cells:")
for low, high in zip(f.lower, f.upper):
    print("  ".join(f"{a:5.1f} to {b:5.1f}" for a, b in zip(low, high)))

# (b) the survey figure is wrong
print()
for wrong in (80, 90):
    for how in ("huber", "gls"):
        q = year5(wrong, how).reconcile.subtotals
        print(f"{wrong} instead of 70, {how:<5}: "
              f"estimate {q['estimate'][0]:.1f}, "
              f"weight {q['weight'][0]:.2f}")
```

Output:

```text
iGRAS: complete older table
Totals: reconciled, largest change 1.47 stated standard errors
Subtotals: 1 (huber), largest change 0.294 stated standard errors, smallest weight 1
Learned from 3 earlier updates: tau 0.00878, 0.00404; phi 0.059; variance 0.0819|x| + 0.000443 x^2

rows
          given   se_given   estimate     change         se      lower      upper
   1        191          4      185.1     -1.468      2.462      180.3        190
   2        189          3      189.7     0.2413      2.028      185.8      193.7
   3         31          1      30.87    -0.1257     0.8903      29.13      32.62

cols
          given   se_given   estimate     change         se      lower      upper
   1         34          1      33.89    -0.1136     0.8978      32.13      35.65
   2        179          2      179.8     0.4155      1.772      176.4      183.3
   3        192          2        192   0.005026      1.799      188.5      195.5

subtotals
          given   se_given   estimate     change         se      lower      upper     weight
   1         70          1      70.29      0.294     0.9169       68.5      72.09          1

table of year 5:
[[ 25.66 107.28  52.19]
 [ 13.3   56.99 119.43]
 [ -5.07  15.56  20.39]]

95% intervals of the cells:
 23.5 to  27.8  103.3 to 111.2   48.5 to  55.8
 11.6 to  15.0   54.7 to  59.3  115.5 to 123.4
 -6.2 to  -3.9   13.7 to  17.4   18.4 to  22.4

80 instead of 70, huber: estimate 74.6, weight 0.25
80 instead of 70, gls  : estimate 77.5, weight 1.00
90 instead of 70, huber: estimate 74.6, weight 0.09
90 instead of 70, gls  : estimate 84.8, weight 1.00
```

- **The totals are reconciled.** The gap of 6 is no larger than the stated errors suggest: its standard error is √(4² + 3² + 1² + 1² + 2² + 2²) = 5.9. The total of materials has the largest standard error and takes most of the gap (191 becomes 185.1). Every other total changes by less than half a standard error, and both sets of totals now add up to 405.7.
- **The subtotal fits.** The estimate is 70.3, within 1.345 standard errors of the reported 70, so it keeps its full weight of 1.
- **Every estimate has its own uncertainty.** `change` is the change in stated standard errors and `se` the new standard error. For the subtotal it is 0.92 instead of the 1 of the survey, because the totals and the older table also say something about these cells.
- **A wrong figure does less harm with `"huber"`.** If the survey reports 80 or 90 instead of 70, the estimate is 74.6 in both cases: the pull of a subtotal that is far away no longer grows with its distance. It is not zero either, so the estimate is still 4.3 higher than with the correct figure. `"gls"` follows the wrong figure to 77.5 and 84.8. A weight far below 1 is a sign to check the source.

## User Reference

```python
igras(b_row, b_col, ival=None, *, ibounds=None, bounds=None,
      preestimation=None, postestimation=None, update=False,
      zero_diagonal=False, gras_tolerance=1e-10, gras_iterations=1000,
      impute=True, a_row=None, a_col=None, se_row=None, se_col=None,
      b_sub=None, se_sub=None, sub=None, history=None, reports="huber",
      conflict="error", level=0.95, doubt=False, **options)

gras(seed, b_row, b_col, tolerance=1e-10, iterations=1000, *,
     bounds=None, zero_diagonal=False)
```

### igras()

`b_row`, `b_col` : *array_like*<br>
Row and column totals (ungrouped equality totals). Exact totals must have the same grand total; totals with standard errors may disagree.

`ival` : *array_like* or *None*, default = *None*<br>
Prior table of shape (`len(b_row)`, `len(b_col)`) with *np.nan* for missing cells, passed to TMPinvi. With `impute=False` it is the seed and must be complete and finite. With the arguments of version 2.0 it is the table of the older year.

`ibounds`, `bounds` : default = *None*<br>
Cell bounds as in pytmpinvi: one `(low, high)` pair or one pair per cell (row-major, *None* for an open end). `ibounds` may also be a function of the prior and overrides `bounds`. The same bounds are used by GRAS: equal ends fix a cell, and the balanced table must satisfy them. With the arguments of version 2.0, `bounds` and `ibounds` are imposed on the new table.

`preestimation`, `postestimation` : *callable* or *None*, default = *None*<br>
Hooks of pytmpinvi: `preestimation(v)` may edit the prior in place; `postestimation(model)` receives the seed model (or `(model, i)` for each final block of a reduced model).

`update` : *bool*, default = *False*<br>
If *True*, `data` takes the observed cells of the prior and the imputed cells of `x`.

`zero_diagonal` : *bool* or *"exact"*, default = *False*<br>
*True* is a soft prior of TMPinvi only; *"exact"* fixes the diagonal at zero in both stages.

`gras_tolerance` : *float*, default = *1e-10*<br>
Stopping tolerance of GRAS, in (0, 1); see [Stopping and Precision](#stopping-and-precision).

`gras_iterations` : *int*, default = *1000*<br>
Maximum number of GRAS sweeps.

`impute` : *bool*, default = *True*<br>
If *False*, TMPinvi is not called and `ival` is balanced directly ([Pure GRAS](#pure-gras)).

`**options`<br>
Other arguments of `tmpinvi()` (e.g. `alpha=1` for an L2 fit, `r`, `reduced=(3, 3)` for blocks, `sweep_limit`), passed unchanged.

The following arguments are new in version 2.0, `doubt` and *"bounded"* in version 2.1 ([The Four Steps](#the-four-steps), [Doubtful Subtotals](#doubtful-subtotals), [Which Setting to Use](#which-setting-to-use)).

`a_row`, `a_col` : *array_like* or *None*, default = *None*<br>
Row and column totals of the older table `ival`. Give them if `ival` has missing cells and `history` is given: without them the cells are filled in as in version 1.0 and the earlier tables are not used. A complete `ival` has its own totals.

`se_row`, `se_col` : *array_like*, *float* or *None*, default = *None*<br>
Standard errors of the new totals, in the units of the table. `0` or *None* means exact.

`b_sub` : *array_like* or *None*, default = *None*<br>
Subtotals: known sums of some cells of the new table.

`se_sub` : *array_like*, *float* or *None*, default = *None*<br>
Standard errors of the subtotals. `0` or *None* means exact.

`sub` : *array_like* or *None*, default = *None*<br>
The cells of each subtotal: one row per subtotal and one column per cell (row by row, as in `bounds`), with 1 for the cells that belong to it and 0 for the others.

`history` : *sequence of array_like* or *None*, default = *None*<br>
Earlier complete tables with the same rows and columns, oldest first and equally spaced in time; the last one is one step before `ival`. The last three are used.

`reports` : *"huber"*, *"gls"* or *"bounded"*, default = *"huber"*<br>
Weights of the subtotals with standard errors. With *"huber"* a subtotal that is far from the rest of the information loses weight; with *"gls"* the stated standard errors are taken literally. *"bounded"* (version 2.1) also limits the pull of very precise subtotals.

`conflict` : *"error"* or *"rescale"*, default = *"error"*<br>
What to do if all totals are exact but their two sums differ: raise an error, or move both sums to their mean.

`level` : *float*, default = *0.95*<br>
Level of the intervals, in (0, 1).

`doubt` : *bool* or one or two *numbers*, default = *False*<br>
Switched on, the standard errors also cover the doubt whether a subtotal or the updated table is wrong where the two are far apart (version 2.1, [Doubtful Subtotals](#doubtful-subtotals)); the table does not change. True sets the prior probabilities of a wrong report and of a wrong sum of the table to 0.02 and 0.02. Two numbers from 0 to 0.5 replace them, one number replaces both; 0 means that this figure is never wrong.

### gras()

`seed` : *array_like*<br>
Complete, real and finite table; its zeros are structural.

`b_row`, `b_col` : *array_like*<br>
Row and column totals with the same grand total.

`tolerance` : *float*, default = *1e-10*<br>
Stopping tolerance in (0, 1).

`iterations` : *int*, default = *1000*<br>
Maximum number of sweeps (a positive integer).

`bounds` : default = *None*<br>
One `(low, high)` pair or one per cell; equal ends fix a cell, and the result must satisfy all bounds.

`zero_diagonal` : *False* or *"exact"*, default = *False*<br>
*"exact"* fixes the diagonal at zero (the diagonal bounds must admit zero).

### igras_dynamic(), igras_bayes() and igras_reduced()

`igras_dynamic(ival, b_row, b_col, *, history=None, tables=None, ...)`<br>
Dynamic estimation from complete earlier tables (`history`) or candidate tables (`tables`) and exact current totals. Returns the estimate `x`, its expected WAPE, posterior summaries and, for the measurements proposed in `query`, their ranking by expected gain per unit of cost. See [DYNAMIC.md](DYNAMIC.md) and `help(igras.igras_dynamic)`.

`igras_bayes(b_row, b_col, ival, *, prior=None, reliability=None, ...)`<br>
Balanced table with the smallest posterior expected WAPE. `table_prior()` describes a normal prior for the cells, `scenario_prior()` a finite set of possible tables, and `source_prior()` the reliability of the sources. See [BAYES.md](BAYES.md) and `help(igras.igras_bayes)`.

`igras_reduced(b_row, b_col, ival, reduced, *, a_row=None, a_col=None, zero_diagonal=False)`<br>
Completion and balancing of a large table in blocks of the size `reduced`, without a posterior. See [Reduced models](BAYES.md#reduced-models) and `help(igras.igras_reduced)`.

### Returns

*IGRASResult* (from `igras()`)

`IGRASResult.x` : *np.ndarray*<br>
Balanced table.

`IGRASResult.x_seed` : *np.ndarray*<br>
Seed passed to GRAS (the TMPinvi fit, or `ival` with `impute=False`).

`IGRASResult.data` : *np.ndarray*<br>
Completed data: a copy of `x`, or with `update=True` the observed cells restored.

`IGRASResult.gras` : *GRASResult*<br>
Diagnostics of the balancing (below).

`IGRASResult.fit`, `model`, `full`, `replaced`, `check`, `sweeps`, `converged`<br>
The TMPinvi result and its diagnostics (*None* if TMPinvi was not called).

`IGRASResult.summary(i=None, display=False)`<br>
Text of the TMPinvi summary (block `i` of a reduced model) followed by one GRAS line; printed if `display=True`. With the arguments of version 2.0: what was done with the older table, the totals and the subtotals, what was learned from the earlier tables, the notes, and `rows`, `cols` and `subtotals`.

With the arguments of version 2.0, `x_seed` is the complete older table (step 1), `gras` the balancing to the reconciled totals (step 3) and `x` the final table (step 4). The result then also has

`IGRASResult.se`, `IGRASResult.lower`, `IGRASResult.upper` : *np.ndarray*<br>
Standard errors and intervals of the cells; *nan* for a cell at a limit and without earlier tables.

`IGRASResult.reconcile` : *Reconciliation*<br>
What was done with the totals and subtotals, and what was learned from the earlier tables:

- `rows`, `cols`, `subtotals` : *dicts of arrays* with the reported value (`given`), its stated standard error (`se_given`), the `estimate`, its `change` in stated standard errors, its new standard error (`se`) and its interval (`lower`, `upper`); `subtotals` also has the final `weight` (1 = as stated) and, with `doubt`, the probabilities `p_report` and `p_table` that the report or the sum of the table is wrong.
- `g`, `tau`, `phi`, `a`, `b` : *float* (`tau`: an array of two): common growth of the totals, standard deviations of the growth of row and column totals, size of the update errors (*nan* if it is unknown), and the variance law *a* |*x*| + *b* |*x*|² of a cell.
- `factor` : *float*: the number by which the stated variances of the totals were multiplied (1 = not changed).
- `updates`, `held`, `rounds` : *int*: earlier updates used, cells at a limit, rounds of the weights.
- `reports`, `level`, `doubt`, `route`, `notes`: the settings (`doubt`: the two prior probabilities, or *None* if it is off), the way the older table was completed (*"complete"*, *"history"* or *"tmpinvi"*), and a note for every fallback and for subtotals that do not fit.

*GRASResult* (from `gras()`)

`GRASResult.x` : *np.ndarray*<br>
Balanced table.

`GRASResult.converged` : *bool*<br>
*True* for every returned result (failure raises an error).

`GRASResult.iterations` : *int*<br>
Number of completed sweeps (0 if the seed already meets the totals).

`GRASResult.seed_error`, `GRASResult.error` : *float*<br>
Largest scaled gap of the seed and of the result.

`GRASResult.row_error`, `GRASResult.col_error` : *float*<br>
Largest absolute row and column gaps of the result.

## Warnings and Troubleshooting

Errors and warnings come from the two stages:

- **Input errors** of `igras()` and `gras()` raise an *IGRASInputError* (a subclass of *ValueError*).
- **Numerical failures** of GRAS raise a *FloatingPointError*, and exhausting the sweep limit a *RuntimeError*; no table is returned.
- **A missed small total** issues a *RuntimeWarning* and the table is returned ([Example 3](#3-precision-small-totals-of-large-cells)).
- **Errors and warnings of the first stage** (pytmpinvi, pytmpinv, pyclsp) are passed on unchanged; see the pytmpinvi README.

| Message | Cause and remedy |
|---|---|
| *IGRASInputError*: X must be complete, real and finite. / with impute=False, ival must be complete, real and finite | A seed, total or bound with *nan*, *inf* or complex values. |
| *IGRASInputError*: tolerance must be in (0, 1) / iterations must be a positive integer | Invalid `tolerance` (`gras_tolerance`) or `iterations` (`gras_iterations`). |
| *IGRASInputError*: targets must be vectors / seed dimensions do not match margins / inconsistent grand totals | The totals must be vectors matching the table, and the row and column totals must have the same sum (within the tolerance). If they are uncertain, give their standard errors (`se_row`, `se_col`) or use `conflict="rescale"`. |
| *IGRASInputError*: supply one (low, high) pair or one per cell / invalid lower or upper bounds | Malformed bounds or low > high. |
| *IGRASInputError*: use zero_diagonal='exact' for a hard diagonal / standalone zero_diagonal must be False or 'exact' / diagonal bounds must admit zero | `zero_diagonal=True` is a soft TMPinvi prior; GRAS needs *"exact"*, and the diagonal bounds must contain zero. |
| *IGRASInputError*: infeasible signs or empty support | A row or column cannot reach its target with the signs and zeros of the seed (e.g. a positive target with only negative or zero cells). Check the seed or the totals. |
| *IGRASInputError*: balanced table violates bounds | The balanced table breaks a bound that is not fixed; GRAS cannot impose such bounds. Widen them or fix the cells concerned. |
| *IGRASInputError*: require ungrouped equality margins without Z or symmetric / cannot balance a fit with replaced cells | Unsupported first-stage options, or a TMPinvi fit with cells set to `replace_value`. |
| *IGRASInputError*: impute must be True or False / impute=False accepts no solver options, hooks, update or soft zero_diagonal | Options that require the first stage, used without it. |
| *FloatingPointError*: nonfinite GRAS sum / invalid GRAS factor / GRAS lost a free-cell sign | The arithmetic left the range of double precision or a cell lost its sign; usually a table with extreme cell ranges. Rescale the data. |
| *RuntimeError*: GRAS did not converge in N sweeps at tolerance T (error E); allow more sweeps or a looser tolerance | Increase `iterations` (`gras_iterations`) or loosen the tolerance; very small tolerances may be unattainable ([Example 4](#4-convergence-and-the-sweep-limit)). |
| *RuntimeWarning*: GRAS: row/column i misses its target t by g (…); tighten the tolerance if such totals matter | A nonzero total missed by at least its own size, accepted because the cells of that line are large. Tighten the tolerance. |

The arguments of version 2.0 add the following messages. The errors are of type *IGRASInputError*, except for the one on the weights of the subtotals (*RuntimeError*). Fallbacks that do not stop the calculation are collected in `reconcile.notes` and shown by `summary()` as `Note: …`.

| Message | Cause and remedy |
|---|---|
| … must hold n finite numbers / … must be a vector, not a matrix / … must not be negative / … must be 0 or between 1e-100 and 1e+100 / b_sub must be between -1e+200 and 1e+200 / … must be a (complete) finite numeric r x c matrix / sub must hold 0 and 1, … / subtotals need b_sub (values) and sub (cells) / b_row and b_col must not be empty / level must be a number between 0 and 1 / doubt must be True, False, or one or two numbers from 0 to 0.5 / update must be True or False | Check the size and values of the argument. A standard error is 0 (exact) or between 1e-100 and 1e+100, because its square is needed. The absolute value of a subtotal cannot exceed 1e+200. |
| subtotals with standard errors, and subtotals or bounds together with uncertain totals, need at least one earlier table in history / a known older cell or one more earlier table: … | The size of the update errors is unknown, so their weight against the other errors is, too. It is learned from `history`; if no cell of the older table is known, this takes two earlier tables. Give them, or state the subtotals (and totals) as exact. |
| exact subtotal m contradicts the totals or the other exact subtotals / no table meets the exact totals, exact subtotals and bounds | Give a standard error to the figures that may be wrong, or widen the bounds. |
| grand totals of different sign cannot be rescaled / the grand totals of the older table and of the new totals must have the same sign | The growth of the totals must be a positive factor. Check the totals. |
| the (exact) totals of a separate block of the table disagree | The zeros divide the table into blocks without common cells, and the totals of one block do not agree. Check them or give them standard errors. |
| row/column i has no free cell but a nonzero exact total / row/column i cannot reach the total t with cells of one sign | The zeros and signs of the older table do not allow this total. Check the table and the total. |
| the total of row/column i is lost in the rounding of much larger totals: state a smaller standard error for it | The other totals are larger by so many orders that the estimate of this total has no correct digit. With a smaller standard error it stays close to its reported value. |
| bounds contradict the sign of a cell | Cells keep their sign, so a bound must leave room for it. |
| a_row and a_col have different sums / a_row and a_col disagree with the known cells of ival / ival is complete, but its sums differ from a_row and a_col | The totals of the older table are exact and must agree with each other and with its known cells. For a complete `ival` leave them out. |
| the missing cells cannot meet the totals a_row and a_col with the signs of the last earlier table; supply a cell that changed its sign | The signs of missing cells come from the last earlier table. Give the value of a cell that changed its sign. |
| the last earlier table cannot be updated to the older totals: … | GRAS failed for the reason given. Check the zeros and signs of this table. |
| TMPinvi is not used here: remove its options, the hooks and zero_diagonal=True / update=True needs missing cells in ival | The older table is complete, or it is completed from an earlier table, so the first stage of version 1.0 is not called. |
| the weights of the subtotals did not settle | More than 1,000 rounds. Use `reports="gls"` and check the subtotals. |
| subtotal m is too far from the table to be used: check its value and its unit / doubt: subtotal m is too far from the table, check its value and its unit / doubt: the standard error of subtotal m is too large for the table, check its value and its unit | The distance or the standard error is too large for the calculation. Check that the subtotal and its standard error are in the same unit as the table. |
| doubt: more than 10 subtotals report the same sum of cells, or sums that exact totals and subtotals tie together | The number of explanations doubles with every further report of the same sum. Combine some of these reports into one before the call. |
| Note: the grand totals differ by … standard errors of their difference: all stated standard errors of the totals were multiplied by … | The two sums differ by more than the stated errors allow. The stated errors are too small, or a total is wrong. |
| Note: standard errors rest on n earlier updates instead of 3 / no earlier update can be judged: no standard errors / earlier table k could not be updated to the next one and was left out | Less history than the method can use. The standard errors are less certain or missing. |
| Note: the last earlier table predicts the older table without error / an earlier table predicts the next one without error: phi was set to its lower limit | There are no update errors to learn from, for example because one table was computed from the other. |
| Note: no known older cell and no earlier update tells the size of the update errors: phi is unknown | All cells of the older table are missing, and there is only one earlier table. Give a second one if you have it. |
| Note: the missing cells were filled in by TMPinvi …: no standard errors / the earlier tables were not used: they need a_row and a_col | Give the totals of the older table (`a_row`, `a_col`) and `history`. |
| Note: subtotals and updated table disagree more than the standard errors allow, most of all for subtotal m: … | The subtotals contradict the updated table. A subtotal or a total may be wrong, standard errors may be too small, or the cells have really changed. Check the source of the named subtotal first. `doubt` enlarges the standard errors where the answer is open. |
| Note: doubtful subtotals (report or table wrong with a probability above 50%): … | Only with `doubt`. Either the report or the updated table is probably wrong there; `p_report` and `p_table` say how probable each is. A person should look at these figures. |
| Note: doubt: there is no subtotal with a standard error, nothing was changed | `doubt` judges only subtotals with a standard error. Totals and exact subtotals are taken as right. |
| Note: doubt: too many subtotals depend on each other to add up all patterns of wrong figures, the probabilities are approximate | Only the most probable combinations of wrong figures were used. `p_report`, `p_table` and the standard errors are approximate; the table is not affected. |

## Limitations

- **Totals, not accuracy.** A balanced table meets its totals; it is not therefore a better estimate of the true table. The result depends on the seed.
- **Ungrouped equality totals.** The first stage must use ungrouped totals (`i`, `j` = 1) without `Z` or `symmetric`; inequality totals are not supported.
- **Bounds are checked only.** Only fixed cells and an exact zero diagonal are imposed during balancing; other bounds are verified on the result, unless an argument of version 2.0 is used.
- **Zeros cannot become nonzero.** A total that needs a cell that is zero in the seed cannot be met (`infeasible signs or empty support`).
- **Relative tolerance.** Small totals of large cells are met only to the precision of the cells ([Stopping and Precision](#stopping-and-precision)).
- **Slow convergence.** Nearly decomposable tables can need many thousands of sweeps.
- **Dense matrices.** All tables are dense NumPy arrays; the first stage inherits the size limits of pytmpinvi.

With the arguments of version 2.0:

- **Stated errors.** The standard errors and intervals are valid only if the stated standard errors of the totals and subtotals are. Byron (1978) doubted the meaning of such standard errors if the reliabilities are guesses.
- **Approximation.** The standard errors come from a linear approximation of GRAS and from at most three earlier updates. The estimates of steps 2 and 4 are optimal only for this linearized model with known variances.
- **Gross errors.** `reports="gls"` is sensitive to a wrong subtotal. `reports="huber"` is less sensitive but not immune, and its standard errors are approximate, because the final weights are treated as known. `reports="bounded"` limits the harm of a precise wrong subtotal further, but a right one that shows a real change of the cells loses weight in the same way, and it does not help where two subtotals contradict each other. A subtotal with the standard error 0 has no limit. These settings concern the subtotals only: a wrong total is noticed only if the two grand totals disagree or if the subtotals contradict the updated table.
- **Doubt.** `doubt` does not make the table more exact. It does not see a wrong subtotal near the updated table, it believes two subtotals with the same mistake, and its probabilities are rough.
- **Cells at a limit** have no standard error and no interval.
- **Earlier tables** must be complete, have the same rows and columns and be equally spaced in time. If none of the earlier updates has an error, *a* = *b* = 0, and the standard errors contain only the errors of the totals and subtotals.
- **Length of the update.** The standard errors are meant for a new table that is about as far from the older one as the earlier tables are from each other. In a test with yearly tables the 95% intervals of the cells held in 91% of the cases for a new table three years away and in 86% for five years. Earlier tables as far apart as the new one did not help: the intervals held in 97 to 98% of the cases, but they were two to three times as wide, and the table did not become more exact.
- **Signs and zeros** are those of the older table and do not change.
- **Small units.** The tolerance of GRAS is relative to at least 1. Tables whose cells are far below 1 need larger units or a smaller `gras_tolerance`.

## What's New in 2.3.0

Version 2.3.0 adds `igras_dynamic()`. It learns from earlier tables, pools changes across related cells and allows individual links to appear, disappear or change sign. It ranks proposed measurements by the expected reduction in WAPE per unit of cost. It requires complete past tables and exact current margins ([DYNAMIC.md](DYNAMIC.md)). Existing calls to `igras` are unchanged.

## What's New in 2.2.0

Version 2.2.0 adds `igras_bayes()`, which chooses a balanced table by minimizing posterior expected WAPE and allows for structural change and correlated reporting errors, and `igras_reduced()`, which completes and balances a table in blocks without computing a posterior ([BAYES.md](BAYES.md)). Existing calls to `igras` are unchanged.

## What's New in 2.1.0

Version 2.1.0 adds two options for subtotals that may be wrong. The default settings are the same: calls without the new options return the same tables and the same standard errors as version 2.0.2. Only some intervals are shorter, because they now end at zero or at a bound, and an error with very precise subtotals that contradict each other is corrected.

- **Doubtful subtotals** (`doubt`). If a subtotal and the updated table are far apart, one of the two is probably wrong. With this option the standard errors also cover the doubt which one it is, and every subtotal gets two probabilities: that the report is wrong and that the table is wrong there. The table does not change. The option is off by default.
- **`reports="bounded"`.** This third setting for the weights of the subtotals limits the pull of a subtotal that is more precise than the updated table more strictly than `reports="huber"`.
- **A new note.** If the subtotals contradict the updated table more than all standard errors allow, a note names the subtotal with the largest distance in standard errors, given all others.
- **Intervals.** The interval of a cell no longer crosses zero or a bound, because the sign of the cell is known. The standard errors are the same.
- **Very precise subtotals.** If subtotals with very small standard errors contradict each other, their large forces hold each other. The rounding of these numbers moved the table, or the call stopped because the weights did not settle. Both are corrected.
- **Units and exact sums.** With `reports="huber"` a subtotal in a wrong unit could give a misleading message about the exact totals. The call now names the subtotal if its distance or standard error is too large for the calculation. The absolute value of a subtotal cannot exceed 1e+200. Exact subtotals of very different sizes keep their values and have zero standard errors.
- **Documentation.** The new section "Doubtful Subtotals", how to get standard errors from past revisions, and what the standard errors mean if the new table is several years away.

## What's New in 2.0.2

Version 2.0.2 corrects errors that further tests of version 2.0.0 have found. The method and the arguments are the same, and calls that version 2.0.0 solved correctly return the same results up to rounding. The errors concerned rare tables, most of them with very small numbers beside very large ones or with very precise figures beside uncertain ones. There is no version 2.0.1.

- **Very small numbers beside very large ones.** Small known cells, small uncertain totals and small totals of earlier tables could be taken for rounding noise: they were set to zero, or the call stopped with an error. Now every number is judged by the size of its own cell, row or column. For known cells this also concerns calls written for version 1.0.
- **Very precise figures.** If subtotals or totals with very small standard errors depended on each other, or if a bound lay beside such a subtotal, the weights could be wrong, or the call stopped although there was a solution. Step 4 now keeps errors apart that differ by many orders of size.
- **Bounds and exact totals.** If a bound contradicted exact totals by less than about one millionth of the cell, the cell was moved to the bound, and the total was missed without a message. Now the call stops, unless the difference is only rounding.
- **Missing cells of the older table.** In rare cases the search for them stopped although there was a solution. A new algorithm finds it. Small rounding differences between the totals of the older table and separate groups of missing cells no longer stop the call. If no cell of the older table is known, the size of the update errors comes from the update before; version 2.0.0 took the last update as almost free of errors, so that uncertain subtotals had hardly any weight.
- **Unknown totals.** If several totals have a very large standard error, their estimates no longer lose digits.
- **Standard errors.** A cell that fills its row and its column almost alone no longer counts for the variance law: its update error is only rounding noise. If totals differ by many orders of size, small shares are no longer cut off. A `level` next to 1 no longer gives infinite intervals.
- **Inputs.** A matrix in place of a vector of totals, empty totals and standard errors that cannot be squared give a clear message.
- **Numbers.** Complex numbers and numbers written as text were accepted. Both are errors now.
- **Documentation.** The new section "Rules in Detail" has all rules of the method, among them those that were missing: which totals count for their growth, how the variance law is fitted, and the smallest size of a cell.

## What's New in 2.0.0

Version 2.0.0 adds uncertain data and standard errors. Calls written for version 1.0 return the same tables as before, up to rounding.

- **Standard errors of the totals** (`se_row`, `se_col`). The totals may disagree and are reconciled before the update.
- **Subtotals** (`b_sub`, `se_sub`, `sub`). Known sums of any cells, exact or with standard errors. With `reports="huber"` (default) a subtotal that does not fit loses weight; with `reports="gls"` the stated errors are taken literally.
- **Earlier tables** (`history`). Their updates show how large the errors are. Each cell, total and subtotal gets a standard error and an interval (`se`, `lower`, `upper`, `reconcile`, `level`).
- **Totals of the older table** (`a_row`, `a_col`). Together with earlier tables, the missing cells of the older table are completed to its own totals.
- **`conflict="rescale"`** moves exact totals that disagree to their mean.
- **Bounds** are imposed, not only checked, if one of the new arguments is used.
- **Rounding noise of the first stage.** Values of at most `1e-12` times the largest cell of the first-stage table are now set to zero, also in calls written for version 1.0. Before, their sign could decide whether a call was solved or stopped with an error.
- **Documentation.** A chapter on the new method with formulas and advice, Example 9, new messages and limitations, and a longer bibliography.

## Citing

If you use iGRAS in your work, please cite the methods:

Temurshoev, U., Miller, R. E., & Bouwmeester, M. C. (2013). A note on the GRAS method. *Economic Systems Research*, *25*(3), 361–367. [https://doi.org/10.1080/09535314.2012.746645](https://doi.org/10.1080/09535314.2012.746645)

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

and the version of the package you used (`igras.__version__`):

pyigras, version 2.3.0: Imputation-Initialized Generalized RAS [Python package]. [https://github.com/econcz/pyigras](https://github.com/econcz/pyigras)

```bibtex
@article{temurshoev2013gras,
  author  = {Temurshoev, U. and Miller, R. E. and Bouwmeester, M. C.},
  title   = {A Note on the {GRAS} Method},
  journal = {Economic Systems Research},
  year    = {2013},
  volume  = {25},
  number  = {3},
  pages   = {361--367},
  doi     = {10.1080/09535314.2012.746645}
}

@article{bolotov2025clsp,
  author  = {Bolotov, I.},
  title   = {{CLSP}: Linear Algebra Foundations of a Modular Two-Step Convex
             Optimization-Based Estimator for Ill-Posed Problems},
  journal = {Mathematics},
  year    = {2025},
  volume  = {13},
  number  = {21},
  pages   = {3476},
  doi     = {10.3390/math13213476}
}

@software{pyigras,
  title   = {pyigras: Imputation-Initialized Generalized {RAS}},
  version = {2.3.0},
  url     = {https://github.com/econcz/pyigras}
}
```

## Acknowledgments

The preparation of versions 1.0.0, 1.0.2, 2.0.0, 2.0.2 and 2.1.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant. ChatGPT (OpenAI) assisted with the code, tests and documentation of versions 2.2.0 and 2.3.0.

## Bibliography

Bacharach, M. (1965). Estimating nonnegative matrices from marginal data. *International Economic Review*, *6*(3), 294–310. [https://doi.org/10.2307/2525582](https://doi.org/10.2307/2525582)

Bacharach, M. (1970). *Biproportional Matrices and Input–Output Change*. Cambridge University Press.

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

Byron, R. P. (1978). The estimation of large social account matrices. *Journal of the Royal Statistical Society. Series A (General)*, *141*(3), 359–367. [https://doi.org/10.2307/2344807](https://doi.org/10.2307/2344807)

de la Torre Cuevas, F., Pereira López, X., & López Iglesias, E. (2024). A new alternative for matrix balancing under conflicting information. *Economic Systems Research*, *36*(2), 265–291. [https://doi.org/10.1080/09535314.2023.2170217](https://doi.org/10.1080/09535314.2023.2170217)

Deming, W. E., & Stephan, F. F. (1940). On a least squares adjustment of a sampled frequency table when the expected marginal totals are known. *The Annals of Mathematical Statistics*, *11*(4), 427–444. [https://doi.org/10.1214/aoms/1177731829](https://doi.org/10.1214/aoms/1177731829)

Fernandez-Vazquez, E. (2026). Balancing matrices with both positive and negative entries: A generalized cross-entropy solution. *Economic Systems Research*, *38*(4), 570–583. [https://doi.org/10.1080/09535314.2026.2710608](https://doi.org/10.1080/09535314.2026.2710608)

Glass, D. V. (Ed.). (1954). *Social Mobility in Britain*. Routledge & Kegan Paul.

Golan, A., Judge, G., & Robinson, S. (1994). Recovering information from incomplete or partial multisectoral economic data. *The Review of Economics and Statistics*, *76*(3), 541–549. [https://doi.org/10.2307/2109978](https://doi.org/10.2307/2109978)

Goodman, L. A. (1979). Simple models for the analysis of association in cross-classifications having ordered categories. *Journal of the American Statistical Association*, *74*(367), 537–552. [https://doi.org/10.1080/01621459.1979.10481650](https://doi.org/10.1080/01621459.1979.10481650)

Harrison, P. J., & Stevens, C. F. (1976). Bayesian forecasting. *Journal of the Royal Statistical Society. Series B (Methodological)*, *38*(3), 205–228. [https://doi.org/10.1111/j.2517-6161.1976.tb01586.x](https://doi.org/10.1111/j.2517-6161.1976.tb01586.x)

Huang, W., Kobayashi, S., & Tanji, H. (2008). Updating an input–output matrix with sign-preservation: Some improved objective functions and their solutions. *Economic Systems Research*, *20*(1), 111–123. [https://doi.org/10.1080/09535310801892082](https://doi.org/10.1080/09535310801892082)

Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics*, *35*(1), 73–101. [https://doi.org/10.1214/aoms/1177703732](https://doi.org/10.1214/aoms/1177703732)

Junius, T., & Oosterhaven, J. (2003). The solution of updating or regionalizing a matrix with both positive and negative entries. *Economic Systems Research*, *15*(1), 87–96. [https://doi.org/10.1080/0953531032000056954](https://doi.org/10.1080/0953531032000056954)

Lenzen, M., Gallego, B., & Wood, R. (2009). Matrix balancing under conflicting information. *Economic Systems Research*, *21*(1), 23–44. [https://doi.org/10.1080/09535310802688661](https://doi.org/10.1080/09535310802688661)

McNeil, S., & Hendrickson, C. (1985). A regression formulation of the matrix estimation problem. *Transportation Science*, *19*(3), 278–292. [https://doi.org/10.1287/trsc.19.3.278](https://doi.org/10.1287/trsc.19.3.278)

Mínguez, R., Oosterhaven, J., & Escobedo, F. (2009). Cell-corrected RAS method (CRAS) for updating or regionalizing an input–output matrix. *Journal of Regional Science*, *49*(2), 329–348. [https://doi.org/10.1111/j.1467-9787.2008.00594.x](https://doi.org/10.1111/j.1467-9787.2008.00594.x)

Mosteller, F. (1968). Association and estimation in contingency tables. *Journal of the American Statistical Association*, *63*(321), 1–28. [https://doi.org/10.1080/01621459.1968.11009219](https://doi.org/10.1080/01621459.1968.11009219)

Robinson, S., Cattaneo, A., & El-Said, M. (2001). Updating and estimating a social accounting matrix using cross entropy methods. *Economic Systems Research*, *13*(1), 47–64. [https://doi.org/10.1080/09535310120026247](https://doi.org/10.1080/09535310120026247)

Stone, R. (1961). *Input–Output and National Accounts*. Organisation for European Economic Co-operation.

Stone, R., Champernowne, D. G., & Meade, J. E. (1942). The precision of national income estimates. *The Review of Economic Studies*, *9*(2), 111–125. [https://doi.org/10.2307/2967664](https://doi.org/10.2307/2967664)

Taplin, R. H., & Raftery, A. E. (1994). Analysis of agricultural field trials in the presence of outliers and fertility jumps. *Biometrics*, *50*(3), 764–781. [https://doi.org/10.2307/2532790](https://doi.org/10.2307/2532790)

Temursho, U., Oosterhaven, J., & Cardenete, M. A. (2021). A multi-regional generalized RAS updating technique. *Spatial Economic Analysis*, *16*(3), 271–286. [https://doi.org/10.1080/17421772.2020.1825782](https://doi.org/10.1080/17421772.2020.1825782)

Temurshoev, U., Miller, R. E., & Bouwmeester, M. C. (2013). A note on the GRAS method. *Economic Systems Research*, *25*(3), 361–367. [https://doi.org/10.1080/09535314.2012.746645](https://doi.org/10.1080/09535314.2012.746645)

van der Ploeg, F. (1984). Generalized least squares methods for balancing large systems and tables of national accounts. *Review of Public Data Use*, *12*(1), 17–33.

## License

MIT License — see the [LICENSE](https://github.com/econcz/pyigras/blob/main/LICENSE) file.
