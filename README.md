# Imputation-Initialized Generalized RAS

**Imputation-Initialized Generalized RAS (iGRAS)** completes and balances tables with known row and column totals, such as input–output tables, supply and use tables, social accounting matrices and transaction matrices. It works in two stages: [pytmpinvi](https://pypi.org/project/pytmpinvi/ "Interactive Tabular Matrix Problems via Pseudoinverse Estimation") first estimates the missing cells of a table (the *seed*), and the Generalized RAS method (GRAS) of Temurshoev, Miller and Bouwmeester (2013) then rescales the whole seed so that it meets the totals exactly within a tolerance, keeping its zeros and the signs of its cells.

The second stage can be used on its own ("pure GRAS"): a complete table, e.g. last year's accounts, is rebalanced to new totals without the imputation (`gras()` or `igras(..., impute=False)`).

GRAS is described in Temurshoev, Miller and Bouwmeester (2013) and the first-stage estimator in Bolotov (2025), see [Bibliography](#bibliography). Changes between versions are listed in [CHANGELOG.md](https://github.com/econcz/pyigras/blob/main/CHANGELOG.md).

The same estimator is available in R ([rigras](https://github.com/econcz/rigras)), Julia ([ImputedGRAS.jl](https://github.com/econcz/ImputedGRAS.jl)), MATLAB and GNU Octave ([migras](https://github.com/econcz/migras)) and Stata ([`igras`](https://github.com/econcz/stata-igras)). They follow the same methodology and return the same tables up to rounding, and their READMEs and help files contain similar examples with their output.

## Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [How iGRAS Works](#how-igras-works): [In Plain Terms](#in-plain-terms), [A Worked Example](#a-worked-example), [The Two Stages](#the-two-stages), [Formal Statement](#formal-statement), [Stopping and Precision](#stopping-and-precision), [Zeros, Signs, Fixed Cells and Bounds](#zeros-signs-fixed-cells-and-bounds), [Rounding Safeguards](#rounding-safeguards), [Pure GRAS](#pure-gras), [Fitted Table and Completed Data](#fitted-table-and-completed-data-update), [Relation to RAS and IPF](#relation-to-ras-and-iterative-proportional-fitting), [Applications](#applications)
- [Examples](#examples):
  [1. Pure GRAS](#1-pure-gras-rebalancing-a-complete-table),
  [2. Fixed Cells, Zero Diagonal and Bounds](#2-fixed-cells-an-exact-zero-diagonal-and-bounds),
  [3. Precision](#3-precision-small-totals-of-large-cells),
  [4. Convergence](#4-convergence-and-the-sweep-limit),
  [5. `update`](#5-update-restoring-the-observed-cells),
  [6. Hooks](#6-hooks-and-callable-bounds),
  [7. Diagnostics](#7-reading-the-diagnostics),
  [8. A Larger Table](#8-a-larger-table-occupational-mobility)
- [User Reference](#user-reference): [igras()](#igras), [gras()](#gras), [Returns](#returns)
- [Warnings and Troubleshooting](#warnings-and-troubleshooting)
- [Limitations](#limitations)
- [What's New in 1.0.2](#whats-new-in-102)
- [Citing](#citing)
- [Acknowledgments](#acknowledgments) · [Bibliography](#bibliography) · [License](#license)

## Installation

```bash
pip install pyigras
```

The package requires Python ≥ 3.11 (tested on Python 3.11, 3.12 and 3.13). The module is imported as `igras`.

- **Dependencies.** NumPy ≥ 2.0 and [pytmpinvi](https://pypi.org/project/pytmpinvi/) ≥ 5.1.2 (imported as `tmpinvi`), which pip installs together with pytmpinv and pyclsp. The GRAS stage (`gras()`) uses NumPy only.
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
- **Bounds are checked, not imposed.** GRAS cannot enforce general bounds while rescaling: a result that violates them raises an error ([Example 2](#2-fixed-cells-an-exact-zero-diagonal-and-bounds)).

### Rounding Safeguards

An exactly balanced line keeps the factor one. A sole free nonzero cell receives the residual target directly, and two opposite cells at zero net share one scaled geometric mean. Negative targets use the reciprocal factor so that opposite totals are treated alike. For subnormal cells or a stalled table, GRAS can resolve successive single-cell lines directly; this shortcut is accepted only if all signs and both sets of totals match exactly. Large sums and ratios use scaled arithmetic.

### Pure GRAS

`gras(seed, b_row, b_col)` balances a complete table without the first stage. `igras(b_row, b_col, ival, impute=False)` does the same and returns an `IGRASResult`: `ival` must then be complete and finite (its zeros are structural), bounds, `ibounds` and an exact zero diagonal still apply, while solver options, hooks, `update` and a soft zero diagonal (`zero_diagonal=True`) are errors; `fit` and the other first-stage attributes are *None*.

### Fitted Table and Completed Data (`update`)

`x` is the balanced table and meets the totals. By default `data` is a copy of `x`. With `update=True`, `data` takes the observed (non-*nan*) cells of the prior and the imputed cells of `x`; its totals then generally no longer hold ([Example 5](#5-update-restoring-the-observed-cells)). The table passed to GRAS is always the full fit.

### Relation to RAS and Iterative Proportional Fitting

For a nonnegative seed, GRAS reduces to the classical RAS method of input–output analysis (Stone, 1961; Bacharach, 1970), which is the same algorithm as iterative proportional fitting (IPF) in statistics (Deming and Stephan, 1940) and as the Sinkhorn–Knopp scaling of matrices. Each row step then multiplies a row by the ratio of its target to its current sum, each column step does the same for a column, and the solution is the biproportional table **X** = diag(**r**) **A** diag(**s**). It minimizes the Kullback–Leibler divergence from the seed subject to the totals, and it preserves every cross-product (odds) ratio *x*ᵢⱼ *x*ₖₗ / (*x*ᵢₗ *x*ₖⱼ) of the seed: the totals are imposed, while the interaction structure of the seed is retained ([Example 8](#8-a-larger-table-occupational-mobility)).

Classical RAS fails for tables with negative entries, which occur in practice as changes in inventories, net taxes on products, subsidies, net exports and the balancing items of social accounting matrices. Junius and Oosterhaven (2003) generalized the method by treating the positive and negative parts of the table separately, and Temurshoev, Miller and Bouwmeester (2013) gave the closed-form multipliers and the information-loss objective used here. The algorithm is therefore applicable to signed tables, preserves the sign of every cell and coincides with RAS when no cell is negative.

iGRAS adds a first stage to this scheme. Classical RAS and GRAS require a complete seed; a missing cell is either set to zero, in which case it remains zero, or filled in by an ad hoc rule. iGRAS estimates the missing cells by TMPinvi from the totals and the observed cells, so that the seed is consistent with the available information before it is balanced.

### Applications

Typical applications are the following:

- **Updating input–output tables and social accounting matrices.** A table for a base year is rebalanced to the row and column totals of a later year (pure GRAS), with the base-year structure serving as the seed. This is the standard use of RAS and GRAS in national accounting.
- **Completing partially observed tables.** Supply and use tables, regional input–output tables and bilateral trade matrices are often observed only in part. iGRAS imputes the unobserved cells from the totals and the observed cells and then balances the complete table.
- **Regionalization and disaggregation.** A national table, or a table at a coarser level of detail, provides the seed for a regional or more detailed table whose totals are known from other sources.
- **Contingency tables.** Two-way frequency tables are adjusted to known marginal distributions (raking, post-stratification), as in survey weighting; this is the IPF case without negative cells.

Pure GRAS is appropriate when a complete and trusted seed is available and only the totals have changed. The imputation stage is appropriate when cells are missing, or when a seed must be constructed from the totals and partial observations alone. In either case, the balanced table reproduces the totals; it is not a substitute for direct observation of the cells, and its quality depends on the quality of the seed.

## Examples

Each example below (and the Quick Start) is self-contained; the output shown was produced by running it with pyigras 1.0.2 and pytmpinvi 5.1.2 on Python 3.12.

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

## User Reference

```python
igras(b_row, b_col, ival=None, *, ibounds=None, bounds=None,
      preestimation=None, postestimation=None, update=False,
      zero_diagonal=False, gras_tolerance=1e-10, gras_iterations=1000,
      impute=True, **options)

gras(seed, b_row, b_col, tolerance=1e-10, iterations=1000, *,
     bounds=None, zero_diagonal=False)
```

### igras()

`b_row`, `b_col` : *array_like*<br>
Row and column totals (ungrouped equality totals with the same grand total).

`ival` : *array_like* or *None*, default = *None*<br>
Prior table of shape (`len(b_row)`, `len(b_col)`) with *np.nan* for missing cells, passed to TMPinvi. With `impute=False` it is the seed and must be complete and finite.

`ibounds`, `bounds` : default = *None*<br>
Cell bounds as in pytmpinvi: one `(low, high)` pair or one pair per cell (row-major, *None* for an open end). `ibounds` may also be a function of the prior and overrides `bounds`. The same bounds are used by GRAS: equal ends fix a cell, and the balanced table must satisfy them.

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
The TMPinvi result and its diagnostics (*None* with `impute=False`).

`IGRASResult.summary(i=None, display=False)`<br>
Text of the TMPinvi summary (block `i` of a reduced model) followed by one GRAS line; printed if `display=True`.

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
| *IGRASInputError*: targets must be vectors / seed dimensions do not match margins / inconsistent grand totals | The totals must be vectors matching the table, and the row and column totals must have the same sum (within the tolerance). |
| *IGRASInputError*: supply one (low, high) pair or one per cell / invalid lower or upper bounds | Malformed bounds or low > high. |
| *IGRASInputError*: use zero_diagonal='exact' for a hard diagonal / standalone zero_diagonal must be False or 'exact' / diagonal bounds must admit zero | `zero_diagonal=True` is a soft TMPinvi prior; GRAS needs *"exact"*, and the diagonal bounds must contain zero. |
| *IGRASInputError*: infeasible signs or empty support | A row or column cannot reach its target with the signs and zeros of the seed (e.g. a positive target with only negative or zero cells). Check the seed or the totals. |
| *IGRASInputError*: balanced table violates bounds | The balanced table breaks a bound that is not fixed; GRAS cannot impose such bounds. Widen them or fix the cells concerned. |
| *IGRASInputError*: require ungrouped equality margins without Z or symmetric / cannot balance a fit with replaced cells | Unsupported first-stage options, or a TMPinvi fit with cells set to `replace_value`. |
| *IGRASInputError*: impute must be True or False / impute=False accepts no solver options, hooks, update or soft zero_diagonal | Options that require the first stage, used without it. |
| *FloatingPointError*: nonfinite GRAS sum / invalid GRAS factor / GRAS lost a free-cell sign | The arithmetic left the range of double precision or a cell lost its sign; usually a table with extreme cell ranges. Rescale the data. |
| *RuntimeError*: GRAS did not converge in N sweeps at tolerance T (error E); allow more sweeps or a looser tolerance | Increase `iterations` (`gras_iterations`) or loosen the tolerance; very small tolerances may be unattainable ([Example 4](#4-convergence-and-the-sweep-limit)). |
| *RuntimeWarning*: GRAS: row/column i misses its target t by g (…); tighten the tolerance if such totals matter | A nonzero total missed by at least its own size, accepted because the cells of that line are large. Tighten the tolerance. |

## Limitations

- **Totals, not accuracy.** A balanced table meets its totals; it is not therefore a better estimate of the true table. The result depends on the seed.
- **Ungrouped equality totals.** The first stage must use ungrouped totals (`i`, `j` = 1) without `Z` or `symmetric`; inequality totals are not supported.
- **Bounds are checked only.** Only fixed cells and an exact zero diagonal are imposed during balancing; other bounds are verified on the result.
- **Zeros cannot become nonzero.** A total that needs a cell that is zero in the seed cannot be met (`infeasible signs or empty support`).
- **Relative tolerance.** Small totals of large cells are met only to the precision of the cells ([Stopping and Precision](#stopping-and-precision)).
- **Slow convergence.** Nearly decomposable tables can need many thousands of sweeps.
- **Dense matrices.** All tables are dense NumPy arrays; the first stage inherits the size limits of pytmpinvi.

## What's New in 1.0.2

Documentation and layout only; numerical results are unchanged.

- This README in the layout of the sibling packages, with a plain-language account of imputation and GRAS, a worked example, a formal statement of the method and runnable examples with their output.
- Docstrings follow the NumPy style and contain doctests.
- Sections on the relation of GRAS to RAS and iterative proportional fitting and on its applications, and Example 8 with the occupational mobility table of Glass (1954).
- Code wrapped at 79–80 columns; comments in US English.

## Citing

If you use iGRAS in your work, please cite the methods:

Temurshoev, U., Miller, R. E., & Bouwmeester, M. C. (2013). A note on the GRAS method. *Economic Systems Research*, *25*(3), 361–367. [https://doi.org/10.1080/09535314.2012.746645](https://doi.org/10.1080/09535314.2012.746645)

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

and the version of the package you used (`igras.__version__`):

pyigras, version 1.0.2: Imputation-Initialized Generalized RAS [Python package]. [https://github.com/econcz/pyigras](https://github.com/econcz/pyigras)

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
  version = {1.0.2},
  url     = {https://github.com/econcz/pyigras}
}
```

## Acknowledgments

The preparation of versions 1.0.0 and 1.0.2 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

## Bibliography

Bacharach, M. (1970). *Biproportional Matrices and Input–Output Change*. Cambridge University Press.

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

Deming, W. E., & Stephan, F. F. (1940). On a least squares adjustment of a sampled frequency table when the expected marginal totals are known. *The Annals of Mathematical Statistics*, *11*(4), 427–444. [https://doi.org/10.1214/aoms/1177731829](https://doi.org/10.1214/aoms/1177731829)

Glass, D. V. (Ed.). (1954). *Social Mobility in Britain*. Routledge & Kegan Paul.

Goodman, L. A. (1979). Simple models for the analysis of association in cross-classifications having ordered categories. *Journal of the American Statistical Association*, *74*(367), 537–552. [https://doi.org/10.1080/01621459.1979.10481650](https://doi.org/10.1080/01621459.1979.10481650)

Junius, T., & Oosterhaven, J. (2003). The solution of updating or regionalizing a matrix with both positive and negative entries. *Economic Systems Research*, *15*(1), 87–96. [https://doi.org/10.1080/0953531032000056954](https://doi.org/10.1080/0953531032000056954)

Mosteller, F. (1968). Association and estimation in contingency tables. *Journal of the American Statistical Association*, *63*(321), 1–28. [https://doi.org/10.1080/01621459.1968.11009219](https://doi.org/10.1080/01621459.1968.11009219)

Stone, R. (1961). *Input–Output and National Accounts*. Organisation for European Economic Co-operation.

Temurshoev, U., Miller, R. E., & Bouwmeester, M. C. (2013). A note on the GRAS method. *Economic Systems Research*, *25*(3), 361–367. [https://doi.org/10.1080/09535314.2012.746645](https://doi.org/10.1080/09535314.2012.746645)

## License

MIT License — see the [LICENSE](https://github.com/econcz/pyigras/blob/main/LICENSE) file.
