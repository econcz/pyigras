# Bayesian estimation and reduced models

`igras_bayes` estimates a balanced table under a specified prior and a model
of reporting errors. It minimizes **posterior expected weighted absolute percentage error (WAPE)**. It also returns
the posterior mean, uncertainty about cells and sums, and the probabilities
of structural change, source error and their joint occurrence.

For a table with many uncertain cells, use the [large-table calculation](#large-tables).
It keeps every margin and subtotal in one joint model. The default method
remains available as a reference on small problems.
For a large, incomplete starting table, [reduced models](#reduced-models)
use the same blocks for completion and GRAS. You can also obtain the
balanced prediction alone.

Import `table_prior`, `source_prior` and `scenario_prior` from `igras`. Use `None` for an omitted input. `scenario_prior` takes a list of tables, `prob` and a Boolean `changed`
vector. Use lists of matrices for `history` and `directions`, and a
dictionary keyed by source name for source-specific parameters.

## Example: two observations from one survey

```python
import numpy as np
from igras import igras_bayes, table_prior, source_prior

fit = igras_bayes([100,100], [100,100], [[60,40],[40,60]],
    sub=[[1,0,0,0],[0,0,0,1]], b_sub=[72,68], se_sub=2,
    source=["survey","survey"],
    prior=table_prior(sd=4, p_change=.10, shift=[[10,-10],[-10,10]], inflation=2),
    reliability=source_prior(p_bad=.05, p_bad_change=.15, rho=.6))
print(fit.x, fit.sources, fit.expected_wape)
```

The margins force both diagonal cells to have the same value. The two
reported values differ by four. This difference is informative about
survey error; their average is informative about the table. The user
has assigned a 10% prior probability to a structural change. In that
regime, the center of the prior moves from 60 to 70 on the diagonal and the cell
standard deviations double. The survey has a 5% chance of unusually large
errors in ordinary years and a 15% chance in years of structural change.

The fitted diagonal is **69.70366** and the other two cells are **30.29634**.
The posterior probabilities are 87.72% for structural change, 15.15% for
large survey errors and 4.19% for both. The last event is included in each
of the first two. Under these assumptions, the estimated table has expected
WAPE **4.684%**, against **4.962%** for the posterior mean. These are risks
under the specified model. An improvement on unseen data remains untested.

In the numeric results outside R:

- `expected_wape` lists the decision first and the posterior mean second.
- `totals` lists rows, columns and subtotals, in that order. The columns
  are estimate, posterior mean, SD and the two limits.
- `sources` lists the number of distinct noisy reports, prior and posterior
  probabilities of a source error, then the four joint probabilities in
  the order ordinary, source error only, change only, both.
- `scenarios` lists the change flag, feasibility, original prior, prior
  conditional on hard constraints and posterior probability. Empty
  results such as sources with no noisy observations are omitted in Stata.

## Choosing the prior

**Candidate tables.** Supply `tables` (for example `[old, new]`), `prob` (relative weights, e.g. 0.6 and 0.4) and `changed` (change flags, false and true). Pass these to `scenario_prior` and supply the result as `prior`. The first candidate has diagonal 60 and the second 70. Suppose there are no noisy reports.

Weights and regime labels follow the order of `tables`. The weights are
normalized. Infeasible tables receive zero probability, and there must be
positive weight on at least one feasible table. In this example the first table has
loss zero if correct and 20% if the second table is correct, giving 8% expected WAPE.
The posterior mean gives 9.6%. With reports, the source likelihood updates
the probabilities of all feasible tables. The estimated table may be a
feasible solution outside the supplied list.

**Continuous prior.** The continuous model starts from a normal prior around a
prediction. Give `mean` as a table to specify the location directly. With
exact current margins the default is the 2.1 GRAS prediction. If any margin
is noisy, the default is the completed older table. This keeps noisy
observations out of the prior and uses them once in the likelihood.

- `sd` is a scalar or a matrix of cell standard deviations in table units.
  Without `sd` the model uses `sqrt(phi * abs(mean))` when the historical
  2.1 estimate of `phi` is positive. Otherwise it uses an illustrative
  10% of the absolute prediction. Give a positive
  SD for every free cell. Set equal lower and upper bounds to fix a cell.
- `p_change` (default 0.02) is the probability of one structural change
  affecting the table. `shift` (default 0) adds to the center and `inflation`
  (default 10) multiplies the SD in that regime. Each inflation factor
  must be at least 1. Either argument can be a scalar or a matrix. Set zero shifts and unit multipliers outside the affected area.
  Each regime is conditioned separately on the exact restrictions and
  bounds; `p_change` describes the mixture *after* that conditioning.
- In place of `sd`, specify one to four directions. For two matrices,
  use `directions=[D1, D2]` with two NumPy arrays. Each matrix describes the change caused by one independent
  standard normal shock. For example, `D1 = (new - old)/5` changes the
  diagonal by two and the off-diagonal by minus two per unit of shock,
  keeping all margins fixed. The prior can express only the movements
  spanned by the directions and the stated regime shift. A direction active
  in four cells of a 44 by 44 table leaves every other cell fixed.

## Observations and sources

`ival` is an older table. Use the program's numeric missing value (`NA` in
R, `NaN` in Python, Julia or MATLAB/Octave, `.` in Stata). Supply `a_row` and
`a_col` together for the older totals, and `history` as in 2.1. Older
totals are necessary when `ival` is incomplete and current margins are noisy.
The sign pattern and structural zeros come from the 2.1 prediction. Its sign
limits apply even with a custom prior. `bounds` is a lower/upper pair or
one pair per cell in row order, with a missing value for an open side. To fix
the diagonal at zero, set `zero_diagonal = "exact"` in R, Python or Julia,
`o.zero_diagonal = 1` in MATLAB/Octave, or `zerodiagonal(1)` in Stata.

`b_row`, `b_col` and `b_sub` have standard errors `se_row`, `se_col` and
`se_sub`. An omitted or zero SE makes the corresponding figure **exact**.
A positive SE makes it an observation. Each row of `sub` selects a nonempty
set of cells with zeros and ones. Cells run across the first row, then the
second, and so on. The SE arguments accept one value or a vector.

Use `source` for the origin of each subtotal, or for all figures in the
order rows, columns, subtotals. The default assigns distinct sources.
Within one source, identical masks, amounts and SEs count once. To distinguish
different readings that happen to agree, supply separate `report_id` labels.
One repeated ID within a source requires consistent copies. In R,
`totals$counted_as` gives the label of the observation used for each line.
The other implementations return the index in `counted_as` (zero-based
in Python, one-based elsewhere).

Each source has one common error flag. Given the table and regime, flags of
different sources are independent. If the flag is off, observations have
normal errors with the stated SEs. If on, all SEs for that source are
multiplied by `bad_scale` (default 10). This factor must exceed 1.
Both distributions have zero mean:
this models elevated dispersion, without estimating a directional bias.
`p_bad` (default 0.02) and `p_bad_change` (default `p_bad`) are the prior
flag probabilities conditional on the regime. These parameters and `rho`
can be scalar or named by every source with noisy observations.

Within one source, `rho` is the pairwise correlation of the errors. For a
different structure, use `correlation={"survey": R}`
and leave `rho` at zero for that source. `R` must be positive definite, with one row and column
per distinct noisy observation in input order. Exact copies need one
observation. Source identities and correlations are supplied by the user.
One discrepancy alone cannot establish its cause.

## What is minimized

For a possible true table `T`, let `G(T) = sum(abs(T))`. The action `X`
minimizes

```
100 * E[sum(abs(X - T)) / G(T) | observations]
```

over all tables satisfying the exact restrictions, signs and bounds.
For a finite posterior with probabilities `p[s]`, each absolute deviation
therefore has weight `p[s] / G(T[s])`. The denominator belongs inside the
expectation. Signed tables with equal margins can have different gross
amounts. The posterior mean, source probabilities and credible intervals
use ordinary posterior probabilities throughout.

For a finite set of scenarios or integration nodes, a table of weighted
medians solves the joint problem if it balances. Otherwise a linear
program enforces the restrictions simultaneously.
Among equivalent minima, the tie rule selects the table nearest to the
posterior mean in squared Euclidean distance. R and Python use external
optimization libraries. Julia, MATLAB/Octave and Mata include an active-set
solver that projects search directions using QR. The final choice must
remain feasible and attain the minimum loss to numerical tolerance.

## Reading the result and checking accuracy

- `x` is the WAPE decision; `mean`, `sd`, `lower` and `upper` summarize
  marginal posterior distributions. `level` defaults to 0.95. Interval
  endpoints taken together need not form a balanced table.
- `expected_wape` gives percentage losses for `x` and `mean`. `totals`
  gives estimates and posterior summaries. In R it includes the reported
  figures and their standard errors as well.
  `x_seed` and `prediction` show the two stages inherited from 2.1.
- `prior_change` and `p_change` give the probability of change before and
  after the noisy observations. For each source, `ordinary`, `bad_only`,
  `change_only` and `both` are mutually exclusive and sum to one.
- In R and Python, `diagnostics` contains the approximation flag and the
  count of copies. In Julia and MATLAB/Octave, read `approximate` and
  `copies` directly. Stata returns `r(approximate)` and `r(copies)`.
- `keep` retains the finite tables or integration nodes, probabilities,
  change indicators and conditional source error probabilities in `support`.
  Stata uses `keep(1)` and returns separate matrices `r(support)`,
  `r(probability)`, `r(regime)` and, when applicable, `r(errors)`.
  For a continuous prior, retained nodes can approximate the distribution
  even when the main result uses a direct formula.

Finite scenarios use explicit probabilities. With a single shared free
direction and fixed gross amount, truncated normal formulas and a scalar
median calculation give the result directly. With a variable gross amount,
adaptive integration computes the WAPE weights and losses within 12 standard
deviations per component. Extreme truncation, different lines and higher
dimensions use deterministic Gauss–Legendre integration in normal probability
coordinates. These numerical approximations are marked. Compare results at
several `order` values, particularly for narrow bounds or separated modes.
The default orders for one through four free dimensions are 121, 25, 11 and 7.
In multiple dimensions the programs choose axes from the prior, observations
and bounds. When the data leave equivalent choices of axes, the calculation
averages over the tied grids. This prevents a choice based on cell order
alone from moving the credible limits in the symmetric test cases.

The default continuous calculation allows **up to four free directions** after exact
constraints, ten uncertain source flags and 64 tied grids per regime. The
quadrature budget allows up to 250,000 nodes, with at most 3,000,000 entries
across cells and sources combined. Projected bounds, memory and the host
program's matrix limits can impose tighter restrictions.

## Reduced models

Use `reduced` to choose the block size for completing the older table and
balancing it to the new margins. Use `scalable` to choose how to calculate
the posterior. The two options serve different purposes and can be combined.

The two integers in `reduced` include the margin strips, as in TMPinvi.
For example, `(32, 39)` allows up to 31 rows and 38 columns of cells per
block. Both integers must be at least three. Short final blocks are valid.
All cells of a row share one row equation, and likewise for columns.

In Python, import `igras_reduced` from `igras` and pass `reduced=(4,5)`.
In Julia use `igras_reduced(; b_row, b_col, ival, a_row, a_col, reduced=(4,5))`.
In MATLAB and Octave set `o.reduced = [4 5]` and call `igras_reduced(o)`.
In Stata, define `matrix blocks = (4,5)` and use
`igras_reduced, ival(old) brow(r) bcol(c) arow(ar) acol(ac) reduced(blocks)`.
The same size argument works with `igras_bayes` in each language.
For a point prediction, supply the matrix of older cells, the current
row and column totals and the block size. The older totals are optional
as a pair. With missing cells and no older totals, completion uses the
current totals. An exact zero diagonal can be imposed in both interfaces.

`igras_reduced` returns `x_seed` (the completed table), `x` (the balanced
prediction) and `reduction`. It makes no posterior calculation. In
`igras_bayes` the balanced prediction is `prediction`; `x` is the final
decision. The eight entries of `reduction` in either interface are:

1. requested row and column sizes, including margins;
2. numbers of row and column blocks;
3. scaled normal-equation residual and scaled GRAS margin error;
4. largest relative changes in `x_seed` and the prediction on shifting
   the block boundaries, each relative to the larger maximum absolute cell.

### Calculation and safeguards

With missing cells, the first stage solves the unweighted CLSP-PI
least-squares equations. The observations consist of the available
cells and the two sets of totals. Known cells can move if these
observations conflict. An exact zero diagonal is fixed. With complete
data, the older table is used directly. In the Bayesian interface,
supplying history retains the historical completion and variance
estimate of 2.1. Supply the older totals if the table is incomplete.
If any current margin is noisy, the posterior uses the completed older
table as its starting point. The current margins enter the posterior once.

For CLSP-PI the blocks contribute to whole-table residuals. Conjugate
gradients for least squares start from the observed values with zero
in the missing cells. This start lies in the row space of the observation
matrix, giving the minimum-norm solution in exact arithmetic. Neither
the dense cell selectors nor the pseudoinverse is stored. GRAS then uses
the same blocks to accumulate the positive and negative sums for one
multiplier per row and per column. All blocks participate in every sweep.
The targets are the whole-table equations; results can differ from
fitting separate local problems with a particular allocation of margins.

Completion and GRAS check their respective residuals after every sweep
with a scaled tolerance of `2e-14` and limits of 4,000 and 1,000 updates.
GRAS also checks the signs. The calculation runs a second time with
shorter initial blocks. A relative discrepancy above `1e-9` stops the
fit. The shifted layout checks sensitivity to one change of partition.
These stages retain several arrays the size of the table.
The point interface avoids the joint Bayesian design entirely. With
`igras_bayes`, uncertainty and overlapping subtotals are still calculated
jointly and the [posterior size limits](#size-limits) still apply.

### Size and accuracy of the prediction

The largest shared prediction check used 256 × 257 cells, including
21,931 missing observations. With `reduced = (32, 39)` there were nine
row blocks and seven column blocks. The last blocks held eight rows and
29 columns. Across all six programs, the largest absolute discrepancies
from the known answers were below `1.92e-13` in the completed table and
`2.92e-13` in the balanced prediction. Moving the block boundaries changed
either table by at most `1.06e-14` relative to the largest absolute cell.
The R call took 0.204 seconds, including the second layout.

This size is feasible for the point prediction. The joint Bayesian
design for the same table would have 513 × 65,792 entries before adding
any subtotals. The size check rejects that request. The shared tests
combine `reduced` and `scalable` on 44 × 44 tables, including overlapping
reports and uncertain totals. Where a whole-table comparison was available,
the largest scaled difference in the posterior comparisons was `7.56e-15`.

## Large tables

Use the continuous prior with a cell SD or a matrix of SDs. The same
historical SD defaults apply if `sd` is omitted. Leave `directions` and
`order` unspecified and `keep` off. The switch is `scalable = TRUE` in R,
`scalable=True` in Python, `scalable=true` in Julia, `o.scalable = true`
in MATLAB/Octave, and `scalable(1)` in Stata.

### Reduction and approximation

1. Complete missing historical cells and compute the prediction using the
   native 2.1 implementation. Remove fixed cells, dependent equations and
   cells determined by exact equations. A point or one free direction uses
   the direct small-model calculation, including its treatment of bounds.
2. With two or more free directions, solve the Gaussian conditioning
   equations in the space of the independent restrictions and distinct noisy
   reports. The calculation uses a diagonal covariance minus a correction of
   low rank. It never forms a covariance matrix with one row and column per
   cell. A subtotal that spans several parts of the table enters the
   likelihood once. A noisy observation of a known sum can inform source
   reliability even though the sum has zero posterior SD.
3. Use expectation propagation to represent cell bounds. The algorithm
   matches the first two moments of each truncated marginal by iterating
   Gaussian factors. It accounts for the bounds in each regime before and
   after the noisy observations. It enumerates the source flags exactly,
   using the approximate likelihood for each combination. Cell intervals
   come from mixtures of truncated normals; intervals for uncertain sums
   use mixtures of normals.
4. Choose a table by a constrained Newton iteration on expected absolute
   deviations. For each regime and set of flags, the WAPE weight uses the
   reciprocal of that state's posterior expected gross amount. This is
   exact for a fixed denominator, for example positive cells with exact
   margins. It adds an approximation when the gross amount varies. The
   estimate must satisfy the hard restrictions and have estimated loss no
   greater than the posterior mean, up to numerical tolerance.

Steps 2–4 set `approximate` even if bounds have negligible effect.
Convergence of the numerical iterations does not give a statistical error
bound. The programs stop on severe truncation, an unresolved narrow bound,
or a failure of the moment or decision iterations to converge. Use the
default calculation on a small problem to examine sensitivity.

### Size limits

Let `N` count table cells and `P` count all input row totals, column
totals and subtotals. The dense design uses `P × N` entries, and the
conditioning system is at most `P × P`. With `scalable` or `reduced`,
`igras_bayes` checks `P * max(P, N) <= 32,000,000` before constructing
the design. Several matrices of these sizes may coexist, so available
memory can impose a smaller limit. `igras_reduced` needs no such design.

Each regime allows at most ten uncertain source flags. With `k` uncertain
flags there are `2^k` combinations. For the multivariate approximation,
the number of combinations summed over active regimes times `max(P, N)`
must not exceed 3,000,000. A source with a known flag probability of zero
or one does not double the work. For a survey that reports many figures,
specify the actual source identities and error correlations. The default
assumption of distinct sources can exhaust the flag limit. Keep genuinely
independent sources separate.

## Numerical checks

The development checks covered 287 shared inputs: 236 fits and 51 expected rejections. The six programs agreed to rounding across 6,958,260 numerical comparisons. These checks address calculation and consistency. Predictive accuracy on new data depends on the supplied priors, the reports and the relevance of the earlier tables.

## Monte Carlo comparison of iGRAS 1.0 to 2.3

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

GLS gave the lowest mean WAPE in cases 1 to 4 and 7. The bounded method gave the lowest mean in cases 5 and 6, where the errors in the subtotals were larger than stated. The nominal 95% intervals of the dynamic method covered 11.4% to 13.7% of the nonzero true values. They describe uncertainty among the candidate tables with the working totals held fixed.

The results concern these simulated tables. The design does not test changes in the signs of cells, overlapping reports or errors shared by several sources.
