# Dynamic iGRAS

`igras_dynamic` estimates a table from a finite set of possible balanced
tables. It uses earlier tables to learn how much to pool changes across
related cells, updates the probabilities with current reports and chooses a
balanced estimate by minimizing posterior expected weighted absolute percentage error (WAPE). It can also rank
measurements by the expected reduction in WAPE per unit of cost.

The [Bayesian estimator](BAYES.md) remains available alongside this entry
point. Use `igras_bayes` for its continuous priors, uncertain margins, bounds,
custom source correlations and large-table approximation. `igras_reduced`
still supplies completion and GRAS prediction. The new dynamic entry point
uses **complete historical tables and exact current margins**. Its support
can include openings, closures and sign changes in selected cells.

## Worked example

```python
from igras import igras_dynamic
s = [100,100]
fit = igras_dynamic([[60,40],[40,60]], s, s,
    tables=[[60,40,40,60],[70,30,30,70]], prob=[.6,.4],
    query=[[1,0,0,0],[0,1,0,1],[0,1,1,0]], cost=[1,1,2])
print(fit.acquisition)
```

The two diagonal entries are both 60 in the estimate and 64 in the posterior
mean. The respective risks are 8% and 9.6%. If the estimate is `old` and the
truth is `new`, the absolute errors sum to 40 on a total of 200. This happens
with probability 0.4, giving `100 × 0.4 × 40 / 200 = 8`.

| Proposed measurement | Outcomes | Remaining WAPE (%) | Gain (pp) | Gain per cost | Rank |
|---|---:|---:|---:|---:|---:|
| First cell | 2 | 0 | 8 | 8 | 1 |
| Second column total | 1 | 8 | 0 | 0 | 3 |
| Both off-diagonal cells together | 2 | 0 | 8 | 4 | 2 |

Every **row** of `tables`,
`history`, `sub` or `query` contains one table or mask, with cells in row
order. In contrast, `ival`, `mutable` and `groups` have the shape of the
table. Pass labels as positive integers and masks as numeric zeros and ones.

## Model, inputs and outputs

### Historical forecast and empirical Bayes

`ival` is the latest complete table. `history` holds strictly earlier tables
from oldest to newest, in comparable units at equally spaced dates. Use one
consistent set of row and column definitions. With no history the historical
step leaves the candidate probabilities alone.

For cell \(i\) in group \(g\), model its one-period increment as
\(D_{it} = u_g + v_i + e_{it}\). The independent, zero-mean normal effects
have standard deviations \(\kappa,\tau,\sigma\), respectively.
`groups` assigns cells to groups, defaulting to a single group. The
likelihood of an increment \(j\) periods back has power
\(w_j=\mathrm{discount}^j\), with the latest at \(j=0\) and
`discount` in (0,1], default 0.9. Put \(a=\sum w_j\), let \(d_i\) be
the weighted average increment and write \(\bar d_g\) for the mean of
the \(d_i\) in a group of size \(m_g\).

Use `innovation` (>0), `individual` (≥0) and `pooled` (≥0) to set the
three standard deviations \(\sigma,\tau,\kappa\) in cell units. Missing
parameters are estimated by moments:

1. Pool the weighted within-cell sums of squares over the \(N\) cells.
   Divide by \(N(a-\sum w_j^2/a)\) to estimate \(\sigma^2\). With fewer
   than two increments or negligible variation, use 10% of the mean
   absolute value of `ival` as the standard deviation.
2. Set \(e=\sigma^2/a\). Estimate \(\tau^2\) by the within-group sum of
   squared deviations of \(d_i\) divided by \(N-G\), less \(e\), where
   \(G\) counts the groups. When all groups are singletons the within
   component is zero.
3. Set \(r=e+\tau^2\). Estimate \(\kappa^2\) by the mean of
   \(\bar d_g^2-r/m_g\) over groups. Clip negative variance estimates to zero.

The returned `drift` is
\(\alpha d_i+(1-\alpha)\beta_g\bar d_g\), with
\(\alpha=\tau^2/r\), \(\beta_g=m_g\kappa^2/(r+m_g\kappa^2)\).
With no increments both weights are zero. `hyper` contains
\((\sigma,\tau,\kappa,a,\alpha)\). The predictive covariance within a group is

\[
 [\sigma^2+(1-\alpha)\tau^2]I+
 (1-\alpha)^2(1-\beta_g)\kappa^2\,\mathbf1\mathbf1^\top .
\]

`forecast_sd` is the square root of its diagonal. The shared component
enters the predictive density of each **whole candidate table**. These
are plug-in estimates: uncertainty in the fitted hyperparameters is omitted.

### Balanced candidates and local structural changes

* `b_row` and `b_col` are exact current margins. Every candidate must
  have these margins and a positive sum of absolute cell amounts.
* Supply `tables` to define alternatives directly. Otherwise the program
  uses the latest table, the latest table plus `drift`, and the latest
  table plus its most recent increment as seeds. Each seed retains zeros
  and signs and at least 5% of each nonzero cell's original magnitude.
  The shared 2.2 reduced GRAS routine balances each seed. `reduced`
  defaults to `(33,33)` including margins. Coincident forecasts are
  retained just once, in the order above.
* For automatic candidates only, each row of `moves` specifies
  `(r1,r2,c1,c2,delta)`, using **one-based** distinct rows and columns.
  Add `delta` to `(r1,c1)` and `(r2,c2)` and subtract it from the other
  two corners. Each move creates a separate alternative from the first
  balanced table. To combine several changes, supply complete tables.
* `mutable` defaults to all zeros. A one authorizes entry, exit or a
  sign reversal in that cell. Otherwise the sign of the candidate must
  match `ival`, including zero. The final decision respects weak sign
  constraints and structural zeros for unmarked cells. `opened`, `closed`
  and `flipped` give posterior event probabilities per cell relative to
  `ival`. No structural event outside the proposed alternatives is inferred.

### Prior, reports and posterior

`prob` contains nonnegative relative weights, one per final candidate
in `candidates`, including moves. The default assigns equal mass. For
automatic generation, check the candidate order before specifying weights.
Exact reports exclude incompatible candidates. At least one feasible
candidate needs positive prior weight.

`weights` contains four columns:

1. `base`: normalized feasible weights \(p\).
2. `history`: multiply \(p\) by the predictive normal densities centered
   on `ival` plus `drift`, then normalize to obtain \(h\).
3. `prior`: \((1-z)[(1-r)h+rp]+zu\). Here `robust` \(r\) (default .05)
   protects against a misleading trend. `reserve` \(z\) (default 0)
   protects against excessive concentration in the supplied prior by
   mixing in uniform weights \(u\) over eligible candidates. Both lie in
   [0,1]. An explicit zero remains zero.
4. `posterior`: update the prior by the source likelihoods below.

`sub` selects nonempty sums with binary masks. `b_sub` is the vector
of reports. `se_sub` gives one nonnegative standard error or one per
report. A zero or omitted standard error means an exact sum. `source`
labels the reports; by default every report is independent. Repeated
identical masks, values and standard errors within a source count once.

A noisy source is in its ordinary state with probability `1-p_bad`.
Otherwise all its standard deviations are multiplied by `bad_scale`.
The dynamic model allows any factor greater than or equal to 1.
Within either state the errors have a joint normal distribution and
correlation `rho` between distinct readings. Sources are conditionally
independent. Default settings are `p_bad=.02`, `bad_scale=10` and `rho=0`.
Scalar settings apply to all sources; vectors follow first appearance
among **noisy** reports. The correlation matrix must be positive definite.
`sources` lists source label, count of distinct noisy readings, prior
and posterior probabilities of the inflated-error state.

### Decision and measurement value

For feasible actions \(x\), scenario tables \(T_s\) and posterior weights
\(p_s\), minimize

\[
 100\sum_s p_s\,\frac{\sum_i|x_i-T_{si}|}{\sum_i |T_{si}|}.
\]

`x` is the minimizing balanced table, with ties resolved in favor of the
closest optimum to the posterior mean. It can differ from every candidate.
`expected_wape` gives the risks of `x` and `mean` in percent. `sd`, `lower`
and `upper` summarize each cell's posterior, with equal tails at `level`
(default .95). The marginal limits need not balance.

`query` optionally specifies proposed measurements as binary masks.
`resolution=0` distinguishes exact sums up to numerical tolerance.
A positive resolution rounds the sum to a multiple of that width,
with half steps rounded upward. With probability `mistake` (default 0)
the signal is replaced by a uniformly drawn outcome, which may coincide
with the correct one. `cost` defaults to 1 and must be positive. These
three settings accept a scalar or one value per query.

For each query separately, the program enumerates its signals, updates
the weights for each, solves the balanced decision again with the same
hard constraints, and averages the resulting risks. `acquisition` reports
outcome count, remaining expected WAPE, gain in percentage points, gain
per cost and descending rank by gain per cost. This ranks **one next
measurement**. The signals carry information and do not impose new hard
equations on the action. The ranking depends on the alternatives, their
probabilities and the stated measurement model.

## Scope and reproducibility

The dynamic calculation assumes finite, comparable complete historical
tables and a nonzero baseline. It allows up to 3 million candidate-cell
entries and 32 million entries in the margin and report design. Memory,
solver and host matrix limits can bind earlier. All probabilities and
risks are conditional on the specified model; predictive gains on
unseen tables have not been established.

The six programs were checked on 285 shared cases, including 27 expected rejections. The 1,872,060 pairwise numerical comparisons agreed to rounding.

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
