# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).


## [2.3.0] – 2026-12-29

`igras_dynamic` learns from earlier tables, pools changes across related cells and allows individual links to appear, disappear or change sign. It ranks proposed measurements by the expected reduction in WAPE per unit of cost. It requires complete past tables and exact current margins. The original `igras` interface and defaults are unchanged.

The Monte Carlo comparison covers versions 1.0 through 2.3 on the original 10,240 draws. The calculations retain small prior weights, avoid cancellation in forecast variances and resolve ties on the set of feasible tables.

The 233 shared certification calls are now in `reconciliation.csv`, `corrections.csv` and `doubt.csv`.

OpenAI ChatGPT assisted with implementation, tests and documentation.

## [2.2.0] – 2026-12-29

`igras_bayes` chooses a balanced table by minimizing posterior expected WAPE. It allows for structural change and correlated reporting errors. Use `scalable` for large posterior calculations. `igras_reduced` completes and balances a table in blocks without computing a posterior. The original `igras` interface and defaults are unchanged.

OpenAI ChatGPT assisted with implementation, tests and documentation.

## [2.1.0] – 2026-12-28

Version 2.1.0 adds two options for subtotals that may be wrong, and a note that names a subtotal that does not fit. The defaults are unchanged. Apart from the corrections below, calls without the new options return the same tables and standard errors as version 2.0.2. Some intervals are shorter because they now end at zero or at a bound.

### Added

- `doubt`: standard errors that also cover the doubt whether a subtotal or the updated table is wrong where the two are far apart. The table does not change. `subtotals` gets the probabilities `p_report` and `p_table`, and a note names the subtotals for which they add up to more than 50%. The option is off by default.
- `reports="bounded"`: the pull of a subtotal that is more precise than the updated table is limited more strictly than with `reports="huber"`.
- A note if the subtotals contradict the updated table more than all standard errors allow. It names the subtotal with the largest distance in standard errors, given all others.
- Documentation: the method of `doubt`, how to get standard errors from past revisions, and what the standard errors mean if the new table is several years away.
- Tests: 108 more calls with saved results, and results calculated by hand.

### Changed

- The interval of a cell no longer crosses zero or a bound, because the sign of the cell is known. The standard errors are the same.

### Fixed

- Subtotals with very small standard errors that contradict each other, directly or through exact totals. Their large forces hold each other, but the rounding of these numbers moved the table, or the call stopped because the weights did not settle.
- With `reports="huber"` a subtotal in a wrong unit could give a misleading message about the exact totals. If the distance or the standard error is too large for the calculation, the message now names the subtotal. The absolute value of a reported subtotal cannot exceed `1e200`.
- When one exact subtotal was the sum of two others, rounding could erase the smaller one and make the program reject a valid table. Exact subtotals now have zero standard errors. A very precise report that contradicts an exact subtotal could also interrupt the calculation of the note.
- The confidence level is checked also in calls of version 1.0.

## [2.0.2] – 2026-12-27

Version 2.0.2 corrects errors that further tests of version 2.0.0 have found. The method and the arguments are the same, and calls that version 2.0.0 solved correctly return the same results up to rounding. There is no version 2.0.1.

### Fixed

- Very small numbers beside very large ones. Known cells, uncertain totals and totals of earlier tables below about `1e-12` times the largest one were set to zero, or the call stopped with an error. Every number is now judged by the size of its own cell, row or column. For known cells this also concerns calls without the new arguments.
- Subtotals and totals with very small standard errors. If they depended on each other, their weights could be wrong, or the call stopped with a message about a contradiction although there was a solution. The same happened if a bound lay beside a very precise subtotal. Step 4 is now calculated from the single errors and not from their covariance matrix, which keeps errors apart that differ by many orders of size.
- Bounds that contradict exact totals by less than about one millionth of the cell. The cell was moved to the bound, and the total was missed without a message. Now the call stops, unless the difference is only rounding.
- An older table without known cells. The size of the update errors (`phi`) was set to its lower limit, so that uncertain subtotals had hardly any weight. It now comes from the latest update between two earlier tables. If there is none, calls that need it stop with a message.
- Missing cells of the older table. In rare cases the search for them stopped with an error although there was a solution, or it needed hundreds of steps. A new algorithm solves these cases.
- Rounded totals of the older table (`a_row`, `a_col`). If the missing cells form separate groups, a small rounding difference within a group stopped the call with a message about a changed sign. The difference is now spread over the group. As before, `a_row` and `a_col` must have the same sum.
- Several totals with very large standard errors (unknown totals): their estimates lost digits.
- A cell that fills its row and its column almost alone no longer counts for the variance law (`a`, `b`): its update error is only rounding noise.
- Standard errors of tables whose totals differ by many orders of size: shares of a total below `1e-10` were cut off.
- A `level` next to 1 gave infinite intervals.
- A matrix in place of a vector of totals, empty totals, and standard errors that are neither 0 nor between `1e-100` and `1e100` give a clear message.
- A wrong value of `update` together with a new argument is an error.
- Complex numbers and numbers written as text were accepted. Both are errors now.

### Added

- Documentation: all rules of the method in detail, among them those that were missing: which totals count for their growth (only those that are positive in both years), how the variance law is fitted, and the smallest size of a cell.
- Tests: 97 more calls with saved results, the balancing alone, and unusual inputs.

## [2.0.0] – 2026-12-26

The totals may now be uncertain. `igras()` takes the standard errors of the row and column totals, known sums of some cells (subtotals) and earlier tables, reconciles them, and returns standard errors and intervals. Calls without the new arguments run the code of version 1.0 and return the same tables up to rounding.

### Added

- `se_row`, `se_col`: standard errors of the new totals. Totals that contain errors and disagree are reconciled before the table is balanced.
- `b_sub`, `se_sub`, `sub`: subtotals, exact or with standard errors. With `reports="huber"` (default) a subtotal that is far from all other information loses weight; `reports="gls"` takes the stated standard errors literally.
- `history`: earlier complete tables. They show how much such tables change in one step and give the standard errors of the results.
- `a_row`, `a_col`: totals of the older table. Together with `history` they complete its missing cells by weighted least squares.
- `conflict="rescale"`: exact totals that disagree are moved to their mean. The default stops with an error, as before.
- `level`: level of the intervals.
- Results `se`, `lower`, `upper` and `reconcile`: standard errors and intervals of the cells, the given and the estimated totals and subtotals, the final weights of the subtotals, what was learned from the earlier tables, and notes. `print(f.reconcile)` and `f.summary()` show them.
- Documentation: a chapter on the method with all formulas, a worked example and a Monte Carlo comparison with other methods.

### Changed

- With the new arguments, bounds are imposed on the final table. Without them they are checked after balancing, as before.
- Values of the first stage of at most `1e-12` times its largest cell are rounding noise and are now set to zero, also in calls without the new arguments. Before, their sign could decide whether a call was solved or stopped with an error.

## [1.0.2] – 2026-12-15

### Changed

- Documentation: the README follows the layout of the sibling packages, with a plain-language account of imputation and GRAS, a worked example, runnable examples with their output, a user reference, a table of messages and the limitations. Docstrings follow the NumPy style and include doctested examples.
- Layout: code lines are wrapped at 79 columns; comments use US English.
- The PyPI workflow publishes through a trusted publisher in the `pypi` environment.
- Numerical results are unchanged: the same inputs return the same tables, diagnostics and messages as in 1.0.0.

## [1.0.0] – 2026-12-15

### Added

- `igras()`: Imputation-Initialized Generalized RAS. One ordinary `tmpinvi()` fit (pytmpinvi 5.1.2 or later) of the complete table, followed by one native generalized RAS balancing of the fitted table to the row and column totals (Temurshoev, Miller and Bouwmeester, 2013). The diagnostics of the first stage are kept unchanged; `update=True` restores the observed cells in `data` only.
- `impute=False` in `igras` skips the first stage and balances a complete table directly (pure GRAS).
- `gras()`: standalone signed balancing of a complete table, with optional bounds, fixed cells and an exact zero diagonal.
- Stopping is tested at zero and after every completed sweep on the unrounded gaps: each absolute row and column gap must not exceed `tolerance` times the largest of 1, the absolute target and the largest absolute free cell of that row or column, so the tolerance is relative to the size of the cells. A small net total of large cells can be missed; a warning is issued when a nonzero target is missed by at least its own size. The default tolerance is 1e-10 and the default limit is 1000 sweeps. Structural zeros, the signs of free cells, fixed cells and final bounds are enforced; invalid inputs, impossible support, numeric failure and exhausted sweeps are reported as errors, never as a returned table.
- Rounding safeguards of the balancer: one scaled geometric mean for two opposite cells at zero net, the reciprocal multiplier for negative targets, scaled sums and ratios near the limits of double precision, and an exact resolution of successive singleton rows and columns that is accepted only if all signs and both sets of margins match exactly.
