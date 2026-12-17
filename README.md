# popdgp

The population data-generating process, as a referee: an eval-only harness
that scores any candidate synthetic population against the surveys that
observe it.

One latent population produces individuals; each survey is a *view* of it — a
variable subset, a sampling design, a measurement idiom — and a survey's
holdout is a weighted sample from that view. popdgp projects a candidate
weighted file through each view and scores it against that view's holdout in
the view's own variable space, with up to four blocks per view:

- **weighted energy distance** — a joint score whose population version is
  strictly proper when the scale is fixed. Each column is scaled by the
  holdout's weighted SD, and a column that is constant in the holdout is left
  unscaled, so on a holdout small enough to miss a column's rare extreme
  values, a candidate hedged toward modal households can score better in
  expectation;
- **weighted PRDC coverage** — support geometry; for a candidate no larger
  than the size cap (2,048 points by default) it is invariant to any
  reweighting of the candidate, so there it is the calibration-blind block
  (a larger candidate is first resampled in proportion to its weights, so a
  reweighting can change its coverage);
- **weighted classifier two-sample AUC** — the omnibus distinguishability
  check (about 0.5 when this classifier finds nothing that separates the two
  files);
- **a tail block computed without subsampling**, on the columns a view
  declares as imputed (per-variable weighted W1/sd between the 0.05th and
  99.95th percentiles, and q90/q99 ratios) — added after a file whose imputed
  99th percentile was about twice the holdout's tied the same model's weighted
  fit on the other three blocks. One of those three, the classifier, uses
  every row, so the size cap is not the whole explanation.

Sampling-noise **floors** (a survey's own complementary split, 80/20 by
default, scored as a candidate) anchor every axis. Generator-agnostic. The
evaluation is valid only if the holdout rows were used nowhere upstream of the
candidates being scored, in fitting or in calibration. The package cannot
check that.

## Lineage and status

Successor to the original `CosilicoAI/popdgp` (which also tried to *build*
the generator; this package deliberately does not — Microcosm and anyone
else's generators are contestants, popdgp is the referee). First application
and reference implementation:
[imputation-paper](https://github.com/PolicyEngine/imputation-paper)
(`experiments/views.py`, `experiments/metrics.py`), from which the package is
being extracted — see the issues. Targets: PyPI, a JOSS software note, and a
methods paper (Survey Methodology / JOS) formalizing the framework with a
designed metric-blind-spot simulation study and a multi-view instantiation.
