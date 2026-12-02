# Stage 9 — CLI and reports

**Status:** done — 11 acceptance tests in `tests/test_report.py`, full suite
171 passed.
**Depends on:** Stages 1–8 (the pipeline, the gate, the ledger, the holdout,
the portfolio arithmetic, the monitor).
**Unblocks:** Stage 10 (the autoresearch loop reuses `run_experiment` and the
ledger), Stage 11 (the report is what "no investment advice, every command
works" is checked against).

## Build checklist

- [x] `report/experiment.py` — `ExperimentConfig` (validated, YAML-loadable,
      refuses unknown keys), `run_experiment`, `run_directory`, `load_run`,
      `stored_ic`, `feature_panels`.
- [x] `report/text.py` — `report_lines`, `capacity_lines`: verdict first, then
      every section the stage document names.
- [x] `cli.py` — `run`, `scan-horizon`, `promote`, `capacity`, `monitor`,
      `holdout`, plus the existing `synth`, `audit` (now also accepting a run
      id), `stages`, `version`.
- [x] `configs/run_lab.yaml` — the declaration a run can be replayed from.

## Acceptance tests

| Requirement | Test | Status |
|---|---|---|
| Run writes `run.json`, `trials.jsonl` and a verdict-first report with every section; re-render matches | `test_run_writes_a_verdict_first_report_and_record` | passing |
| A YAML declaration is honoured and its seed drives the panel | `test_run_reads_a_declared_yaml_configuration` | passing |
| An invalid declaration exits 2 | `test_run_refuses_an_invalid_declaration` | passing |
| `audit <run_id>` re-prints the stored verdict first | `test_audit_reprints_a_stored_run_verdict_first` | passing |
| `promote` prints the gate and its noise bar | `test_promote_prints_the_gate_and_its_noise_bar` | passing |
| `capacity` prints buckets and the parametric landmarks | `test_capacity_prints_buckets_and_the_parametric_landmarks` | passing |
| `monitor` prints the rolling IC and the triage probes | `test_monitor_reads_the_stored_ic_and_lists_triage` | passing |
| `monitor --model gbm` reads the other model | `test_monitor_can_read_the_other_model` | passing |
| `holdout --open` opens once, records the reason, refuses the second look | `test_holdout_opens_once_and_records_the_reason` | passing |
| `scan-horizon` reports a peak and a recommendation | `test_scan_horizon_reports_a_peak_and_a_recommendation` | passing |
| A missing run exits 1 with a message | `test_unknown_run_fails_with_a_message` | passing |

## Numbers the demo run produced

50 names x 320 dates, one sector, no restrictions, seed 7, horizon 5, four
20-date purged folds.

| Quantity | Value |
|---|---|
| Out-of-sample dates / n_eff | 75 / 15.0 |
| Null SE / row-split inflation | 0.1155 / 7.1x |
| Ridge IC / IC IR / spread / turnover | 0.1612 / 0.93 / 133.38 bp / 0.238 |
| GBM IC / IC IR / spread / turnover | 0.1278 / 0.68 / 103.11 bp / 0.330 |
| Gate | keep ridge, delta -0.0334 = -1.83 SE, 1/4 sub-periods |
| Shuffled-label null / best-of-2 band | -0.0006 / 0.1360 |
| Trials / deflated IC / sigma | 2 of 20 / +0.1083 / 0.0449 |
| Portfolio gross / cost / net | +91.74 / 0.34 / +91.41 bp per date |
| Turnover / cost share | 0.034 / 0.37% |
| Capacity, illiquid bucket | 48 names, 2.00e+07 gross, 3.98e+06 capacity, 5.02x |
| Parametric break-even / peak | 1.74x / 0.94x |
| Decay months 1–6 | +0.0596, +0.2149, +0.2218, +0.0921, +0.1925, +0.1671 |
| Decay fit | no half-life: improving, rate -0.1128/month, r2 0.16 |
| Audit | PASS on 5 probes (canary IC 1.0000, plausibility 0.1612 < 0.35) |

## Design decisions worth keeping

- **A run is a file, not a transcript.** `run.json` holds every number the
  report prints, and the later commands read it. Two readers of the same run
  see the same IC series, the same gate and the same audit, regardless of what
  the data or the code has done since.
- **The first line is the verdict, and it is the audit's.** The report cannot
  open with a Sharpe ratio, because the question "did this survive the audit?"
  has to be answered before any number is read.
- **The report names its accounting.** Model scores are zero-cost; the P&L is
  net of cost with the three components separated; capacity is ADV-first with
  the parametric curve alongside. A single "net" number that mixes conventions
  is not produced anywhere.
- **The decay study freezes one model.** Refitting between months would make a
  decay curve that measures the refits, not the decay. The study refits once,
  on the first 60% of the calendar, and scores the rest.
- **A non-fittable decay is reported, not hidden.** Monthly IC has a standard
  error near `1/sqrt(dates in the month)`; when a month is not positive the
  report prints the curve and says why no half-life is claimed.
- **YAML is the declaration, flags are the shortcut.** Supplying `--config`
  wins over the flags, its seed drives the panel and the models, and an unknown
  key is refused — the same rule `PanelSpec` follows.
- **`autoresearch` is not stubbed.** The command arrives with the loop that
  makes it true; a placeholder that prints "not implemented" would break the
  gate it is listed under.

## Fixed in the Stage 9 review

- **`backtest` multiplied by `capital` and then reported basis points.** The
  first real report showed it: gross +917,447,222 bp per date on a 1 crore book
  against a 5 bp cost. Every figure is now a fraction of the book, which is what
  the docstring always claimed, and the `capital` argument — unused once the
  currency scaling went — is gone. At the old default of 1.0 every Stage 7
  number is unchanged; the Stage 7 test now pins the unindexed-book refusal in
  place of the removed positive-capital check.
- **`run.json` was written with sorted keys**, so the stored capacity buckets
  re-rendered in a different order from the report the run printed. Insertion
  order is now preserved and the report re-renders identically.
- **`n/a%` and `n/ax`** were produced by appending a unit to a non-finite
  number; ratios now print `n/a` without one.

## Findings carried forward

- **The gate keeps the simpler model on a linear oracle.** Ridge 0.1612 against
  GBM 0.1278, 1/4 sub-periods: the trees spend capacity on noise, exactly as
  Stage 5's linear-only test predicted, and the report says "keep ridge".
- **A run can pass the audit and still be small.** 75 out-of-sample dates give
  n_eff 15 and a null standard error of 0.1155: the IC of 0.1612 is real
  against that noise, and the *portfolio* result is still 91 bp a day on a
  synthetic oracle, not an estimate about markets.
- **Turnover is tiny because the band is doing its job.** One-way turnover
  0.034 against a 0.05 band on a gross-2 book: most of the daily score change is
  inside the band, so the cost line is 0.34 bp against 91.74 bp of gross.
- **Monthly decay cannot be fitted at this sample size**, and the honest report
  says so instead of quoting a half-life from a rising curve.

## Known limits

- **One panel, one feature pair, one mapper.** `run` uses 20-day momentum and
  20-day realised volatility, a z-score mapper at a 1.5 cap and a fixed 2x
  gross. A different book is a different run, not a flag on this one.
- **Capacity buckets depend on the panel's dollar-volume scale.** The synthetic
  lab's volumes put almost every name in the illiquid tier; the report says
  which date the ADV came from and leaves the judgement to the reader.
- **The decay curve has six monthly points at best.** More history needs a
  longer panel; the alternative — quarterly buckets — would have a standard
  error larger than the decay being measured.
- **`run.json` is a record, not a database.** Two runs are compared by reading
  two files; there is no index, query layer or retention policy.
- **The holdout command opens the lock; nothing yet scores the holdout.** Using
  the opened dates is Stage 10's loop, and the record is there so it can only
  be used once.
- **RESEARCH ONLY.** Every command prints the disclaimer; none of these outputs
  is investment advice.
