# Input Drift Monitoring

## 1. Objective and architecture

The objective is to detect changes in the distribution of production input features
before using the signal in the model lifecycle. The monitoring path is:

    fixtures -> src/monitoring/drift.py -> Evidently -> summary JSON and HTML

The CI fixtures contain a stable current sample and a drifted current sample.
`drift.py` validates the feature schema, runs Evidently `DataDriftPreset`, extracts
the drifted-column count and share, and writes a summary JSON. Its exit codes are:

- `0`: no drift; decision `SURVEILLER`.
- `1`: drift; decision `ANALYSER`.
- `2`: input error.
- `3`: internal error.

The global drift threshold is `0.20`. The pipeline decision uses
`drift_share >= threshold`. A threshold of `0.50` would have missed the measured
drift, whose share is `0.21052631578947367`.

## 2. Reference data and interpretation

`data/splits/train/X_train.csv` is an APPROXIMATION of the reference population.
It represents the champion v2 retrained on train + stream, not a clean frozen
pre-deployment population. This approximation must be stated when interpreting
any drift result.

## 3. Results from the versioned JSON summaries

The following results are limited to `reports/drift/stable.json`,
`reports/drift/drift.json`, and `reports/drift/sensitivity.json`.

- `stable`: reference rows `4930`, current rows `1000`, drift share `0.0`,
  `0` drifted columns, decision `SURVEILLER`.
- `drift`: reference rows `4930`, current rows `1000`, drift share
  `0.21052631578947367`, `4` drifted columns (`tenure`, `MonthlyCharges`,
  `TotalCharges`, `Contract`), decision `ANALYSER`.
- `sensitivity`: one-variable scenarios have drift share
  `0.05263157894736842` and remain `SURVEILLER`; the two-variable scenario has
  drift share `0.10526315789473684` and is `SURVEILLER` at `0.20` but
  `ANALYSER` at `0.10526315789473684`; the four-variable scenario has drift
  share `0.21052631578947367` and is `ANALYSER` at both thresholds. The three
  false-alert samples have drift share `0.0` and decision `SURVEILLER`.

## 4. Limits

- Drift in fewer than `4` variables is not detected by the global `0.20` rule in
  this `19`-feature schema.
- `drift.py` classifies a variable when its score is `> its threshold`, while
  some Evidently tests use `>=` or `<=`; boundary results therefore need review.
- False positives measured on subsets of the reference are biased because the
  subsets are not independent of the reference population.
- Production labels are not available in this monitoring path, so input drift
  is not proof of model degradation.
- Concept drift is not measured.

## 5. Decision policy

    no drift
        |
        +--> monitor

    drift
        |
        +--> analyze the report and check ChurnHighValidationErrorRate
                    |
                    +--> drift confirmed
                              |
                              +--> use simulated labels from feedback of A
                                   -> python scripts/run.py retrain
                                   -> quality gate
                                   -> promote only if validated
                                   -> otherwise keep the active version and
                                      document the rejection

If a regression appears after promotion, roll back the release image using
Procedure B in `docs/deployment_strategy.md`.

## 6. Prometheus cross-check

| Signal | What it observes | Interpretation |
|---|---|---|
| `ChurnPositiveRateShift` | Model outputs: the positive prediction rate | It is an output-distribution signal, not an input-feature drift measurement. It can trigger investigation, but it does not prove model failure. |
| `ChurnHighValidationErrorRate` | HTTP validation failures | Check payload and schema problems before considering retraining. |

`ChurnPositiveRateShift` observes outputs, not inputs. It is therefore a
cross-check for the drift investigation, not a replacement for the Evidently
feature report.

## 7. Quality gate

The quality gate in `src/lifecycle/gate.py` has exactly these controls:

1. Data validation: `data_validation_valid` must be `True`.
2. Beat naive baselines: candidate `f1 > 0.42`.
3. Recall threshold: candidate `recall >= 0.70`.
4. F1 threshold: candidate `f1 >= 0.50`.
5. ROC-AUC threshold: candidate `roc_auc >= 0.75`.
6. Champion comparison, when current champion metrics exist: candidate `f1 >=
   champion_f1 - 0.01`.

All controls must pass; otherwise the candidate is rejected and the active
champion remains in place.

## 8. Confidentiality and retention

The pseudonym is a truncated SHA-256 value of `16` hexadecimal characters,
without a salt. It can be re-identified by dictionary attack. This is acceptable
for the public sample; for real clients use HMAC with a secret. Raw API logs are
not versioned. Only the summary JSON files are versioned.

## 9. Simulated or limited functionality

This implementation is a fixture-based, offline-oriented monitoring path. CI
generates representative current inputs and checks the stable and drifted exit
codes; it is not a live production scheduler. The reference is approximate,
production labels are absent, concept drift is outside the measurement, and
retraining, promotion, and rollback still require the documented lifecycle
decisions and human validation.
