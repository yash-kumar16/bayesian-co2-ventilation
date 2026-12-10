# TU Delft PhD assignment 3924 — Bayesian CO₂ modelling and ventilation

Yash Kumar

## Run the analysis

The three original UCI data files are included in `data/` under CC BY 4.0 (see `data/README.md`). Python 3.11 and the dependencies in `environment.yml` are required. For a new environment, run `conda env create -f environment.yml`, then `conda activate tudelft_cf`. If the environment already exists, use it with the listed dependencies, including scikit-learn.

From the extracted project directory, the entire analysis runs with **one command**:

```bash
python reproduce.py
```

This fits both validation models, fits the selected physical model and the two sensitivity models, calculates historical counterfactuals, evaluates the frozen primary posterior, runs the ridge benchmark, and writes `results/final/summary.json` and `manager_airflow.pdf`. The five full NUTS fits are deliberately not replaced with approximate inference. Use a fresh output directory for a second run, e.g. `python reproduce.py --output results/repeat`. For an alternative dataset, use `--data-dir PATH` with the same file names; the lower-level `run.py --help` exposes the room volume, date, threshold, input file names and modelling options. The fixed February validation windows and historical date are specific to this assignment; adjust these when working with a different period. The ridge benchmark additionally needs the non-CO₂ sensor columns.

## Final configuration

The primary model is `daily-split`: separate occupied and vacant ventilation rates, hierarchical daily generation, Gaussian observation and interval process errors. **All 10,808 fitting measurements are retained**, including six flagged readings. Flags are diagnostic, not proof of sensor failure. The six-reading-masked and constant-rate models are sensitivity analyses only. Training-file chronological validation slightly favoured the constant rate (71.5% versus 70.4%). The primary split-rate model is retained for its structural relevance to the intervention and the estimated ratio, not because it predicts better. The third file was inspected and the separate-rate, constant-rate and humidity-dependent Bayesian models were scored during development before the final primary configuration was settled. The separate-rate model's posterior ratio is approximately 0.65; comparable validation does not establish that the true physical rates are equal or unequal.

Primary sampling uses 4 chains, 1,000 tuning and 1,000 retained draws per chain, target acceptance 0.93, non-centred daily effects and seed 3924. Task 3 uses 2,000 draws (seed 3928), a 0.1 h⁻¹ monotonicity check and per-draw bisection where warranted. Task 2 uses 1,000 draws (seed 3929). The two all-readings validation fits and shared-rate sensitivity use centred daily effects, 1,500 tuning draws and target acceptance 0.97; the masked sensitivity uses the original non-centred settings. Masked and shared counterfactual sensitivities use a 0.01 h⁻¹ grid. The sampler screen is enforced; failures are not silently accepted.

The Bayesian open-loop forecast uses only the first CO₂ observation, timestamps and supplied occupancy from the third file. Rolling forecasts additionally use CO₂ observed at each forecast origin and supplied future occupancy; they do not update parameters. Ridge is a supplementary sensor-conditional prediction model using timestamps, temperature, humidity, humidity ratio, light and occupancy and backward-looking features. Its coefficients, standardisation and candidate selection use the first two files. The third file had already been examined in exploratory work; the test is not blind. `sensor_forecast_audit.py` saves the training-only selection before evaluating the third file, and preserves the other test scores explicitly as exploratory. Do not select based on those scores. Ridge is not used for Task 3 because it has no ventilation parameter.

## Outputs and interpretation

- `primary/posterior_summary.csv`, `sampler_diagnostics.json`, `trace.png`: Task 1.
- `primary/heldout/prediction_metrics.csv`, `rolling_metrics.csv`, `evaluation_manifest.json`: Task 2.
- `ridge/selection.json`, `validation.csv`, `selected_predictions.csv`: supplementary Task 2.
- `primary/counterfactual/counterfactual.json`, `per_draw_delta.csv`, `trajectory.csv`, `ventilation_sensitivity.csv`: Task 3.
- `comparison/`: training-only validation and sensitivities; do not select using the unstable joint log score.
- `summary.json`, `manager_airflow.pdf`: consolidated outputs and manager figure.

The report's recorded primary results are 51.56% acceptable (5028/9751), MAE 250.69 ppm, additional ventilation 1.13 h⁻¹ (81.67 m³/h equivalent dilution flow), and empirical success 1831/2000. Ridge is 61.74% (6020/9751), MAE 210.61 ppm, recall 415/1509. `verification/` contains reference outputs transcribed from the actual recorded local runs, not substitute posterior samples. NUTS draws, Monte Carlo estimates and grid thresholds may differ across platforms and library versions; compare diagnostics and substantive results. `environment.yml` pins the numerical libraries recorded in the local installation logs, including the pip-installed scikit-learn 1.9.1. Environment resolution and the full wrapper run in that pinned environment still require verification. The original saved posterior is not included because it was not available in the shared files. An attempted full wrapper run in the packaging environment stopped at the first Bayesian fit because PyMC and ArviZ were incompatible. The individual original fits and evaluations were executed locally by the applicant; full wrapper reproduction remains unverified.

The recorded posterior estimates (including `r_occ = 0.65021`) are in `verification/primary_posterior_summary.csv`. The occupied and vacant prediction scores (913/2048 and 4115/7703) are in `verification/primary_prediction_metrics.csv` under `occupied` and `unoccupied`; `acceptable25` is the proportion meeting the 25% error criterion. The ridge score and validation record are in `verification/ridge_local_metrics.json` and `verification/ridge_validation_reference.csv`. All sources, including the ridge regularisation reference added retrospectively, are listed in `REFERENCES.md`.

## Tests and code map

Run `python -m pytest -q` for exact dynamics, Kalman likelihood and gradients, missing observations, ventilation split, counterfactual threshold logic, chronological selection checks and ridge feature invariance. `python synthetic_smoke.py` exercises non-MCMC stages on synthetic data. `run.py` is the CLI; `src/data.py` handles segmentation and flags, `physics.py` exact transitions, `kalman.py` the marginal likelihood and backward sampling, `bayes.py` PyMC priors and NUTS, `diagnostics.py` model checks, `prediction.py` open-loop and rolling prediction, and `counterfactual.py` historical reconstruction and intervention. `src/laplace.py` and `experiments.py` are optional diagnostic utilities, not the final inference. See `REFERENCES.md` and `AI_DISCLOSURE.md` for provenance. Earlier alternative model development is disclosed, not silently relabelled as independent testing.

## Report source

`report_source/report.tex` and `report_source/manager_airflow.pdf` are the source and figure for the final submitted report. Compile from `report_source/` with `pdflatex report.tex` (twice if needed). The supplied PDF reports the recorded local results; a fresh stochastic run need not give identical last digits. New posterior archives are saved as `posterior.npz` in each fit directory; retain them along with the run manifests and diagnostics after a successful full reproduction.
