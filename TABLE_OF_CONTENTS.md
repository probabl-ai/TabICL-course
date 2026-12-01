# Table of contents

Expected order of the course. Each notebook lives in `python_scripts/` and is
converted to `notebooks/` (see [CONTRIBUTING.md](CONTRIBUTING.md)).

## Regression on bike rentals

| # | Notebook | Title |
|---|---|---|
| 1 | [`TabICL_intro`](python_scripts/TabICL_intro.py) | First look at tabular foundation models with TabICL |
| 1a | [`TabICL_ex_01`](python_scripts/TabICL_ex_01.py) | Exercise: Choosing TabICL's number of ensemble members |
| 1b | [`TabICL_sol_01`](python_scripts/TabICL_sol_01.py) | Solution: Choosing TabICL's number of ensemble members |
| 2 | [`TabICL_learning_curve`](python_scripts/TabICL_learning_curve.py) | Learning curves of TabICL and gradient boosting |
| 2a | [`TabICL_ex_02`](python_scripts/TabICL_ex_02.py) | Exercise: Caching TabICL's training rows with `kv_cache` |
| 2b | [`TabICL_sol_02`](python_scripts/TabICL_sol_02.py) | Solution: Caching TabICL's training rows with `kv_cache` |
| 3 | [`TabICL_missing_values`](python_scripts/TabICL_missing_values.py) | Handling missing values with TabICL and gradient boosting |
| 4 | [`TabICL_pinball_loss_timeseries`](python_scripts/TabICL_pinball_loss_timeseries.py) | Prediction intervals with TabICL and quantile regression |

## Classification

| # | Notebook | Title |
|---|---|---|
| 5 | [`TabICL_decision_boundary`](python_scripts/TabICL_decision_boundary.py) | Probability maps of TabICL and other classifiers |
| 6 | [`TabICL_calibration`](python_scripts/TabICL_calibration.py) | Calibration of fraud probabilities with TabICL and gradient boosting |
| 7 | [`TabICL_business_metric`](python_scripts/TabICL_business_metric.py) | Tuning the decision threshold with a business metric |

## Not yet placed

| Notebook | Title |
|---|---|
| [`TabICL_extrapolation`](python_scripts/TabICL_extrapolation.py) | Extrapolating with TabICL |
| [`TabICL_landscapes`](python_scripts/TabICL_landscapes.py) | Extrapolation and missing values with TabICL on a synthetic landscape |

## Appendix

| Notebook | Title |
|---|---|
| [`datasets_bike_sharing`](python_scripts/datasets_bike_sharing.py) | The bike sharing dataset |
| [`datasets_credit_card`](python_scripts/datasets_credit_card.py) | The credit card fraud dataset |
