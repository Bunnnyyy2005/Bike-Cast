# ShiftBike

**[Explore the live dashboard](https://shiftbike-dc-forecast.mattemeringue512.chatgpt.site)** · [Compare all 12 models](reports/comparison.csv) · [Review the evaluation](notebooks/06_final_evaluation.ipynb)

ShiftBike forecasts hourly Capital Bikeshare trip starts across the Washington, DC network. At each local midnight it predicts demand for the next 24 hours. The project tests how much accuracy comes from pretrained models, fine-tuning and weather forecasts, and whether the prediction intervals cover enough of the observed demand.

**38.6 million trips** · **695 forecast days** · **16,680 matched hours** · **8 quarterly folds**

## What changed the forecasts?

- **Weather helped most in the Chronos-2 experiment.** Adding archived temperature and rain forecasts reduced mean absolute error (MAE) from 119.63 to 111.99 rentals per hour. Fine-tuning that model with LoRA increased MAE to 115.88.
- **Calibration improved uncertainty estimates.** For Chronos-T5 Small with LoRA, the share of observations inside the nominal 80% interval rose from 64.96% to 80.57%. Width rose from 220 to 357 rentals. The interval score improved from 678 to 626 after accounting for that extra width.
- **The preferred model depends on the cost of errors.** At ₹30 per rental underestimated and ₹10 per rental overestimated, frozen Chronos-T5 Small had the lowest average penalty at ₹2,063 per hour, versus ₹3,482 for seasonal naïve. These editable assumptions illustrate a decision trade-off. They do not measure actual savings.

## Benchmark

The original evaluation covers January 2025 through November 2026. Each model sees the same eligible dates. Earlier test observations become available for later forecasts and quarterly refits. The seasonal baseline and Chronos-2 experiments were added after reviewing the original test results, so their comparisons are exploratory.

| Selected model | MAE ↓ | RMSE ↓ | WAPE ↓ |
|---|---:|---:|---:|
| Seasonal naïve, 168-hour lag | 173.96 | 304.06 | 23.01% |
| SARIMAX | 172.14 | 274.72 | 22.77% |
| XGBoost | 124.82 | 215.99 | 16.51% |
| PatchTST | 129.18 | 217.73 | 17.09% |
| Chronos-T5 Small | 116.90 | 216.99 | 15.46% |
| Chronos-T5 Small + LoRA | 116.77 | 216.43 | 15.44% |
| Chronos-T5 Base + LoRA | 116.61 | 218.04 | 15.42% |
| Chronos-2 + calendar | 119.63 | 212.81 | 15.82% |
| Chronos-2 + calendar and weather | **111.99** | **199.59** | **14.81%** |
| Chronos-2 + calendar, weather and LoRA | 115.88 | 201.34 | 15.33% |

Small LoRA beat XGBoost by 8.05 rentals per hour. The approximate 95% paired seven-day block bootstrap interval was 3.09 to 12.72. Its gain over frozen Small was only 0.13, with an interval of −1.11 to 1.89. The evidence for a fine-tuning gain is inconclusive. These intervals reflect one training seed.

[Paired comparisons](reports/kaggle-06-v1/paired.csv) · [Interval metrics](reports/kaggle-06-v1/intervals.csv) · [Data validation](reports/validation.md)

## Try the dashboard

Open [the dashboard](https://shiftbike-dc-forecast.mattemeringue512.chatgpt.site) or open `dashboard/index.html` with `forecasts.js` beside it. The saved comparison works offline with plain HTML, CSS and JavaScript.

- **Prediction** lets you replay a day, compare predicted and observed demand, and switch between raw and conformal bands for the two T5 LoRA models.
- **Results** lets you filter by year, change the error costs and rank models by accuracy or cost.

**Live mode** uses a separate calendar XGBoost model with a weather adjustment. Public station inventory measures available bikes, while the research models require recent trip starts. The dashboard opens on the latest saved forecast and its issue time in Washington, DC. It reads the [GitHub Actions feed](https://raw.githubusercontent.com/Bunnnyyy2005/ShiftBike/forecast-logs/latest.json) and checks for updates every 15 minutes while the latest forecast is visible. It does not run Chronos or read a local scheduler. Calendar projections cover 2027–28. Their historical error bands are separate from the benchmark intervals.

## Reproduce

Use Python 3.13 in a virtual environment. From the repository root, run the following commands to test the checked-in dashboard and preprocessing logic.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Research pipeline

The notebooks ran on Kaggle using CPU for data preparation and a Tesla T4 for the neural models. Attach the listed outputs as notebook inputs. Enable Internet for downloads and pretrained checkpoints. Run 07 in a disposable Kaggle runtime because it removes an incompatible optional torchao installation.

| Notebook | Inputs | Purpose |
|---|---|---|
| [01 Collect](notebooks/01_collect.ipynb) | Public archives | Download 107 months and record checksums |
| [02 Preprocess](notebooks/02_preprocess.ipynb) | 01 | Build hourly counts, quality flags and eligible dates |
| [03 Statistical EDA](notebooks/03_statistical_eda.ipynb) | 02 | Examine seasonality and dependence |
| [04 Forecasting models](notebooks/04_forecasting_models.ipynb) | 02 | Fit SARIMAX, XGBoost and PatchTST |
| [05 Foundation models](notebooks/05_foundation_finetuning.ipynb) | 02, 04 | Tune adapters and calibrate intervals on development dates |
| [06 Final evaluation](notebooks/06_final_evaluation.ipynb) | 02, 05 | Compare eight configurations on matched hourly targets |
| [07 Chronos-2](notebooks/07_chronos_weather.ipynb) | 02, 06 | Compare calendar, weather and LoRA variants |

Set `REPEAT_V3=True` in 05 to repeat the Bayesian search and frozen benchmarks. Each T5 LoRA refit uses the latest 512 eligible days. Rolling conformal calibration expands each hour’s interval using the 46th smallest miss distance from its previous 56 eligible days. The target is marginal hourly coverage. Drift and serial dependence can affect it.

### Rebuild the dashboard

Large training archives, checkpoints and intermediate tables are excluded. Copy these notebook outputs into the following directories.

| Directory | Files |
|---|---|
| `data/processed/` | 02 → hourly.parquet |
| `reports/kaggle-06-v1/` | 06 → forecasts.parquet, metrics.csv, intervals.csv |
| `reports/kaggle-07/` | 07 → chronos2.parquet, weather.parquet |

Run `python build_dashboard.py` to verify aligned targets and regenerate the dashboard data and comparison table. Alternatively, `python run_data.py` recreates the processed inputs from about 1.35 GB of compressed archives. Model reruns can vary with library versions and GPU behavior.

### Daily operation

[GitHub Actions](https://github.com/Bunnnyyy2005/ShiftBike/actions/workflows/daily.yml) runs [daily.py](daily.py) on a standard Ubuntu runner at 01:17 UTC with a retry at 02:37 UTC. Both times fall on the preceding evening in Washington, DC. No laptop, API key or self-hosted runner is required. Standard runners are free while this repository is public.

The [forecast-logs branch](https://github.com/Bunnnyyy2005/ShiftBike/tree/forecast-logs) keeps the first successful forecast per DC date in a JSON file. Each record includes the issue time, 24 estimates, GFS inputs and a separate station inventory snapshot when available. The job adds a dated CSV of signed and absolute errors after the monthly trip archive becomes available. It skips clock-change dates. A manual **Run workflow** on main safely retries a missed run before DC midnight. The dashboard shows the most recent fully scored day separately, with MAE, RMSE and an expandable hourly comparison. Until published counts arrive, it marks errors as pending.

GitHub can delay schedules or disable them after 60 days of repository inactivity. Check the Actions tab for failures. The bundled projections run through December 2028. Refresh the calendar model and date bounds before then. To test locally, run `python daily.py` and inspect the ignored `data/daily/` folder.

## Data sources

[Capital Bikeshare system data and license](https://capitalbikeshare.com/system-data) · [Open-Meteo previous runs](https://open-meteo.com/en/docs/previous-runs-api) · [Amazon Chronos](https://github.com/amazon-science/chronos-forecasting)

Weather inputs use GFS forecasts at a fixed 48-hour lead, aligned to DC time. The archived forecasts predate the prediction cutoff, although exact delivery timestamps are unavailable. Missing values use fixed defaults and a missingness flag.
