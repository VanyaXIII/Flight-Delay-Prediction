# Predicting flight departure delays

[Notebook with results](notebooks/flight_delay_prediction.ipynb) · [Defense slides](slides/flight_delay_prediction.pdf) · [Reproduce the analysis](#reproduce-the-analysis) · [Русская версия](README_ru.md)

Does a late morning departure help predict the next flight of the same aircraft? Across **566,941 US flights in December 2023**, adding three features about the aircraft’s earlier flights reduced LightGBM’s mean absolute error from **14.15 to 13.03 minutes**. That result assumes the earlier delays are already known when we make the prediction.

The notebook includes the code, plots and final report in Russian. The [original Russian slides](slides/flight_delay_prediction_ru.pdf) are also available.

## What we predicted

We used 6,743,404 completed US flights from 2023. The target, `Dep_Delay`, measures the difference in minutes between actual and scheduled departure. A negative value means the flight left early. We excluded cancelled and diverted flights.

We chose mean absolute error (MAE) because it measures the average size of a miss in minutes. We also report root mean squared error (RMSE) to show how much large misses affect performance.

## Model comparison

We trained eight models on the same sample of 1.5 million flights. LightGBM with L1 loss narrowly beat HistGB on MAE, our primary metric. Switching to L2 gave LightGBM the lowest RMSE but increased MAE.

![Eight models compared by MAE and RMSE. Adding earlier flights of the same aircraft reduced tuned LightGBM’s MAE from 12.82 to 11.90 minutes on validation and from 14.15 to 13.03 on the December test.](figures/model_comparison.png)

The right panel shows **how much the aircraft’s earlier flights helped**. For each period, we trained two LightGBM models on the full training set with identical settings. They differed only in whether they used the three history features. Adding those features cut MAE by **0.92 minutes on validation** and **1.11 minutes on the December test**.

### December test results

| Model | MAE (min) | RMSE (min) |
| --- | ---: | ---: |
| Training median | 14.6380 | 48.3315 |
| LightGBM without same-day aircraft history | 14.1461 | 48.1563 |
| **LightGBM with same-day aircraft history** | **13.0332** | **45.9566** |

The full model reduced MAE by **10.96%** relative to the median and beat it on all 31 days in December. The gain over the median was largest in the evening, at 3.29 minutes per flight.

## Earlier flights and later delays

On the October and November validation flights, when the same aircraft averaged 60 to 120 minutes of delay in its previous time block, the median delay in the current block was 50 minutes. When the previous average was between 0 and 15 minutes, the median was 0.

![Mean and median departure delays by the aircraft’s average delay in its previous time block, in minutes](figures/aircraft_history.png)

We grouped flights by tail number, date and time of day (night, morning, afternoon, evening). For each flight, we calculated the mean delay in the last observed block, the maximum delay across all earlier blocks that day and the number of earlier flights. Flights in the current block never contribute to their own history.

**Prediction time matters.** The data lack precise departure times and time zones. We could not verify that every earlier delay would have been available at a fixed forecast horizon. For a forecast made before the day’s first departure, the model without same-day history is the better reference. The relationship in the chart can also reflect shared weather or airport conditions.

## How we evaluated the model

| Period in 2023 | Purpose |
| --- | --- |
| January to September | Train the candidate models. Within this period, Optuna used September 10 to 30 for early stopping and scoring. |
| October and November | Compare features, models and loss functions on one fixed validation set. Check the tuned model with three random seeds. |
| December | Evaluate the final models after refitting on January through November. |

The final model uses 21 features, including the previous day’s weather at the departure airport and the distance between airports. SHAP ranked the aircraft’s previous average delay first, followed by airline and maximum prior delay. Sections 16 to 19 of the notebook cover SHAP, LIME, error analysis and the December test.

## Reproduce the analysis

### 1. Get the data

Download [US 2023 Civil Flights on Kaggle](https://www.kaggle.com/datasets/bordanova/2023-us-civil-flights-delay-meteo-and-aircraft) and extract all five CSVs directly into `data/`. The notebook also reads the cancelled and diverted flights and the January 2024 file for the data overview. Keep the original filenames, including spaces.

If you already have the Kaggle CLI configured, run this from the repository root.

```bash
kaggle datasets download bordanova/2023-us-civil-flights-delay-meteo-and-aircraft -p data --unzip
```

To check your files against the [original checksums](data/SHA256SUMS), run `(cd data && shasum -a 256 -c SHA256SUMS)` on macOS or `(cd data && sha256sum -c SHA256SUMS)` on Linux.

### 2. Set up Python

Use Python 3.12. The original run used Python 3.12.10. On macOS, LightGBM also needs the OpenMP runtime (`brew install libomp` if missing).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

### 3. Run the notebook

From the repository root, run `jupyter lab notebooks/flight_delay_prediction.ipynb` and execute the cells in order. The notebook reads `../data` relative to the `notebooks/` directory.

To keep the saved results intact, you can run the full experiment from the terminal and write the outputs to a separate file.

```bash
cd notebooks
jupyter nbconvert --to notebook --execute flight_delay_prediction.ipynb \
  --ExecutePreprocessor.timeout=-1 \
  --output flight_delay_prediction.executed.ipynb
```

The full run trains several models on millions of rows. Check the test table in section 18 against the values above. Small differences can occur across platforms.

To rebuild the [model comparison chart](figures/model_comparison.py) from the saved notebook outputs without retraining, run `python figures/model_comparison.py` from the repository root.

## Team

| Team member | Responsibilities |
| --- | --- |
| Ivan Guryanov | Data analysis, feature experiments, temporal validation, LightGBM tuning, SHAP, final evaluation and presentation |
| Gor Aperyan | Weather data integration and baseline models (planned at project kickoff) |
