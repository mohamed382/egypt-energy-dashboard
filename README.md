# Egyptian Home Energy Dashboard

A web dashboard that reads a home's electricity data and shows how much each major appliance uses, what it costs under Egyptian electricity tariffs, and how well machine-learning models estimate that usage.

Graduation project, Faculty of Engineering, Sohag University, 2025–2026.

## What it does

- Reads the monthly CSV files for one house and finds the fridge, washing machine, water heater and air conditioner in them.
- Estimates each appliance's weekly electricity use and compares it with the measured use.
- Calculates the monthly bill and tariff tier, and flags months close to the next tier.
- Shows charts and a month-by-month table.

## Research extra: one meter instead of many

The dashboard needs a reading for each appliance. We also tested a way around that: a deep learning model (VAE) that estimates an appliance's use from the main meter alone, known as NILM.

It detects about **80% of the time** the fridge or washing machine is running, in a house it never saw in training. It is an early experiment with many false alarms, so it isn't connected to the dashboard yet.

[See the NILM experiment →](nilm/README.md)

## Run the dashboard

You need Python 3.11 (check with `python --version`). The commands below are for Windows PowerShell.

1. Download the project and open its folder:

   ```powershell
   git clone https://github.com/mohamed382/egypt-energy-dashboard.git
   cd egypt-energy-dashboard
   ```

2. Install the packages the dashboard uses:

   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install flask==3.1.3 numpy==2.4.4 pandas==3.0.2 scikit-learn==1.8.0 lightgbm==4.6.0 torch==2.12.0
   ```

   Use this list rather than `requirements.txt`, which doesn't cover the dashboard. The saved models were made with scikit-learn, so keep its version as shown.

3. In `demo_app/app.py`, find the line that starts with `BASE` and change the path to your own copy of the project:

   ```python
   BASE      = Path(r"C:\path\to\egypt-energy-dashboard")
   ```

4. Start it, then open <http://localhost:5000>:

   ```powershell
   .venv\Scripts\python.exe demo_app\app.py
   ```

### Data to upload

The dashboard expects files laid out like the Plegma dataset: one CSV per month, with a reading every 10 seconds, in watts.

```
timestamp,V,A,P_agg,ac_1,ac_2,dishwasher,boiler,fridge,washing_machine,issues
2023-05-01 00:00:00,236.913,0.404,45.089,0.0,0.0,0.0,0.0,2.549,0.0,0
```

To try it, download the Plegma dataset (see [Datasets](#datasets-and-credits)) and select everything in one house's `Electric_data` folder. Each appliance needs at least four weeks of data, and weeks with fewer than five days are skipped.

## Results

W30 is the share of weeks where the estimate was within 30% of the measured use. Every figure below comes from houses the model was not trained on.

**Tested on held-out houses from the same datasets** ([source](weekly_results/houses/weekly_houses_summary.csv))

| Appliance | Model | Training data | W30 |
|---|---|---|---|
| Water heater | Two-stage LightGBM | Plegma | 95.7% |
| Fridge | Neural network (MLP) | DEDDIAG, UK-DALE | 92.3% |
| Washing machine | Two-stage LightGBM | DEDDIAG | 85.7% |
| Air conditioner | LightGBM | Plegma | 46.1% |

Several combinations of training data were tried, and the best score on these same test houses was kept, so these figures are slightly optimistic.

**Tested on a whole dataset the model never saw** ([source](weekly_results/lodo/weekly_lodo_summary.csv))

| Held-out dataset | Fridge W30 | Washing machine W30 |
|---|---|---|
| Plegma (Greece) | 81.7% | 64.7% |
| DEDDIAG (Germany) | 80.6% | 70.2% |
| UK-DALE (UK) | 98.1% | 80.1% |
| REFIT (UK) | 58.1% | 77.9% |

The REFIT fridge score leaves out five houses that were treated as outliers.

The dashboard uses the models from the Plegma row for the fridge and washing machine, and the models from the first table for the water heater and air conditioner.

## Limitations

- **The models estimate a week; they don't forecast it.** Their inputs include measurements from that same week, such as how long the appliance was on.
- **The "Rolling Monthly Forecast" chart doesn't use the trained models.** It is a weighted average of earlier months with a seasonal adjustment.
- **No Egyptian homes were measured.** The models were trained on homes in Greece, Germany and the UK. Greek and British homes stand in for Egyptian ones in the simulations.
- **The air conditioner model is weak.** It had only 8 training houses, all in Greece.
- **The tariff rates are fixed in the code.** Check them against current Egyptian rates before relying on a bill.
- **The AI recommendations box shows an error by default.** It needs the `anthropic` package and an `ANTHROPIC_API_KEY`, and hasn't been tested with them. With a key set, it sends a summary of the household's usage to Anthropic.
- **Run it on your own computer only.** The app starts in debug mode, which isn't safe on a public server.

## What's in the repository

| Path | Contents |
|---|---|
| `demo_app/` | The dashboard (latest version) |
| `energy_app/` | The previous version of the dashboard |
| [`nilm/`](nilm/README.md) | Extra experiment: estimates fridge and washing machine use from the main meter alone. Separate from the dashboard, and under its own licence (GPL v3) |
| `landing.html`, `pitch_for_project.html` | Project pages in Arabic |
| `weekly_preprocessing_*.py` | Turn the raw datasets into weekly data |
| `weekly_model_houses.py`, `weekly_lodo_eval.py` | Train and test the models the dashboard uses |
| `egypt_cost_optimizer.py`, `egypt_plegma_optimizer.py` | Egyptian cost simulations |
| `weekly_preprocessed/`, `weekly_results/` | Weekly data, trained models and scores |
| `egypt_simulation/`, `egypt_plegma_simulation/` | Simulation results |
| `general_appliance_model_*.py`, `refit_*.py`, `model_results*/`, `old models/` | Earlier experiments, mostly on monthly data |

## Retrain the models

The weekly data is included, so you can retrain without the raw datasets. Change the folder paths at the top of each script first, and install `matplotlib` as well. Then run:

1. `weekly_model_houses.py`
2. `weekly_lodo_eval.py`
3. `egypt_cost_optimizer.py` and `egypt_plegma_optimizer.py`

These scripts overwrite the saved models and results.

To start from raw data, download the datasets below and run the `weekly_preprocessing_*.py` scripts first.

## Datasets and credits

The raw datasets are not included. The processed data and models here were made from them, with readings combined into weekly and monthly totals.

| Dataset | Country | Source | Licence |
|---|---|---|---|
| Plegma | Greece | Athanasoulias et al., *Scientific Data* 11, 376 (2024). [doi:10.1038/s41597-024-03208-0](https://doi.org/10.1038/s41597-024-03208-0) | See the source |
| DEDDIAG | Germany | Wenninger, Maier and Schmidt, *Scientific Data* 8, 176 (2021). [doi:10.1038/s41597-021-00963-2](https://doi.org/10.1038/s41597-021-00963-2) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UK-DALE | UK | Kelly and Knottenbelt, *Scientific Data* 2, 150007 (2015). [doi:10.1038/sdata.2015.7](https://doi.org/10.1038/sdata.2015.7) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| REFIT | UK | Murray et al., "A data management platform for personalised real-time energy feedback", *Proc. 8th International Conference on Energy Efficiency in Domestic Appliances and Lighting* (2015) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| ENERTALK | South Korea | Shin et al., *Scientific Data* 6 (2019). [doi:10.1038/s41597-019-0212-5](https://doi.org/10.1038/s41597-019-0212-5) | CC0 |

ENERTALK was used only in the earlier experiments.
