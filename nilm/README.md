# NILM: appliance use from a single meter

Estimates how much power one appliance uses from the whole house's main meter reading, with no sensor on the appliance itself. This is called non-intrusive load monitoring (NILM).

This is an extra research experiment in the graduation project (book sections 4.11–4.17). It is separate from the dashboard, which needs a reading for each appliance. Connecting the two is future work.

The model is the variational autoencoder (VAE) from Langevin et al. (2021), trained on the UK-DALE dataset for two appliances: the fridge and the washing machine.

## Results

Each model was tested on a house it was not trained on.

| | Fridge | Washing machine |
|---|---|---|
| Training houses | 2 and 5 | 1 (15% of it) and 5 |
| Test house | 1 (first 20% of its recordings) | 2 |
| Runs | 8 | 1 |
| Recall | 0.803 | 0.801 |
| Precision | 0.478 | 0.488 |
| F1 | 0.599 | 0.606 |
| Mean absolute error | 38.8 W | 54.3 W |
| Error in total energy (SAE) | 59% | 61% |
| Energy accuracy (1 − SAE/2) | 0.705 | 0.693 |

Fridge figures are the average of the 8 runs. Sources: [fridge](results/Fridge/results_summary.json), [washing machine](results/WashingMachine/results_summary.json).

The models catch about 80% of the time an appliance is on, but about half of their "on" readings are wrong. The energy estimates are not accurate enough for billing. For the washing machine, the original paper reports an F1 of 0.886 and an error of 6.4 W, averaged over 10 runs.

![Washing machine: main meter, measured and predicted power, and error](results/WashingMachine/WashingMachine_House2_48h_prediction_plot.png)

More plots: [fridge over 48 hours](results/Fridge/Fridge_House1_48h_prediction_plot.png), [fridge over a week](results/Fridge/Fridge_House1_168h_prediction_plot.png), [training loss](results/fig_training_loss_curves.png).

## Run it

Training needs a GPU, so Google Colab is the easiest way. Open [`COLAB_SETUP.ipynb`](COLAB_SETUP.ipynb) there and run the cells in order. You need a free [CEDA](https://services.ceda.ac.uk) account to download the data; the notebook asks for your login.

The trained weights are not included, so train a model before testing it.

To run it on your own computer, work from this folder:

1. Install the packages:

   ```
   pip install -r requirements.txt
   ```

2. Download the UK-DALE `.dat` files for houses 1, 2 and 5 into `Data/UKDALE/house_1`, `house_2` and `house_5`. The notebook lists the channels needed.

3. Prepare the data:

   ```
   python preprocess/uk_dale_process.py
   ```

4. Train, then test the latest trained model:

   ```
   python NILM_disaggregation.py --config Config/House_1/Fridge_VAE.json
   python NILM_test.py --config Config/House_1/Fridge_VAE.json
   ```

   For the washing machine, use `Config/House_2/WashingMachine_VAE.json`.

The fridge config trains 8 separate models, one per run. For a quicker try, set `"run"` to 1 in the config before training.

## Files

| Path | Contents |
|---|---|
| `COLAB_SETUP.ipynb` | Every step, from download to testing |
| `preprocess/` | Matches meter and appliance readings by time |
| `VAE_functions.py` | Building blocks of the model |
| `NILM_functions.py` | Data loading, models and scores |
| `NILM_disaggregation.py` | Training |
| `NILM_test.py` | Testing |
| `Config/House_N/` | Settings, where N is the test house |
| `results/` | Scores and plots |

`Config/` also has settings from the original code for other appliances and models (DAE, S2P, S2S). They were not used for the results here.

## Credits and licence

The code in this folder is a modified version of [VAE-NILM](https://github.com/ETSSmartRes/VAE-NILM) by Langevin et al., under the [GNU GPL v3](LICENSE). The preprocessing code originally comes from [seq2subseq](https://github.com/DLZRMR/seq2subseq).

Changes made in 2026:

- Updated the code to run on current TensorFlow 2 and Keras: imports, random sampling, loss calculation, checkpoints and the DTW import.
- Reduced the number of runs from 10 to 8 for the fridge and 1 for the washing machine.
- Made preprocessing use houses 1, 2 and 5 only, and run from any folder.
- Added the Colab notebook.

References:

- A. Langevin, M.-A. Carbonneau, M. Cheriet and G. Gagnon, "Energy Disaggregation using Variational Autoencoders" (2021). [arXiv:2103.12177](https://arxiv.org/abs/2103.12177)
- J. Kelly and W. Knottenbelt, "The UK-DALE dataset", *Scientific Data* 2, 150007 (2015). [doi:10.1038/sdata.2015.7](https://doi.org/10.1038/sdata.2015.7). Data licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
