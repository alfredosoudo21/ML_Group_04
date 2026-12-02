# ML Group 04 - Repeat Purchase Prediction

Course group project for predicting whether a customer makes another purchase within 90 days of a purchase occasion.

## Final project

Start with [Notebook 01](notebooks/01_data_exploration.ipynb) for the abstract, the business question and the reading order. Section II continues in [Notebook 02](notebooks/02_client_data_integration.ipynb). Section III starts with the logistic baseline in [Notebook 03](notebooks/03_temporal_baseline_experiments.ipynb). [Notebook 04](notebooks/04_model_comparison.ipynb) completes model assessment and feature selection, compares errors by purchase frequency in Section IV and generates the selected CSV in Section V. The group will supply its contribution breakdown before hand-in.

The selected submission is the random forest with four client attributes plus the purchase month, the weekday and the number of days until the next peak month (March, July or November, the three busiest months by purchase volume). It uses 500 trees, a minimum of five purchases per leaf, square-root feature sampling, seed 42 and threshold 0.43, chosen on the development windows. It was the only change that met the promotion rule fixed before testing (Notebook 04, Section 4.6.5) and scored **0.81067** public F1 (submission `59252452`). The first forest, without the calendar inputs, scored 0.80798 and remains the reference model.

From the repository root, create a fresh environment with Python **3.14.6**, the version used to generate the submitted file. With that environment active, run:

```sh
python -m pip install -r requirements-final.txt
python -m src.final_forest
```

The command reads the four official files, refits the model and writes `outputs/notebook04/submission_rf_clients_calendar_peak_500_t043.csv`. The submitted version contains 986 predictions in sample order, 763 of them positive. Its SHA-256 is `9fcbbf6d826ce855646c1deb060a0c424580b9b05dd81ea0f73053d5fb3377a6`. To reproduce the analysis as well, start `python -m jupyter lab` in the same environment and run the notebooks in order.

To build the final delivery after running the four notebooks from top to bottom, run `python scripts/package_project.py`. It checks that every notebook was executed in order without errors and that the selected CSV matches submission `59252452`. It then writes `Project_Group04.zip` with the four notebooks, `src/`, the experiment scripts, the official data, `requirements-final.txt`, this README and the selected CSV. The Portuguese translation of Notebook 01 in `study/` is for the group and is not part of the delivery.

## Repository layout

```text
data/                         # Official project files
  train.csv                   # Labelled purchase occasions; contains the target
  test.csv                    # Purchase occasions to predict; no target
  clientes.csv                # Optional customer-level data, joined on customer_id
  sample_submission.csv       # Required Kaggle submission layout
notebooks/
  01_data_exploration.ipynb   # Transaction EDA and cleaning decisions
  02_client_data_integration.ipynb # Client EDA, feature decisions and safe joins
  03_temporal_baseline_experiments.ipynb # Temporal evaluation, L1 selection and predictions
  04_model_comparison.ipynb   # Model comparisons, error analysis and the final submission
study/01_data_exploration_pt.ipynb # Portuguese translation of Notebook 01 for the group (not delivered)
src/history_cleaning.py      # Shared, deterministic same-row audit and corrections
src/final_forest.py           # Calendar inputs, reference and selected forests, and their submissions
requirements-final.txt       # Versions used for the final notebooks and prediction command
scripts/                     # Experiments called by Notebook 04, delivery packaging and homework tools
Homework_Group04.pdf          # Two-page intermediate report
Homework_Group04.zip          # Verified intermediate submission package
Project_Group04.zip           # Final delivery package, built by scripts/package_project.py
outputs/notebook03/           # Generated metrics, feature lists and submission CSV
outputs/notebook04/           # Scored submission CSVs, including the selected one
```

`data/` contains the original CSV files from the supplied project archive. Do not overwrite these files. Any derived datasets, charts or submissions should go in a local `outputs/` folder, which is intentionally ignored by Git.

## Intermediate homework setup

Use Python 3.11 or later. NumPy 2.3.1 or later is required to include the fix for false floating-point warnings with Accelerate on newer Apple Silicon Macs.

Clone the repository and open the project folder:

```powershell
git clone https://github.com/alfredosoudo21/ML_Group_04.git
cd ML_Group_04
```

Create and activate a virtual environment, then install the shared dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyter lab
```

Run each notebook from top to bottom, starting in the repository root or the `notebooks` directory. Keep `src/` beside `data/` and `notebooks/` so Notebooks 01, 03 and 04 can import the shared cleaning rules.

Notebook 04 compares eight classifiers on three expanding temporal windows and then an RBF support vector machine. It tests purchase rhythm, four further relationships, groups of original inputs, client geography and recursive feature elimination. Section 4.6.5 adds the purchase month, the weekday and the days until the next peak month. Together they raised mean F1 over the 500-tree reference by 0.0080 across the six windows and four seeds, with a gain in every window. This forest is selected, with a threshold of 0.43 chosen on the development windows. Section IV compares the forest with simple frequency rules. It also selects thresholds and training lengths on earlier purchases and checks them with three later refits; neither change met the promotion rule.

Section V reproduces the reference client forest (0.80798) and the alternatives sent to Kaggle: purchase rhythm (0.80299), the transaction-only rhythm forest with different settings (0.79487), the client forest without the five count inputs (0.80000), postal area (0.79800, submission `59220683`) and the equal-weight vote of random forest, logistic regression and KNN (0.78328, submission `59221104`). Section 4.8 writes the selected forest with calendar inputs and threshold 0.43 (submission `59252452`, 0.81067) and lists the public scores of all scored submissions. `scripts/peak_forest.py`, `scripts/logistic_max.py` and `scripts/blend_forest_logistic.py` rebuild the other calendar, logistic and vote files. The Version09 upload (submission `58829860`) reproduced the reference predictions and its public F1 of 0.80798.

Section 4.5.3 tests 11 equal-weight combinations of four classifiers used in the course practicals: random forest, logistic regression, K-nearest neighbours and histogram gradient boosting. The first three windows select the combination and the three recent windows evaluate it on the original 38 inputs. Section 4.6.3 tests municipality and postal area individually. Section V exports the 39-input postal-area submission to `outputs/notebook04/submission_rf_clients_postal_area_leaf5_t045.csv`.

The original CSVs are never overwritten. The shared rules reconstruct invalid or missing historical means from total/count when count is positive; invalidate impossible maxima and recover the exact one/two-purchase cases; and reconstruct annual spend only through exact equal-count identities. Unrecoverable invalid values remain missing for training-fold imputation. Structural missing means for customers without purchase history remain undefined. Counts, totals, minima, spread and shorter-window spend are trusted after the cross-column checks in Notebook 01.

Notebook 03 compares transaction-only and client-enriched logistic regression using the same chronological split and a 90-day gap. An inner chronological split with its own 90-day gap selects the L1 strength and whether to remove `random_noise`. Preprocessing and selection are fitted only on the corresponding training rows. Main-validation scores select the final feature set, so they are not an independent final test of the complete decision process.

The final pipeline is refitted on all eligible labelled purchases and writes six files to `outputs/notebook03/`:

- `submission_logistic_temporal.csv`: predictions for all 986 test IDs.
- `validation_metrics.csv`: scores for the two selected procedures and constant-positive reference.
- `feature_selection_search.csv`: the 16 inner candidates and their scores.
- `selected_features.csv`: the final retained columns, original variables and coefficients.
- `cleaning_audit.csv`: action counts and residual-violation checks for train and test.
- `report_summary.json`: the execution results consumed by the PDF builder.

Running the notebook does not upload a submission to Kaggle. The first two notebooks retain the shared EDA and cleaning decisions; Notebook 03 contains the executable preprocessing, feature selection and model comparison. The two-page report is `Homework_Group04.pdf`.

The intermediate delivery consists of `Homework_Group04.pdf` and `Homework_Group04.zip`. The ZIP includes Notebooks 01 to 03, original data, shared source, environment requirements, the report and the six generated files listed above.

The corrected workflow was executed on Python 3.11.17, NumPy 2.4.6, pandas 3.0.6 and scikit-learn 1.8.0. Current validation F1 is 0.7350 for transactions and 0.7338 for transactions plus clients; these are development scores, not independent final test estimates. The chosen L1 rule retains 12 encoded columns from 12 original variables after final refitting. Raw `random_noise` enters the chosen candidate but is discarded by its fitted selector. Do not reuse predictions from an earlier cleaning version.

## Rebuild and verify the intermediate delivery

After running all notebooks, install the small reporting-only dependency list and run:

```powershell
python -m pip install -r requirements-report.txt
python scripts/build_homework_report.py
python scripts/verify_homework.py
python scripts/package_homework.py
```

The intermediate report reads the Notebook 03 outputs. Verification checks execution, index links, fixed split/search sizes, cleaning counts, report consistency and all test IDs. The packaging script rebuilds the intermediate archive with a SHA-256 manifest. The final project uses all four notebooks and the submission described above.

## Collaboration rules

1. Pull the latest changes before starting: `git pull`.
2. Do not edit the raw CSVs in `data/`.
3. Make one focused change at a time, describe it in the commit message, and push it when it runs.
4. Keep modelling decisions and observations in Markdown cells beside the code that supports them.
5. Never use `test.csv` to fit imputers, encoders, scalers, feature selection or model parameters.

## What the files mean

- `train.csv`: labelled data used to train and validate models. Its target is `repeat_purchase_90d`.
- `test.csv`: unlabelled future data. It is used only for final predictions.
- `clientes.csv`: optional extra customer information; test the impact of joining it through `customer_id`.
- `sample_submission.csv`: template for the Kaggle file, with `ID` and `repeat_purchase_90d` columns.
