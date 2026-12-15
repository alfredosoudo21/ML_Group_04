# ML Group 04 - Repeat Purchase Prediction

Course group project for predicting whether a customer makes another purchase within 90 days of a purchase occasion. [Project repository](https://github.com/alfredosoudo21/ML_Group_04)

## Final project

Start with [Notebook 01](notebooks/01_data_exploration.ipynb) for the abstract, the business question and the reading order. Section II continues in [Notebook 02](notebooks/02_client_data_integration.ipynb). Section III starts with the logistic baseline in [Notebook 03](notebooks/03_temporal_baseline_experiments.ipynb). [Notebook 04](notebooks/04_model_comparison.ipynb) completes model assessment and feature selection, examines errors by purchase frequency and for customers new to the training data, seasonal timing and the effect of the test mix in Section IV and generates the selected CSV in Section V. Estimated contributions are João 30%, Alfredo 30%, Maria 20% and Filipa 20%. The contribution section opens Notebook 01.

The selected submission is the random forest with four client attributes plus the purchase month, the weekday and the number of days until the next peak month (March, July or November, the three busiest months by purchase volume). It uses 500 trees, a minimum of five purchases per leaf, square-root feature sampling and seed 42. The three development windows selected the 0.43 threshold. Two variants met the rule in Section 4.6.4. Days until the next peak alone gained 0.00529 mean F1 over the six windows. The full calendar gained 0.00799 and scored **0.81067** public F1 (submission `59252452`), against 0.80798 for the original forest. The other six public files of the same forest, which change only the threshold (0.42 to 0.45) or the seed, scored 0.79805 to 0.80693, so the public subset cannot separate the two forests and the choice rests on the fixed-threshold temporal comparison of Section 4.6.4.

Roman numerals (Sections I to V) follow the outline of the project brief. Numbered sections start with the notebook number, so Section 4.6 is in Notebook 04.

### What Notebook 04 contains

Section 4.4 gives the starting benchmark of eight models on three expanding development windows. Section 4.5 tunes all eight with `GridSearchCV`, using those windows as predefined time-ordered folds, and checks the chosen settings on the three later windows. No tuned model beat the reference forest there, and the forest's best grid setting lost to the reference over four seeds. Sections 4.5.1–4.5.3 cover the RBF support vector machine, equal-weight votes of the forest and three tuned models, and bagging, time-ordered blending (a form of stacking), AdaBoost and linear discriminant analysis. The best vote, tuned logistic regression with histogram boosting, met the promotion rule against the reference forest but not against the calendar forest (end of Section 4.6.4). The grid search and Section 4.5.3 were run after the calendar forest had been selected.

Section 4.6 opens with a table of every feature-selection method and its outcome, then tests purchase rhythm, four further relationships, groups of original inputs, client geography and recursive feature elimination. Section 4.6.4 adds the purchase month, the weekday and the days until the next peak month. Together they raised mean F1 over the 500-tree reference by 0.0080 across the six windows and four seeds, with a mean gain in every window and for every seed; it won 21 of the 24 window and seed pairs. This forest is selected, with a threshold of 0.43 chosen on the development windows.

Section IV (4.7 to 4.10) compares the selected forest with a three-purchase rule on 1,942 later purchases, using a single fit before the 90-day gap. The rule scored 0.7545, the original forest 0.7587 and the selected forest 0.7699. On purchases from customers absent from the training data the selected forest scored 0.619, against 0.787 for known customers; such purchases are 14.9% of this block but only 5.5% of the test file. The section also examines purchase timing and how the composition of the test set affects a historical F1 estimate.

Section V (4.11 and 4.12) prepares the test file, refits the reference and selected forests inside the notebook and checks whether the selected CSV is byte-identical to submission `59252452`. Its public-score table records the historical alternatives. Run `python -m scripts.export_past_submissions` to reproduce the five older rhythm, count, postal-area and voting CSVs. The other calendar, logistic and blended submissions can be rebuilt with `python -m scripts.calendar_forest`, `python -m scripts.peak_forest`, `python -m scripts.logistic_max` and `python -m scripts.blend_forest_logistic`, in that order and after running Notebook 04, because the last three compare their files with earlier submissions.

### Reproduce the selected submission

From the repository root, create a fresh environment with Python **3.14.6**, the version used to generate the submitted file. With that environment active, run:

```sh
python -m pip install -r requirements-final.txt
python -m src.final_forest
```

The command reads the four official files, refits the model and writes `outputs/notebook04/submission_rf_clients_calendar_peak_500_t043.csv`. The submitted version contains 986 predictions in sample order, 763 of them positive. Its SHA-256 is `9fcbbf6d826ce855646c1deb060a0c424580b9b05dd81ea0f73053d5fb3377a6`. To reproduce the analysis as well, start `python -m jupyter lab` in the same environment and run the notebooks in order. In our verification runs with Python 3.14.6 on a 10-core machine, Notebooks 01 to 03 took about 14 seconds together and Notebook 04 about 10 minutes; its grid searches use every available core, so runtime depends on the machine (about 20 minutes on a 14-core Windows laptop). On another operating system or processor, even with the same package versions, some intermediate scores and a few test predictions can differ; Section 4.12 then reports that the file differs from the submission instead of stopping.

To build the final delivery after running the four notebooks from top to bottom, run `python scripts/package_project.py`. It checks that every notebook was executed in order without errors and that the selected CSV matches submission `59252452`. It then writes `Group_04_notebook.zip` with the four notebooks, `src/`, the scripts that rebuild older submissions, the official data, `requirements-final.txt`, this README and the selected CSV. The Portuguese translations of Notebooks 01 and 02 in `study/` are for the group and are not part of the delivery.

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
study/                        # Portuguese translations of Notebooks 01 and 02 for the group (not delivered)
src/history_cleaning.py      # Same-row audit and corrections, written by Notebook 01 (Section 1.11)
src/final_forest.py           # Command-line version of the deployment in Notebook 04 (Section 4.12)
requirements-final.txt       # Versions used for the final notebooks and prediction command
scripts/                     # Rebuilding older Kaggle files, delivery packaging and homework tools
Homework_Group04.pdf          # Two-page intermediate report
Group_04_notebook.zip         # Final delivery package, built locally by scripts/package_project.py (not in Git)
outputs/notebook03/           # Generated metrics, feature lists and submission CSV
outputs/notebook04/           # Scored submission CSVs, including the selected one
```

`data/` contains the original CSV files from the supplied project archive. Do not overwrite these files. Any derived datasets, charts or submissions should go in a local `outputs/` folder, which is intentionally ignored by Git.

## Intermediate homework (October 2026)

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
- `test.csv`: unlabelled future data. It is used for the final predictions and, without fitting anything on it, to describe its purchases in Notebook 01 (including the leak check of Section 1.7) and in Section IV of Notebook 04.
- `clientes.csv`: optional extra customer information; test the impact of joining it through `customer_id`.
- `sample_submission.csv`: template for the Kaggle file, with `ID` and `repeat_purchase_90d` columns.
