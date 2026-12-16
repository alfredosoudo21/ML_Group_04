"""Write the two calendar comparison files sent to Kaggle (500 trees, seed 42, threshold
0.45).

Notebook 04, Section 4.6.4 compares these inputs on the temporal windows. From the
repository root, python -m scripts.peak_forest rewrites:
  submission_rf_clients_calendar_peak_500_t045.csv  (client forest + month + weekday +
      days_to_peak)
  submission_rf_clients_peak_500_t045.csv           (client forest + days_to_peak)
"""

# Import the libraries used to write the submissions
from hashlib import sha256
from pathlib import Path

import pandas as pd

# Import the model and the data preparation of the project
from src.final_forest import (CALENDAR_FEATURES, CLIENT_FEATURES, TARGET,
                              add_calendar_features, add_client_features, export_forest,
                              final_forest, peak_months, transaction_columns)
from src.history_cleaning import recover_time_intervals, repair_history

# Set the paths used by the script
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / 'outputs' / 'notebook04'


# Prepare train and test with the same steps
def prepare_rows(frame, clients, peaks):
    """
    prepare_rows:
    -------------
        It cleans the purchases and adds the client and calendar inputs

    Args:
    -----
        frame: purchases to prepare
        clients: client file with one row per customer
        peaks: numbers of the peak months

    Returns:
    --------
        Purchases with every input of the model
    """
    cleaned, _ = repair_history(frame)
    intervals = recover_time_intervals(cleaned)
    cleaned[intervals.columns] = intervals
    return add_calendar_features(add_client_features(cleaned, clients), peaks)


# Write both submissions and compare them with the reference
def main():
    """
    main:
    -----
        It trains the final forest with two groups of calendar inputs and saves the
        predictions
    """
    # Load the official files and keep the labelled purchases with a date
    data = ROOT / 'data'
    train = pd.read_csv(data / 'train.csv')
    test = pd.read_csv(data / 'test.csv')
    clients = pd.read_csv(data / 'clientes.csv')
    sample = pd.read_csv(data / 'sample_submission.csv')
    dated = train.loc[train['purchase_date'].notna()]

    # Find the peak months in the labelled purchases only
    peaks = peak_months(dated['purchase_date'])
    print('Peak months by purchase volume in the labelled data:', peaks)

    # Prepare both files and load the reference submission
    train_rows, test_rows = (prepare_rows(dated, clients, peaks),
                             prepare_rows(test, clients, peaks))
    base = transaction_columns(train) + CLIENT_FEATURES
    reference = (pd.read_csv(OUTPUT_DIR / 'submission_rf_clients_leaf5_t045.csv')
                     .set_index('ID')[TARGET])

    # Write one submission for each group of inputs
    for filename, columns in [('submission_rf_clients_calendar_peak_500_t045.csv',
                               base + CALENDAR_FEATURES),
                              ('submission_rf_clients_peak_500_t045.csv',
                               base + ['days_to_peak'])]:
        path = OUTPUT_DIR / filename
        submission = export_forest(final_forest(),
                                   train_rows,
                                   test_rows,
                                   columns,
                                   0.45,
                                   sample,
                                   path)

        # Count the predictions that changed against the reference submission
        new = submission.set_index('ID')[TARGET]
        changed = new.ne(reference.loc[new.index])
        print(f'{filename}: {int(new.sum())} positive | {int(changed.sum())} differ '
              f'from the 0.80798 file ({int((changed & new.eq(1)).sum())} new '
              f'returns, {int((changed & new.eq(0)).sum())} removed) | SHA-256 '
              f'{sha256(path.read_bytes()).hexdigest()[:16]}')


# Run the script only when it is called directly
if __name__ == '__main__':
    main()
