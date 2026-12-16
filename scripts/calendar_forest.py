"""Write submission 58829753 (Notebook 04, Section 4.11) from the repository root with
python -m scripts.calendar_forest.

Reference client forest with the purchase month and weekday as categories, 500 trees and
threshold 0.45. The selected submission file is left untouched.
"""

# Import the libraries used to write the submission
from hashlib import sha256
from pathlib import Path

import pandas as pd

# Import the model and the data preparation of the project
from src.final_forest import (CLIENT_FEATURES, TARGET, add_client_features,
                              client_forest, export_forest, transaction_columns)
from src.history_cleaning import recover_time_intervals, repair_history

# Set the paths and the calendar inputs of this submission
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / 'outputs' / 'notebook04'
OUTPUT = OUTPUT_DIR / 'submission_rf_clients_calendar_500_t045.csv'
CALENDAR = ['purchase_month', 'purchase_weekday']


# Prepare train and test with the same steps
def prepare_rows(frame, clients):
    """
    prepare_rows:
    -------------
        It cleans the purchases and adds the client and calendar inputs

    Args:
    -----
        frame: purchases to prepare
        clients: client file with one row per customer

    Returns:
    --------
        Purchases with every input of the model
    """
    # Repair the history and recover the missing intervals
    cleaned, _ = repair_history(frame)
    intervals = recover_time_intervals(cleaned)
    cleaned[intervals.columns] = intervals

    # Add the client data and treat the month and the weekday as categories
    joined = add_client_features(cleaned, clients)
    date = pd.to_datetime(joined['purchase_date'])
    joined['purchase_month'] = date.dt.month.astype(str)
    joined['purchase_weekday'] = date.dt.dayofweek.astype(str)
    return joined


# Write the submission and compare it with the earlier files
def main():
    """
    main:
    -----
        It trains the forest with the calendar inputs and saves its predictions
    """
    # Load the official files and confirm that every test purchase has a date
    data = ROOT / 'data'
    train = pd.read_csv(data / 'train.csv')
    test = pd.read_csv(data / 'test.csv')
    clients = pd.read_csv(data / 'clientes.csv')
    sample = pd.read_csv(data / 'sample_submission.csv')
    assert pd.to_datetime(test['purchase_date']).notna().all()

    # Select the inputs and the labelled purchases with a date
    columns = transaction_columns(train) + CLIENT_FEATURES + CALENDAR
    dated = train.loc[train['purchase_date'].notna()]

    # Train the forest and write the submission
    forest = client_forest().set_params(n_estimators=500)
    submission = export_forest(forest,
                               prepare_rows(dated, clients),
                               prepare_rows(test, clients),
                               columns,
                               0.45,
                               sample,
                               OUTPUT)

    # Show the summary and the digest that identifies the exact content of the file
    print(f'{len(submission)} predictions, {int(submission[TARGET].sum())} positive, '
          f'written to {OUTPUT}')
    print('SHA-256:', sha256(OUTPUT.read_bytes()).hexdigest())

    # Count the predictions that changed against the files that exist in the folder
    new = submission.set_index('ID')[TARGET]
    for name in ['submission_rf_clients_leaf5_t045.csv', 'ML_Group_04_Version08.csv']:
        path = OUTPUT_DIR / name
        if path.exists():
            old = pd.read_csv(path).set_index('ID')[TARGET].loc[new.index]
            changed = new.ne(old)
            print(f'vs {name}: {int(changed.sum())} predictions differ '
                  f'({int((changed & new.eq(1)).sum())} new returns, '
                  f'{int((changed & new.eq(0)).sum())} removed)')


# Run the script only when it is called directly
if __name__ == '__main__':
    main()
