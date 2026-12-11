"""Write the two calendar comparison files sent to Kaggle (500 trees, seed 42, threshold 0.45).

Notebook 04, Section 4.6.4 compares these inputs on the temporal windows. From the repository root,
python -m scripts.peak_forest rewrites:
  submission_rf_clients_calendar_peak_500_t045.csv  (client forest + month + weekday + days_to_peak)
  submission_rf_clients_peak_500_t045.csv           (client forest + days_to_peak)
"""
from hashlib import sha256
from pathlib import Path

import pandas as pd

from src.final_forest import (CALENDAR_FEATURES, CLIENT_FEATURES, TARGET, add_calendar_features,
                              add_client_features, export_forest, final_forest, peak_months, transaction_columns)
from src.history_cleaning import recover_time_intervals, repair_history

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / 'outputs' / 'notebook04'


def prepare_rows(frame, clients, peaks):
    cleaned, _ = repair_history(frame)
    intervals = recover_time_intervals(cleaned)
    cleaned[intervals.columns] = intervals
    return add_calendar_features(add_client_features(cleaned, clients), peaks)


def main():
    data = ROOT / 'data'
    train = pd.read_csv(data / 'train.csv')
    test = pd.read_csv(data / 'test.csv')
    clients = pd.read_csv(data / 'clientes.csv')
    sample = pd.read_csv(data / 'sample_submission.csv')
    dated = train.loc[train['purchase_date'].notna()]
    peaks = peak_months(dated['purchase_date'])
    print('Peak months by purchase volume in the labelled data:', peaks)
    train_rows, test_rows = prepare_rows(dated, clients, peaks), prepare_rows(test, clients, peaks)
    base = transaction_columns(train) + CLIENT_FEATURES
    reference = pd.read_csv(OUTPUT_DIR / 'submission_rf_clients_leaf5_t045.csv').set_index('ID')[TARGET]
    for filename, columns in [
        ('submission_rf_clients_calendar_peak_500_t045.csv', base + CALENDAR_FEATURES),
        ('submission_rf_clients_peak_500_t045.csv', base + ['days_to_peak']),
    ]:
        path = OUTPUT_DIR / filename
        submission = export_forest(final_forest(), train_rows, test_rows, columns, 0.45, sample, path)
        new = submission.set_index('ID')[TARGET]
        changed = new.ne(reference.loc[new.index])
        print(f'{filename}: {int(new.sum())} positive | {int(changed.sum())} differ from the 0.80798 file '
              f'({int((changed & new.eq(1)).sum())} new returns, {int((changed & new.eq(0)).sum())} removed) '
              f'| SHA-256 {sha256(path.read_bytes()).hexdigest()[:16]}')


if __name__ == '__main__':
    main()
