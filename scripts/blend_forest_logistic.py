"""Write the soft vote of the calendar forest and the optimized logistic regression.

Run from the repository root with python -m scripts.blend_forest_logistic. Both models use the client inputs plus
the purchase month, the weekday and the days to the next peak month. Their return probabilities are averaged with
equal weights, and a return is predicted at 0.40, the threshold chosen for this vote on the three early validation
windows. Validation: +0.0018 mean F1 over the forest at 0.45 across the six windows and four seeds.
"""
from hashlib import sha256
from pathlib import Path

import pandas as pd
from sklearn.pipeline import make_pipeline

from scripts.logistic_max import logistic_model
from scripts.peak_forest import prepare_rows
from src.final_forest import (CALENDAR_FEATURES, CLIENT_FEATURES, TARGET, final_forest, make_preparation, peak_months,
                              transaction_columns)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / 'outputs' / 'notebook04'
OUTPUT = OUTPUT_DIR / 'submission_vote_calendar_forest_logistic_t040.csv'
THRESHOLD = 0.40


def main():
    data = ROOT / 'data'
    train = pd.read_csv(data / 'train.csv')
    test = pd.read_csv(data / 'test.csv')
    clients = pd.read_csv(data / 'clientes.csv')
    sample = pd.read_csv(data / 'sample_submission.csv')
    dated = train.loc[train['purchase_date'].notna()]
    peaks = peak_months(dated['purchase_date'])
    train_rows, test_rows = prepare_rows(dated, clients, peaks), prepare_rows(test, clients, peaks)
    columns = transaction_columns(train) + CLIENT_FEATURES + CALENDAR_FEATURES
    forest = make_pipeline(make_preparation(), final_forest()).fit(train_rows[columns], train_rows[TARGET])
    logistic = logistic_model().fit(train_rows[columns], train_rows[TARGET])
    probability = (forest.predict_proba(test_rows[columns])[:, 1] + logistic.predict_proba(test_rows[columns])[:, 1]) / 2
    labels = pd.Series((probability >= THRESHOLD).astype(int), index=test_rows['ID'])
    submission = sample[['ID']].copy()
    submission[TARGET] = submission['ID'].map(labels)
    assert submission[TARGET].isin([0, 1]).all() and len(submission) == len(sample)
    submission.to_csv(OUTPUT, index=False, lineterminator='\n')
    pd.testing.assert_frame_equal(pd.read_csv(OUTPUT), submission)
    new = submission.set_index('ID')[TARGET]
    print(f'{len(submission)} predictions, {int(new.sum())} positive, written to {OUTPUT}')
    print('SHA-256:', sha256(OUTPUT.read_bytes()).hexdigest()[:16])
    for name in ['submission_rf_clients_calendar_peak_500_t045.csv', 'submission_rf_clients_leaf5_t045.csv']:
        old = pd.read_csv(OUTPUT_DIR / name).set_index('ID')[TARGET].loc[new.index]
        print(f'vs {name}: {int(new.ne(old).sum())} predictions differ')


if __name__ == '__main__':
    main()
