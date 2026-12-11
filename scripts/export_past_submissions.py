"""Reproduce the five historical CSVs listed in Notebook 04, Section 4.11."""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from src.final_forest import (
    CLIENT_FEATURES, _official_rows, client_forest, export_forest, make_geography_preparation,
)


COUNT_FEATURES = ['prior_purchase_count'] + [f'purchase_count_{days}d' for days in (30, 90, 180, 365)]


def purchase_rhythm(frame):
    gap = frame['prior_mean_gap_days']
    usable = frame['prior_purchase_count'].ge(2) & gap.gt(0)
    return frame['days_since_previous_purchase'] / gap.where(usable)


def write_past_submissions(data_dir, output_dir):
    train, test, columns, sample = _official_rows(data_dir)
    for frame in (train, test):
        frame['recency_over_mean_gap'] = purchase_rhythm(frame)
    transactions = [name for name in columns if name not in CLIENT_FEATURES]
    vote = VotingClassifier([
        ('RF', client_forest()),
        ('LR', LogisticRegression(max_iter=10000, random_state=42)),
        ('KNN', KNeighborsClassifier(n_neighbors=5)),
    ], voting='soft')
    variants = [
        ('rf_transactions_rhythm_leaf10', client_forest().set_params(min_samples_leaf=10, max_features=0.5),
         transactions + ['recency_over_mean_gap']),
        ('rf_clients_rhythm_leaf5', client_forest(), columns + ['recency_over_mean_gap']),
        ('rf_clients_without_counts_leaf5', client_forest(), [c for c in columns if c not in COUNT_FEATURES]),
        ('vote_rf_lr_knn', vote, columns),
    ]
    for name, model, inputs in variants:
        export_forest(model, train, test, inputs, 0.45, sample, output_dir / f'submission_{name}_t045.csv')

    postal_area = pd.read_csv(data_dir / 'clientes.csv').set_index('customer_id')['postal_area']
    for frame in (train, test):
        frame['postal_area'] = frame['customer_id'].map(postal_area)
    export_forest(client_forest(), train, test, columns + ['postal_area'], 0.45, sample,
                  output_dir / 'submission_rf_clients_postal_area_leaf5_t045.csv',
                  preparation=make_geography_preparation(columns, 'postal_area'))


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    write_past_submissions(root / 'data', root / 'outputs' / 'notebook04')
