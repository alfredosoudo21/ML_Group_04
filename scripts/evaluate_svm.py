"""Compare an RBF SVM with the selected forest using six temporal windows.

Run from the repository root with python -m scripts.evaluate_svm.
"""
from itertools import product
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.svm import SVC

from scripts.evaluate_gap_order import temporal_windows
from src.final_forest import (
    CLIENT_FEATURES, TARGET, add_client_features, client_forest, make_preparation, transaction_columns,
)
from src.history_cleaning import recover_time_intervals, repair_history


ROOT = Path(__file__).resolve().parents[1]
SVM_GRID = list(product((0.1, 1.0, 10.0), ('scale', 0.01, 0.1)))


def classification_metrics(actual, predicted):
    _, false_positives, false_negatives, _ = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        'f1': f1_score(actual, predicted, zero_division=0),
        'precision': precision_score(actual, predicted, zero_division=0),
        'recall': recall_score(actual, predicted, zero_division=0),
        'false_positives': false_positives,
        'false_negatives': false_negatives,
    }


def evaluate_windows(purchases, columns, windows, settings, first_period, *, progress):
    results = []
    for period, (training, validation) in enumerate(windows, start=first_period):
        x_train = purchases.loc[training, columns]
        x_valid = purchases.loc[validation, columns]
        y_train = purchases.loc[training, TARGET]
        y_valid = purchases.loc[validation, TARGET]
        preparation = make_preparation()
        train_encoded = preparation.fit_transform(x_train)
        valid_encoded = preparation.transform(x_valid)

        window = {
            'period': period,
            'train_rows': len(x_train),
            'validation_rows': len(x_valid),
            'last_training_date': purchases.loc[training, 'purchase_date'].max().date(),
            'first_validation_date': purchases.loc[validation, 'purchase_date'].min().date(),
        }
        forest = client_forest().fit(train_encoded, y_train)
        forest_prediction = forest.predict_proba(valid_encoded)[:, 1] >= 0.45
        results.append({
            **window, 'model': 'Random Forest', 'C': None, 'gamma': None, 'threshold': 0.45,
            **classification_metrics(y_valid, forest_prediction),
        })

        for penalty, gamma in settings:
            svm = SVC(kernel='rbf', C=penalty, gamma=gamma).fit(train_encoded, y_train)
            svm_prediction = svm.predict(valid_encoded)
            results.append({
                **window, 'model': 'SVM RBF', 'C': penalty, 'gamma': gamma, 'threshold': 0.0,
                **classification_metrics(y_valid, svm_prediction),
            })

        if progress:
            print(f'Period {period}: {len(x_train)} training purchases, {len(x_valid)} validation purchases.',
                  flush=True)
    return pd.DataFrame(results)


def compare_svm(purchases, columns, *, progress=False):
    """Select the SVM on the early windows and score its frozen settings on the recent windows."""
    assert len(columns) == 38
    windows = list(temporal_windows(purchases['purchase_date']))
    development = evaluate_windows(
        purchases, columns, windows[:3], SVM_GRID, first_period=1, progress=progress,
    )
    # Stable ties prefer the first configured option in SVM_GRID.
    ranked = (
        development.loc[development['model'].eq('SVM RBF')]
        .groupby(['C', 'gamma'], sort=False)['f1'].mean()
        .sort_values(ascending=False, kind='stable')
    )
    best_penalty, best_gamma = ranked.index[0]
    if progress:
        print('\nSVM grid, mean F1 in the three development periods:')
        print(ranked.round(5).to_string())
        print(f'\nSelected before evaluating the recent periods: C={best_penalty}, gamma={best_gamma}.',
              flush=True)

    recent = evaluate_windows(
        purchases, columns, windows[3:], [(best_penalty, best_gamma)], first_period=4, progress=progress,
    )
    return development, recent, ranked


def run():
    data_dir = ROOT / 'data'
    raw = pd.read_csv(data_dir / 'train.csv')
    clients = pd.read_csv(data_dir / 'clientes.csv')
    columns = transaction_columns(raw) + CLIENT_FEATURES
    purchases, _ = repair_history(raw.loc[raw['purchase_date'].notna()])
    intervals = recover_time_intervals(purchases)
    purchases[intervals.columns] = intervals
    purchases = add_client_features(purchases, clients)
    purchases['purchase_date'] = pd.to_datetime(purchases['purchase_date'])

    development, recent, ranked = compare_svm(purchases, columns, progress=True)
    best_penalty, best_gamma = ranked.index[0]
    chosen = development['C'].eq(best_penalty) & development['gamma'].eq(best_gamma)
    reference = development['model'].eq('Random Forest')
    print('\nDevelopment mean F1, selected settings and seed-42 forest:')
    print(development.loc[chosen | reference].groupby('model')['f1'].mean().round(5).to_string())
    print('\nRecent F1 by period:')
    print(recent.pivot(index='period', columns='model', values='f1').round(5).to_string())
    print('\nRecent mean and error totals:')
    print(recent.groupby('model').agg(
        mean_f1=('f1', 'mean'),
        false_positives=('false_positives', 'sum'),
        false_negatives=('false_negatives', 'sum'),
    ).round(5).to_string())

    output = ROOT / 'outputs' / 'svm' / 'validation_metrics.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([development, recent], ignore_index=True).to_csv(output, index=False)
    print(f'\nSaved metrics to {output.relative_to(ROOT)}')


if __name__ == '__main__':
    run()
