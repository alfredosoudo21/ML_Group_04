"""Compare grouped recursive feature elimination with the full random forest.

Run from the repository root with python -m scripts.evaluate_rfe.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_gap_order import SEEDS, temporal_windows
from scripts.evaluate_svm import classification_metrics
from src.final_forest import (
    CLIENT_FEATURES, TARGET, add_client_features, client_forest, make_preparation, transaction_columns,
)
from src.history_cleaning import recover_time_intervals, repair_history


ROOT = Path(__file__).resolve().parents[1]
FEATURE_COUNTS = (38, 32, 26, 20, 14)


def encoded_sources(preparation):
    """Map each transformed column back to the original variable it represents."""
    numbers, categories = preparation.named_transformers_['numbers'], preparation.named_transformers_['categories']
    numeric = numbers.named_steps['simpleimputer'].get_feature_names_out()
    _, _, categorical_names = preparation.transformers_[1]
    category_sizes = [len(levels) for levels in categories.named_steps['onehotencoder'].categories_]
    return np.concatenate((
        [name.removeprefix('missingindicator_') for name in numeric],
        np.repeat(categorical_names, category_sizes),
    ))


def evaluate_rfe_windows(purchases, columns, windows, path, report_counts, first_period, *, progress):
    results = []
    for period, (train, valid) in enumerate(windows, start=first_period):
        x_train, x_valid = purchases.loc[train, columns], purchases.loc[valid, columns]
        y_train, y_valid = purchases.loc[train, TARGET], purchases.loc[valid, TARGET]
        preparation = make_preparation()
        train_values = preparation.fit_transform(x_train)
        valid_values = preparation.transform(x_valid)
        sources = encoded_sources(preparation)
        assert len(sources) == train_values.shape[1] and set(sources) == set(columns)

        for seed in SEEDS:
            retained = list(columns)
            for position, count in enumerate(path):
                assert len(retained) == count
                keep = np.isin(sources, retained)
                forest = client_forest().set_params(random_state=seed, n_jobs=4).fit(train_values[:, keep], y_train)
                if count in report_counts:
                    forest.set_params(n_jobs=1)
                    prediction = forest.predict_proba(valid_values[:, keep])[:, 1] >= 0.45
                    results.append({
                        'period': period, 'seed': seed, 'feature_count': count,
                        'train_rows': len(y_train), 'validation_rows': len(y_valid),
                        'retained_fields': '|'.join(retained),
                        **classification_metrics(y_valid, prediction),
                    })
                if position + 1 < len(path):
                    # Rank raw variables on training data, keeping their encoded levels together.
                    importance = pd.Series(forest.feature_importances_, index=sources[keep])
                    rank = importance.groupby(level=0, sort=False).sum().sort_values(kind='stable')
                    drop = rank.index[:count - path[position + 1]]
                    retained = [column for column in retained if column not in drop]
        if progress:
            print(f'RFE: completed period {period}.', flush=True)
    return pd.DataFrame(results)


def compare_rfe(purchases, columns, *, progress=False):
    """Choose one reduced feature count on the early windows and freeze it for later evaluation."""
    assert len(columns) == FEATURE_COUNTS[0]
    windows = list(temporal_windows(purchases['purchase_date']))
    development = evaluate_rfe_windows(
        purchases, columns, windows[:3], FEATURE_COUNTS, FEATURE_COUNTS, first_period=1, progress=progress,
    )
    early_means = development.groupby('feature_count')['f1'].mean()
    # Counts are in ascending index order, so exact ties favour fewer inputs.
    chosen_count = int(early_means.drop(index=FEATURE_COUNTS[0]).idxmax())
    if progress:
        print(f'Chosen reduced feature count before recent evaluation: {chosen_count}.', flush=True)
    path = FEATURE_COUNTS[:FEATURE_COUNTS.index(chosen_count) + 1]
    recent = evaluate_rfe_windows(
        purchases, columns, windows[3:], path, (FEATURE_COUNTS[0], chosen_count), first_period=4, progress=progress,
    )
    return development, recent, chosen_count


def retained_frequency(development, recent, chosen_count, columns):
    """Count in how many window and seed fits each original variable was retained."""
    counts = {}
    for label, metrics in [('Development', development), ('Recent', recent)]:
        chosen = metrics.loc[metrics['feature_count'].eq(chosen_count), 'retained_fields']
        counts[f'{label} (of {len(chosen)})'] = (
            chosen.str.split('|').explode().value_counts().reindex(columns, fill_value=0)
        )
    return pd.DataFrame(counts).rename_axis('Variable')


def run():
    raw = pd.read_csv(ROOT / 'data' / 'train.csv')
    clients = pd.read_csv(ROOT / 'data' / 'clientes.csv')
    columns = transaction_columns(raw) + CLIENT_FEATURES
    purchases, _ = repair_history(raw.loc[raw['purchase_date'].notna()])
    intervals = recover_time_intervals(purchases)
    purchases[intervals.columns] = intervals
    purchases = add_client_features(purchases, clients)
    purchases['purchase_date'] = pd.to_datetime(purchases['purchase_date'])

    development, recent, chosen_count = compare_rfe(purchases, columns, progress=True)
    print('\nDevelopment mean F1 by raw feature count:')
    print(development.groupby('feature_count')['f1'].mean().round(5).to_string())
    print('\nRecent F1 by period and in total:')
    recent_scores = recent.groupby(['period', 'feature_count'])['f1'].mean().unstack()
    recent_scores.loc['Mean'] = recent_scores.mean()
    print(recent_scores.round(5).to_string())
    print('\nRetained variables across windows and seeds:')
    print(retained_frequency(development, recent, chosen_count, columns).to_string())

    output = ROOT / 'outputs' / 'preparation' / 'rfe_metrics.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([development, recent], ignore_index=True).to_csv(output, index=False)
    print(f'\nSaved metrics to {output.relative_to(ROOT)}')


if __name__ == '__main__':
    run()
