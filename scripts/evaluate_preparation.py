"""Compare histogram boosting preprocessing and random forest feature sets.

Run from the repository root with python -m scripts.evaluate_preparation.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from scripts.evaluate_gap_order import SEEDS, temporal_windows
from scripts.evaluate_svm import classification_metrics
from src.final_forest import (
    CLIENT_FEATURES, TARGET, add_client_features, client_forest, make_geography_preparation,
    make_preparation, transaction_columns,
)
from src.history_cleaning import recover_time_intervals, repair_history


ROOT = Path(__file__).resolve().parents[1]
COUNT_FEATURES = ['prior_purchase_count'] + [f'purchase_count_{days}d' for days in (30, 90, 180, 365)]
EXTRA_CLIENT_FEATURES = ['municipality', 'postal_area']
HISTOGRAM_VARIANTS = (
    ('One-hot + median', False, False),
    ('Native categories', True, False),
    ('Native numeric missing values', False, True),
    ('Both native', True, True),
)


def histogram_preparation(native_categories, native_missing):
    preparation = make_preparation()
    if native_categories:
        preparation.set_params(categories=make_pipeline(
            SimpleImputer(strategy='constant', fill_value='Missing'),
            OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan),
        ))
    if native_missing:
        # Keep the original scaling and indicators. Leave the numerical gaps for the trees.
        preparation.set_params(numbers=make_pipeline(
            make_union(FunctionTransformer(), MissingIndicator(error_on_new=False)),
            StandardScaler(),
        ))
    return preparation


def compare_histogram_preparation(purchases, columns, *, progress=False):
    """Keep the original histogram booster settings and vary the preprocessing only."""
    assert len(columns) == 38
    results = []
    with threadpool_limits(limits=2, user_api='openmp'):
        for period, (train, valid) in enumerate(temporal_windows(purchases['purchase_date']), start=1):
            x_train, x_valid = purchases.loc[train, columns], purchases.loc[valid, columns]
            y_train, y_valid = purchases.loc[train, TARGET], purchases.loc[valid, TARGET]
            for name, native_categories, native_missing in HISTOGRAM_VARIANTS:
                preparation = histogram_preparation(native_categories, native_missing)
                train_values = preparation.fit_transform(x_train)
                valid_values = preparation.transform(x_valid)
                categorical_mask = np.zeros(train_values.shape[1], dtype=bool)
                categorical_mask[preparation.output_indices_['categories']] = native_categories
                model = HistGradientBoostingClassifier(
                    max_iter=100, learning_rate=0.1, max_leaf_nodes=15, early_stopping=False,
                    random_state=42, categorical_features=categorical_mask,
                )
                prediction = model.fit(train_values, y_train).predict_proba(valid_values)[:, 1] >= 0.45
                results.append({
                    'period': period, 'variant': name, 'train_rows': len(y_train),
                    'validation_rows': len(y_valid), 'encoded_columns': train_values.shape[1],
                    **classification_metrics(y_valid, prediction),
                })
            if progress:
                print(f'Histogram boosting: completed period {period}.', flush=True)
    return pd.DataFrame(results)


def forest_scores(name, period, input_count, train_values, valid_values, y_train, y_valid):
    for seed in SEEDS:
        forest = client_forest().set_params(random_state=seed, n_jobs=4).fit(train_values, y_train)
        # Sum tree votes in the same order as the reference prediction command.
        forest.set_params(n_jobs=1)
        prediction = forest.predict_proba(valid_values)[:, 1] >= 0.45
        yield {
            'period': period, 'variant': name, 'seed': seed, 'input_columns': input_count,
            'train_rows': len(y_train), 'validation_rows': len(y_valid),
            **classification_metrics(y_valid, prediction),
        }


def compare_forest_features(purchases, columns, clients, *, progress=False):
    """Compare single-field removals and single-field geographic additions."""
    assert len(columns) == 38
    removed = CLIENT_FEATURES + COUNT_FEATURES
    assert set(removed) <= set(columns)
    client_lookup = clients.set_index('customer_id')
    assert client_lookup.index.is_unique
    assert purchases['customer_id'].isin(client_lookup.index).all()
    with_geography = purchases.join(client_lookup[EXTRA_CLIENT_FEATURES], on='customer_id', validate='many_to_one')
    results = []
    for period, (train, valid) in enumerate(temporal_windows(purchases['purchase_date']), start=1):
        x_train, x_valid = purchases.loc[train, columns], purchases.loc[valid, columns]
        y_train, y_valid = purchases.loc[train, TARGET], purchases.loc[valid, TARGET]
        preparation = make_preparation()
        train_values = preparation.fit_transform(x_train)
        valid_values = preparation.transform(x_valid)
        results.extend(forest_scores(
            'Full forest', period, len(columns), train_values, valid_values, y_train, y_valid,
        ))

        for column in removed:
            preparation = make_preparation()
            without_train = preparation.fit_transform(x_train.drop(columns=column))
            without_valid = preparation.transform(x_valid.drop(columns=column))
            results.extend(forest_scores(
                f'Without {column}', period, len(columns) - 1, without_train, without_valid,
                y_train, y_valid,
            ))

        for column in EXTRA_CLIENT_FEATURES:
            preparation = make_geography_preparation(columns, column)
            geo_train = preparation.fit_transform(with_geography.loc[train])
            geo_valid = preparation.transform(with_geography.loc[valid])
            results.extend(forest_scores(
                f'With {column}', period, len(columns) + 1, geo_train, geo_valid, y_train, y_valid,
            ))

        if progress:
            print(f'Random forest inputs: completed period {period}.', flush=True)
    return pd.DataFrame(results)


def mean_f1_by_block(metrics, reference):
    blocks = metrics['period'].le(3).map({True: 'Development F1', False: 'Recent F1'})
    means = metrics.groupby(['variant', blocks], sort=False)['f1'].mean().unstack()
    means['Development delta'] = means['Development F1'] - means.loc[reference, 'Development F1']
    means['Recent delta'] = means['Recent F1'] - means.loc[reference, 'Recent F1']
    return means[['Development F1', 'Development delta', 'Recent F1', 'Recent delta']]


def run():
    raw = pd.read_csv(ROOT / 'data' / 'train.csv')
    clients = pd.read_csv(ROOT / 'data' / 'clientes.csv')
    columns = transaction_columns(raw) + CLIENT_FEATURES
    purchases, _ = repair_history(raw.loc[raw['purchase_date'].notna()])
    intervals = recover_time_intervals(purchases)
    purchases[intervals.columns] = intervals
    purchases = add_client_features(purchases, clients)
    purchases['purchase_date'] = pd.to_datetime(purchases['purchase_date'])

    output = ROOT / 'outputs' / 'preparation'
    output.mkdir(parents=True, exist_ok=True)
    histogram = compare_histogram_preparation(purchases, columns, progress=True)
    histogram.to_csv(output / 'histogram_metrics.csv', index=False)
    print(mean_f1_by_block(histogram, 'One-hot + median').round(5).to_string(), flush=True)

    forest = compare_forest_features(purchases, columns, clients, progress=True)
    forest.to_csv(output / 'forest_feature_metrics.csv', index=False)
    print(mean_f1_by_block(forest, 'Full forest').round(5).to_string())


if __name__ == '__main__':
    run()
