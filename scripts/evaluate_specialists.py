"""Compare frequency specialists on the six temporal windows. Run with python -m scripts.evaluate_specialists."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from scripts.evaluate_gap_order import SEEDS, paired_bootstrap, temporal_windows
from scripts.evaluate_svm import classification_metrics
from src.final_forest import CLIENT_FEATURES, TARGET, add_client_features, client_forest, make_preparation, transaction_columns
from src.history_cleaning import recover_time_intervals, repair_history


ROOT = Path(__file__).resolve().parents[1]


def evaluate(purchases, columns):
    """Fit one global benchmark and a fixed HGB / RF pair. The other routes are diagnostic controls."""
    low = purchases['purchase_count_365d'].le(2)
    assert purchases['purchase_count_365d'].notna().all()
    scored = []
    metrics = []
    for period, (train, valid) in enumerate(temporal_windows(purchases['purchase_date']), start=1):
        labels = purchases.loc[valid, TARGET].astype(bool)
        route_low = low.loc[valid]
        assert route_low.any() and (~route_low).any()
        predictions = {seed: {} for seed in SEEDS}
        for group, fit_rows, score_rows in [('all', train, valid),
                                            ('low', train & low, valid & low),
                                            ('high', train & ~low, valid & ~low)]:
            prepare = make_preparation()
            x_train = prepare.fit_transform(purchases.loc[fit_rows, columns])
            x_valid = prepare.transform(purchases.loc[score_rows, columns])
            y_train = purchases.loc[fit_rows, TARGET]
            assert y_train.nunique() == 2
            for seed in SEEDS:
                models = {'RF': client_forest().set_params(random_state=seed)}
                if group in ('all', 'low'):
                    models['HGB'] = HistGradientBoostingClassifier(max_leaf_nodes=15, max_iter=100,
                                                                  early_stopping=False, random_state=seed)
                for name, model in models.items():
                    prob = model.fit(x_train, y_train).predict_proba(x_valid)[:, 1]
                    predictions[seed][group, name] = pd.Series(prob >= 0.45, index=purchases.index[score_rows])
        for seed, fits in predictions.items():
            routes = {
                'Global RF': fits['all', 'RF'],
                'Routed global HGB / RF': fits['all', 'HGB'].where(route_low, fits['all', 'RF']),
                'Local HGB / global RF': fits['all', 'RF'].where(~route_low, fits['low', 'HGB']),
                'Local RF / local RF': pd.concat([fits['low', 'RF'], fits['high', 'RF']]),
                'Local HGB / local RF': pd.concat([fits['low', 'HGB'], fits['high', 'RF']]),
            }
            rows = purchases.loc[valid, ['customer_id']].assign(period=period, seed=seed)
            rows[TARGET] = labels
            for name, prediction in routes.items():
                assert prediction.index.is_unique and prediction.index.sort_values().equals(labels.index.sort_values())
                assert prediction.notna().all()
                rows[name] = prediction.reindex(labels.index).astype(bool)
                metrics.append(dict(period=period, seed=seed, model=name, validation_rows=len(labels),
                                    low_rows=int(route_low.sum()), **classification_metrics(labels, rows[name])))
            scored.append(rows)
    return pd.concat(scored, ignore_index=True), pd.DataFrame(metrics)


def main():
    raw = pd.read_csv(ROOT / 'data/train.csv')
    columns = transaction_columns(raw) + CLIENT_FEATURES
    data, _ = repair_history(raw.loc[raw['purchase_date'].notna()])
    intervals = recover_time_intervals(data)
    data[intervals.columns] = intervals
    data = add_client_features(data, pd.read_csv(ROOT / 'data/clientes.csv'))
    data['purchase_date'] = pd.to_datetime(data['purchase_date'])
    with threadpool_limits(limits=1):
        predictions, metrics = evaluate(data, columns)
        boot = paired_bootstrap(predictions, 'Global RF', 'Local HGB / local RF')
    periods = metrics.pivot_table(index='model', columns='period', values='f1')
    summary = pd.DataFrame({'Early': periods[[1, 2, 3]].mean(axis=1),
                            'Recent': periods[[4, 5, 6]].mean(axis=1), 'All six': periods.mean(axis=1)})
    print(summary.round(6).to_string())
    print(periods.round(5).to_string())
    print(metrics[metrics['seed'].eq(42)].groupby(['model', metrics['period'].le(3)])['f1'].mean().round(6))
    print('Mean error counts per seed across all periods:')
    print(metrics.groupby('model')[['false_positives', 'false_negatives']].sum() / len(SEEDS))
    gain = summary.loc['Local HGB / local RF'] - summary.loc['Global RF']
    print('Specialist gain:', gain.round(6).to_dict())
    print('Customer bootstrap (95% interval, fraction positive):', np.quantile(boot, [.025, .975]), (boot > 0).mean())
    print('Promote:', bool(gain['Early'] > 0 and gain['Recent'] > 0 and gain['All six'] >= .005 and (boot > 0).mean() >= .90))
    output = ROOT / 'outputs' / 'specialists' / 'validation_metrics.csv'
    output.parent.mkdir(exist_ok=True, parents=True)
    metrics.to_csv(output, index=False)


if __name__ == '__main__':
    main()
