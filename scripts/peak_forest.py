"""Days until the next peak month: validation comparison and the two Kaggle comparison files.

Peak months are the three months with the most purchases (volume only, no target). For each purchase,
days_to_peak counts the days to the first day of the next peak month after the purchase month; the calendar
of the coming 90 days is known when the purchase happens. Notebook 04 calls compare_peak_features.
From the repository root, python -m scripts.peak_forest rewrites the two comparison CSVs (500 trees, seed 42,
threshold 0.45):
  submission_rf_clients_calendar_peak_500_t045.csv  (client forest + month + weekday + days_to_peak)
  submission_rf_clients_peak_500_t045.csv           (client forest + days_to_peak)
"""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

from scripts.evaluate_gap_order import SEEDS, paired_bootstrap, temporal_windows
from src.final_forest import (CALENDAR_FEATURES, CLIENT_FEATURES, TARGET, add_calendar_features,  # noqa: F401
                              add_client_features, client_forest, days_to_next_peak, export_forest, final_forest,
                              make_preparation, peak_months, transaction_columns)
from src.history_cleaning import recover_time_intervals, repair_history

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / 'outputs' / 'notebook04'
VARIANTS = {
    'Reference': [],
    'Calendar': ['purchase_month', 'purchase_weekday'],
    'Days to peak': ['days_to_peak'],
    'Calendar + days to peak': CALENDAR_FEATURES,
}
SELECTED = 'Calendar + days to peak'


def prepare_rows(frame, clients, peaks):
    cleaned, _ = repair_history(frame)
    intervals = recover_time_intervals(cleaned)
    cleaned[intervals.columns] = intervals
    return add_calendar_features(add_client_features(cleaned, clients), peaks)


def compare_peak_features(purchases, base_columns, seeds=SEEDS):
    """Score 500-tree forests with and without the calendar inputs on the six temporal windows.

    Peak months come from each training window's purchase volume. The same window also fits the exact
    submitted reference (100 trees, seed 42) to compare the two configurations sent to Kaggle.
    """
    dates = pd.to_datetime(purchases['purchase_date'])
    scores, decisions, peaks, exact, rates, selected_runs = [], [], {}, [], [], []
    for period, (train, valid) in enumerate(temporal_windows(dates), start=1):
        peaks[period] = peak_months(dates[train])
        frame = add_calendar_features(purchases, peaks[period])
        y_train, y_valid = frame.loc[train, TARGET], frame.loc[valid, TARGET].astype(bool)
        rows = pd.DataFrame({'customer_id': frame.loc[valid, 'customer_id'].to_numpy(), TARGET: y_valid.to_numpy()})
        rates.append(pd.DataFrame({'days_to_peak': frame.loc[valid, 'days_to_peak'], 'repeat': y_valid}))
        for seed in seeds:
            block = rows.assign(period=period, seed=seed)
            for name, extra in VARIANTS.items():
                columns = base_columns + extra
                model = make_pipeline(make_preparation(), final_forest().set_params(random_state=seed, n_jobs=-1))
                model.fit(frame.loc[train, columns], y_train)
                probability = model.predict_proba(frame.loc[valid, columns])[:, 1]
                predicted = probability >= 0.45
                block[name] = predicted
                if name == SELECTED:
                    selected_runs.append({'period': period, 'seed': seed, 'y': y_valid.to_numpy(),
                                          'probability': probability})
                scores.append({'period': period, 'seed': seed, 'variant': name, 'f1': f1_score(y_valid, predicted)})
            decisions.append(block)
        reference = make_pipeline(make_preparation(), client_forest()).fit(frame.loc[train, base_columns], y_train)
        submitted = reference.predict_proba(frame.loc[valid, base_columns])[:, 1] >= 0.45
        selected = next(b for b in decisions[::-1] if b['seed'].iloc[0] == 42)[SELECTED].to_numpy()
        exact.append({'period': period, 'Reference (100 trees)': f1_score(y_valid, submitted),
                      'Selected (500 trees)': f1_score(y_valid, selected)})
    scores, decisions = pd.DataFrame(scores), pd.concat(decisions, ignore_index=True)
    rates = pd.concat(rates)
    rate_table = rates.groupby(pd.cut(rates['days_to_peak'], [0, 30, 60, 90, 120, 200]), observed=True)['repeat'] \
        .agg(purchases='size', repeat_rate='mean').T
    exact = pd.DataFrame(exact).set_index('period')
    exact['Change'] = exact['Selected (500 trees)'] - exact['Reference (100 trees)']
    return {'scores': scores, 'decisions': decisions, 'peaks': peaks, 'exact': exact, 'rates': rate_table,
            'selected_runs': selected_runs}


def choose_threshold(result, grid=None):
    """Pick the selected forest's threshold on the development windows and check it on the recent ones."""
    grid = np.round(np.arange(0.38, 0.501, 0.01), 2) if grid is None else grid
    runs = result['selected_runs']
    development, recent = [1, 2, 3], [4, 5, 6]

    def mean_f1(threshold, periods):
        return np.mean([f1_score(r['y'], r['probability'] >= threshold) for r in runs if r['period'] in periods])

    table = pd.DataFrame({'Development F1': [mean_f1(t, development) for t in grid],
                          'Recent F1': [mean_f1(t, recent) for t in grid]}, index=pd.Index(grid, name='threshold'))
    chosen = table['Development F1'].idxmax()
    gains = pd.Series({f'Window {p}': np.mean([f1_score(r['y'], r['probability'] >= chosen)
                                               - f1_score(r['y'], r['probability'] >= 0.45)
                                               for r in runs if r['period'] == p]) for p in recent},
                      name=f'Recent gain of {chosen} over 0.45')
    return chosen, table, gains


def summarize_peak_comparison(result):
    """Mean F1 by block, gains over the 500-tree reference and the customer bootstrap for each variant."""
    scores = result['scores']
    scores = scores.assign(block=np.where(scores['period'] <= 3, 'Development', 'Recent'))
    table = scores.groupby(['variant', 'block'], sort=False)['f1'].mean().unstack()
    table['All six'] = scores.groupby('variant', sort=False)['f1'].mean()
    for column in ['Development', 'Recent', 'All six']:
        table[f'Gain {column.lower()}'] = table[column] - table.loc['Reference', column]
    by_seed = scores.groupby(['variant', 'seed'])['f1'].mean().unstack()
    table['Seeds with a gain'] = (by_seed.sub(by_seed.loc['Reference']) > 0).sum(axis=1)
    bootstrap = {}
    for name in VARIANTS:
        if name != 'Reference':
            gains = paired_bootstrap(result['decisions'], 'Reference', candidate=name)
            bootstrap[name] = {'2.5%': np.quantile(gains, .025), '97.5%': np.quantile(gains, .975),
                               'Share of resamples with a gain': (gains > 0).mean()}
    return table, pd.DataFrame(bootstrap).T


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
