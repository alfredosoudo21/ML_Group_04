"""Open-ended analyses for Notebook 04, Section IV.

purchase_timing: whether the peak months reflect timing within a customer or a different mix of customers.
score_noise: how far chance can move public (690) and private (296) F1, and how the test mix shifts its level.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from scripts.evaluate_gap_order import temporal_windows

TARGET = 'repeat_purchase_90d'
PEAKS = (3, 7, 11)
BANDS = ([-1, 0, 2, 5, 11, np.inf], ['0', '1 to 2', '3 to 5', '6 to 11', '12+'])


def purchase_timing(purchases, peaks=PEAKS):
    """Repeat rate in peak months: overall, through the mix of customers and within the same customer."""
    month = purchases['purchase_date'].dt.month
    peak = month.isin(peaks)
    target = purchases[TARGET]
    customer = purchases['customer_id']
    customer_rate = target.groupby(customer).transform('mean')
    customer_peak_share = peak.astype(float).groupby(customer).transform('mean')
    x, y = peak.astype(float) - customer_peak_share, target - customer_rate
    effect = pd.Series({
        'Repeat rate after a peak-month purchase': target[peak].mean(),
        'Repeat rate after a purchase in another month': target[~peak].mean(),
        'Raw difference': target[peak].mean() - target[~peak].mean(),
        'Usual repeat rate of the buyers, peak months': customer_rate[peak].mean(),
        'Usual repeat rate of the buyers, other months': customer_rate[~peak].mean(),
        'Difference within the same customer': (x * y).sum() / (x ** 2).sum(),
    }, name='Value')
    rows = purchases.sort_values(['customer_id', 'purchase_date'])
    following = rows.groupby('customer_id')[['purchase_date', 'prior_purchase_count']].shift(-1)
    immediate = (following['prior_purchase_count'].sub(rows['prior_purchase_count']).eq(1)
                 & following['purchase_date'].gt(rows['purchase_date']))
    gap = (following['purchase_date'] - rows['purchase_date']).dt.days[immediate]
    after_peak = rows['purchase_date'].dt.month.isin(peaks)[immediate]
    intervals = pd.DataFrame({
        'Consecutive purchase pairs': [int(after_peak.sum()), int((~after_peak).sum())],
        'Median days to the next purchase': [gap[after_peak].median(), gap[~after_peak].median()],
        'Next purchase within 90 days': [gap[after_peak].le(90).mean(), gap[~after_peak].le(90).mean()],
    }, index=['Purchase in a peak month', 'Purchase in another month'])
    return effect, intervals


def score_noise(result, purchases, test_frame, threshold=0.43, public_rule=0.77941, public_selected=0.81067,
                draws=5000, seed=0):
    """Chance variation of F1 on leaderboard-sized samples and the effect of the test purchase mix.

    Uses the recent windows of compare_peak_features: the calendar forest (seed 42) at the chosen threshold
    against the 500-tree reference without calendar inputs (seed 42, threshold 0.45).
    """
    dates = pd.to_datetime(purchases['purchase_date'])
    windows = list(temporal_windows(dates))
    parts, selected, reference = [], [], []
    for period in (4, 5, 6):
        valid = windows[period - 1][1]
        run = next(r for r in result['selected_runs'] if r['period'] == period and r['seed'] == 42)
        block = result['decisions']
        paired = block.loc[(block['period'] == period) & (block['seed'] == 42)]
        validation = purchases.loc[valid]
        assert np.array_equal(run['y'], validation[TARGET].to_numpy())
        assert np.array_equal(paired['customer_id'].to_numpy(), validation['customer_id'].to_numpy())
        assert np.array_equal(paired[TARGET].to_numpy(), run['y'])
        parts.append(validation)
        selected.append(run['probability'] >= threshold)
        reference.append(paired['Reference'].to_numpy())
    part = pd.concat(parts)
    actual = part[TARGET].to_numpy()
    selected, reference = np.concatenate(selected), np.concatenate(reference)
    rule = part['purchase_count_365d'].ge(3).to_numpy()

    rng = np.random.default_rng(seed)

    def sample_f1(prediction, index):
        p, t = prediction[index], actual[index]
        tp, fp, fn = (p & (t == 1)).sum(1), (p & (t == 0)).sum(1), (~p & (t == 1)).sum(1)
        return 2 * tp / (2 * tp + fp + fn)

    noise = []
    for label, size in [('Public leaderboard (70%)', 690), ('Private leaderboard (30%)', 296)]:
        index = np.array([rng.choice(len(actual), size, replace=False) for _ in range(draws)])
        a, b = sample_f1(selected, index), sample_f1(reference, index)
        noise.append({'Leaderboard': label, 'Purchases': size, 'SD of one F1': a.std(),
                      'SD of the difference between the two forests': (a - b).std(),
                      'Draws where selected F1 is lower': np.mean(a < b)})
    noise = pd.DataFrame(noise).set_index('Leaderboard')
    full_gain = f1_score(actual, selected) - f1_score(actual, reference)

    edges, labels = BANDS
    valid_band = pd.cut(part['purchase_count_365d'], edges, labels=labels)
    test_band = pd.cut(test_frame['purchase_count_365d'], edges, labels=labels)
    mix = pd.DataFrame({
        'Recent validation %': valid_band.value_counts(normalize=True) * 100,
        'Test %': test_band.value_counts(normalize=True) * 100,
        'Recent repeat rate %': pd.Series(actual, index=part.index).groupby(valid_band, observed=True).mean() * 100,
    }).loc[labels]
    weight = valid_band.map(test_band.value_counts(normalize=True) / valid_band.value_counts(normalize=True)) \
        .astype(float).to_numpy()

    def weighted_f1(prediction):
        tp = (weight * (prediction & (actual == 1))).sum()
        fp = (weight * (prediction & (actual == 0))).sum()
        fn = (weight * (~prediction & (actual == 1))).sum()
        return 2 * tp / (2 * tp + fp + fn)

    levels = pd.DataFrame({
        'Recent validation': [f1_score(actual, rule), f1_score(actual, selected)],
        'Reweighted to the test mix': [weighted_f1(rule), weighted_f1(selected)],
        'Public leaderboard': [public_rule, public_selected],
    }, index=['Three-purchase rule (sample submission)', 'Selected forest'])
    return noise, full_gain, mix, levels
