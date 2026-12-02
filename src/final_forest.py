"""Refit the selected forest and generate its Kaggle CSV.

The selected model is the client forest plus the purchase month, the weekday and the number of days until
the next peak month (500 trees, threshold 0.43). The earlier 100-tree client forest is kept as the reference model.
"""
from hashlib import sha256
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .history_cleaning import recover_time_intervals, repair_history

TARGET = 'repeat_purchase_90d'
CLIENT_FEATURES = ['country_or_region', 'commercial_region', 'island', 'customer_since_year']
CALENDAR_FEATURES = ['purchase_month', 'purchase_weekday', 'days_to_peak']
REFERENCE_FILE = 'submission_rf_clients_leaf5_t045.csv'
SELECTED_FILE = 'submission_rf_clients_calendar_peak_500_t043.csv'
SELECTED_THRESHOLD = 0.43  # chosen on the three early validation windows


def transaction_columns(frame):
    return frame.columns.drop(['ID', 'customer_id', 'purchase_date', TARGET, 'random_noise']).tolist()


def add_client_features(transactions, clients, *, extra_features=()):
    assert transactions['customer_id'].isin(clients['customer_id']).all()
    joined = transactions.merge(clients[['customer_id', *CLIENT_FEATURES, *extra_features]], on='customer_id',
                                how='left', validate='many_to_one', sort=False)
    joined.index = transactions.index
    assert joined['ID'].equals(transactions['ID'])
    joined['customer_since_year'] = joined['customer_since_year'].astype('string')
    return joined


def peak_months(purchase_dates, count=3):
    """Months with the most purchases. Uses purchase volume only, never the target."""
    return sorted(pd.to_datetime(purchase_dates).dt.month.value_counts().nlargest(count).index.tolist())


def days_to_next_peak(purchase_dates, peaks):
    """Days from each purchase to the first day of the next peak month after the purchase month."""
    values = []
    for day in pd.to_datetime(purchase_dates):
        for step in range(1, 13):
            month = (day.month - 1 + step) % 12 + 1
            year = day.year + (day.month - 1 + step) // 12
            if month in peaks:
                values.append((pd.Timestamp(year, month, 1) - day).days)
                break
    return values


def add_calendar_features(frame, peaks):
    """Purchase month and weekday as categories, and the days until the next peak month.

    The calendar of the coming 90 days is known when the purchase happens, so no future purchases are used.
    """
    date = pd.to_datetime(frame['purchase_date'])
    added = frame.copy()
    added['purchase_month'] = date.dt.month.astype(str)
    added['purchase_weekday'] = date.dt.dayofweek.astype(str)
    added['days_to_peak'] = days_to_next_peak(date, peaks)
    return added


def make_preparation():
    numbers = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler())
    categories = make_pipeline(SimpleImputer(strategy='constant', fill_value='Missing'),
                               OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    return ColumnTransformer([
        ('numbers', numbers, make_column_selector(dtype_include='number')),
        ('categories', categories, make_column_selector(dtype_exclude='number')),
    ])


def client_forest():
    """Reference forest: 100 trees, the first submitted configuration."""
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=5, max_features='sqrt',
                                  random_state=42)


def final_forest():
    """Selected forest: the reference settings with 500 trees."""
    return clone(client_forest()).set_params(n_estimators=500)


def make_geography_preparation(base_columns, geographic_column):
    rare_categories = make_pipeline(
        SimpleImputer(strategy='constant', fill_value='Missing'),
        OneHotEncoder(min_frequency=10, handle_unknown='infrequent_if_exist', sparse_output=False),
    )
    return ColumnTransformer([
        ('original', make_preparation(), base_columns),
        ('geography', rare_categories, [geographic_column]),
    ])


def export_forest(forest, train, test, columns, threshold, sample, path, *, preparation=None):
    model = make_pipeline(make_preparation() if preparation is None else preparation, clone(forest))
    model.fit(train[columns], train[TARGET])
    probability = model.predict_proba(test[columns])[:, 1]
    assert pd.Series(probability).between(0, 1).all()
    assert test['ID'].is_unique and sample['ID'].is_unique and set(test['ID']) == set(sample['ID'])
    labels = pd.Series((probability >= threshold).astype(int), index=test['ID'])
    submission = sample[['ID']].copy()
    submission[TARGET] = submission['ID'].map(labels)
    assert submission.columns.equals(sample.columns) and submission[TARGET].isin([0, 1]).all()
    path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(path, index=False, lineterminator='\n')
    pd.testing.assert_frame_equal(pd.read_csv(path), submission)
    return submission


def _official_rows(data_dir):
    """Read the official files and return cleaned labelled rows, cleaned test rows, base columns and sample."""
    train = pd.read_csv(data_dir / 'train.csv')
    test = pd.read_csv(data_dir / 'test.csv')
    clients = pd.read_csv(data_dir / 'clientes.csv')
    sample = pd.read_csv(data_dir / 'sample_submission.csv')
    columns = transaction_columns(train)

    dates = pd.to_datetime(train['purchase_date'])
    assert dates.isna().equals(train[columns + ['random_noise']].isna().all(axis=1))
    assert train['ID'].is_unique and set(train['ID']).isdisjoint(test['ID'])
    assert dates.max() + pd.Timedelta(days=90) < pd.to_datetime(test['purchase_date']).min()

    def prepare_rows(frame):
        cleaned, _ = repair_history(frame)
        intervals = recover_time_intervals(cleaned)
        cleaned[intervals.columns] = intervals
        return add_client_features(cleaned, clients)

    return prepare_rows(train.loc[dates.notna()]), prepare_rows(test), columns + CLIENT_FEATURES, sample


def write_reference_submission(data_dir, output_dir):
    """The 100-tree client forest submitted first (public F1 0.80798)."""
    train_rows, test_rows, columns, sample = _official_rows(data_dir)
    return export_forest(client_forest(), train_rows, test_rows, columns, 0.45, sample, output_dir / REFERENCE_FILE)


def write_selected_submission(data_dir, output_dir):
    """The selected forest with the calendar inputs and threshold 0.43 (public F1 0.81067)."""
    train_rows, test_rows, columns, sample = _official_rows(data_dir)
    peaks = peak_months(train_rows['purchase_date'])
    return export_forest(final_forest(), add_calendar_features(train_rows, peaks),
                         add_calendar_features(test_rows, peaks), columns + CALENDAR_FEATURES, SELECTED_THRESHOLD, sample,
                         output_dir / SELECTED_FILE)


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    output_dir = root / 'outputs' / 'notebook04'
    result = write_selected_submission(root / 'data', output_dir)
    path = output_dir / SELECTED_FILE
    print(f'{len(result)} predictions written to {path}')
    print('SHA-256:', sha256(path.read_bytes()).hexdigest())
