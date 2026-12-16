"""Refit the selected forest and generate its Kaggle CSV.

The selected model is the client forest plus the purchase month, the weekday and the
number of days until the next peak month (500 trees, threshold 0.43). The earlier
100-tree client forest is kept as the reference model.
"""

# Import the libraries used to train the forest and write the submission
from hashlib import sha256
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Import the cleaning rules written by Notebook 01
from .history_cleaning import recover_time_intervals, repair_history

# Name the target and the inputs once, so every script uses the same columns
TARGET = 'repeat_purchase_90d'
CLIENT_FEATURES = ['country_or_region', 'commercial_region', 'island',
                   'customer_since_year']
CALENDAR_FEATURES = ['purchase_month', 'purchase_weekday', 'days_to_peak']

# Set the names of the two submission files and the selected threshold
REFERENCE_FILE = 'submission_rf_clients_leaf5_t045.csv'
SELECTED_FILE = 'submission_rf_clients_calendar_peak_500_t043.csv'
SELECTED_THRESHOLD = 0.43  # Chosen on the three early validation windows


# Select the transaction inputs in one place, so no script uses an identifier by mistake
def transaction_columns(frame):
    """
    transaction_columns:
    --------------------
        It finds the transaction columns that the model can use

        Note: The identifiers, the date, the target and random_noise are left out

    Args:
    -----
        frame: purchases from train.csv

    Returns:
    --------
        List with the names of the transaction inputs
    """
    return frame.columns.drop(['ID', 'customer_id', 'purchase_date', TARGET,
                               'random_noise']).tolist()


# Join the client data in one function, so train and test follow the same steps
def add_client_features(transactions, clients, *, extra_features=()):
    """
    add_client_features:
    --------------------
        It adds the client columns to each purchase

        Note: The number and the order of the purchases do not change

    Args:
    -----
        transactions: purchases that receive the client columns
        clients: client file with one row per customer
        extra_features: other client columns to add

    Returns:
    --------
        Purchases with the client columns
    """
    # Confirm that each purchase has a client before the merge
    assert transactions['customer_id'].isin(clients['customer_id']).all()
    joined = transactions.merge(clients[['customer_id',
                                         *CLIENT_FEATURES,
                                         *extra_features]],
                                on='customer_id',
                                how='left',
                                validate='many_to_one',
                                sort=False)

    # Confirm that the order did not change and treat the entry year as a category
    joined.index = transactions.index
    assert joined['ID'].equals(transactions['ID'])
    joined['customer_since_year'] = joined['customer_since_year'].astype('string')
    return joined


# Find the busiest months, which define the calendar peaks
def peak_months(purchase_dates, count=3):
    """
    peak_months:
    ------------
        It finds the months with the most purchases

        Note: Only the purchase volume is used, never the target

    Args:
    -----
        purchase_dates: dates of the training purchases
        count: number of months to keep

    Returns:
    --------
        Sorted list with the number of each busy month
    """
    return sorted(pd.to_datetime(purchase_dates).dt
                                                .month
                                                .value_counts()
                                                .nlargest(count)
                                                .index
                                                .tolist())


# Measure how far each purchase is from the next busy period
def days_to_next_peak(purchase_dates, peaks):
    """
    days_to_next_peak:
    ------------------
        It counts the days from each purchase to the first day of the next peak month

        Note: Only the months after the purchase month are considered

    Args:
    -----
        purchase_dates: dates of the purchases
        peaks: numbers of the peak months

    Returns:
    --------
        List with the number of days of each purchase
    """
    # Check the next 12 months in order and stop at the first peak month
    values = []
    for day in pd.to_datetime(purchase_dates):
        for step in range(1, 13):
            month = (day.month - 1 + step) % 12 + 1
            year = day.year + (day.month - 1 + step) // 12
            if month in peaks:
                values.append((pd.Timestamp(year, month, 1) - day).days)
                break
    return values


# Add the calendar inputs to any file in the same way
def add_calendar_features(frame, peaks):
    """
    add_calendar_features:
    ----------------------
        It adds the purchase month and weekday as categories, and the days until the
        next peak month

        Note: The calendar of the coming 90 days is known when the purchase happens, so
        no future purchases are used

    Args:
    -----
        frame: purchases with their date
        peaks: numbers of the peak months

    Returns:
    --------
        Copy of the purchases with the three calendar inputs
    """
    date = pd.to_datetime(frame['purchase_date'])
    added = frame.copy()
    added['purchase_month'] = date.dt.month.astype(str)
    added['purchase_weekday'] = date.dt.dayofweek.astype(str)
    added['days_to_peak'] = days_to_next_peak(date, peaks)
    return added


# Prepare every model in the same way, so the comparison is fair
def make_preparation():
    """
    make_preparation:
    -----------------
        It creates the step that fills, scales and encodes the inputs

        Note: The values are learned from the training purchases only

    Returns:
    --------
        Preparation step that is not fitted yet
    """
    # Prepare each type of column in a different way
    numbers = make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                            StandardScaler())
    categories = make_pipeline(SimpleImputer(strategy='constant', fill_value='Missing'),
                               OneHotEncoder(handle_unknown='ignore',
                                             sparse_output=False))

    # Choose the columns by type, so the same function accepts any group of inputs
    return ColumnTransformer([('numbers',
                               numbers,
                               make_column_selector(dtype_include='number')),
                              ('categories',
                               categories,
                               make_column_selector(dtype_exclude='number'))])


# Keep the settings of the reference forest in one place
def client_forest():
    """
    client_forest:
    --------------
        It creates the reference forest with 100 trees, the first submitted
        configuration

    Returns:
    --------
        Random forest that is not fitted yet
    """
    return RandomForestClassifier(n_estimators=100,
                                  min_samples_leaf=5,
                                  max_features='sqrt',
                                  random_state=42)


# Keep the settings of the selected forest in one place
def final_forest():
    """
    final_forest:
    -------------
        It creates the selected forest, with the reference settings and 500 trees

    Returns:
    --------
        Random forest that is not fitted yet
    """
    return clone(client_forest()).set_params(n_estimators=500)


# Prepare the geographic columns in a separate step, since they have many categories
def make_geography_preparation(base_columns, geographic_column):
    """
    make_geography_preparation:
    ---------------------------
        It adds one geographic column to the usual preparation

        Note: Categories with fewer than 10 training purchases are grouped together

    Args:
    -----
        base_columns: usual inputs of the model
        geographic_column: geographic column to add

    Returns:
    --------
        Preparation step that is not fitted yet
    """
    rare_categories = make_pipeline(SimpleImputer(strategy='constant',
                                                  fill_value='Missing'),
                                    OneHotEncoder(min_frequency=10,
                                                  handle_unknown='infrequent_if_exist',
                                                  sparse_output=False))
    return ColumnTransformer([('original', make_preparation(), base_columns),
                              ('geography', rare_categories, [geographic_column])])


# Create every submission with the same steps and checks
def export_forest(forest,
                  train,
                  test,
                  columns,
                  threshold,
                  sample,
                  path,
                  *,
                  preparation=None):
    """
    export_forest:
    --------------
        It trains a model on the labelled purchases and saves its test predictions

    Args:
    -----
        forest: model to train
        train: labelled purchases
        test: test purchases
        columns: inputs of the model
        threshold: lowest probability that counts as a repeat
        sample: submission example
        path: path of the CSV file
        preparation: preparation step, or None to use the usual one

    Returns:
    --------
        Submission with the ID and the predicted class
    """
    # Train on all the given purchases and predict the test
    model = make_pipeline(make_preparation() if preparation is None else preparation,
                          clone(forest))
    model.fit(train[columns], train[TARGET])
    probability = model.predict_proba(test[columns])[:, 1]

    # Confirm that the probabilities are valid and that the test has the expected IDs
    assert pd.Series(probability).between(0, 1).all()
    assert (test['ID'].is_unique
            and sample['ID'].is_unique
            and set(test['ID']) == set(sample['ID']))

    # Follow the order of the submission example by matching the ID
    labels = pd.Series((probability >= threshold).astype(int), index=test['ID'])
    submission = sample[['ID']].copy()
    submission[TARGET] = submission['ID'].map(labels)
    assert (submission.columns.equals(sample.columns)
            and submission[TARGET].isin([0, 1]).all())

    # Save the submission and read it again to confirm that nothing changed
    path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(path, index=False, lineterminator='\n')
    pd.testing.assert_frame_equal(pd.read_csv(path), submission)
    return submission


# Prepare the official files once, so every submission starts from the same data
def _official_rows(data_dir):
    """
    _official_rows:
    ---------------
        It reads the official files and cleans the labelled rows and the test rows

    Args:
    -----
        data_dir: folder with the official files

    Returns:
    --------
        Labelled rows, test rows, names of the base columns and submission example
    """
    # Load the official files and find the transaction inputs
    train = pd.read_csv(data_dir / 'train.csv')
    test = pd.read_csv(data_dir / 'test.csv')
    clients = pd.read_csv(data_dir / 'clientes.csv')
    sample = pd.read_csv(data_dir / 'sample_submission.csv')
    columns = transaction_columns(train)

    # Confirm that the rows without a date are empty and that no test ID is in train
    dates = pd.to_datetime(train['purchase_date'])
    assert dates.isna().equals(train[columns + ['random_noise']].isna().all(axis=1))
    assert train['ID'].is_unique and set(train['ID']).isdisjoint(test['ID'])
    assert (dates.max() + pd.Timedelta(days=90)
            < pd.to_datetime(test['purchase_date']).min())

    # Clean both files with the same steps
    def prepare_rows(frame):
        """
        prepare_rows:
        -------------
            It repairs the history, recovers the intervals and adds the client data

        Args:
        -----
            frame: purchases to clean

        Returns:
        --------
            Clean purchases with the client columns
        """
        cleaned, _ = repair_history(frame)
        intervals = recover_time_intervals(cleaned)
        cleaned[intervals.columns] = intervals
        return add_client_features(cleaned, clients)

    # Use only the purchases with a date, since the others have no data
    return (prepare_rows(train.loc[dates.notna()]),
            prepare_rows(test),
            columns + CLIENT_FEATURES,
            sample)


# Reproduce the first submission, which is the reference for the gains
def write_reference_submission(data_dir, output_dir):
    """
    write_reference_submission:
    ---------------------------
        It writes the submission of the 100-tree client forest (public F1 0.80798)

    Args:
    -----
        data_dir: folder with the official files
        output_dir: folder that receives the submission

    Returns:
    --------
        Submission with the ID and the predicted class
    """
    train_rows, test_rows, columns, sample = _official_rows(data_dir)
    return export_forest(client_forest(),
                         train_rows,
                         test_rows,
                         columns,
                         0.45,
                         sample,
                         output_dir / REFERENCE_FILE)


# Reproduce the selected submission
def write_selected_submission(data_dir, output_dir):
    """
    write_selected_submission:
    --------------------------
        It writes the submission of the selected forest, with the calendar inputs and
        threshold 0.43 (public F1 0.81067)

    Args:
    -----
        data_dir: folder with the official files
        output_dir: folder that receives the submission

    Returns:
    --------
        Submission with the ID and the predicted class
    """
    # Find the peak months in the labelled purchases only
    train_rows, test_rows, columns, sample = _official_rows(data_dir)
    peaks = peak_months(train_rows['purchase_date'])
    return export_forest(final_forest(),
                         add_calendar_features(train_rows, peaks),
                         add_calendar_features(test_rows, peaks),
                         columns + CALENDAR_FEATURES,
                         SELECTED_THRESHOLD,
                         sample,
                         output_dir / SELECTED_FILE)


# Write the selected submission when this file runs as a program
if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    output_dir = root / 'outputs' / 'notebook04'
    result = write_selected_submission(root / 'data', output_dir)
    path = output_dir / SELECTED_FILE

    # Show the path and the digest that identifies the exact content of the file
    print(f'{len(result)} predictions written to {path}')
    print('SHA-256:', sha256(path.read_bytes()).hexdigest())
