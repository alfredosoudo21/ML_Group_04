"""Reproduce the five historical CSVs listed in Notebook 04, Section 4.11."""

# Import the libraries used to rebuild the submissions
from pathlib import Path

import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# Import the model and the data preparation of the project
from src.final_forest import (CLIENT_FEATURES, _official_rows, client_forest,
                              export_forest, make_geography_preparation)


# List the count columns that one of the submissions leaves out
COUNT_FEATURES = (['prior_purchase_count']
                  + [f'purchase_count_{days}d' for days in (30, 90, 180, 365)])


# Compare the time since the last purchase with the usual interval of the customer
def purchase_rhythm(frame):
    """
    purchase_rhythm:
    ----------------
        It calculates the recency divided by the mean gap between purchases

        Note: The ratio is missing for customers with fewer than two previous purchases

    Args:
    -----
        frame: purchases with the history columns

    Returns:
    --------
        Ratio of each purchase
    """
    gap = frame['prior_mean_gap_days']
    usable = frame['prior_purchase_count'].ge(2) & gap.gt(0)
    return frame['days_since_previous_purchase'] / gap.where(usable)


# Rebuild the earlier submissions, so every public score can be checked
def write_past_submissions(data_dir, output_dir):
    """
    write_past_submissions:
    -----------------------
        It writes the five submissions sent before the selected one

    Args:
    -----
        data_dir: folder with the official files
        output_dir: folder that receives the submissions
    """
    # Prepare the data and add the purchase rhythm to both files
    train, test, columns, sample = _official_rows(data_dir)
    for frame in (train, test):
        frame['recency_over_mean_gap'] = purchase_rhythm(frame)
    transactions = [name for name in columns if name not in CLIENT_FEATURES]

    # Create the vote between the forest, the logistic regression and the nearest
    # neighbours
    vote = VotingClassifier([('RF', client_forest()),
                             ('LR',
                              LogisticRegression(max_iter=10000, random_state=42)),
                             ('KNN', KNeighborsClassifier(n_neighbors=5))],
                            voting='soft')

    # List the model and the inputs of each submission
    variants = [('rf_transactions_rhythm_leaf10',
                 client_forest().set_params(min_samples_leaf=10, max_features=0.5),
                 transactions + ['recency_over_mean_gap']),
                ('rf_clients_rhythm_leaf5',
                 client_forest(),
                 columns + ['recency_over_mean_gap']),
                ('rf_clients_without_counts_leaf5',
                 client_forest(),
                 [c for c in columns if c not in COUNT_FEATURES]),
                ('vote_rf_lr_knn', vote, columns)]

    # Write the first four submissions with the same threshold
    for name, model, inputs in variants:
        export_forest(model,
                      train,
                      test,
                      inputs,
                      0.45,
                      sample,
                      output_dir / f'submission_{name}_t045.csv')

    # Add the postal area, which needs a preparation that groups the rare categories
    postal_area = (pd.read_csv(data_dir / 'clientes.csv')
                       .set_index('customer_id')['postal_area'])
    for frame in (train, test):
        frame['postal_area'] = frame['customer_id'].map(postal_area)
    export_forest(client_forest(),
                  train,
                  test,
                  columns + ['postal_area'],
                  0.45,
                  sample,
                  output_dir / 'submission_rf_clients_postal_area_leaf5_t045.csv',
                  preparation=make_geography_preparation(columns, 'postal_area'))


# Run the script only when it is called directly
if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    write_past_submissions(root / 'data', root / 'outputs' / 'notebook04')
