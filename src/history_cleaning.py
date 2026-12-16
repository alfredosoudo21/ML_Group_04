"""Audit and repair purchase-history fields using only the current row.

These rules do not fit statistics, inspect the target, combine customers or use
future purchases. Unknown values remain NaN for training-fold imputation.
"""

# Import the libraries used by the cleaning rules
import numpy as np
import pandas as pd

# Accept very small differences, since decimal calculations are not exact
TOLERANCE = 1e-6


# Compare two columns only where both have a value
def _different(left, right):
    """
    _different:
    -----------
        It marks the rows where two columns have different values

        Note: Absent operands are ignored and floating-point arithmetic noise is
        tolerated

    Args:
    -----
        left: first column to compare
        right: second column to compare

    Returns:
    --------
        Boolean column, True where the two values are different
    """
    return (left.notna()
            & right.notna()
            & ~np.isclose(left, right, rtol=0, atol=TOLERANCE))


# Find the invalid values and calculate their possible replacements
def _rules(frame):
    """
    _rules:
    -------
        It checks the history columns of each row against each other

        Note: Only the current row is used, so no future purchase is needed

    Args:
    -----
        frame: purchases with the history columns

    Returns:
    --------
        Table with the invalid values, the mean, the maximum and the annual spend
        implied by each row
    """
    # Read the history columns and calculate the mean implied by the total and the count
    n = frame['prior_purchase_count']
    total = frame['prior_total_spend']
    mean = total.div(n.where(n > 0))
    minimum = frame['prior_min_purchase_value']
    maximum = frame['prior_max_purchase_value']
    sd = frame['prior_std_purchase_value']

    # A conservative upper bound valid for either population or sample SD. For n=1 the
    # sole purchase is both the total and the maximum
    max_limit = mean + sd * np.sqrt((n - 1).clip(lower=0))

    # Mark the maximum as invalid when it contradicts the other history columns
    invalid_max = ((maximum > total + TOLERANCE)
                   | ((n == 1) & _different(maximum, total))
                   | ((n >= 2) & (maximum > max_limit + TOLERANCE))
                   | (maximum < minimum - TOLERANCE)
                   | (maximum < mean - TOLERANCE))
    valid_max = maximum.mask(invalid_max)

    # Read the count and the spend of the last 365 days
    count365 = frame['purchase_count_365d']
    spend365 = frame['spend_365d']

    # Nested windows with equal counts contain exactly the same purchases
    candidates = {'zero': pd.Series(0., index=frame.index).where(count365 == 0),
                  'all_history': total.where(count365 == n)}
    for window in [180, 90, 30]:
        candidates[str(window)] = (frame[f'spend_{window}d']
                                       .where(count365
                                              == frame[f'purchase_count_{window}d']))
    candidates = pd.DataFrame(candidates)

    # Stop if two sources give different annual values, since we could not choose one
    if ((candidates.max(axis=1) - candidates.min(axis=1)) > TOLERANCE).any():
        raise ValueError('Conflicting same-row sources for annual spend; inspect '
                         'these rows.')

    # Keep the first available source of the annual spend
    annual_value = candidates.bfill(axis=1).iloc[:, 0]

    # Mark the annual spend as invalid when it breaks a logical limit
    invalid_annual = ((spend365 < 0)
                      | spend365.eq(1_000_000_000)
                      | (spend365 > total + TOLERANCE)
                      | (spend365 < frame['spend_180d'] - TOLERANCE)
                      | (spend365 > count365 * valid_max + TOLERANCE)
                      | (spend365 < count365 * minimum - TOLERANCE)
                      | _different(spend365, annual_value))

    # Join the checks of all columns in one table
    flags = pd.DataFrame({
        'days_since_previous_purchase': frame['days_since_previous_purchase'] < 0,
        'prior_mean_gap_days': frame['prior_mean_gap_days'] < 0,
        'prior_mean_purchase_value': _different(frame['prior_mean_purchase_value'],
                                                mean),
        'prior_max_purchase_value': invalid_max,
        'spend_365d': invalid_annual
    }, index=frame.index)

    # Calculate the maximum only for one or two purchases, where it is exact
    max_value = pd.Series(np.nan, index=frame.index)
    max_value.loc[n == 1] = total
    max_value.loc[n == 2] = total - minimum
    return flags, mean, max_value, annual_value


# Give access to the checks without the replacement values
def history_violations(frame):
    """
    history_violations:
    -------------------
        It finds the logical inconsistencies of each history column

        Note: The order of the input rows is preserved

    Args:
    -----
        frame: purchases with the history columns

    Returns:
    --------
        Boolean table, True where a value is invalid
    """
    return _rules(frame)[0]


# Repair the history columns and count each correction
def repair_history(frame):
    """
    repair_history:
    ---------------
        It returns a repaired copy and never overwrites the supplied frame

        Note: Trusted operands are prior counts, totals, minima, standard deviations and
        the 30/90/180-day windows, checked separately in Notebook 01. Reconstruction
        restores identities, so it is not a fitted estimate of an unknown value

    Args:
    -----
        frame: purchases with the history columns

    Returns:
    --------
        Repaired copy of the purchases and the number of corrections of each type
    """
    # Find the invalid values before changing a copy of the data
    flags, mean, max_value, annual_value = _rules(frame)
    cleaned = frame.copy()

    # Rebuild the mean when it is wrong or missing and the row allows it
    missing_mean = frame['prior_mean_purchase_value'].isna() & mean.notna()
    mean_repair = flags['prior_mean_purchase_value'] | missing_mean
    cleaned.loc[mean_repair, 'prior_mean_purchase_value'] = mean

    # Remove the invalid maximum and rebuild it only where it is exact
    invalid_max = flags['prior_max_purchase_value']
    max_repair = invalid_max & max_value.notna()
    cleaned.loc[invalid_max, 'prior_max_purchase_value'] = np.nan
    cleaned.loc[max_repair, 'prior_max_purchase_value'] = max_value

    # Remove the invalid annual spend and recover it from an equal window
    invalid_annual = flags['spend_365d']
    missing_annual = frame['spend_365d'].isna()
    annual_repair = (invalid_annual | missing_annual) & annual_value.notna()
    cleaned.loc[invalid_annual, 'spend_365d'] = np.nan
    cleaned.loc[annual_repair, 'spend_365d'] = annual_value

    # Remove the negative intervals, since time between purchases cannot be negative
    for column in ['days_since_previous_purchase', 'prior_mean_gap_days']:
        cleaned.loc[flags[column], column] = np.nan

    # Check the actual returned copy, not only the proposed replacement values
    if history_violations(cleaned).any().any():
        raise AssertionError('Historical identities remain inconsistent after repair.')

    # Confirm that customers without history still have no mean
    if not cleaned.loc[frame['prior_purchase_count'].eq(0),
                       'prior_mean_purchase_value'].isna().all():
        raise AssertionError('A mean must stay undefined for customers without '
                             'history.')

    # Count the invalid values and the corrections for the quality report
    summary = flags.sum().astype(int).rename(index=lambda c: 'Invalid: ' + c)
    extra = pd.Series({'Distinct rows with invalid values': int(flags.any(axis=1)
                                                                     .sum()),
                       'Missing mean reconstructed': int(missing_mean.sum()),
                       'Invalid maximum reconstructed': int(max_repair.sum()),
                       'Invalid maximum left missing': int((invalid_max & ~max_repair)
                                                               .sum()),
                       'Invalid annual spend reconstructed': int((invalid_annual
                                                                  & annual_repair)
                                                                 .sum()),
                       'Missing annual spend reconstructed': int((missing_annual
                                                                  & annual_repair)
                                                                 .sum()),
                       'Invalid annual spend left missing': int((invalid_annual
                                                                 & ~annual_repair)
                                                                .sum()),
                       'Remaining audited violations': 0},
                      dtype=int)
    return cleaned, pd.concat([summary, extra])


# Fill the missing time intervals that the same row can explain
def recover_time_intervals(frame):
    """
    recover_time_intervals:
    -----------------------
        It calculates the missing recency and mean gap from the other time columns

        Note: The observed values are never replaced

    Args:
    -----
        frame: purchases with the history columns

    Returns:
    --------
        Table with the recency and the mean gap after the recovery
    """
    # Read the columns that describe the timing of the previous purchases
    count = frame['prior_purchase_count']
    tenure = frame['customer_tenure_days']
    recency = frame['days_since_previous_purchase']
    mean_gap = frame['prior_mean_gap_days']

    # Calculate the recency and the mean gap from the customer tenure
    known_recency = (tenure - (count - 1) * mean_gap).where(count >= 2)
    known_recency = known_recency.mask(count == 1, tenure)
    known_gap = (tenure - recency) / (count - 1).where(count >= 2)

    # Confirm that the formulas agree with the values that we can observe
    for observed, derived in [(recency, known_recency), (mean_gap, known_gap)]:
        overlap = observed.notna() & derived.notna()
        assert (observed[overlap] - derived[overlap]).abs().lt(1e-6).all()

    # Fill only the missing values
    return pd.DataFrame({'days_since_previous_purchase': recency.fillna(
                             known_recency.round()
                         ),
                         'prior_mean_gap_days': mean_gap.fillna(known_gap)})
