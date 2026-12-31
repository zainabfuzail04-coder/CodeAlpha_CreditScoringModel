"""Feature engineering helpers shared between training and inference."""

import numpy as np
import pandas as pd

ENGINEERED_FEATURES = [
    "interest_burden",
    "employment_to_age",
    "credit_history_to_age",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with engineered credit-risk ratio features.

    Division by zero is converted to NaN so the pipeline imputer handles it.
    Missing input values remain NaN.
    """
    out = df.copy()
    income = out["person_income"].replace(0, np.nan)
    age = out["person_age"].replace(0, np.nan)

    out["interest_burden"] = (out["loan_amnt"] * out["loan_int_rate"] / 100) / income
    out["employment_to_age"] = out["person_emp_length"] / age
    out["credit_history_to_age"] = out["cb_person_cred_hist_length"] / age

    for col in ENGINEERED_FEATURES:
        out[col] = out[col].replace([np.inf, -np.inf], np.nan)

    return out
