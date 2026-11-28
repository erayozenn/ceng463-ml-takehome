"""Preprocessing per model family (Q1c). Each builder returns an UNFITTED ColumnTransformer that is
placed inside a Pipeline, so it is fitted only on TRAIN or on the training part of each CV fold.

| family                | categorical                                  | numeric                                   |
|-----------------------|----------------------------------------------|-------------------------------------------|
| scaled (LR, k-NN, GNB)| one-hot, rare+unseen -> 'infrequent' column  | median impute -> log1p -> standardise     |
| tree (DT, RF, Ada, GB)| one-hot, rare+unseen -> 'infrequent' column  | median impute (GB/AdaBoost reject NaN)    |
| catnb (CategoricalNB) | ordinal codes, unseen -> reserved code 0     | quantile bins (fitted on TRAIN) -> codes  |
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (FunctionTransformer, KBinsDiscretizer, OneHotEncoder, OrdinalEncoder,
                                   StandardScaler)

MIN_FREQ = 20      # categories seen < 20 times in TRAIN are pooled into one 'infrequent' column


def _onehot():
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_FREQ, sparse_output=False)


def _shift_plus_one(a):
    return a + 1


def scaled(cat, num, log=True):
    """For scale-sensitive models: k-NN (distances), logistic regression (penalty), GaussianNB (normality).
    log=False drops the log1p step (used only for the controlled GaussianNB representation comparison, Q2b)."""
    steps = [SimpleImputer(strategy="median")]
    if log:
        steps.append(FunctionTransformer(np.log1p, feature_names_out="one-to-one"))
    steps.append(StandardScaler())
    return ColumnTransformer([
        ("cat", _onehot(), cat),
        ("num", make_pipeline(*steps), num),
    ])


def tree(cat, num):
    """For tree models: thresholds are scale-invariant, so no log/scaling."""
    return ColumnTransformer([
        ("cat", _onehot(), cat),
        ("num", SimpleImputer(strategy="median"), num),
    ])


def catnb(cat, num, n_bins=10):
    """For CategoricalNB: every feature becomes a small integer code >= 0.
    Unknown categories get -1 from the encoder, then +1 makes them 0 (a reserved 'unseen' code)."""
    return make_pipeline(
        ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                   encoded_missing_value=-1), cat),
            ("num", make_pipeline(SimpleImputer(strategy="median"),
                                  KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile",
                                                   quantile_method="averaged_inverted_cdf")), num),
        ]),
        FunctionTransformer(_shift_plus_one),
    )
