from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor():
    """
    Build a reusable preprocessing pipeline

    Numeric columns:
        1. Fill missing values using the median
        2. Scale values using StandardScaler

    Categorical columns:
        1. Fill missing values using the most frequent value
        2. Convert categories into numerical columns using OneHotEncoder
    """

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                make_column_selector(dtype_include="number")
            ),
            (
                "categorical",
                categorical_pipeline,
                make_column_selector(dtype_exclude="number")
            )
        ],
        remainder="drop"
    )

    return preprocessor
