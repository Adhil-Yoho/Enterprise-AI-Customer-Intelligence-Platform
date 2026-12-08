import pandas as pd


class DataMerger:

    def merge_data(
        self,
        left_df,
        right_df,
        join_column,
        how="inner"
    ):

        if join_column not in left_df.columns:
            raise ValueError(
                f"{join_column} not found in left dataset"
            )

        if join_column not in right_df.columns:
            raise ValueError(
                f"{join_column} not found in right dataset"
            )

        if how not in ["inner", "left", "right", "outer"]:
            raise ValueError("Unsupported join type")

        return pd.merge(
            left_df,
            right_df,
            on=join_column,
            how=how
        )