import pandas as pd


class DataCleaner:

    def clean_dataframe(self, df):

        cleaned_df = df.copy()

        cleaned_df.columns = (
            cleaned_df.columns
            .astype(str)
            .str.strip()
        )

        text_columns = cleaned_df.select_dtypes(
            include=["object", "string"]
        ).columns

        for column in text_columns:
            cleaned_df[column] = (
                cleaned_df[column]
                .astype("string")
                .str.strip()
            )

            cleaned_df[column] = cleaned_df[column].replace(
                r"^\s*$",
                pd.NA,
                regex=True
            )

        duplicates_before = cleaned_df.duplicated().sum()

        cleaned_df = cleaned_df.drop_duplicates()

        duplicates_removed = duplicates_before

        print(f"Duplicate rows removed: {duplicates_removed}")
        print(f"Rows remaining: {len(cleaned_df)}")

        return cleaned_df