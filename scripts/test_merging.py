import pandas as pd

from src.ingestion.data_merger import DataMerger


def main():

    customers = pd.DataFrame({
        "CustomerID": [1, 2, 3],
        "CustomerName": ["A", "B", "C"]
    })

    orders = pd.DataFrame({
        "CustomerID": [1, 1, 2],
        "Amount": [500, 300, 700]
    })

    merger = DataMerger()

    for join_type in ["inner", "left", "right", "outer"]:

        print("\nJOIN TYPE:", join_type)

        result = merger.merge_data(
            customers,
            orders,
            join_column="CustomerID",
            how=join_type
        )

        print(result)


if __name__ == "__main__":
    main()