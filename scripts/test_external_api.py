from src.ingestion.api_loader import APIDataLoader


def main():

    loader = APIDataLoader()

    url = "https://jsonplaceholder.typicode.com/users"

    df = loader.fetch_data(url)

    if df.empty:
        print("No API data received.")
        return

    print("\nAPI DATA")
    print(df.head())

    print("\nShape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())


if __name__ == "__main__":
    main()