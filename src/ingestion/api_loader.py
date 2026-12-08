import requests
import pandas as pd


class APIDataLoader:

    def fetch_data(self, url, timeout=10):

        try:
            response = requests.get(
                url,
                timeout=timeout
            )

            response.raise_for_status()

            data = response.json()

            if isinstance(data, list):
                return pd.json_normalize(data)

            if isinstance(data, dict):
                return pd.json_normalize(data)

            print("API returned an unsupported JSON structure.")
            return pd.DataFrame()

        except requests.exceptions.Timeout:
            print("API request timed out.")

        except requests.exceptions.HTTPError as error:
            print(f"HTTP error: {error}")

        except requests.exceptions.RequestException as error:
            print(f"Request error: {error}")

        except ValueError:
            print("API response was not valid JSON.")

        return pd.DataFrame()