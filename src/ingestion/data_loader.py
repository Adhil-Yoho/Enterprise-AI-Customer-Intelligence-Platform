import json
from pathlib import Path

import pandas as pd


class DataLoader:

    def load_csv(self, file_path):
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        return pd.read_csv(file_path)

    def load_excel(self, file_path):
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        return pd.read_excel(file_path)

    def load_json(self, file_path):
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, list):
            return pd.json_normalize(data)

        if isinstance(data, dict):
            return pd.json_normalize(data)

        raise ValueError("JSON must contain a list or dictionary.")

    def load_file(self, file_path):
        file_path = Path(file_path)
        extension = file_path.suffix.lower()

        if extension == ".csv":
            return self.load_csv(file_path)

        if extension in [".xlsx", ".xls"]:
            return self.load_excel(file_path)

        if extension == ".json":
            return self.load_json(file_path)

        raise ValueError(
            f"Unsupported structured data format: {extension}"
        )