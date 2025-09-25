import argparse
import json
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict stroke risk for one record")
    parser.add_argument("--model_dir", type=str, default="models/stroke")
    parser.add_argument("--input_json", type=str, required=True, help="Path to JSON with feature:value pairs")
    args = parser.parse_args()

    model_path = Path(args.model_dir) / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Train first.")

    model = joblib.load(model_path)
    features = load_json(args.input_json)
    df = pd.DataFrame([features])
    prob = float(model.predict_proba(df)[:, 1][0])
    print(json.dumps({"probability": prob}, indent=2))


if __name__ == "__main__":
    main()


