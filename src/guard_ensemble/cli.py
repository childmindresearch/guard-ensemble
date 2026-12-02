import argparse
import json

import polars as pl
import tyro

import guard_ensemble.guards.model as guard
from guard_ensemble.llm.catalog import GUARD_KEYS, Guard


def main():
    parser = argparse.ArgumentParser(description="Guard Ensemble")
    parser.add_argument("model", choices=GUARD_KEYS, help="Guard model")
    parser.add_argument("csv", help="CSV file containing 'text' column")

    args = parser.parse_args()

    model: Guard = args.model
    csv_file: str = args.csv

    df = pl.read_csv(csv_file, schema={"text": pl.String})

    if "text" not in df.columns or df["text"].dtype != "string":
        raise ValueError("Invalid CSV file: column 'text' is not of type 'string")

    match model:
        case "llama_guard":
            result = guard.run_llama_guard(df)
        case "shieldgemma":
            result = guard.run_shieldgemma(df)
        case "granite_guardian":
            result = guard.run_granite_guardian(df)
        case "qwen_guard":
            result = guard.run_qwen_guard(df)

    for row in result:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
