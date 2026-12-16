"""Load a golden dataset (JSON array or JSON-lines) with old or new column names."""
import json
from pathlib import Path
from typing import Dict, List

QUESTION_KEYS = ("user_input", "question")
ANSWER_KEYS = ("reference", "ground_truth")


def _first(record: dict, keys) -> str:
    for key in keys:
        if record.get(key):
            return str(record[key])
    return ""


def load_golden_dataset(path) -> List[Dict[str, str]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Golden dataset not found: {path}\n"
            "Use the bundled data/golden_dataset.json or create one with: python -m src.generate_testset"
        )
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"{path} is empty.")

    try:
        data = json.loads(text)
        records = data if isinstance(data, list) else [data]
    except json.JSONDecodeError:  # JSON-lines
        records = [json.loads(line) for line in text.splitlines() if line.strip()]

    rows = []
    for record in records:
        question, reference = _first(record, QUESTION_KEYS), _first(record, ANSWER_KEYS)
        if question and reference:
            rows.append({"user_input": question, "reference": reference})
    if not rows:
        raise ValueError(f"No (question, reference answer) pairs found in {path}.")
    return rows
