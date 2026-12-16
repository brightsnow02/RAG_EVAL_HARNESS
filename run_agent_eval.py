"""Run the agent over the golden dataset and score it with Ragas.

    python run_agent_eval.py                      # agent picks the retriever
    python run_agent_eval.py --strategy dense     # force simple chunks + dense search
    python run_agent_eval.py --strategy hybrid    # force semantic chunks + hybrid + rerank
    python run_agent_eval.py --limit 3            # quick smoke test (3 questions)
    python run_agent_eval.py --compare            # table of all saved runs
"""
import argparse
import json
from pathlib import Path
import sys
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd

from src.agent.graph import build_agent, run_question
from src.agent.tools import STRATEGY_TOOLS
from src.config import ConfigError, golden_dataset_path, results_dir
from src.dataset import load_golden_dataset
from src.eval.ragas_evaluator import METRIC_COLUMNS, evaluate_agent_traces


def compare_saved_runs():
    rows = {}
    for strategy in STRATEGY_TOOLS:
        path = results_dir() / f"eval_{strategy}.csv"
        if path.exists():
            frame = pd.read_csv(path, encoding="utf-8-sig")
            rows[strategy] = frame[[c for c in METRIC_COLUMNS if c in frame]].mean(numeric_only=True)
    if not rows:
        print("No saved runs yet. Run: python run_agent_eval.py --strategy dense  (then hybrid / agent)")
        return
    print(pd.DataFrame(rows).T.round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=str(golden_dataset_path()))
    parser.add_argument("--strategy", choices=list(STRATEGY_TOOLS), default="agent")
    parser.add_argument("--limit", type=int, default=None, help="only use the first N questions")
    parser.add_argument("--compare", action="store_true", help="print a comparison of saved runs and exit")
    args = parser.parse_args()

    if args.compare:
        compare_saved_runs()
        return

    print(f"1. Loading dataset from {args.dataset}...")
    rows = load_golden_dataset(args.dataset)
    if args.limit:
        rows = rows[: args.limit]
    print(f"   {len(rows)} questions, strategy = {args.strategy}")

    agent = build_agent(tools=STRATEGY_TOOLS[args.strategy])

    print("2. Running the agent and capturing retrieval traces...")
    records, skipped = [], 0
    for i, row in enumerate(rows, start=1):
        print(f"   [{i}/{len(rows)}] {row['user_input'][:80]}")
        try:
            run = run_question(agent, row["user_input"])
        except ConfigError:
            raise  # missing key / DB: fail fast with a clear message
        except Exception as exc:
            if not records and i == 1:
                raise  # the very first call failing means bad key/model/quota - say so loudly
            skipped += 1
            print(f"   ! skipped ({type(exc).__name__}: {str(exc)[:120]})")
            continue
        records.append(
            {
                "user_input": row["user_input"],
                "retrieved_contexts": run.contexts or ["No tool was invoked by the agent."],
                "response": run.answer,
                "reference": row["reference"],
            }
        )

    if not records:
        sys.exit("No questions were answered - check your API key / quota.")
    if skipped:
        print(f"   WARNING: {skipped} question(s) skipped because of errors.")

    print("3. Evaluating with Ragas (judge calls are rate-limited, this can take a while)...")
    out = results_dir() / f"eval_{args.strategy}.csv"
    frame = evaluate_agent_traces(records, output_csv_path=str(out))

    print("\n================ AGENT EVALUATION RESULTS ================")
    means = frame[[c for c in METRIC_COLUMNS if c in frame]].mean(numeric_only=True)
    print(means.round(3).to_string())
    print(f"\nPer-question results saved to {out}")

    metric_cols = [c for c in METRIC_COLUMNS if c in frame.columns]
    eval_items = []
    for idx, rec in enumerate(records):
        row_scores = {}
        if idx < len(frame):
            for col in metric_cols:
                val = frame.iloc[idx][col]
                if pd.notna(val):
                    row_scores[col] = round(float(val), 4)
        eval_items.append(
            {
                "question": rec["user_input"],
                "answer": rec["response"],
                "reference": rec.get("reference", ""),
                "contexts": rec["retrieved_contexts"],
                "scores": row_scores,
            }
        )

    payload = {
        "strategy": args.strategy,
        "summary_metrics": {
            col: float(means.get(col, 0.0)) for col in METRIC_COLUMNS
        },
        "results": eval_items,
    }

    output_path = Path("data/agent_eval_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved evaluation report to {output_path}")


if __name__ == "__main__":
    try:
        main()
    except ConfigError as err:
        sys.exit(f"\nConfiguration problem: {err}")