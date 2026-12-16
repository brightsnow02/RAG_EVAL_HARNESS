"""Score agent traces with Ragas (faithfulness, answer relevancy, context precision/recall)."""
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)

from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

from src.config import results_dir
from src.models import get_embeddings, get_judge_llm

METRIC_COLUMNS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def evaluate_agent_traces(
    records: List[Dict],
    output_csv_path: Optional[str] = None,
    llm=None,
    embeddings=None,
    run_config: Optional[RunConfig] = None,
) -> pd.DataFrame:
    """`records`: dicts with user_input, retrieved_contexts (list[str]), response, reference."""
    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": r["user_input"],
                "retrieved_contexts": list(r["retrieved_contexts"]),
                "response": r["response"],
                "reference": r["reference"],
            }
            for r in records
        ]
    )
    # Few workers + generous retries keep us inside free-tier rate limits.
    run_config = run_config or RunConfig(timeout=240, max_retries=10, max_wait=60, max_workers=2)

    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=LangchainLLMWrapper(llm or get_judge_llm()),
        embeddings=LangchainEmbeddingsWrapper(embeddings or get_embeddings()),
        run_config=run_config,
        raise_exceptions=False,  # a single failed judge call becomes NaN instead of crashing the run
        show_progress=True,
    )
    frame = result.to_pandas()

    out = Path(output_csv_path) if output_csv_path else results_dir() / "agent_evaluation_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows Rs/dash correctly
    return frame
