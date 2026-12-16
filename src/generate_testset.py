"""Optional: synthesize a NEW golden dataset with Ragas.

    python -m src.generate_testset --docs 12 --size 10

A ready-made dataset already ships in data/golden_dataset.json, so you only need
this to create more questions. Ragas builds a knowledge graph with many LLM calls
per document, so on a free API key keep --docs small. Output goes to
data/golden_dataset_generated.json (the curated file is never overwritten).
"""
import argparse
import random
import warnings

warnings.filterwarnings("ignore")

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from ragas import RunConfig
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset import TestsetGenerator

from src.config import ROOT, raw_data_dir
from src.models import get_embeddings, get_judge_llm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=12, help="how many documents to sample")
    parser.add_argument("--size", type=int, default=10, help="how many questions to generate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=1500, help="skip very short documents")
    args = parser.parse_args()

    print(f"1. Loading raw Markdown documents from {raw_data_dir()}...")
    docs = DirectoryLoader(
        str(raw_data_dir()), glob="**/*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
    ).load()
    docs = [d for d in docs if len(d.page_content) >= args.min_chars]
    if not docs:
        print("No suitable documents found! Run: python download_data.py")
        return
    random.Random(args.seed).shuffle(docs)
    docs = docs[: args.docs]
    print(f"   Using {len(docs)} documents.")

    print("2. Initialising models...")
    generator = TestsetGenerator(
        llm=LangchainLLMWrapper(get_judge_llm()),
        embedding_model=LangchainEmbeddingsWrapper(get_embeddings()),
    )

    print("3. Building the knowledge graph and synthesising Q&A pairs (slow on free tiers)...")
    dataset = generator.generate_with_langchain_docs(
        docs,
        testset_size=args.size,
        run_config=RunConfig(timeout=240, max_retries=10, max_wait=60, max_workers=2),
        raise_exceptions=False,
    )

    out = ROOT / "data" / "golden_dataset_generated.json"
    dataset.to_pandas().to_json(out, orient="records", lines=True, force_ascii=False)
    print(f"Success! Saved to {out}")
    print("Use it with:  python run_agent_eval.py --dataset data/golden_dataset_generated.json")


if __name__ == "__main__":
    main()
