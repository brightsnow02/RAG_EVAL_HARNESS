"""Offline smoke tests: no API key, no network, no model downloads."""
import os

import pandas as pd
import pytest

from src.config import SEMANTIC_COLLECTION, SIMPLE_COLLECTION, ConfigError, golden_dataset_path
from src.dataset import load_golden_dataset
from tests.conftest import clear_caches
from tests.fakes import AlwaysFailingModel, ScriptedToolModel


# ----------------------------------------------------------------- config / models
def test_missing_api_key_gives_clear_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    from src.models import get_llm

    with pytest.raises(ConfigError, match="GOOGLE_API_KEY"):
        get_llm()


def test_llm_factory_builds_gemini_and_openai(monkeypatch):
    from src.models import get_llm

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-key-for-offline-test")
    assert type(get_llm()).__name__ == "ChatGoogleGenerativeAI"

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    assert type(get_llm()).__name__ == "ChatOpenAI"


# --------------------------------------------------------------------------- data
def test_golden_dataset_loads():
    rows = load_golden_dataset(golden_dataset_path())
    assert len(rows) >= 10
    assert all(r["user_input"] and r["reference"] for r in rows)


def test_dataset_loader_accepts_json_array_and_old_column_names(tmp_path):
    path = tmp_path / "old.json"
    path.write_text('[{"question": "Q1?", "ground_truth": "A1"}]', encoding="utf-8")
    assert load_golden_dataset(path) == [{"user_input": "Q1?", "reference": "A1"}]


def test_empty_dataset_is_reported(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_golden_dataset(path)


# ----------------------------------------------------------------- ingest + dense
def test_collections_are_populated(built_db):
    from src.retriever.dense import get_vectorstore

    assert get_vectorstore(SIMPLE_COLLECTION)._collection.count() > 1000
    assert get_vectorstore(SEMANTIC_COLLECTION)._collection.count() > 200


def test_semantic_chunks_respect_size_cap(built_db):
    from src.retriever.dense import get_vectorstore

    texts = get_vectorstore(SEMANTIC_COLLECTION).get()["documents"]
    assert max(len(t) for t in texts) <= 1500


def test_dense_retriever_finds_tyre_doc(built_db):
    from src.retriever.dense import get_dense_retriever

    docs = get_dense_retriever(SIMPLE_COLLECTION, k=4).invoke("Where are the spare tyre and toolkit in an Aventro hatchback?")
    assert any("Change a Tyre" in d.metadata["source"] for d in docs)


def test_reingest_replaces_instead_of_duplicating(built_db):
    from src import ingest
    from src.chunking.simple import simple_chunks
    from src.models import get_embeddings
    from src.retriever.dense import get_vectorstore

    before = get_vectorstore(SIMPLE_COLLECTION)._collection.count()
    ingest.store_chunks(SIMPLE_COLLECTION, simple_chunks(built_db["docs"]), get_embeddings())
    clear_caches()
    assert get_vectorstore(SIMPLE_COLLECTION)._collection.count() == before


def test_embedding_mismatch_is_detected(built_db, monkeypatch):
    from src.retriever import dense

    clear_caches()
    monkeypatch.setattr(dense, "embedding_signature", lambda: "local:some-other-model")
    with pytest.raises(dense.RetrievalSetupError, match="python -m src.ingest"):
        dense.get_vectorstore(SIMPLE_COLLECTION)
    clear_caches()


def test_missing_collection_is_reported(built_db):
    from src.retriever import dense

    clear_caches()
    with pytest.raises(dense.RetrievalSetupError, match="python -m src.ingest"):
        dense.get_vectorstore("does_not_exist")


# ------------------------------------------------------------------------- hybrid
def test_hybrid_rerank_retriever(built_db):
    from src.offline import LexicalScorer
    from src.retriever.hybrid_rerank import get_hybrid_rerank_retriever

    retriever = get_hybrid_rerank_retriever(SEMANTIC_COLLECTION, top_n=3, scorer=LexicalScorer())
    docs = retriever.invoke("maximum towing speed Aventro")
    assert 1 <= len(docs) <= 3
    assert all("rerank_score" in d.metadata for d in docs)
    assert any("Tow" in d.metadata["source"] for d in docs)


# --------------------------------------------------------------------------- agent
def test_agent_runs_tool_and_captures_contexts(built_db, monkeypatch):
    from src.agent.graph import build_agent, run_question
    from src.agent.tools import STRATEGY_TOOLS
    from src.offline import LexicalScorer
    from src.retriever import hybrid_rerank

    monkeypatch.setattr(hybrid_rerank, "_default_scorer", lambda name: LexicalScorer())
    clear_caches()

    agent = build_agent(
        tools=STRATEGY_TOOLS["hybrid"],
        llm=ScriptedToolModel(tool_name="search_hybrid_rerank_db", final_text="25 km/h"),
    )
    run = run_question(agent, "What is the maximum speed allowed when towing an Aventro car?")
    assert run.answer == "25 km/h"
    assert run.tools_used == ["search_hybrid_rerank_db"]
    assert run.contexts and all(isinstance(c, str) for c in run.contexts)
    assert any("25 km/h" in c for c in run.contexts)


def test_agent_dense_tool_path(built_db):
    from src.agent.graph import build_agent, run_question
    from src.agent.tools import STRATEGY_TOOLS

    agent = build_agent(
        tools=STRATEGY_TOOLS["dense"],
        llm=ScriptedToolModel(tool_name="search_simple_vector_db", final_text="ok"),
    )
    run = run_question(agent, "What is the web check-in window for CloudWay 24?")
    assert run.tools_used == ["search_simple_vector_db"]
    assert len(run.contexts) == 4


# -------------------------------------------------------------------------- ragas
def test_ragas_wiring_accepts_our_schema():
    """Runs the real ragas.evaluate() with a model that always fails: every score is NaN,
    but this proves the dataset schema, metric names and wrappers are valid."""
    from ragas import RunConfig

    from src.eval.ragas_evaluator import METRIC_COLUMNS, evaluate_agent_traces
    from src.offline import HashingEmbeddings

    frame = evaluate_agent_traces(
        [
            {
                "user_input": "What is the maximum towing speed?",
                "retrieved_contexts": ["Maximum speed should not exceed 25 km/h."],
                "response": "25 km/h",
                "reference": "The maximum towing speed should not exceed 25 km/h.",
            }
        ],
        output_csv_path=os.path.join(os.environ.get("TMPDIR", "/tmp"), "ragas_wiring_test.csv"),
        llm=AlwaysFailingModel(),
        embeddings=HashingEmbeddings(),
        run_config=RunConfig(timeout=20, max_retries=1, max_wait=1, max_workers=1),
    )
    assert isinstance(frame, pd.DataFrame) and len(frame) == 1
    for column in METRIC_COLUMNS:
        assert column in frame.columns
