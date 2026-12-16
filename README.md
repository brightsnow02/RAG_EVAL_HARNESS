# RAG Evaluation Harness

Benchmarks retrieval strategies for a RAG agent and scores them with **Ragas**.

```
data/raw (234 markdown docs)
   |-- simple chunking   (500 chars / 50 overlap)  --> Chroma: simple_collection   --> dense search
   '-- semantic chunking (percentile 90)           --> Chroma: semantic_collection --> BM25 + dense (RRF) + cross-encoder rerank
                                   |
                     LangGraph agent (picks a retrieval tool, answers from the retrieved text)
                                   |
        Ragas: faithfulness - answer relevancy - context precision - context recall
```

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

copy .env.example .env        # then open .env and paste your NEW free Gemini key
python -m src.ingest          # builds ./chroma_db  (first run downloads a ~130 MB embedding model)
python run_agent_eval.py --limit 3     # quick check on 3 questions
python run_agent_eval.py               # full run on the 14 bundled questions
```

macOS / Linux: `python3 -m venv .venv && source .venv/bin/activate`, `cp .env.example .env`.

Get a free key at <https://aistudio.google.com/apikey>.

## Commands

| Command | What it does |
|---|---|
| `python -m src.ingest` | (Re)builds both Chroma collections. `--only simple` / `--only semantic` for one. |
| `python run_agent_eval.py` | Agent chooses the retriever, results -> `results/eval_agent.csv` |
| `python run_agent_eval.py --strategy dense` | Force simple chunks + dense search |
| `python run_agent_eval.py --strategy hybrid` | Force semantic chunks + hybrid + rerank |
| `python run_agent_eval.py --compare` | Table of all saved runs (simple vs semantic comparison) |
| `python -m src.generate_testset --docs 12 --size 10` | Optional: synthesise more questions with Ragas |
| `python -m pytest` | Offline tests (no API key / network needed) |
| `python download_data.py` | Re-download the corpus (already bundled) |

## Free tier notes

* **LLM** (agent + Ragas judge): Gemini free key, model `gemini-flash-lite-latest` (an alias that
  follows Google's newest Flash-Lite, so it doesn't break when a model version is retired; Flash-Lite
  has the most generous free quota). All calls go through one shared rate limiter (`LLM_RPM`, default 8/min).
  A full run is ~170 LLM calls, so expect roughly 20 minutes on the free tier.
* **Embeddings**: run **locally** (`BAAI/bge-small-en-v1.5`) - free and no quota. Gemini's free embedding
  quota is far too small for this corpus (the semantic chunker alone embeds >10k sentences).
* **Reranker**: local `BAAI/bge-reranker-base` (~1.1 GB, downloaded once). For a lighter download set
  `RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2` in `.env`.

## Switching to a paid / different API later

Only `.env` changes, no code:

```ini
LLM_PROVIDER=openai            # any OpenAI-compatible API: OpenAI, Groq, OpenRouter, Ollama...
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-4o-mini
OPENAI_BASE_URL=               # e.g. https://api.groq.com/openai/v1 (leave empty for OpenAI)
# and/or for embeddings:
EMBEDDING_PROVIDER=gemini      # or openai
```

Optional `JUDGE_MODEL` lets Ragas use a stronger model than the agent. **If you change the embedding
provider/model you must re-run `python -m src.ingest`** - the code detects a mismatch and tells you.

## What was broken and how it was fixed

| Problem in the original | Fix |
|---|---|
| **Google API key hard-coded** in `run_agent_eval.py` | Removed. Keys live only in `.env` (git-ignored). **Revoke the old key** - see below. |
| `retriever.as_rettriever`, `presist_directory`, `embeddings_function`, `model_compressor` typos | Rewrote retrievers (`src/retriever/`). |
| Dense retriever used `models/embedding-001`, ingest used `gemini-embedding-001` (different vector spaces) | One embedding factory (`src/models.py`) used everywhere; the model name is stored in each collection and checked on load. |
| `from langchain.agents import AgentExecutor` and `from langchain.retrievers import ...` no longer exist in LangChain 1.x | Agent rebuilt as a LangGraph graph (`src/agent/graph.py`); hybrid retriever built on `langchain_core` only. |
| `answer_relevance` does not exist in Ragas | `answer_relevancy`, and the current Ragas schema (`user_input / retrieved_contexts / response / reference`). |
| `gemini-2.5-flash` is retired/restricted for new projects | Default is the `gemini-flash-lite-latest` alias, configurable via `GEMINI_MODEL`. |
| `chroma_db/` shipped with an empty `simple_collection` and no `semantic_collection` | Removed; `python -m src.ingest` builds both. Re-running now *replaces* collections (it used to append duplicates). |
| Whole-corpus Gemini embeddings blow the free quota | Local embeddings by default. |
| Retrieval tools rebuilt the BM25 index and reloaded the reranker on **every** call | Cached; the index is built once. |
| `data/trace_golden_dataset.json`, `src/chunking/semantic.py`, `eval-ci.yml` were empty files; `src/x.html` was an unrelated stray file | Real golden dataset (14 Q&A, `data/golden_dataset.json`), real chunking modules, a working CI workflow; stray file deleted. |
| `download_data.py` crashes on Windows (file name with `:`) | File names are sanitised; temp files always cleaned up. |
| Relative paths broke when run from another folder; missing `__init__.py` | Paths anchored to the project root; packages added. |
| Ragas crashed the whole run on one failed judge call | `raise_exceptions=False`, few workers, retries - a failed call becomes `NaN`, not a crash. |

## Security: revoke the leaked key

The key that was hard-coded in `run_agent_eval.py` should be treated as compromised, especially if the
repo was ever public on GitHub (deleting the line does not remove it from git history). Delete it at
<https://aistudio.google.com/apikey> and create a new one for `.env`.

## Troubleshooting

* `429 / RESOURCE_EXHAUSTED` -> lower `LLM_RPM` in `.env` (e.g. 5) or wait for the daily quota reset.
* `404 model not found` -> set `GEMINI_MODEL` to a model your key can use (see AI Studio).
* `was built with embeddings 'X' but the current setting is 'Y'` -> run `python -m src.ingest`.
* Many `NaN` scores -> the judge model failed or hit quota; rerun later, or set `JUDGE_MODEL` to a stronger model.
* Scores are written per question to `results/*.csv`; open them to see which questions fail.

## Layout

```
src/config.py          paths + env helpers          src/models.py     LLM / embedding factories (switch providers here)
src/chunking/          simple.py, semantic.py       src/ingest.py     build Chroma collections
src/retriever/         dense.py, hybrid_rerank.py   src/agent/        tools.py, graph.py (LangGraph)
src/eval/              ragas_evaluator.py           src/dataset.py    golden dataset loader
src/generate_testset.py  optional synthetic data    src/offline.py    fake embeddings/scorer for tests + CI
tests/                 offline tests                .github/workflows/eval-ci.yml
```

Tested with: langchain-core 1.9, langchain-community 0.4, langgraph 1.3, ragas 0.4.4, chromadb 1.5,
langchain-google-genai 4.6, Python 3.12.
