# mlflow-monitor

An experimentation repo for learning MLflow's GenAI surface — tracing, evaluation, prompt versioning, scorers — by anchoring it to a real use case: a RAG over my [Data in Brief paper](https://doi.org/10.1016/j.dib.2026.112594) on ATR-FTIR spectra of textile fibres.

The point isn't the RAG. It's understanding MLflow's mechanics deeply enough that I'd reach for the right tool in a new project without thinking.

## Setup

Windows + VS Code + uv. Python 3.12.

```cmd
uv venv
.venv\Scripts\activate
uv add -r requirements.txt
```

Local tracking server: (`mlflow server` or `mlflow ui`)
```cmd
mlflow server --host 127.0.0.1 --port 5000
```

`.env`:
```
OPENAI_API_KEY=sk-...
MLFLOW_ENABLE_ASYNC_TRACE_LOGGING=false
```
*(async false added because of a Python 3.12 issue)*

## What I'm working through

Roughly five capability layers, each one built on the previous:

1. **Tracing** — `mlflow.openai.autolog()` and `mlflow.langchain.autolog()` over a basic LangChain RAG. Reading raw spans in the MLflow UI to actually see what gets captured.
2. **Evaluation datasets** — a 15-question ground-truth set across factual lookups, table grounding, hierarchical class fidelity, and negative tests
3. **Built-in scorers** — `Correctness`, `RetrievalGroundedness`, `RelevanceToQuery`, `RetrievalRelevance`, `RetrievalSufficiency` via `mlflow.genai.evaluate()`.
4. **Custom scorers** — a `@scorer` for a specific task
5. **Prompt versioning** — Something TBD


**Official MLflow docs:**
- [Evaluation & Monitoring overview](https://mlflow.org/docs/latest/genai/eval-monitor/) for the main RAG
- [Tracing Quickstart](https://mlflow.org/docs/latest/genai/tracing/quickstart/)
- [Built-in RAG judges](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/rag/)
- [Custom code-based scorers](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/custom/) will be adding custom scorer later
- [Prompt Registry](https://mlflow.org/docs/latest/genai/prompt-registry/)
- [Production Tracing](https://mlflow.org/docs/latest/genai/tracing/prod-tracing/)
- [Tracing FAQ](https://mlflow.org/docs/latest/genai/tracing/faq/)
- and necessary [LangChain](https://reference.langchain.com/) reference docs for RAG, and other things
