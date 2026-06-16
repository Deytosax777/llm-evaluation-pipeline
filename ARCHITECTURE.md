# 🏗️ Architecture

This document explains how the **LLM Evaluation Pipeline** is put together: the
end-to-end flow, why `asyncio` is used for parallel model execution, the SQLite
schema, and the LLM-as-judge pattern.

---

## 1. End-to-end flow

```mermaid
flowchart TD
    A[QA dataset<br/>JSON or upload] --> B[EvaluationPipeline.run]
    B --> C[BatchProcessor<br/>chunks + inter-batch delay]
    C --> D{For each question}
    D --> E[ModelRunner.run_all_models<br/>asyncio.gather]

    subgraph Providers [parallel model calls]
        E --> M1[Groq: llama-3.1-70b]
        E --> M2[Groq: llama-3.1-8b]
        E --> M3[Groq: gemma2-9b]
        E --> M4[Google: gemini-1.5-flash]
    end

    M1 & M2 & M3 & M4 --> F[ModelResponse<br/>text + latency + extras]

    F --> G[Score each response]
    subgraph Evaluators
        G --> R[RAGAS<br/>faithfulness / relevancy / context precision]
        G --> J[LLM-as-Judge + regex<br/>instruction following]
        G --> K[Custom<br/>length / consistency / cost efficiency]
    end

    R & J & K --> O[overall_score<br/>weighted mean]
    O --> AGG[Aggregate per model + rank]
    AGG --> DB[(SQLite)]
    AGG --> UI[Streamlit dashboard]
    DB --> UI
    AGG --> EXP[CSV + PDF export]
```

### Component responsibilities

| Layer | Module | Responsibility |
|---|---|---|
| Config | `src/config.py` | Models, prompts, weights, settings, logging |
| Schemas | `src/schemas.py` | Typed dataclasses passed between layers |
| Models | `src/models/*` | Provider clients + parallel async runner |
| Evaluators | `src/evaluators/*` | RAGAS, custom metrics, LLM-judge |
| Pipeline | `src/pipeline/*` | Orchestration + rate-limit-aware batching |
| Storage | `src/storage/database.py` | Persist & query runs |
| Reporting | `src/reporting/*` | CSV + PDF + DataFrame helpers |
| UI | `src/ui/app.py` | Streamlit dashboard |

---

## 2. Why `asyncio` for parallel execution

A naive evaluator queries models **sequentially**: ask model A, wait for the
network round-trip, ask model B, wait again, and so on. For *N* models and *Q*
questions that is `N × Q` round-trips serialised back to back.

Each LLM call is **I/O-bound** — almost all the wall-clock time is spent waiting
for the provider's HTTP response, not using local CPU. That is the ideal case for
`asyncio`: while one request is in flight, the event loop can dispatch the others.

```python
# src/models/model_runner.py  (simplified)
responses = await asyncio.gather(
    *[self._run_model(client, prompt, num_runs) for client in self.clients.values()]
)
```

`asyncio.gather` fires all model requests for a question concurrently, so the
per-question latency drops from *"sum of all model latencies"* to roughly *"the
slowest single model"*.

### Keeping it safe under rate limits

Pure concurrency would blow through free-tier rate limits, so each **provider**
shares one `AsyncRateLimiter` (a min-interval token gate). The limiter is awaited
*inside* each request, so even when 4 calls launch "at once" they are spaced to
respect e.g. Groq's 30 RPM. Layered on top:

- **Retry with exponential backoff** (`async_retry`): 3 attempts, 1s→2s→4s.
- **Per-request timeout** via `asyncio.wait_for` (default 30s).
- **Inter-batch delay** (`BatchProcessor`) as an extra safety margin.
- **Per-loop limiters**: the pipeline creates fresh limiters per run, so the
  asyncio locks always bind to the current event loop (important for Streamlit,
  which starts a new loop on every "Run" click).

```mermaid
sequenceDiagram
    participant P as Pipeline
    participant R as ModelRunner
    participant L as RateLimiter(groq)
    participant G as Groq API
    P->>R: run_all_models(question)
    par concurrent
        R->>L: acquire()
        L-->>R: ok (spaced)
        R->>G: llama-70b
    and
        R->>L: acquire()
        L-->>R: ok (spaced)
        R->>G: gemma2-9b
    end
    G-->>R: responses + latency
    R-->>P: List[ModelResponse]
```

---

## 3. SQLite schema

Three tables mirror the dataclasses and are managed with SQLAlchemy 2.0 ORM.

```mermaid
erDiagram
    evaluation_runs ||--o{ question_results : has
    evaluation_runs ||--o{ model_summaries : has

    evaluation_runs {
        int id PK
        string timestamp
        string dataset_name
        int num_questions
        text models_evaluated "JSON list"
        string status
        int consistency_enabled
    }
    question_results {
        int id PK
        int run_id FK
        string question_id
        string model_name
        text response
        float latency
        float faithfulness_score
        float relevancy_score
        float context_precision_score
        float length_score
        float consistency_score
        float instruction_following_score
        float cost_efficiency_score
        float overall_score
        text judge_reason
        text error
    }
    model_summaries {
        int id PK
        int run_id FK
        string model_name
        float avg_faithfulness
        float avg_relevancy
        float avg_latency
        float avg_consistency
        float avg_instruction_following
        float avg_overall_score
        int overall_rank
        int num_errors
    }
```

- `question_results` holds one row per **(question, model)** pair — the raw,
  inspectable evidence.
- `model_summaries` holds one **aggregated** row per model per run, including the
  computed `overall_rank`, so the History page and PDF can render instantly
  without recomputation.
- Deleting a run cascades to its children (`cascade="all, delete-orphan"`).

---

## 4. LLM-as-Judge pattern

```mermaid
flowchart LR
    A[Model response] --> B[Regex / heuristic check<br/>sentence count, no lists]
    A --> C[Judge prompt<br/>instruction + response + expected format]
    C --> D[Groq judge LLM<br/>temperature 0]
    D --> E[Parse JSON<br/>score + reason]
    B --> F[combine<br/>0.7*judge + 0.3*regex]
    E --> F
    F --> G[instruction_following_score]
```

Design choices that make the judge reliable:

1. **Deterministic** — judge runs at `temperature=0` for stable scores.
2. **Structured output** — the prompt demands `{"score": float, "reason": str}`,
   parsed with a tolerant JSON extractor that survives code fences and stray prose.
3. **Explicit rubric** — the prompt anchors each score band (1.0 / 0.7 / 0.5 /
   0.3 / 0.0), reducing judge variance.
4. **Graceful fallback** — if the judge errors or returns garbage, the metric
   falls back to the regex heuristic instead of failing the run.

See [`PROMPTS.md`](PROMPTS.md) for the full prompts and rationale.

---

## 5. Error handling philosophy

Robustness is a first-class requirement: a single model or metric failing must
**never** abort a whole evaluation.

- A failed model call → recorded as a `ModelResponse(success=False, error=...)`
  and surfaced as an error row; other models continue.
- A failed metric (RAGAS, judge) → that score becomes `null`; the `overall_score`
  renormalises its weights over the metrics that *did* compute.
- A failed DB save → logged as a warning; the in-memory result is still returned.
