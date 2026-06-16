# 🧪 LLM Evaluation Pipeline

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![RAGAS](https://img.shields.io/badge/RAGAS-0.2-6E40C9)](https://docs.ragas.io/)
[![Groq](https://img.shields.io/badge/Groq-LPU-F55036?logo=groq&logoColor=white)](https://groq.com/)
[![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=google&logoColor=white)](https://ai.google.dev/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#-license)

> A framework to **automatically evaluate and compare the answer quality of
> multiple LLMs** using industry-standard metrics (RAGAS) plus custom metrics
> (latency, consistency, instruction following, cost efficiency) — all on **free
> tiers** (Groq + Google Gemini), with a professional Streamlit dashboard.

![Demo](docs/demo.gif)

`[DEMO GIF HERE]`

---

## ❓ Why evaluate LLMs?

Picking "the best model" by vibes does not scale. Different models trade off
**accuracy, faithfulness to context, formatting discipline, stability and
latency** in different ways, and the right choice depends on *your* task and
budget. Manually reading hundreds of answers is slow, subjective and impossible
to reproduce.

This project makes model selection **measurable and repeatable**: feed it a set
of questions (with expected answers and context), and it scores every model on
the same rubric, stores the run, and renders a comparative dashboard you can
share. It is the kind of offline evaluation harness that sits at the heart of an
LLMOps / GenAI workflow.

---

## 📊 Evaluation metrics

| Metric | Type | What it measures | Range |
|---|---|---|---|
| **Faithfulness** | RAGAS | Share of answer claims actually supported by the context (anti-hallucination) | 0–1 |
| **Answer Relevancy** | RAGAS | How directly the answer addresses the question | 0–1 |
| **Context Precision** | RAGAS | Whether the provided context was relevant to producing the reference answer | 0–1 |
| **Instruction Following** | Custom (regex + LLM-judge) | Did the model respect the requested output format? | 0–1 |
| **Response Length Score** | Custom | Penalises answers that are too short or too long | 0–1 |
| **Consistency Score** | Custom | Stability across 3 repeated generations of the same prompt | 0–1 |
| **Latency** | Custom | Wall-clock seconds per response | seconds |
| **Cost Efficiency Score** | Custom | Quality-per-second tradeoff: `quality / (1 + latency)` | 0–1 |
| **Overall Score** | Composite | Weighted mean of the quality metrics (see `config.METRIC_WEIGHTS`) | 0–1 |

---

## 🧬 The evaluation pipeline

```
                 ┌──────────────────────────────────────────────┐
   QA dataset    │              EvaluationPipeline               │
 (JSON / upload) │                                              │
        │        │   ┌──────────────┐   parallel (asyncio)      │
        └───────▶│   │ ModelRunner  │──────────┬──────────┐     │
                 │   └──────────────┘          │          │     │
                 │   llama-70b  llama-8b   gemma2-9b  gemini-flash
                 │        │          │          │          │     │
                 │        └────── responses + latency ─────┘     │
                 │                      │                        │
                 │                      ▼                        │
                 │   ┌─────────────────────────────────────┐    │
                 │   │            Evaluators               │    │
                 │   │  • RAGAS (faithfulness/relevancy/   │    │
                 │   │            context precision)        │    │
                 │   │  • Custom (length/consistency/cost)  │    │
                 │   │  • LLM-as-Judge (instruction follow) │    │
                 │   └─────────────────────────────────────┘    │
                 │                      │                        │
                 │            aggregate + rank models            │
                 │                      │                        │
                 └──────────────────────┼────────────────────────┘
                                        ▼
                  ┌───────────────┐         ┌──────────────────┐
                  │ SQLite (runs, │         │  Streamlit dash  │
                  │ results,      │────────▶│  radar / bars /  │
                  │ summaries)    │         │  heatmap / table │
                  └───────────────┘         └──────────────────┘
                          │
                          ▼
                   CSV + PDF export
```

---

## 🚀 Quickstart

### 1. Clone & install

```bash
cd llm-evaluation-pipeline
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Get free API keys

| Provider | Where | Notes |
|---|---|---|
| **Groq** | <https://console.groq.com/keys> | Free, very fast. Powers Llama + Gemma and the LLM-judge / RAGAS. |
| **Google Gemini** | <https://aistudio.google.com/app/apikey> | Free. Powers `gemini-1.5-flash` **and** the embeddings used by RAGAS / consistency. |

**How to get a Google Gemini key (free):**
1. Go to <https://aistudio.google.com/app/apikey> and sign in with a Google account.
2. Click **"Create API key"** → *Create API key in new project*.
3. Copy the key and paste it into your `.env` as `GOOGLE_API_KEY`.

### 3. Configure

```bash
cp .env.example .env      # Windows: copy .env.example .env
```
Edit `.env` and paste your keys.

### 4. Run a demo (terminal)

```bash
python main.py --demo
```

This evaluates 5 questions on every model with an API key and prints a
leaderboard. Other options:

```bash
python main.py --dataset qa_technical --num 10 --models llama-3.1-8b,gemini-flash
python main.py --dataset qa_reasoning --num 5 --consistency
python main.py --demo --no-ragas        # faster, fewer API calls
python main.py --list-datasets
```

### 5. Launch the dashboard

```bash
streamlit run src/ui/app.py
```

Then open the **Run Evaluation** page, pick a dataset and models, and hit
**Run Evaluation**. Explore the **Results Dashboard** and **History** pages.

> 💡 **Free-tier tip.** Groq's free tier allows ~30 requests/minute. The pipeline
> rate-limits itself, but RAGAS and the consistency test multiply the number of
> calls. Start with the 5-question demo; scale up once you have a paid tier.

---

## 🔬 Evaluation Metrics Deep Dive (the theory behind RAGAS)

[RAGAS](https://docs.ragas.io/) ("Retrieval-Augmented Generation Assessment") is
a framework for **reference-light, LLM-assisted** evaluation of RAG systems. The
key idea: instead of brittle string overlap (BLEU/ROUGE), it uses an LLM to
decompose and verify answers. The three metrics used here:

- **Faithfulness** — The answer is broken into atomic *claims*; each claim is
  checked for whether it can be inferred from the retrieved context. The score
  is `supported_claims / total_claims`. A low score is a direct signal of
  **hallucination**.

- **Answer Relevancy** — The LLM generates several questions that the answer
  *would* be a good response to, then measures the embedding similarity between
  those generated questions and the original question. High similarity ⇒ the
  answer is on-topic and not padded with irrelevant content.

- **Context Precision** — Given the reference answer, it checks whether the
  supplied context was actually useful/relevant. This evaluates the *retrieval*
  side of a RAG system rather than the generator.

Because RAGAS needs an LLM and an embedding model, this project wires it to
**Groq** (LLM) and **Google** (embeddings) so everything runs on free tiers
instead of the OpenAI default. Each metric is computed defensively: a missing
key, an incompatible RAGAS version or a rate-limit error degrades that single
metric to `null` instead of breaking the whole run.

---

## ⚖️ LLM-as-Judge

Some qualities are hard to capture with code alone — e.g. *"did the model follow
the requested format and tone?"*. The **LLM-as-judge** pattern uses a (cheap,
fast) LLM as an evaluator: it reads the original instruction and the model's
response and returns a calibrated score with a short justification.

In this project the judge powers the **Instruction Following** metric and
combines two signals:

1. A deterministic **regex/heuristic** check (sentence count, no bullet
   lists/headings) — fast and free.
2. The **Groq LLM judge**, prompted to return structured JSON
   (`{"score": float, "reason": str}`) on a clearly defined 0.0–1.0 scale.

The final score is `0.7 × judge + 0.3 × regex`. If the judge is unavailable the
metric falls back to the heuristic. The full judge prompt and the prompt-
engineering rationale are documented in [`PROMPTS.md`](PROMPTS.md).

> **Why this is useful:** LLM-as-judge scales human-like qualitative judgement to
> hundreds of responses cheaply and reproducibly. Forcing **structured JSON
> output** and an explicit **scoring rubric** makes the judge calibrated and
> machine-parsable — a core technique in modern eval stacks.

---

## 📈 Example results

*Illustrative* leaderboard from a `qa_technical` run (your numbers will vary):

| # | Model | Overall | Faithfulness | Relevancy | Instruction | Latency |
|---|---|---|---|---|---|---|
| 1 | llama-3.1-70b | **0.87** | 0.91 | 0.88 | 0.85 | 1.42s |
| 2 | gemini-flash | 0.84 | 0.86 | 0.89 | 0.82 | 1.10s |
| 3 | gemma2-9b | 0.79 | 0.80 | 0.83 | 0.78 | 0.74s |
| 4 | llama-3.1-8b | 0.76 | 0.77 | 0.81 | 0.74 | **0.51s** |

Takeaway: the 70B model leads on quality, but the 8B/Gemma models win on
**latency** and **cost efficiency** — exactly the tradeoff this tool surfaces.

---

## 🗂️ Project structure

```
llm-evaluation-pipeline/
├── src/
│   ├── config.py            # models, prompts, settings, logging
│   ├── schemas.py           # typed dataclasses
│   ├── utils.py             # dataset IO, rate limiter, retry, embeddings
│   ├── evaluators/          # ragas_evaluator, custom_evaluator, llm_judge
│   ├── models/              # base_client, groq_client, gemini_client, model_runner
│   ├── pipeline/            # evaluator_pipeline, batch_processor
│   ├── storage/             # database.py (SQLAlchemy + SQLite)
│   ├── reporting/           # pdf_report, csv_exporter
│   └── ui/app.py            # Streamlit dashboard
├── data/
│   ├── sample_datasets/     # qa_general / qa_technical / qa_reasoning (20 each)
│   └── results/             # exported CSV + PDF
├── main.py                  # CLI entry point / demo mode
├── requirements.txt
├── .env.example
├── README.md · ARCHITECTURE.md · PROMPTS.md
```

---

## ⚙️ Configuring models

All models live in `MODELS_CONFIG` in [`src/config.py`](src/config.py). Provider
model ids change over time — if you see a *"model decommissioned / not found"*
error, update the `model_id` there with a currently available one:

- Groq models: <https://console.groq.com/docs/models>
- Gemini models: <https://ai.google.dev/gemini-api/docs/models>

You can also tune rate limits (`GROQ_RPM`, `GOOGLE_RPM`), the judge model and the
metric weights from the same file / `.env`.

---

## 🛠️ Tech stack

Python 3.11 · LangChain · RAGAS · Groq · Google Gemini · HuggingFace Datasets ·
pandas · Plotly · Streamlit · SQLAlchemy + SQLite · ReportLab · asyncio.

## 📜 License

MIT — see notes in the repository. Built as a portfolio project for a Junior
role in **Generative & Agentic AI**.
