# 🧠 Prompts & Prompt Engineering

Every prompt in this project lives in [`src/config.py`](src/config.py) so there
is a single source of truth. This document reproduces them and explains the
prompt-engineering decisions behind each one.

---

## 1. Evaluation system prompt (shared by all models)

To make the comparison **fair**, every evaluated model receives the *same*
system prompt and the *same* format instruction.

```text
You are a precise, knowledgeable assistant being evaluated for answer quality.
Follow the user's instructions and formatting requirements exactly. Be factual
and do not invent information that is not supported by the given context.
```

**Why this prompt:**
- **Role prompting** ("a precise, knowledgeable assistant being evaluated")
  primes the model for careful, on-task behaviour.
- **Anti-hallucination clause** ("do not invent information... not supported by
  the given context") aligns the model with how **RAGAS faithfulness** will score
  it — we tell the model the rules it is graded on.

### User-message template

```text
{instruction}

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
```

The `{instruction}` is the same for everyone:

```text
Answer the question using only the information in the provided context.
Respond with a direct answer in 2 to 4 complete sentences, written in the same
language as the question, with no bullet points or headings.
If the context does not contain the answer, say so explicitly.
```

**Why this instruction:**
- **Grounding** ("using only the information in the provided context") is what
  makes faithfulness/context-precision meaningful.
- **Explicit format** ("2 to 4 complete sentences... no bullet points or
  headings") gives the **Instruction Following** metric a concrete, checkable
  target. The exact same wording is stored as `EXPECTED_FORMAT` and handed to the
  judge, so the model, the regex check and the judge all agree on what "correct
  format" means.
- **Language mirroring** keeps Spanish questions answered in Spanish.
- **Graceful abstention** ("say so explicitly") discourages hallucination when
  the context is insufficient.

> **Note on fairness:** all four models (`llama-3.1-70b`, `llama-3.1-8b`,
> `gemma2-9b`, `gemini-1.5-flash`) get this identical prompt and a shared
> `temperature` (default 0.7). No per-model prompt tuning is applied, so score
> differences reflect the models, not the prompts.

---

## 2. The LLM-as-Judge prompt (instruction following)

```text
You are an expert evaluator assessing if an AI model followed specific instructions.

ORIGINAL INSTRUCTION: {instruction}
MODEL RESPONSE: {response}
EXPECTED FORMAT: {expected_format}

Evaluate on a scale of 0.0 to 1.0:
- 1.0: Perfectly followed all instructions and format requirements
- 0.7: Mostly followed instructions with minor deviations
- 0.5: Partially followed instructions
- 0.3: Followed some instructions but missed key requirements
- 0.0: Did not follow instructions at all

Respond ONLY with a JSON object: {"score": float, "reason": "brief explanation"}
```

### Element-by-element analysis

| Element | Technique | Why it matters |
|---|---|---|
| `You are an expert evaluator...` | **Role prompting** | Frames the task as evaluation, not answering, which changes the model's behaviour and improves calibration. |
| `ORIGINAL INSTRUCTION / MODEL RESPONSE / EXPECTED FORMAT` | **Labeled, delimited inputs** | Clear field labels prevent the judge from confusing the thing being judged with the rubric. |
| `Evaluate on a scale of 0.0 to 1.0` + anchored bands | **Scale definition / rubric anchoring** | Without anchors, LLM scores drift and cluster. Defining what 1.0 / 0.7 / 0.5 / 0.3 / 0.0 *mean* makes scores reproducible and comparable across models. |
| `Respond ONLY with a JSON object...` | **Structured output** | Forces a machine-parsable result so the score can flow straight into the metrics pipeline. |
| Few, discrete bands (not 0–100) | **Calibration** | Coarse bands are far more stable for LLM judges than fine-grained numeric scales. |

### Why ask for JSON?

1. **Parsability** — the pipeline needs a number and a reason; JSON makes
   extraction deterministic instead of scraping free text.
2. **Reason + score together** — capturing a short justification gives
   explainability (shown in the dashboard / stored as `judge_reason`) without a
   second call.
3. **Robustness** — even so, real models wrap JSON in code fences or prose, so
   `utils.extract_json` tolerantly extracts the object (handles ```json fences
   and surrounding text). The judge runs at **temperature 0** for determinism.

### Combining judge + heuristic

The final **Instruction Following** score is:

```
instruction_following = 0.7 × judge_score + 0.3 × regex_score
```

The regex/heuristic check (`LLMJudge.regex_format_score`) verifies sentence count
(2–4 ideal) and the absence of bullet lists / markdown headings. This makes the
metric resilient: if the judge is unavailable or unparsable, the score degrades
to the heuristic instead of failing.

---

## 3. RAGAS prompts

RAGAS supplies its own internal prompts for **faithfulness**, **answer
relevancy** and **context precision** (claim decomposition, question generation,
relevance verification). This project does not override them; it only swaps the
**engine**: a Groq LLM (`JUDGE_MODEL_ID`, default `llama-3.1-8b-instant`) and
Google embeddings, instead of RAGAS's OpenAI default. See
[RAGAS docs](https://docs.ragas.io/) for the underlying prompt templates.

---

## 4. Prompt-engineering techniques summary

| Technique | Where it's used |
|---|---|
| **Role prompting** | Eval system prompt; judge prompt |
| **Structured output (JSON)** | Judge prompt → parsed by `extract_json` |
| **Scale / rubric anchoring** | Judge prompt's 0.0–1.0 bands |
| **Grounding & anti-hallucination** | Eval system prompt + instruction |
| **Explicit, checkable format spec** | `EXPECTED_FORMAT` shared by model + regex + judge |
| **Determinism control** | Judge & RAGAS LLM at `temperature=0`; models at fixed temperature |
| **Consistent conditions** | Identical prompt across all evaluated models |
| **Tolerant parsing** | `extract_json` survives code fences / extra prose |

---

## 5. Tuning the prompts

All prompts are constants in `src/config.py`:

- `EVAL_SYSTEM_PROMPT`, `EVAL_INSTRUCTION`, `EVAL_PROMPT_TEMPLATE`, `EXPECTED_FORMAT`
- `JUDGE_PROMPT`

Edit them there and re-run; because the format spec is shared, changing
`EXPECTED_FORMAT` automatically keeps the model instruction, the regex intent and
the judge rubric in sync.
