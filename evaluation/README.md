# FUNNEL Evaluation Harness

This directory contains the quantitative evaluation framework requested for the Applied Clinical Informatics revision.

## What It Runs

- 50 fixed clinical queries across medication reconciliation, problem-list synthesis, longitudinal tracking, temporal conflicts, cross-encounter synthesis, unanswerable questions, and adversarial edge cases.
- Three conditions on the same corpus:
  - `A_vanilla_llm`: full chart to Gemini Pro, no citation instruction.
  - `B_prompt_citation`: retrieval/reranking plus simple citation instruction.
  - `C_funnel`: retrieval/reranking plus constrained synthesis, conflict instruction, unanswerable handling, and post-generation citation validation.
- Claim extraction and faithfulness judging with Gemini Flash.
- JSON/CSV logs for raw responses, retrieved documents, verified claims, timings, token counts, and cost estimates.

## Reproduce Full Evaluation

Install dependencies:

```bash
pip install -r requirements.txt
```

Set the Gemini API key:

```bash
$env:GOOGLE_API_KEY="your-key"
```

Run all 50 queries against the generated 128-document synthetic corpus:

```bash
python -m evaluation.run_eval --output-dir evaluation/results
```

Run a cheap smoke test without completing all queries:

```bash
python -m evaluation.run_eval --limit 2 --output-dir evaluation/results_smoke
```

Use an external JSON or JSONL corpus:

```bash
python -m evaluation.run_eval --corpus path/to/corpus.jsonl --output-dir evaluation/results_real
```

Generate manuscript tables:

```bash
python -m evaluation.generate_tables --results evaluation/results/metrics.json --output-dir evaluation/results/tables
```

## Outputs

- `corpus_used.json`: exact corpus used, including total document count.
- `raw_outputs.jsonl`: full audit log for each query and condition.
- `metrics.json` and `metrics.csv`: row-level metrics.
- `summary_by_condition.*`: comparative performance table inputs.
- `summary_by_category.*`: category-level performance inputs.
- `tables/*.md`: publication-oriented Markdown tables and examples.

## Metrics

- Total claims count.
- Citation coverage.
- Citation precision.
- Unsupported claim rate.
- Within-context hallucination rate for sycophantic citations.
- Conflict detection rate.
- Unanswerable handling.
- Response time.
- Input/output token usage.
- Cost per query with embedding, reranking, and synthesis breakdowns.
