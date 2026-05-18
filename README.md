# FUNNEL: A Three-Stage Agentic RAG Architecture for Clinical Documentation

This repository contains the core implementation of the **FUNNEL** pipeline, a specialized Retrieval-Augmented Generation (RAG) architecture designed for intelligent longitudinal reasoning within Electronic Medical Records (EMRs). 

This codebase is provided as supplementary material for reproducibility in support of the FUNNEL clinical RAG manuscript.

## Overview
FUNNEL addresses the challenge of retrieving and synthesizing information from dense, years-long clinical timelines through a three-stage process:

1.  **Stage 1: Multi-Modal Retrieval**: Combines vector similarity (Google `embedding-001`), keyword search (BM25), and temporal weighting to retrieve the top 50 candidates.
2.  **Stage 2: LLM-Based Reranking**: Uses `gemini-1.5-flash` to score and refine the candidates down to the top 10 most semantically relevant documents.
3.  **Stage 3: Evidence-Grounded Synthesis**: Leverages `gemini-1.5-pro` to generate a clinical answer with mandatory inline citations and automated conflict detection.

## Repository Structure
- `config.py`: Default weights, decay rates, top-k settings, thresholds, and model names.
- `stage1_retrieval.py`: Implementation of the unified scoring formula and temporal decay logic.
- `stage2_reranking.py`: Relevance scoring logic using Gemini Flash.
- `stage3_synthesis.py`: Cited answer generation and contradiction detection.
- `prompts.py`: The exact prompt templates used for reranking and synthesis.
- `demo.py`: End-to-end demonstration script.
- `evaluation/`: Comparative evaluation harness, query set, metrics, claim verification, and table generation.

## Setup Instructions

### 1. Requirements
- Python 3.9+
- A Google Gemini API Key

### 2. Installation
```bash
pip install -r requirements.txt
```

### 3. Configuration
Set your API key as an environment variable.

PowerShell:
```powershell
$env:GOOGLE_API_KEY="your-api-key-here"
```

Bash:
```bash
export GOOGLE_API_KEY='your-api-key-here'
```

## Usage

Run a single end-to-end FUNNEL example:
```bash
python demo.py
```

Run the full 50-query x 3-condition evaluation:
```bash
python -m evaluation.run_eval --output-dir evaluation/results
```

Generate publication tables after evaluation:
```bash
python -m evaluation.generate_tables --results evaluation/results/metrics.json --output-dir evaluation/results/tables
```

For an offline smoke test without a Gemini API key, the code uses deterministic fallback embeddings and empty model responses:

```bash
python -m evaluation.run_eval --limit 1 --output-dir evaluation/results_smoke
```

## Input Document Format
The pipeline expects document objects (clinical events) in the following JSON-like format:
```json
{
  "id": "event_uuid",
  "type": "SOAP Notes | Lab Results | Imaging Reports",
  "timestamp": "YYYY-MM-DD",
  "text": "Full document content...",
  "embedding": [0.1, 0.2, ...] // 768-dim vector
}
```

## Evaluation Conditions

- **Condition A, Vanilla LLM**: full chart context, no retrieval, no citation instruction.
- **Condition B, Prompt-Based Citation**: Stage 1 retrieval and Stage 2 reranking, followed by a simple citation prompt.
- **Condition C, FUNNEL**: Stage 1 retrieval, Stage 2 reranking, constrained Stage 3 synthesis, unanswerable score threshold, conflict instruction, and post-generation citation validation.

## License
MIT License. See `LICENSE` for details.

