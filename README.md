# Legal RAG Assistant

A fast, privacy-focused **Legal Document RAG Assistant** powered by **FastAPI**, **LangChain**, **Hybrid RAG (FAISS + BM25 + RRF)**, **FastEmbed ONNX**, **Groq Cloud API (`llama-3.3-70b-versatile`)** with **automatic Gemini fallback (`gemini-3.5-flash-lite`)**, an automated **Evals suite**, and a local **Model Context Protocol (MCP) Server**.

Upload legal PDFs (contracts, agreements, certificates) and ask natural-language questions through the web UI **or** plug Claude Desktop / Cursor / VS Code directly into your local contract index via MCP.

---

## Screenshots

### 1. Minimalist Web UI with Grounded Answers & Interactive Page Citations
![Legal RAG Assistant Web UI](docs/screenshots/ui-demo.png)

### 2. Local `stdio` MCP Server Live in Cursor Agent
![Cursor Agent calling legal-rag-assistant MCP tools live](docs/screenshots/cursor-mcp-demo.png)

### 3. Local `stdio` MCP Server (`compare_contracts` Live in MCP Inspector)
![MCP Inspector showing compare_contracts live response](docs/screenshots/mcp-inspector.jpg)

### 4. Reproducible Evals: Dense-Only FAISS vs. Hybrid RAG (FAISS + BM25 + RRF)
![Evaluation benchmark results comparing Dense vs Hybrid RAG](docs/screenshots/eval-results.jpg)

---

## Key Features

- **Hybrid RAG (Dense + Sparse + RRF):** Combines **FAISS** semantic search (`BAAI/bge-small-en-v1.5`) with **BM25** (`rank-bm25`) exact keyword/clause-number search (`NDA-302`, `Section 7.1`, `$250,000`), fused via **Reciprocal Rank Fusion (RRF)** (`RRF_K=60`).
- **Automatic LLM Fallback (Groq $\rightarrow$ Gemini):** Primary inference via Groq Cloud (`llama-3.3-70b-versatile`); automatically falls back to Google Gemini (`gemini-3.5-flash-lite`) on rate limits, timeouts, or outages.
- **Ultra-Lightweight Local Embeddings:** Direct `fastembed.TextEmbedding` adapter running `BAAI/bge-small-en-v1.5` on **ONNX Runtime** (no PyTorch required), cached as a singleton with in-memory FAISS & BM25 caching.
- **Page-Level Clause Citations:** Every answer includes interactive monospace citation tags (e.g. `[contract.pdf · p.4]`) that expand to show the exact quoted text snippet.
- **Local `stdio` MCP Server (`backend/mcp_server.py`):** Exposes **5 composable tools**, **2 live resources**, and **1 legal audit prompt** using the official `mcp>=2.0.0` SDK (`MCPServer`)—free of cost ($0 hosting), lazy-loaded for fast handshake (`27.2s → ~1.9s`), and verified live in Cursor & MCP Inspector.
- **Sliding-Window Query-Rewriting History:** Supports multi-turn follow-up questions (`MAX_HISTORY_MESSAGES=6` with zero extra LLM calls on turn 1), stripping duplicate client messages and redacting PII locally before rewriting pronouns into standalone search queries.
- **Reproducible Evaluation Suite (`evals/`):** Compares Dense-Only FAISS vs. Hybrid RAG (`Recall@1`, `Recall@4`, `MRR`, latency `p50`/`p95`) on an isolated temp index without touching `data/`.
- **Minimalist Black & White UI:** Strict two-color editorial design with FOUC-free Light/Dark theme switching (`data-theme`).
- **Programmatic AI Security & Guardrails (`backend/guardrails.py`):**
  - **Relevance Score Gate:** Checks best dense FAISS similarity (`1 / (1 + L2)`) against `MIN_SIMILARITY_THRESHOLD` (empirically calibrated at `0.52`: all 15 in-domain queries scored `0.5803–0.7102`, while off-topic queries like *"Write a pasta recipe"* scored `0.4387–0.4765`), refusing off-topic questions at **$0 LLM cost**.
  - **Local PII Redaction:** Regex-masks emails, SSNs, card numbers, and phone numbers locally (`[EMAIL_REDACTED]`, `[SSN_REDACTED]`, `[CARD_REDACTED]`, `[PHONE_REDACTED]`) before chunks or questions transit Groq/Gemini.
  - **Prompt-Injection Hardening:** Uses separate `system` / `human` message roles, wraps retrieved text inside `<document_context>...</document_context>` XML delimiters, strips delimiter-breakout tags, and flags suspicious injection patterns.
  - **PDF Upload Hardening:** Streams uploads in 1 MB chunks, enforces `MAX_UPLOAD_MB` (default `15 MB`), and verifies `%PDF-` magic bytes before saving.
- **Strict Legal Prompt & Disclaimer:** Context-only rules at `temperature=0.1`, explicit refusal when answers are absent, and a persistent legal disclaimer.

### Production / High-Scale Guardrails Roadmap
For a 0-user portfolio deployment, the zero-cost local checks above avoid unnecessary latency and login friction. At higher user scale (1k–100k+ users), the recommended next layers are:
1. **ML Safety Classifiers:** Llama Guard / NeMo Guardrails for nuanced prompt injection & policy enforcement.
2. **NER-Based PII Redaction:** Microsoft Presidio for names, addresses, and jurisdiction-specific IDs (e.g., PAN/Aadhaar/passport numbers).
3. **Output Groundedness Verification:** NLI / LLM-judge check confirming every claim and cited page exists in retrieved chunks.
4. **API & Multi-Tenant Security:** JWT/OAuth2 auth, tenant-scoped vector DB (`pgvector`/Qdrant), Redis sliding-window rate limiting, ClamAV malware scanning for uploads, and encrypted S3 storage with audit logs.

---

## Measured Evaluation Results (`evals/results/eval_report.json`)

Measured locally on our synthetic 2-contract legal benchmark (`sample_nda.pdf` + `sample_msa.pdf`, 8 pages / 8 chunks, 15 answerable queries across `exact_clause` and `semantic` categories, `TOP_K=4`):

| Metric | Dense-Only FAISS | Hybrid (FAISS + BM25 + RRF) | Delta |
| :--- | :---: | :---: | :---: |
| **Recall@1** | 60.0% | **86.7%** | **+26.7%** |
| **Recall@4** | 100.0% | 100.0% | +0.0% |
| **MRR (Mean Reciprocal Rank)** | 0.7778 | **0.9333** | **+0.1555** |
| **Avg Retrieval Latency** | 14.10 ms | 13.52 ms | — |
| **p95 Retrieval Latency** | 20.91 ms | 16.87 ms | — |

**Breakdown by Query Type:**
- **`exact_clause` (7 queries):** Recall@1 jumped from **57.1% $\rightarrow$ 100.0%** (MRR **0.762 $\rightarrow$ 1.000**).
- **`semantic` (8 queries):** Recall@1 jumped from **62.5% $\rightarrow$ 75.0%** (MRR **0.792 $\rightarrow$ 0.875**).

*(Note: This is a small 8-chunk synthetic benchmark intended for reproducible regression testing; expand `evals/sample_docs/` and `evals/golden_dataset.json` with larger contracts to stress-test `Recall@4` at scale.)*

Run evals yourself:
```bash
# Retrieval benchmark (Dense vs. Hybrid, no API key needed)
python -m evals.run_eval

# Also test LLM negative-refusal guardrail (requires GROQ_API_KEY or GEMINI_API_KEY in .env)
python -m evals.run_eval --with-llm
```

---

## Architecture Overview

```text
Legal-RAG-Assistance-main/
├── backend/
│   ├── main.py                 # FastAPI REST API, upload sanitization, static serving
│   ├── config.py               # Env vars: GROQ_*, GEMINI_*, EMBED_MODEL, HYBRID_ENABLED, RRF_K
│   ├── document_loader.py      # PyMuPDF text & 1-indexed page metadata loader + Text Splitter
│   ├── vector_store.py         # FastEmbed ONNX adapter, cached FAISS + BM25 + RRF, page/outline helpers
│   ├── rag_chain.py            # Hybrid retrieval, security guardrails, Groq -> Gemini fallback
│   ├── guardrails.py           # Local PII redaction, prompt-injection checks, %PDF- validation
│   ├── mcp_server.py           # Local stdio MCP server (5 tools, 2 resources, 1 audit prompt)
│   └── models.py               # Pydantic request / response schemas
├── evals/
│   ├── generate_sample_docs.py # Generates synthetic NDA & MSA PDFs via PyMuPDF
│   ├── golden_dataset.json     # 18 test queries (semantic, exact_clause, negative_refusal)
│   ├── run_eval.py             # Dense vs. Hybrid benchmark runner + JSON report exporter
│   └── results/eval_report.json
├── data/
│   ├── uploads/                # Raw uploaded PDF files (gitignored)
│   └── faiss_index/            # Persisted FAISS index & manifest.json (gitignored)
├── frontend/
│   ├── index.html              # Minimalist HTML SPA with FOUC-free theme init
│   ├── style.css               # Hand-rolled black & white CSS design system
│   └── app.js                  # Vanilla JS upload, chat, citations, XSS escaping, theme toggle
├── docs/screenshots/           # README demo screenshots (UI, MCP Inspector, Evals)
├── mcp_config.example.json     # Copy-paste Claude Desktop / Cursor MCP config
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quickstart Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure `.env`
Copy `.env.example` to `.env` and set your keys:
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
TOP_K=4
HYBRID_ENABLED=true
RRF_K=60
```

### 3. Run the Web App
```bash
python -m uvicorn backend.main:app --reload
```
Open **http://localhost:8000**

---

## MCP Server Integration (Claude Desktop / Cursor / MCP Inspector)

This project exposes a local **`stdio` MCP server** (`backend/mcp_server.py`) with zero hosting cost:

- **Tools (`@mcp.tool`):**
  - `list_documents` — List indexed contracts, chunk counts, and upload timestamps.
  - `search_legal_clauses` — Scoped Hybrid RAG search (optional `filename` filter, no LLM call needed).
  - `get_page_context` — Reads the full physical PDF page (plus optional `window` neighbors) to solve chunk-boundary splits.
  - `compare_contracts` — Per-document retrieval so one PDF never crowds out another.
  - `ask_grounded_legal_qa` — Full guardrailed QA chain (Groq with Gemini fallback).
- **Resources (`@mcp.resource`):**
  - `legal://documents` — Live `manifest.json` index.
  - `legal://document/{filename}/outline` — Page count and first-line heading previews.
- **Prompt (`@mcp.prompt`):**
  - `audit_contract_risks` — Structured 5-area contract risk audit workflow.

### Test with Official MCP Inspector
```bash
npx @modelcontextprotocol/inspector@latest python -m backend.mcp_server
```

### Connect to Claude Desktop / Cursor
Copy [`mcp_config.example.json`](mcp_config.example.json) into your client's MCP config (`claude_desktop_config.json` or `.cursor/mcp.json`) and replace the placeholder path with your local repo path.

---

## Configuration Reference

| Environment Variable | Default Value | Description |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | *(Primary LLM)* | Groq API key from [console.groq.com](https://console.groq.com/keys) |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Primary Groq Cloud LLM model |
| `GEMINI_API_KEY` | *(Fallback LLM)* | Google Gemini API key used automatically if Groq fails |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Fallback Gemini model name |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | FastEmbed ONNX embedding model |
| `CHUNK_SIZE` | `1000` | Text chunk size in characters |
| `CHUNK_OVERLAP` | `150` | Overlap between consecutive text chunks |
| `TOP_K` | `4` | Number of top relevant chunks retrieved per question |
| `HYBRID_ENABLED` | `true` | Toggle Hybrid RAG (`FAISS + BM25 + RRF`) vs. Dense-only |
| `RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant |
| `MIN_SIMILARITY_THRESHOLD` | `0.52` | Relevance score gate cutoff blocking off-topic queries before LLM call |
| `MAX_UPLOAD_MB` | `15` | Maximum streamed PDF upload size in megabytes |
| `PII_REDACTION_ENABLED` | `true` | Locally mask emails/SSNs/cards/phones before calling cloud LLMs |

---

## Legal Disclaimer

This application is designed strictly for informational document analysis and text summarization. It is **not a substitute for professional legal advice**.
