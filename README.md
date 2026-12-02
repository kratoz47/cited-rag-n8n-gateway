# Cited RAG & n8n Gateway

A local-first, zero-hallucination Retrieval-Augmented Generation (RAG) API gateway and n8n webhook automation kit. Built on **FastAPI + ChromaDB + Ollama (`bge-m3` / OpenAI-compatible LLMs)**, it enforces mandatory `[chunk_id]` evidence citations, dual-layer refusal gating, and 3-tier gray-zone routing to eliminate unsupported claims and cross-domain hallucinations.

## Key Capabilities

- **Dual-Layer Zero-Hallucination Refusal Gate**: Combines vector similarity hard rejection (L1) with an evidence-grounded LLM refusal gate (`REFUSE_NO_EVIDENCE`) and post-generation citation verifier that strips any fabricated `[chunk_id]`.
- **3-Tier Gray-Zone Routing (`[0.50, 0.65]`)**: Queries falling in the ambiguous similarity band are routed through a lightweight L2 fast-judge (`max_tokens=32`, `temperature=0.0`) before full generation, blocking cross-domain trap queries at minimal latency.
- **Cross-Lingual Citation Normalization & Retry**: Automatically normalizes formatting drift (`【id】`, `[chunk_id: id]`, `(id)`) into strict `[chunk_id]` tokens, with a one-shot enforcement retry when citations are omitted.
- **Multi-Collection Isolation**: Isolate independent knowledge bases within persistent ChromaDB collections, supporting both local neural dense embeddings (`ollama:bge-m3`) and deterministic 2048-dim bilingual lexical hashing.
- **Ready-to-Import n8n Workflows**: Includes two drop-in n8n webhook pipelines (`01_doc_ingest_pipeline.json` and `02_cited_rag_qa_webhook.json`) with automated branching for answered vs. refused payloads.

## Architecture

```mermaid
flowchart TD
    Q["Client / n8n Webhook POST /query"] --> R["ChromaDB Retriever (Top-K Cosine Similarity)"]
    R --> G1{"3-Tier Routing Gate\n(top_score vs [0.50, 0.65])"}

    G1 -- "Score < 0.50\nZone 1: L1 Hard Reject" --> REF1["Refused (< 40ms)\nreason: below_confidence_threshold"]
    G1 -- "0.50 <= Score <= 0.65\nZone 2: Gray-Zone L2 Fast-Judge" --> J{"L2 Fast-Judge\n(max_tokens=32)"}
    G1 -- "Score > 0.65\nZone 3: High-Confidence Pass" --> GEN

    J -- "REJECT" --> REF2["Refused\nreason: gray_zone_l2_rejected"]
    J -- "PASS" --> GEN["Grounded LLM Generation\n(Strict [chunk_id] Prompt)"]

    GEN --> G2{"Gate 2: Evidence Check\n& Citation Verifier"}
    G2 -- "REFUSE_NO_EVIDENCE" --> REF3["Refused\nreason: llm_insufficient_evidence"]
    G2 -- "Missing [chunk_id]" --> RETRY["One-Shot Citation Enforcement Retry"]
    RETRY --> VERIFY["Normalize & Strip Invalid chunk_ids"]
    G2 -- "Valid [chunk_id]" --> VERIFY
    VERIFY --> ANS["Structured JSON Response\n(answer + verified citations[])"]
```

## Benchmark Results (v3.1 · 20-Question Evaluation Suite)

Evaluated on a 20-question cross-domain benchmark (15 in-domain factual questions + 5 cross-platform / out-of-scope trap questions) running locally on **Ollama `qwen3.5:9b-q4_K_M` + `bge-m3`** with 3-tier gray-zone routing `[0.50, 0.65]`:

| Metric | v3.1 Measured Score | Evaluation Criteria |
| :--- | :---: | :--- |
| **Retrieval Recall@5** | **100.0%** | 15 / 15 in-domain questions retrieved the exact source document in Top-5 |
| **Valid Citation Rate** | **100.0%** | 15 / 15 answers contained valid `[chunk_id]` citations with 0 hallucinated IDs |
| **Claim-Level Faithfulness** | **97.8%** (Micro) / **96.7%** (Macro) | 45 / 46 atomic factual claims verified in both answer and cited evidence text |
| **Out-of-Scope Refusal Rate** | **100.0%** | 5 / 5 trap queries intercepted (1 L1 hard reject + 4 gray-zone L2 rejects) |
| **Positive / Negative Safety Margin** | **`+0.1144`** | In-domain Min `0.6946` vs. Out-of-scope Max `0.5802` |
| **OOS Trap Avg Latency** | **3.12 s** | L1 hard reject `< 40 ms`; Gray-zone L2 fast-judge `~3.8 s` |

## 3-Step Quick Start

### 1. Install Dependencies & Configure Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Pull local models if using Ollama (default):
ollama pull bge-m3
ollama pull qwen3.5:9b-q4_K_M
```

### 2. Start the RAG Gateway (and Optional n8n)

```bash
# Terminal 1: Start FastAPI RAG Gateway on http://127.0.0.1:8790
./start_rag.sh

# Terminal 2 (Optional): Start local n8n on http://127.0.0.1:5678
./start_n8n.sh
```

Import `n8n_workflows/01_doc_ingest_pipeline.json` and `n8n_workflows/02_cited_rag_qa_webhook.json` in the n8n UI to expose webhook endpoints (`/webhook/rag-ingest` and `/webhook/rag-qa`).

### 3. Ingest Sample Docs & Run Queries

The repository includes 3 sanitized Yunnan High-Altitude Travel SOP documents under `sample_docs/`.

```bash
# Ingest a sample document
curl -X POST http://127.0.0.1:8790/ingest \
  -F "file=@sample_docs/01_altitude_acclimatization_sop.md"

# Query an in-scope question (returns grounded answer + verified citations)
curl -s -X POST http://127.0.0.1:8790/query \
  -H "Content-Type: application/json" \
  -d '{"question": "过夜海拔超过 3000 米时，相邻两晚的过夜海拔净增幅上限是多少？", "top_k": 5}' | jq .

# Query an out-of-scope trap question (triggers zero-hallucination refusal)
curl -s -X POST http://127.0.0.1:8790/query \
  -H "Content-Type: application/json" \
  -d '{"question": "SpaceX 星舰首次载人登陆火星的生命维持系统规格是什么？", "top_k": 5}' | jq .
```

To run the automated 20-question evaluation harness against `sample_docs/`:

```bash
python eval/run_eval.py
```

## Project Structure

```text
cited-rag-n8n-gateway/
├── app/
│   ├── config.py          # Environment & threshold configuration
│   ├── parser.py          # Markdown / TXT / PDF section-aware chunker
│   ├── retriever.py       # Multi-collection ChromaDB + bge-m3 / hashed embedders
│   ├── llm_client.py      # Ollama / OpenAI-compatible client & L2 fast-judge
│   └── main.py            # FastAPI endpoints, 3-tier routing & citation verifier
├── eval/
│   ├── eval_dataset.json  # 20-question benchmark (15 in-scope + 5 OOS traps)
│   └── run_eval.py        # Automated Recall@K, Faithfulness & Refusal harness
├── n8n_workflows/
│   ├── 01_doc_ingest_pipeline.json
│   └── 02_cited_rag_qa_webhook.json
├── sample_docs/           # 3 sanitized Yunnan High-Altitude Travel SOPs
├── start_rag.sh
├── start_n8n.sh
├── requirements.txt
└── .env.example
```

## License

Released under the [MIT License](LICENSE).
