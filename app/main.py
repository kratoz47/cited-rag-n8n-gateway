from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import settings
from app.llm_client import fast_judge_gray_zone, generate_cited_answer
from app.parser import extract_text_from_bytes, extract_text_from_file, parse_and_chunk
from app.retriever import ChromaRetriever

REFUSAL_MESSAGE = "知识库中未找到足够依据"
CITATION_RE = re.compile(r"\[([a-zA-Z0-9_\-]+)\]")

# Per-collection dual-threshold gray-zone routing (low_reject, high_pass)
# Preserves sample_sop_kb single threshold (0.12) untouched.
COLLECTION_GRAY_ZONE_THRESHOLDS: dict[str, tuple[float, float]] = {
    "multi_domain_kb": (0.50, 0.65),
}

# Pre-validation citation normalizers for cross-lingual LLM formatting drift
_PREFIXED_BRACKET_RE = re.compile(
    r"[\[\【]\s*(?:chunk_id|ref|source|id)\s*[:：]\s*([a-zA-Z0-9_\-]+)\s*[\]\】]",
    flags=re.IGNORECASE,
)
_FULLWIDTH_BRACKET_RE = re.compile(r"【\s*([a-zA-Z0-9_\-]+)\s*】")
_PAREN_OR_TICK_RE = re.compile(
    r"[\(（`]\s*(?:(?:chunk_id|ref|source|id)\s*[:：]\s*)?([a-zA-Z0-9_\-]+)\s*[\)）`]",
    flags=re.IGNORECASE,
)


def normalize_citations(text: str, valid_chunk_ids: set[str]) -> str:
    """Normalize 【id】, [chunk_id: id], [ref: id], (id), `id` into standard [id]."""
    out = _PREFIXED_BRACKET_RE.sub(r"[\1]", text)
    out = _FULLWIDTH_BRACKET_RE.sub(r"[\1]", out)

    def _replace_if_known(match: re.Match[str]) -> str:
        cid = match.group(1)
        return f"[{cid}]" if cid in valid_chunk_ids else match.group(0)

    out = _PAREN_OR_TICK_RE.sub(_replace_if_known, out)
    return out

app = FastAPI(
    title="Cited RAG & n8n Gateway",
    version="1.1.0",
    description="Local ChromaDB (Multi-Collection Isolated) + Zero-Hallucination Refusal Gate + Strict Citation Verification RAG API",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

retriever = ChromaRetriever(
    persist_dir=settings.chroma_persist_dir,
    default_collection=settings.chroma_collection,
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question")
    top_k: int | None = Field(default=None, ge=1, le=20)
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    collection: str | None = Field(default=None, description="Target ChromaDB collection")


class IngestJSONRequest(BaseModel):
    file_path: str | None = None
    filename: str | None = None
    content: str | None = None
    reset: bool = False
    collection: str | None = None


@app.get("/health")
async def health(collection: str | None = Query(default=None)) -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "cited-rag-api",
        "version": "1.1.0",
        "port": settings.rag_port,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.ollama_model if settings.llm_provider == "ollama" else settings.openai_model,
        "confidence_threshold": settings.confidence_threshold,
        "default_collection": settings.chroma_collection,
        "stats": retriever.stats(collection=collection),
        "collections": retriever.list_collections(),
    }


@app.get("/collections")
async def list_collections() -> dict[str, Any]:
    return {
        "default_collection": settings.chroma_collection,
        "collections": retriever.list_collections(),
    }


@app.get("/stats")
async def stats(collection: str | None = Query(default=None)) -> dict[str, Any]:
    return retriever.stats(collection=collection)


@app.post("/reset")
async def reset_kb(collection: str | None = Query(default=None)) -> dict[str, Any]:
    retriever.reset(collection=collection)
    return {"status": "reset_ok", "stats": retriever.stats(collection=collection)}


@app.post("/ingest")
async def ingest_document(
    request: Request,
    file: UploadFile | None = File(default=None),
    reset: bool = Form(default=False),
    collection: str | None = Form(default=None),
) -> dict[str, Any]:
    """
    Ingest .md / .txt / .pdf into target ChromaDB collection with mandatory metadata:
    {"source_file", "section", "chunk_id", "text"}.
    Supports both multipart/form-data file upload and application/json payload.
    """
    content_type = request.headers.get("content-type", "")
    source_file = ""
    raw_text = ""
    should_reset = reset
    target_collection = collection or request.query_params.get("collection")

    if "application/json" in content_type:
        body = await request.json()
        payload = IngestJSONRequest(**body)
        should_reset = payload.reset
        if payload.collection:
            target_collection = payload.collection
        if payload.file_path:
            fp = Path(payload.file_path).expanduser().resolve()
            try:
                raw_text = extract_text_from_file(fp)
            except (FileNotFoundError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            source_file = fp.name
        elif payload.filename and payload.content is not None:
            source_file = payload.filename
            raw_text = payload.content
        else:
            raise HTTPException(
                status_code=400,
                detail="JSON payload requires either 'file_path' or ('filename' + 'content').",
            )
    elif file is not None:
        source_file = file.filename or "uploaded.txt"
        raw_bytes = await file.read()
        try:
            raw_text = extract_text_from_bytes(source_file, raw_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide either a multipart 'file' upload or JSON body.",
        )

    if should_reset:
        retriever.reset(collection=target_collection)

    chunks = parse_and_chunk(
        source_file=source_file,
        text=raw_text,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    indexed = retriever.upsert_chunks(chunks, collection=target_collection)
    col_stats = retriever.stats(collection=target_collection)

    return {
        "status": "ingested",
        "collection": col_stats["collection"],
        "source_file": source_file,
        "chunks_indexed": indexed,
        "chunk_ids": [c["chunk_id"] for c in chunks],
        "total_chunks_in_kb": col_stats["total_chunks"],
    }


@app.post("/query")
async def query_kb(req: QueryRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    top_k = req.top_k or settings.top_k
    target_collection = req.collection or settings.chroma_collection
    gray_zone_bounds = COLLECTION_GRAY_ZONE_THRESHOLDS.get(target_collection)
    if req.confidence_threshold is not None:
        low_threshold = req.confidence_threshold
        high_threshold = req.confidence_threshold
    elif gray_zone_bounds is not None:
        low_threshold, high_threshold = gray_zone_bounds
    else:
        low_threshold = settings.confidence_threshold
        high_threshold = settings.confidence_threshold

    retrieved = retriever.query(req.question, top_k=top_k, collection=target_collection)
    top_score = retrieved[0]["score"] if retrieved else 0.0
    gray_zone_triggered = False
    route_zone = "high_confidence_pass"

    # Zone 1: Hard L1 Reject (< low_threshold)
    if not retrieved or top_score < low_threshold:
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "status": "refused",
            "reason": "below_confidence_threshold",
            "route_zone": "l1_hard_reject",
            "gray_zone_triggered": False,
            "collection": target_collection,
            "answer": REFUSAL_MESSAGE,
            "citations": [],
            "top_score": top_score,
            "threshold": low_threshold,
            "gray_zone_bounds": [low_threshold, high_threshold],
            "latency_ms": elapsed_ms,
            "retrieved_chunks": retrieved,
        }

    # Zone 2: Gray-Zone L2 Fast-Judge (low_threshold <= top_score <= high_threshold)
    if low_threshold < high_threshold and top_score <= high_threshold:
        gray_zone_triggered = True
        try:
            judge = await fast_judge_gray_zone(req.question, retrieved)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Gray-zone judge error: {exc}") from exc

        if judge["verdict"] != "PASS":
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            return {
                "status": "refused",
                "reason": "gray_zone_l2_rejected",
                "route_zone": "gray_zone_reject",
                "gray_zone_triggered": True,
                "gray_zone_verdict": judge["verdict"],
                "collection": target_collection,
                "answer": REFUSAL_MESSAGE,
                "citations": [],
                "top_score": top_score,
                "threshold": low_threshold,
                "gray_zone_bounds": [low_threshold, high_threshold],
                "latency_ms": elapsed_ms,
                "retrieved_chunks": retrieved,
            }
        route_zone = "gray_zone_pass"

    # Call LLM strictly grounded on retrieved chunks
    try:
        llm_res = await generate_cited_answer(req.question, retrieved)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM backend error: {exc}") from exc

    raw_answer = llm_res["raw_answer"]

    # Gate 2: LLM Evidence Refusal Gate
    if not raw_answer or "REFUSE_NO_EVIDENCE" in raw_answer:
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "status": "refused",
            "reason": "llm_insufficient_evidence",
            "route_zone": route_zone,
            "gray_zone_triggered": gray_zone_triggered,
            "collection": target_collection,
            "answer": REFUSAL_MESSAGE,
            "citations": [],
            "top_score": top_score,
            "threshold": low_threshold,
            "gray_zone_bounds": [low_threshold, high_threshold],
            "latency_ms": elapsed_ms,
            "provider": llm_res["provider"],
            "model": llm_res["model"],
            "retrieved_chunks": retrieved,
        }

    # Normalize formatting variants (【id】 / [chunk_id: id] / [ref: id] / (id)) before verification
    retrieved_map = {c["chunk_id"]: c for c in retrieved}
    valid_id_set = set(retrieved_map.keys())
    raw_answer = normalize_citations(raw_answer, valid_id_set)
    raw_cited_ids = CITATION_RE.findall(raw_answer)

    # One-shot citation enforcement retry if LLM answered with facts but omitted [chunk_id]
    if not any(cid in retrieved_map for cid in raw_cited_ids):
        retry_question = (
            f"{req.question}\n"
            f"（系统校验提示：你上一轮回答漏标了标准半角 [chunk_id] 引用标签。请严格基于上方证据重新作答，"
            f"并在每条结论末尾附带真实存在的半角英文 [chunk_id]（不要加 chunk_id: 前缀或全角括号）；"
            f"若证据不足则只输出 REFUSE_NO_EVIDENCE。）"
        )
        try:
            retry_res = await generate_cited_answer(retry_question, retrieved)
            retry_raw = retry_res["raw_answer"]
            if retry_raw and "REFUSE_NO_EVIDENCE" in retry_raw:
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
                return {
                    "status": "refused",
                    "reason": "llm_insufficient_evidence",
                    "route_zone": route_zone,
                    "gray_zone_triggered": gray_zone_triggered,
                    "collection": target_collection,
                    "answer": REFUSAL_MESSAGE,
                    "citations": [],
                    "top_score": top_score,
                    "threshold": low_threshold,
                    "gray_zone_bounds": [low_threshold, high_threshold],
                    "latency_ms": elapsed_ms,
                    "provider": retry_res["provider"],
                    "model": retry_res["model"],
                    "retrieved_chunks": retrieved,
                }
            if retry_raw:
                raw_answer = normalize_citations(retry_raw, valid_id_set)
                raw_cited_ids = CITATION_RE.findall(raw_answer)
        except Exception:
            pass

    valid_ids_ordered: list[str] = []
    invalid_ids: list[str] = []
    for cid in raw_cited_ids:
        if cid in retrieved_map:
            if cid not in valid_ids_ordered:
                valid_ids_ordered.append(cid)
        else:
            if cid not in invalid_ids:
                invalid_ids.append(cid)

    cleaned_answer = raw_answer
    for bad_id in invalid_ids:
        cleaned_answer = cleaned_answer.replace(f"[{bad_id}]", "")

    citations = [
        {
            "chunk_id": cid,
            "source_file": retrieved_map[cid]["source_file"],
            "section": retrieved_map[cid]["section"],
            "score": retrieved_map[cid]["score"],
            "text": retrieved_map[cid]["text"],
        }
        for cid in valid_ids_ordered
    ]

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "status": "answered",
        "route_zone": route_zone,
        "gray_zone_triggered": gray_zone_triggered,
        "collection": target_collection,
        "answer": cleaned_answer.strip(),
        "citations": citations,
        "invalid_citations_stripped": invalid_ids,
        "top_score": top_score,
        "threshold": low_threshold,
        "gray_zone_bounds": [low_threshold, high_threshold],
        "latency_ms": elapsed_ms,
        "provider": llm_res["provider"],
        "model": llm_res["model"],
        "retrieved_chunks": retrieved,
    }
