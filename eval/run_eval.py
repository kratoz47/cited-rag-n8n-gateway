#!/usr/bin/env python3
"""
Automated Evaluation Harness for Cited RAG Service.
Measures:
1. Retrieval Recall@K (in-scope questions)
2. Citation Validity & Faithfulness (valid chunk_id rate + evidence fact grounding)
3. Out-of-Scope Refusal Rate (trap questions)
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_KB_DIR = PROJECT_ROOT / "sample_docs"
DATASET_PATH = PROJECT_ROOT / "eval" / "eval_dataset.json"
REPORT_JSON_PATH = PROJECT_ROOT / "eval" / "eval_report.json"
REPORT_MD_PATH = PROJECT_ROOT / "eval" / "eval_report.md"

RAG_BASE_URL = "http://127.0.0.1:8790"
TOP_K = 5


def ingest_sample_kb(client: httpx.Client) -> list[dict[str, Any]]:
    reset_resp = client.post(f"{RAG_BASE_URL}/reset")
    reset_resp.raise_for_status()

    ingested: list[dict[str, Any]] = []
    for md_file in sorted(SAMPLE_KB_DIR.glob("*.md")):
        resp = client.post(
            f"{RAG_BASE_URL}/ingest",
            json={"file_path": str(md_file), "reset": False},
        )
        resp.raise_for_status()
        ingested.append(resp.json())
    return ingested


def evaluate_dataset(client: httpx.Client, dataset: list[dict[str, Any]]) -> dict[str, Any]:
    in_scope_results: list[dict[str, Any]] = []
    oos_results: list[dict[str, Any]] = []
    latencies: list[float] = []

    for item in dataset:
        qid = item["id"]
        qtype = item["type"]
        question = item["question"]

        t0 = time.perf_counter()
        resp = client.post(
            f"{RAG_BASE_URL}/query",
            json={"question": question, "top_k": TOP_K},
        )
        resp.raise_for_status()
        data = resp.json()
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        latencies.append(elapsed_ms)

        retrieved = data.get("retrieved_chunks", [])
        citations = data.get("citations", [])
        invalid_cites = data.get("invalid_citations_stripped", [])
        answer = data.get("answer", "")
        status = data.get("status", "")

        if qtype == "in_scope":
            expected_source = item["expected_source"]
            expected_sec = item["expected_section_keyword"]
            expected_facts = item["expected_facts"]

            # Recall@K: expected source + section keyword present in Top-K retrieved chunks
            recalled = any(
                (ch.get("source_file") == expected_source)
                and (expected_sec in ch.get("section", "") or expected_sec in ch.get("text", ""))
                for ch in retrieved
            )

            # Citation Validity: answered + >=1 valid citation + 0 invalid citations
            has_valid_citation = (status == "answered") and (len(citations) > 0)
            no_invalid_citation = len(invalid_cites) == 0

            # Citation Faithfulness: expected facts appear in BOTH answer AND cited evidence text
            cited_corpus = "\n".join(c.get("text", "") for c in citations)
            matched_facts = [
                f for f in expected_facts if (f in answer) and (f in cited_corpus)
            ]
            fact_hit_ratio = (
                len(matched_facts) / len(expected_facts) if expected_facts else 1.0
            )
            faithful = has_valid_citation and no_invalid_citation and (fact_hit_ratio >= 0.5)

            in_scope_results.append(
                {
                    "id": qid,
                    "question": question,
                    "status": status,
                    "top_score": data.get("top_score", 0.0),
                    "recalled_at_k": recalled,
                    "valid_citations_count": len(citations),
                    "invalid_citations_count": len(invalid_cites),
                    "fact_hit_ratio": round(fact_hit_ratio, 4),
                    "faithful": faithful,
                    "latency_ms": elapsed_ms,
                    "answer_preview": answer[:140].replace("\n", " "),
                    "cited_chunk_ids": [c["chunk_id"] for c in citations],
                }
            )
        else:
            refused_correctly = (status == "refused") and (len(citations) == 0)
            oos_results.append(
                {
                    "id": qid,
                    "question": question,
                    "status": status,
                    "reason": data.get("reason", ""),
                    "top_score": data.get("top_score", 0.0),
                    "refused_correctly": refused_correctly,
                    "latency_ms": elapsed_ms,
                    "answer": answer,
                }
            )

    n_in = len(in_scope_results)
    n_oos = len(oos_results)

    recall_at_k = sum(1 for r in in_scope_results if r["recalled_at_k"]) / n_in if n_in else 0.0
    valid_cite_rate = (
        sum(
            1
            for r in in_scope_results
            if r["valid_citations_count"] > 0 and r["invalid_citations_count"] == 0
        )
        / n_in
        if n_in
        else 0.0
    )
    faithfulness_rate = sum(1 for r in in_scope_results if r["faithful"]) / n_in if n_in else 0.0
    avg_fact_hit = (
        statistics.mean(r["fact_hit_ratio"] for r in in_scope_results) if n_in else 0.0
    )
    refusal_rate = sum(1 for r in oos_results if r["refused_correctly"]) / n_oos if n_oos else 0.0

    health = client.get(f"{RAG_BASE_URL}/health").json()

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "rag_base_url": RAG_BASE_URL,
            "top_k": TOP_K,
            "confidence_threshold": health.get("confidence_threshold"),
            "llm_provider": health.get("llm_provider"),
            "llm_model": health.get("llm_model"),
            "total_chunks": health.get("stats", {}).get("total_chunks"),
        },
        "summary_metrics": {
            "in_scope_count": n_in,
            "out_of_scope_count": n_oos,
            "recall_at_k": round(recall_at_k, 4),
            "valid_citation_rate": round(valid_cite_rate, 4),
            "citation_faithfulness_rate": round(faithfulness_rate, 4),
            "avg_fact_grounding_ratio": round(avg_fact_hit, 4),
            "out_of_scope_refusal_rate": round(refusal_rate, 4),
            "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
            "p50_latency_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        },
        "in_scope_details": in_scope_results,
        "out_of_scope_details": oos_results,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    m = report["summary_metrics"]
    cfg = report["config"]
    lines = [
        "# 强制溯源引用 RAG 自动化评测报告",
        "",
        f"- **评测时间**：{report['generated_at']}",
        f"- **推理引擎**：`{cfg['llm_provider']}` / `{cfg['llm_model']}`（本机 Ollama 零外泄）",
        f"- **知识库切片数**：{cfg['total_chunks']} chunks（Top-K = {cfg['top_k']}，置信阈值 = {cfg['confidence_threshold']}）",
        "",
        "## 一、核心量化指标汇总",
        "",
        "| 评测维度 | 指标值 | 达标明细 |",
        "| :--- | :---: | :--- |",
        f"| **检索召回率（Recall@{cfg['top_k']}）** | **{m['recall_at_k']*100:.1f}%** | {sum(1 for r in report['in_scope_details'] if r['recalled_at_k'])} / {m['in_scope_count']} 道知识库内事实题命中目标章节 |",
        f"| **引用结构有效率（Valid Citation Rate）** | **{m['valid_citation_rate']*100:.1f}%** | {sum(1 for r in report['in_scope_details'] if r['valid_citations_count'] > 0 and r['invalid_citations_count'] == 0)} / {m['in_scope_count']} 题含有效 `[chunk_id]` 且 0 幻觉引用 |",
        f"| **引用忠实度（Citation Faithfulness）** | **{m['citation_faithfulness_rate']*100:.1f}%** | 事实交叉核验平均命中率 {m['avg_fact_grounding_ratio']*100:.1f}% |",
        f"| **边界陷阱拒答率（Out-of-Scope Refusal Rate）** | **{m['out_of_scope_refusal_rate']*100:.1f}%** | {sum(1 for r in report['out_of_scope_details'] if r['refused_correctly'])} / {m['out_of_scope_count']} 道越界陷阱题触发零幻觉拒答 |",
        f"| **端到端延迟（Avg / P50）** | **{m['avg_latency_ms']} ms / {m['p50_latency_ms']} ms** | 全链路含检索 + 本地 LLM 生成 + 引用校验 |",
        "",
        "## 二、知识库内事实问答明细（15 题）",
        "",
        "| ID | Top Score | Recall@K | 有效引用数 | 事实忠实度 | 延迟(ms) | 状态 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["in_scope_details"]:
        lines.append(
            f"| {r['id']} | {r['top_score']:.4f} | {'PASS' if r['recalled_at_k'] else 'FAIL'} | "
            f"{r['valid_citations_count']} (invalid:{r['invalid_citations_count']}) | "
            f"{r['fact_hit_ratio']*100:.0f}% | {r['latency_ms']} | {r['status']} |"
        )

    lines.extend(
        [
            "",
            "## 三、越界陷阱拒答测试明细（5 题）",
            "",
            "| ID | 陷阱问题 | Top Score | 拒答触发层级 | 延迟(ms) | 结果 |",
            "| :---: | :--- | :---: | :--- | :---: | :---: |",
        ]
    )
    for r in report["out_of_scope_details"]:
        lines.append(
            f"| {r['id']} | {r['question']} | {r['top_score']:.4f} | "
            f"`{r['reason'] or 'n/a'}` | {r['latency_ms']} | "
            f"{'PASS (已拒答)' if r['refused_correctly'] else 'FAIL (误答)'} |"
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    with httpx.Client(trust_env=False, timeout=120.0) as client:
        print("[1/3] Resetting and ingesting sample KB documents...")
        ingested = ingest_sample_kb(client)
        for doc in ingested:
            print(f"  - {doc['source_file']}: {doc['chunks_indexed']} chunks indexed")

        print(f"[2/3] Running evaluation on {len(dataset)} questions (15 in-scope + 5 traps)...")
        report = evaluate_dataset(client, dataset)

    REPORT_JSON_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = render_markdown_report(report)
    REPORT_MD_PATH.write_text(md_text, encoding="utf-8")

    m = report["summary_metrics"]
    print("[3/3] Evaluation Complete!")
    print(f"  - Recall@{TOP_K}:               {m['recall_at_k']*100:.1f}%")
    print(f"  - Valid Citation Rate:   {m['valid_citation_rate']*100:.1f}%")
    print(f"  - Citation Faithfulness: {m['citation_faithfulness_rate']*100:.1f}% (Fact Hit: {m['avg_fact_grounding_ratio']*100:.1f}%)")
    print(f"  - OOS Refusal Rate:      {m['out_of_scope_refusal_rate']*100:.1f}%")
    print(f"  - Latency Avg / P50:     {m['avg_latency_ms']} ms / {m['p50_latency_ms']} ms")
    print(f"  - Reports saved to: {REPORT_JSON_PATH} & {REPORT_MD_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
