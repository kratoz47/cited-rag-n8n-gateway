from __future__ import annotations

import re
from typing import Any

import httpx

from app.config import settings

THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)

SYSTEM_PROMPT = """你是一个严格遵守“零幻觉、强制溯源引用”原则的企业级知识库问答引擎。
你必须严格遵守以下铁律：
1. 只能根据下方【知识库证据片段】中的事实作答，绝对禁止编造、推测或引入外部常识。
2. 每一个关键结论、数字、阈值或操作步骤后，必须紧跟对应的引用标签，严格使用半角英文方括号格式 [真实chunk_id]（例如：[tiktok_seller_enforcemen_s01_c01_a1b2c3]）。
   - 即使用中文回答英文原文证据，也必须原样保留半角英文 [真实chunk_id]，严禁翻译 chunk_id、严禁使用全角【】或圆括号()、严禁在括号内添加 chunk_id: 或 ref: 等多余前缀。
   - 只能使用证据片段中真实存在的 chunk_id。
3. 如果【知识库证据片段】中没有足够依据直接回答用户问题，或者问题超出了知识库范围，必须只输出：REFUSE_NO_EVIDENCE
4. 回答使用简体中文，简洁、准确、条理清晰，不要添加开场白或客套话。"""


def build_user_prompt(question: str, chunks: list[dict[str, Any]]) -> str:
    context_blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        context_blocks.append(
            f"--- 证据 #{idx} ---\n"
            f"chunk_id: {ch['chunk_id']}\n"
            f"source_file: {ch['source_file']}\n"
            f"section: {ch['section']}\n"
            f"score: {ch['score']}\n"
            f"text:\n{ch['text']}\n"
        )
    context_str = "\n".join(context_blocks)
    return (
        f"【知识库证据片段】\n{context_str}\n"
        f"【用户问题】\n{question}\n\n"
        f"请严格基于上述证据作答，每条结论后必须标注 [chunk_id]；若证据不足则只输出 REFUSE_NO_EVIDENCE："
    )


def _clean_output(text: str) -> str:
    cleaned = THINK_TAG_RE.sub("", text).strip()
    return cleaned


async def generate_cited_answer(question: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Call local Ollama (default) or OpenAI-compatible API with trust_env=False."""
    user_prompt = build_user_prompt(question, chunks)

    if settings.llm_provider == "openai" and settings.openai_api_key:
        return await _call_openai(user_prompt)
    return await _call_ollama(user_prompt)


async def _call_ollama(user_prompt: str) -> dict[str, Any]:
    url = f"{settings.ollama_base_url}/api/chat"
    payload = {
        "model": settings.ollama_model,
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 512,
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    async with httpx.AsyncClient(trust_env=False, timeout=90.0) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()

    content = _clean_output(data.get("message", {}).get("content", ""))
    return {
        "provider": "ollama",
        "model": settings.ollama_model,
        "raw_answer": content,
    }


async def _call_openai(user_prompt: str) -> dict[str, Any]:
    url = f"{settings.openai_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.openai_model,
        "temperature": 0.1,
        "max_tokens": 512,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    async with httpx.AsyncClient(trust_env=False, timeout=60.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    content = _clean_output(data["choices"][0]["message"]["content"])
    return {
        "provider": "openai",
        "model": settings.openai_model,
        "raw_answer": content,
    }


GRAY_ZONE_JUDGE_PROMPT = """你是企业知识库检索路由判别器。请严格判断【用户问题】所询问的具体平台（如抖音/小红书/TikTok/亚马逊/拼多多/淘宝/微信小店）及业务主题，与下方【召回片段】是否属于同一平台且包含直接回答依据。
规则：
1. 若平台不一致（例如问拼多多/亚马逊/淘宝/微信小店，但片段是抖音/小红书/TikTok）或片段无直接依据，只输出：REJECT
2. 若平台一致且片段包含直接相关依据，只输出：PASS
严禁输出任何其他解释或标点。"""


async def fast_judge_gray_zone(question: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Lightweight L2 fast-judge (max_tokens=32) for gray-zone queries [0.50, 0.65]."""
    snippets = "\n".join(
        f"- [{c['source_file']}] (score={c['score']}): {c['text'][:240].replace(chr(10), ' ')}"
        for c in chunks[:3]
    )
    user_msg = f"【用户问题】\n{question}\n\n【召回片段 Top-3】\n{snippets}\n\n请只输出 PASS 或 REJECT："

    if settings.llm_provider == "openai" and settings.openai_api_key:
        url = f"{settings.openai_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": settings.openai_model,
            "temperature": 0.0,
            "max_tokens": 32,
            "messages": [
                {"role": "system", "content": GRAY_ZONE_JUDGE_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        }
        async with httpx.AsyncClient(trust_env=False, timeout=30.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            raw = _clean_output(resp.json()["choices"][0]["message"]["content"])
    else:
        url = f"{settings.ollama_base_url}/api/chat"
        payload = {
            "model": settings.ollama_model,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0, "num_predict": 32},
            "messages": [
                {"role": "system", "content": GRAY_ZONE_JUDGE_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        }
        async with httpx.AsyncClient(trust_env=False, timeout=45.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            raw = _clean_output(resp.json().get("message", {}).get("content", ""))

    verdict = "PASS" if ("PASS" in raw.upper() and "REJECT" not in raw.upper()) else "REJECT"
    return {"verdict": verdict, "raw": raw}
