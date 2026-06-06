import json
import os
from io import BytesIO
from typing import Dict, Iterable, List

import requests
from pypdf import PdfReader

def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract plain text from all pages of a PDF."""
    reader = PdfReader(BytesIO(pdf_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def _chat_completion(messages: List[Dict[str, str]], api_key: str, model: str, base_url: str) -> str:
    base = base_url.rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"

    response = requests.post(
        f"{base}/chat/completions",
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
        json={"model": model, "messages": messages, "temperature": 0},
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    return payload["choices"][0]["message"]["content"]


def _parse_claims(raw_text: str) -> List[str]:
    text = (raw_text or "").strip()
    if not text:
        return []

    try:
        data = json.loads(text)
        if isinstance(data, list):
            return [str(item).strip() for item in data if str(item).strip()]
    except json.JSONDecodeError:
        pass

    claims = []
    for line in text.splitlines():
        line = line.strip().lstrip("-•0123456789. ").strip()
        if line:
            claims.append(line)
    return claims


def extract_claims(text: str, api_key: str, model: str, base_url: str) -> List[str]:
    sample = text[:12000]
    prompt = (
        "Extract up to 10 factual claims from the text. "
        "Return ONLY a JSON array of short claim strings, no markdown."
    )
    raw = _chat_completion(
        [
            {"role": "system", "content": "You extract verifiable factual claims."},
            {"role": "user", "content": f"{prompt}\n\nDocument:\n{sample}"},
        ],
        api_key=api_key,
        model=model,
        base_url=base_url,
    )
    return _parse_claims(raw)


def search_serper(claim: str, api_key: str, max_results: int = 5) -> List[Dict[str, str]]:
    response = requests.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        json={"q": claim, "num": max_results},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    organic = data.get("organic", [])[:max_results]
    return [
        {
            "title": item.get("title", ""),
            "snippet": item.get("snippet", ""),
            "url": item.get("link", ""),
        }
        for item in organic
    ]


def search_tavily(claim: str, api_key: str, max_results: int = 5) -> List[Dict[str, str]]:
    response = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": api_key,
            "query": claim,
            "search_depth": "advanced",
            "max_results": max_results,
            "include_answer": False,
            "include_raw_content": False,
        },
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    return [
        {
            "title": item.get("title", ""),
            "snippet": item.get("content", ""),
            "url": item.get("url", ""),
        }
        for item in data.get("results", [])[:max_results]
    ]


def _normalize_verdict(value: str) -> str:
    norm = (value or "").strip().lower()
    if norm in {"verified", "true", "supported"}:
        return "Verified"
    if norm in {"false", "incorrect", "debunked"}:
        return "False"
    return "Inaccurate"


def _evidence_blob(evidence: Iterable[Dict[str, str]]) -> str:
    rows = []
    for item in evidence:
        title = item.get("title", "").strip()
        snippet = item.get("snippet", "").strip()
        url = item.get("url", "").strip()
        rows.append(f"- {title}\n  Snippet: {snippet}\n  URL: {url}")
    return "\n".join(rows)


def verify_claim(claim: str, evidence: List[Dict[str, str]], api_key: str, model: str, base_url: str) -> Dict[str, str]:
    if not evidence:
        return {
            "Status": "Inaccurate",
            "Evidence": "No search evidence found",
            "Source": "",
        }

    prompt = (
        "Given a claim and evidence snippets, classify the claim as Verified, Inaccurate, or False. "
        "Return only JSON object with keys status, evidence, source_url."
    )
    raw = _chat_completion(
        [
            {
                "role": "system",
                "content": "You are a strict fact checker. Use only provided evidence.",
            },
            {
                "role": "user",
                "content": f"{prompt}\n\nClaim: {claim}\n\nEvidence:\n{_evidence_blob(evidence)}",
            },
        ],
        api_key=api_key,
        model=model,
        base_url=base_url,
    )

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"status": "Inaccurate", "evidence": raw, "source_url": ""}

    return {
        "Status": _normalize_verdict(parsed.get("status", "")),
        "Evidence": str(parsed.get("evidence", "")).strip() or "Insufficient evidence",
        "Source": str(parsed.get("source_url", "")).strip(),
    }


def search_claim(claim: str, provider: str, search_key: str) -> List[Dict[str, str]]:
    if provider == "Serper":
        return search_serper(claim, search_key)
    return search_tavily(claim, search_key)


def verify_claims(
    claims: List[str],
    provider: str,
    search_key: str,
    llm_key: str,
    llm_model: str,
    llm_base_url: str,
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for claim in claims:
        evidence = search_claim(claim, provider, search_key)
        judgment = verify_claim(claim, evidence, llm_key, llm_model, llm_base_url)
        rows.append({"Claim": claim, **judgment})
    return rows


def read_key(explicit_key: str, env_name: str) -> str:
    return (explicit_key or "").strip() or os.getenv(env_name, "").strip()
