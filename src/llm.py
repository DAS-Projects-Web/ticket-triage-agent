"""Tiny client for any OpenAI-compatible chat API.

Works with LM Studio (http://localhost:1234/v1), Ollama (http://localhost:11434/v1),
vLLM, llama.cpp server, OpenAI, OpenRouter, etc. Only dependency: requests.
"""
import json
import re
import time

import requests


class LLMError(RuntimeError):
    pass


def _post(url, body, api_key, timeout):
    return requests.post(url, json=body, timeout=timeout,
                         headers={"Authorization": f"Bearer {api_key}"})


def chat(messages, model, base_url, api_key="none", temperature=0.0,
         json_mode=False, timeout=600, retries=2):
    """Send a list of {"role": ..., "content": ...} messages, return the reply text."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    body = {"model": model, "messages": messages, "temperature": temperature}
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    last_error = None
    for attempt in range(retries + 1):
        try:
            r = _post(url, body, api_key, timeout)
            # Some servers (e.g. LM Studio) reject "json_object". Retry without it;
            # the judge prompt asks for JSON anyway and parse_json() is forgiving.
            if r.status_code == 400 and "response_format" in body:
                body.pop("response_format")
                r = _post(url, body, api_key, timeout)
            if r.status_code >= 400:
                raise LLMError(f"{r.status_code} from {url}: {r.text[:300]}")
            text = r.json()["choices"][0]["message"].get("content") or ""
            # "Thinking" models may wrap their reasoning in <think> tags. Drop it.
            return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        except requests.ConnectionError as e:
            raise LLMError(
                f"Could not reach {base_url}. Is the model server running? "
                "(LM Studio: Developer tab -> Start server. Ollama: `ollama serve`)") from e
        except (requests.Timeout, LLMError, KeyError, ValueError) as e:
            last_error = e
            time.sleep(1 + attempt)
    raise LLMError(str(last_error))


def parse_json(text):
    """Best-effort JSON parse: small models sometimes wrap JSON in prose or ``` fences."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        match = re.search(r"\{.*\}", text or "", re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return None


def embed(texts, model, base_url, api_key="none", timeout=600, batch=32):
    """Turn a list of strings into vectors via an OpenAI-compatible /embeddings endpoint."""
    url = f"{base_url.rstrip('/')}/embeddings"
    vectors = []
    for i in range(0, len(texts), batch):
        try:
            r = _post(url, {"model": model, "input": texts[i:i + batch]}, api_key, timeout)
        except requests.ConnectionError as e:
            raise LLMError(f"Could not reach {base_url} for embeddings.") from e
        if r.status_code >= 400:
            raise LLMError(f"Embedding model '{model}' failed ({r.status_code}): {r.text[:200]}")
        data = sorted(r.json()["data"], key=lambda d: d.get("index", 0))
        vectors += [d["embedding"] for d in data]
    return vectors
