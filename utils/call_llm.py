"""Shared LLM calling utilities for EnvScaler pipelines."""

from __future__ import annotations

import asyncio
import os
import time
from typing import List, Optional

from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI

load_dotenv()


def _get_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )


def _get_async_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )


def llm_call(
    model: str,
    messages: List[dict],
    temperature: float = 0.6,
    max_retries: int = 5,
) -> str:
    client = _get_client()
    for attempt in range(max_retries):
        try:
            if "gpt-5" in model:
                response = client.responses.create(model=model, input=messages)
                return response.output_text or ""
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            wait = (attempt + 1) * 10
            print(f"[llm_call] error: {exc} retry in {wait}s ({attempt + 1}/{max_retries})")
            time.sleep(wait)
    print(f"[llm_call] failed after {max_retries} retries")
    return ""


async def async_llm_call(
    client: AsyncOpenAI,
    model: str,
    messages: List[dict],
    temperature: float = 0.6,
    max_retries: int = 5,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> str:
    sem = semaphore or asyncio.Semaphore(10)
    async with sem:
        for attempt in range(max_retries):
            try:
                if "gpt-5" in model:
                    response = await client.responses.create(model=model, input=messages)
                    return response.output_text or ""
                response = await client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                )
                return response.choices[0].message.content or ""
            except Exception as exc:
                wait = (attempt + 1) * 5
                print(f"[async_llm_call] error: {exc} retry in {wait}s ({attempt + 1}/{max_retries})")
                await asyncio.sleep(wait)
    print(f"[async_llm_call] failed after {max_retries} retries")
    return ""


def llm_inference(
    provider: str,
    model: str,
    messages: List[dict],
    temperature: float = None,
    stop_strs: Optional[List[str]] = None,
    max_tokens: int = None,
) -> str:
    if provider != "openai":
        raise ValueError(f"Invalid provider: {provider}")

    client = _get_client()
    retries = 0
    max_retries = 5
    while retries < max_retries:
        try:
            if "gpt-5" in model:
                response = client.responses.create(model=model, input=messages)
                return response.output_text or ""

            response = client.chat.completions.create(
                model=model,
                messages=messages,
                stop=stop_strs,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            wait = retries * 10 + 10
            print(f"[llm_inference] error: {exc} retry in {wait}s")
            time.sleep(wait)
            retries += 1

    print(f"[llm_inference] failed after {max_retries} retries")
    return ""


def openai_single_embedding_inference(model: str, text: str) -> List[float]:
    client = _get_client()
    retries = 0
    max_retries = 5
    while retries < max_retries:
        try:
            response = client.embeddings.create(model=model, input=text)
            return response.data[0].embedding
        except Exception as exc:
            wait = retries * 10 + 10
            print(f"[single_embedding] error: {exc} retry in {wait}s")
            time.sleep(wait)
            retries += 1
    print(f"[single_embedding] failed after {max_retries} retries")
    return []


def openai_batch_embedding_inference(model: str, texts: List[str]) -> List[List[float]]:
    client = _get_client()
    retries = 0
    max_retries = 5
    while retries < max_retries:
        try:
            response = client.embeddings.create(model=model, input=texts)
            return [item.embedding for item in response.data]
        except Exception as exc:
            wait = retries * 10 + 10
            print(f"[batch_embedding] error: {exc} retry in {wait}s")
            time.sleep(wait)
            retries += 1
    print(f"[batch_embedding] failed after {max_retries} retries")
    return []
