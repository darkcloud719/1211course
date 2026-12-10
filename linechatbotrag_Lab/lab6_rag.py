import json
import os
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from sentence_transformers import SentenceTransformer

from linebot.v3 import WebhookHandler
from linebot.v3.exceptions import InvalidSignatureError
from linebot.v3.messaging import (
    ApiClient,
    Configuration,
    MessagingApi,
    ReplyMessageRequest,
    TextMessage,
)
from linebot.v3.webhooks import MessageEvent, TextMessageContent


# ========================================
# Load settings
# ========================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv()


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"找不到環境變數：{name}，請檢查 .env")
    return value


LINE_CHANNEL_SECRET = require_env("LINE_CHANNEL_SECRET")
LINE_CHANNEL_ACCESS_TOKEN = require_env("LINE_CHANNEL_ACCESS_TOKEN")


# ========================================
# Initialize FastAPI and LINE Bot
# ========================================

app = FastAPI()

handler = WebhookHandler(LINE_CHANNEL_SECRET)

line_configuration = Configuration(
    access_token=LINE_CHANNEL_ACCESS_TOKEN
)


# ========================================
# Load FAISS index and metadata
# ========================================

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index(
    str(BASE_DIR / "knowledge_index.faiss")
)

with open(
    BASE_DIR / "metadata.json",
    "r",
    encoding="utf-8"
) as f:
    metadata = json.load(f)


if index.ntotal != len(metadata):
    raise ValueError(
        f"Index and metadata count mismatch: "
        f"{index.ntotal} vectors, {len(metadata)} metadata entries."
    )

if index.d != embedding_model.get_sentence_embedding_dimension():
    raise ValueError(
        f"Embedding dimension mismatch: "
        f"index={index.d}, "
        f"model={embedding_model.get_sentence_embedding_dimension()}."
    )


# ========================================
# FAISS retrieval
# ========================================

def retrieve(question: str, top_k: int = 3) -> list[dict]:
    if index.ntotal == 0:
        return []

    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    ).astype(np.float32)

    scores, indices = index.search(
        query_embedding,
        min(top_k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue

        item = metadata[int(idx)]

        results.append({
            "text": item["text"],
            "source": item["source"],
            "chunk_id": item["chunk_id"],
            "score": float(score),
        })

    return results


# ========================================
# LINE reply
# ========================================

def reply_message(reply_token: str, text: str) -> None:
    with ApiClient(line_configuration) as api_client:
        messaging_api = MessagingApi(api_client)

        messaging_api.reply_message(
            ReplyMessageRequest(
                reply_token=reply_token,
                messages=[
                    TextMessage(text=text[:4500])
                ],
            )
        )


# ========================================
# Handle incoming text messages
# ========================================

@handler.add(MessageEvent, message=TextMessageContent)
def handle_message(event: MessageEvent) -> None:
    question = event.message.text.strip()
    results = retrieve(question, top_k=3)

    if not results:
        reply_message(event.reply_token, "找不到相關資料。")
        return

    chunks = []

    for rank, item in enumerate(results, start=1):
        chunks.append(
            f"Rank: {rank}\n"
            f"Score: {item['score']:.4f}\n"
            f"Source: {item['source']}\n"
            f"Chunk: {item['chunk_id']}\n"
            f"Text: {item['text']}"
        )

    reply_message(
        event.reply_token,
        "\n\n".join(chunks)
    )


# ========================================
# FastAPI routes
# ========================================

@app.get("/")
def home():
    return {"status": "running"}


@app.post("/callback")
async def callback(request: Request):
    signature = request.headers.get("X-Line-Signature")

    if not signature:
        raise HTTPException(
            status_code=400,
            detail="Missing X-Line-Signature header",
        )

    body = await request.body()

    try:
        await run_in_threadpool(
            handler.handle,
            body.decode("utf-8"),
            signature,
        )
    except InvalidSignatureError:
        raise HTTPException(
            status_code=400,
            detail="Invalid LINE signature",
        )

    return {"status": "OK"}

# pip install faiss-cpu numpy sentence-transformers
# uvicorn lab6_rag:app --port 8000