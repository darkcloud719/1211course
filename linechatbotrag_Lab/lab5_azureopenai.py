import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from openai import AzureOpenAI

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


load_dotenv()
logger = logging.getLogger(__name__)


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"找不到環境變數：{name}，請檢查 .env")
    return value


# LINE 設定
LINE_CHANNEL_SECRET = require_env("LINE_CHANNEL_SECRET")
LINE_CHANNEL_ACCESS_TOKEN = require_env("LINE_CHANNEL_ACCESS_TOKEN")

# Azure OpenAI 設定
AZURE_OPENAI_ENDPOINT = require_env("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = require_env("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_API_VERSION = require_env("AZURE_OPENAI_API_VERSION")
AZURE_OPENAI_CHAT_DEPLOYMENT_NAME = require_env(
    "AZURE_OPENAI_CHAT_DEPLOYMENT_NAME"
)


app = FastAPI()

# 一定要在 @handler.add 之前建立 handler
handler = WebhookHandler(LINE_CHANNEL_SECRET)

line_configuration = Configuration(
    access_token=LINE_CHANNEL_ACCESS_TOKEN
)

azure_client = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    timeout=20.0,
    max_retries=0,
)


def generate_answer(question: str) -> str:
    response = azure_client.chat.completions.create(
        model=AZURE_OPENAI_CHAT_DEPLOYMENT_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. "
                    "Answer in the user's language. "
                    "Keep answers concise."
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ],
    )

    return (
        response.choices[0].message.content
        or "抱歉，目前無法回答。"
    )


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


# handler 已建立，現在才能用 decorator 註冊事件處理函式
@handler.add(MessageEvent, message=TextMessageContent)
def handle_message(event: MessageEvent) -> None:
    question = event.message.text.strip()

    try:
        answer = generate_answer(question)
    except Exception:
        logger.exception("Azure OpenAI 回答生成失敗")
        answer = "系統暫時無法回答，請稍後再試。"

    reply_message(event.reply_token, answer)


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