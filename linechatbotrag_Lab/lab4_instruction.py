import os
from datetime import datetime
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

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

LINE_CHANNEL_SECRET = os.getenv("LINE_CHANNEL_SECRET")
LINE_CHANNEL_ACCESS_TOKEN = os.getenv("LINE_CHANNEL_ACCESS_TOKEN")

if not LINE_CHANNEL_SECRET:
    raise RuntimeError("找不到 LINE_CHANNEL_SECRET，請檢查 .env")

if not LINE_CHANNEL_ACCESS_TOKEN:
    raise RuntimeError("找不到 LINE_CHANNEL_ACCESS_TOKEN，請檢查 .env")


app = FastAPI()

# 先建立 handler，後面的 @handler.add 才能註冊事件處理函式
handler = WebhookHandler(LINE_CHANNEL_SECRET)

configuration = Configuration(
    access_token=LINE_CHANNEL_ACCESS_TOKEN
)


def reply_message(reply_token: str, text: str) -> None:
    with ApiClient(configuration) as api_client:
        messaging_api = MessagingApi(api_client)

        messaging_api.reply_message(
            ReplyMessageRequest(
                reply_token=reply_token,
                messages=[
                    TextMessage(text=text[:4500])
                ],
            )
        )


def process_message(message: str) -> str:
    if message == "/help":
        return (
            "功能選單\n"
            "/hello - 歡迎訊息\n"
            "/time - 目前時間\n"
            "/about - 系統資訊"
        )

    if message == "/hello":
        return "Hello! Welcome to my chatbot."

    if message == "/time":
        now = datetime.now(ZoneInfo("Asia/Taipei"))
        return now.strftime("%Y-%m-%d %H:%M:%S")

    if message == "/about":
        return "LINE Chatbot built with Python."

    return f"You said: {message}"


@handler.add(MessageEvent, message=TextMessageContent)
def handle_message(event: MessageEvent) -> None:
    question = event.message.text.strip()
    answer = process_message(question)

    reply_message(
        event.reply_token,
        answer
    )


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