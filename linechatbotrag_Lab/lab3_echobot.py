import os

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


# 載入目前資料夾的 .env
load_dotenv()

LINE_CHANNEL_SECRET = os.getenv("LINE_CHANNEL_SECRET")
LINE_CHANNEL_ACCESS_TOKEN = os.getenv("LINE_CHANNEL_ACCESS_TOKEN")

if not LINE_CHANNEL_SECRET:
    raise RuntimeError("找不到 LINE_CHANNEL_SECRET，請檢查 .env")

if not LINE_CHANNEL_ACCESS_TOKEN:
    raise RuntimeError("找不到 LINE_CHANNEL_ACCESS_TOKEN，請檢查 .env")


app = FastAPI()

# 建立 webhook handler，事件裝飾器會將處理函式註冊在這個 handler 上
handler = WebhookHandler(LINE_CHANNEL_SECRET)

# 建立 LINE Messaging API 設定
configuration = Configuration(
    access_token=LINE_CHANNEL_ACCESS_TOKEN
)


def reply_message(reply_token: str, text: str) -> None:
    """使用 LINE reply token 回覆文字訊息。"""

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


@handler.add(MessageEvent, message=TextMessageContent)
def handle_message(event: MessageEvent) -> None:
    """收到文字訊息時，回覆相同文字。"""

    user_message = event.message.text
    reply_message(event.reply_token, user_message)


@app.get("/")
def home():
    return {"status": "running"}


@app.post("/callback")
async def callback(request: Request):
    """接收 LINE webhook，並驗證 LINE 簽章。"""

    signature = request.headers.get("X-Line-Signature")

    if not signature:
        raise HTTPException(
            status_code=400,
            detail="Missing X-Line-Signature header",
        )

    body = await request.body()

    try:
        # LINE SDK 的 handle 是同步函式，放到 thread pool 執行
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

#uvicorn app:app --port 8000