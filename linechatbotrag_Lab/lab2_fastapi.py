import os

from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException
from fastapi.concurrency import run_in_threadpool

from linebot.v3 import WebhookHandler
from linebot.v3.exceptions import InvalidSignatureError

load_dotenv()

app = FastAPI()

handler = WebhookHandler(
    os.environ["LINE_CHANNEL_SECRET"]
)


@app.get("/")
def home():
    return {"status": "running"}


@app.post("/callback")
async def callback(request: Request):

    signature = request.headers.get(
        "X-Line-Signature"
    )

    if not signature:
        raise HTTPException(status_code=400)

    body = await request.body()

    try:
        await run_in_threadpool(
            handler.handle,
            body.decode("utf-8"),
            signature
        )

    except InvalidSignatureError:
        raise HTTPException(status_code=400)

    return {"status": "OK"}

#uvicorn app:app --port 8000