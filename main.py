from fastapi import FastAPI, UploadFile, File, Depends, HTTPException, Header
from pydantic import BaseModel
import os
from dotenv import load_dotenv

from service import (
    create_index,
    upload_pdf,
    ask_question
)

load_dotenv()

app = FastAPI()

API_TOKEN = os.getenv("API_TOKEN")


def verify_token(authorization: str = Header(None)):
    if not authorization:
        raise HTTPException(
            status_code=401,
            detail="Authorization header missing"
        )

    expected = f"Bearer {API_TOKEN}"

    if authorization != expected:
        raise HTTPException(
            status_code=401,
            detail="Invalid token"
        )

    return True


class QueryRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "RAG API Running"}


@app.post("/create-index")
def create_pinecone_index(
    _: bool = Depends(verify_token)
):
    return create_index()


@app.post("/upload")
def upload(
    file: UploadFile = File(...),
    _: bool = Depends(verify_token)
):
    return upload_pdf(file)


@app.post("/query")
def query(
    request: QueryRequest,
    _: bool = Depends(verify_token)
):
    return ask_question(
        request.question,
        request.system_prompt
    )