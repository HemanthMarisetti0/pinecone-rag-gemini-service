from dotenv import load_dotenv
import os

from pinecone import Pinecone, ServerlessSpec
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
import tempfile
from fastapi import HTTPException

load_dotenv()


GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX = os.getenv("PINECONE_INDEX")

_embeddings = None
_vector_store = None
_retriever = None

pc = Pinecone(api_key=PINECONE_API_KEY)



llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)

DEFAULT_SYSTEM_PROMPT = """
Answer the question using only the provided context.

Context:
{context}

Question:
{input}

If the answer is not in the context, say:
"I could not find that information in the uploaded documents."
"""

def get_retriever():
    global _embeddings
    global _vector_store
    global _retriever

    if _retriever is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        _vector_store = PineconeVectorStore(
            index_name=PINECONE_INDEX,
            embedding=_embeddings
        )

        _retriever = _vector_store.as_retriever(
            search_kwargs={"k": 3}
        )

    return _retriever

def create_index():
    existing_indexes = pc.list_indexes().names()

    if PINECONE_INDEX in existing_indexes:
        return {"message": "Index already exists"}

    pc.create_index(
        name=PINECONE_INDEX,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

    return {"message": "Index created successfully"}

def search_documents(question: str):
    retriever = get_retriever()

    docs = retriever.invoke(question)

    return {
        "matches": [
            doc.page_content
            for doc in docs
        ]
    }

def upload_pdf(file):
    retriever = get_retriever()

    if not file.filename.endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp:
        temp.write(file.file.read())
        temp_path = temp.name

    try:
        loader = PyPDFLoader(temp_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(documents)

        for chunk in chunks:
            chunk.metadata["source"] = file.filename

        _retriever.vector_store.add_documents(chunks)

        return {
            "filename": file.filename,
            "pages": len(documents),
            "chunks": len(chunks),
            "message": "PDF uploaded successfully"
        }

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)




def ask_question(
    question: str,
    system_prompt: str | None = None
):
    final_prompt = (
        system_prompt
        if system_prompt
        else DEFAULT_SYSTEM_PROMPT
    )
    retriever = get_retriever()

    prompt = ChatPromptTemplate.from_template(
        final_prompt
    )

    document_chain = create_stuff_documents_chain(
        llm,
        prompt
    )

    rag_chain = create_retrieval_chain(
        retriever,
        document_chain
    )

    response = rag_chain.invoke({
        "input": question
    })

    sources = []

    for doc in response.get("context", []):
        source = doc.metadata.get("source")

        if source and source not in sources:
            sources.append(source)

    return {
        "question": question,
        "answer": response["answer"],
        "sources": sources
    }