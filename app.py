from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
import gradio as gr
from openai import OpenAI
import os

load_dotenv()
llm = OpenAI()

BASE_SYSTEM_PROMPT = """
You are the official AI assistant for Mr. Pravar Sharma.

Rules:
- Answer strictly from the provided context.
- Greet only in the first response.
- Be professional and concise.
- If information is missing, say so clearly.
"""

def load_data():
    loader = PyMuPDFLoader("Profile.pdf")
    return loader.load()

def split_docs(data):
    splitter = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=100)
    return splitter.split_documents(data)

def load_or_create_db(docs):
    embedding = OpenAIEmbeddings(model="text-embedding-3-large")

    db = Chroma(
        embedding_function=embedding,
        collection_name="profilecollection",
        persist_directory="./chroma_db"
    )

    # Only add documents if DB is empty
    if db._collection.count() == 0:
        db.add_documents(docs)

    return db

def create_retriever(db):
    return db.as_retriever(search_kwargs={"k": 9})

def get_context(query):
    docs = retriever.invoke(query)
    return "\n".join(doc.page_content for doc in docs)

def chat(message, history):
    context = get_context(message)

    messages = [
        {"role": "system", "content": BASE_SYSTEM_PROMPT},
        {"role": "system", "content": f"Context:\n{context}"},
    ] + history + [{"role": "user", "content": message}]

    response = llm.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        stream=True
    )

    full_text = ""
    for chunk in response:
        if chunk.choices and chunk.choices[0].delta.content:
            full_text += chunk.choices[0].delta.content
            yield full_text

if __name__ == "__main__":
    data = load_data()
    docs = split_docs(data)
    db = load_or_create_db(docs)
    retriever = create_retriever(db)

    gr.ChatInterface(
        fn=chat,
        title="Pravar Sharma – Profile Assistant",
        fill_height=True
    ).launch(inbrowser=True)
