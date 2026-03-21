from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
import shutil
import os


load_dotenv()

# RecursiveCharacterTextSplitter is used for sentences words and paragraphs

apKey = os.getenv("NVIDIA_API_KEY")
print(apKey)


if not apKey:
    raise SystemExit("set api key first")

if os.path.exists("db"):
    shutil.rmtree("db")


# loading the document
loader = TextLoader("docs/info.txt")
docs = loader.load()

# splliting into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = splitter.split_documents(docs)

# Free embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# store embedding in chroma 
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="db"
)

# Rag search tool
retriever = vectorstore.as_retriever()

llm = ChatNVIDIA(
    model="qwen/qwen3.5-122b-a10b",
    api_key=apKey,
    temperature=0.2,
    top_p=0.9,
)


while True:
    query = input("\nAsk: ")

    if query == "exit":
        break

    docs = retriever.invoke(query)

    context = "\n".join([d.page_content for d in docs])

    prompt = f"""
Use the context to answer the question.

Context:
{context}

Question:
{query}
"""

    messages = [
        {"role": "user", "content": prompt}
    ]

    response = llm.invoke(messages)

    print("\nAnswer:\n", response.content)