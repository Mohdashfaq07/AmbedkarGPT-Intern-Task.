import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama

PDF_PATH = "data/speech.pdf"

def load_docs():
    loader = PyPDFLoader(PDF_PATH)
    return loader.load()

def build_rag():
    docs = load_docs()
    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma.from_documents(docs, embedding)
    retriever = vectordb.as_retriever()
    return retriever

def answer_question(retriever, question):
    llm = Ollama(model="mistral")
    results = retriever.get_relevant_documents(question)
    context = "\n".join([doc.page_content for doc in results])
    prompt = f"""Context:
{context}

Question: {question}

Answer:
"""
    return llm.invoke(prompt)

if __name__ == "__main__":
    retriever = build_rag()
    while True:
        q = input("Ask (type exit): ")
        if q.lower() == "exit":
            break
        print(answer_question(retriever, q))
