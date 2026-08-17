"""
Tool #2: RAG (Retrieval-Augmented Generation) for student responses.

Pipeline:
1. Load a text document with a student profile.
2. Split it into chunks (RecursiveCharacterTextSplitter).
3. Create/load a FAISS index with embeddings (text-embedding-3-small).
4. Find relevant chunks on user request (retriever).
5. GPT-4o-mini generates a response based on the found context.

The index is built once at the first launch and cached on disk,
so as not to recalculate the embeddings each time.
"""
import os
from functools import lru_cache

from langchain.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

import config

RAG_SYSTEM_PROMPT = (
    "You are an assistant answering a question about a student based solely on the "
    "context provided below. If the context does not answer the question, "
    "honestly state that you do not have that information. Do not make up facts.\n\n"
    "Context:\n{context}"
)


def _build_or_load_vectorstore() -> FAISS:
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    if os.path.exists(config.FAISS_INDEX_DIR):
        return FAISS.load_local(
            config.FAISS_INDEX_DIR,
            embeddings,
            allow_dangerous_deserialization=True,
        )

    loader = PyPDFLoader(config.STUDENT_PROFILE_PATH)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=70,
    )
    chunks = splitter.split_documents(documents)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(config.FAISS_INDEX_DIR)
    return vectorstore


@lru_cache(maxsize=1)
def _get_rag_chain():
    vectorstore = _build_or_load_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = ChatOpenAI(model=config.OPENAI_MODEL_NAME, temperature=0)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            ("human", "{input}"),
        ]
    )

    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, combine_docs_chain)


@tool
def student_qa(question: str) -> str:
    """
    Answers ANY question about a student based on the context provided.
    Use this tool for any query that concerns the student
    as an individual — even if the question doesn't have a specific word like
    "date of birth", but just asks about him in general
    (e.g. "What's his name?", "Tell me about the student", "Where was he born?").

    Argument question: a natural language question about the student.
    """
    chain = _get_rag_chain()
    result = chain.invoke({"input": question})

    # retrieved_chunks = result["context"]
    # print(f"\n--- Found {len(retrieved_chunks)} relevant chunks ---")
    # for i, doc in enumerate(retrieved_chunks, start=1):
    #     raw_page = doc.metadata.get("page")
    #     page_display = raw_page + 1 if isinstance(raw_page, int) else "?"
    #     print(f"\n[Chunk {i}] (page of PDF: {page_display})")
    #     print(doc.page_content)
    # print("--- End of context ---\n")

    return result["answer"]
