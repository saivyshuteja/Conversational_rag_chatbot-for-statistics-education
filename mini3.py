import streamlit as st
import os
from dotenv import load_dotenv
from sentence_transformers import util

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents.stuff import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain


# ================= CONFIG ================= #
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="Statistics RAG Chatbot", layout="wide")
st.title("📊 Conversational RAG Chatbot For Statistical Learning PDFs")


# ================= SIDEBAR ================= #
with st.sidebar:
    st.header("🎯 Select Objective")
    objective = st.radio(
        "Choose Objective",
        [
            "Objective 1: llama3.1",
            "Objective 2: llama-3.1-8b-instant",
            "Objective 3: openai/gpt-oss-20b",
            "Objective 4: Comparison"
        ]
    )


# ================= EMBEDDINGS ================= #
def get_embeddings(objective):
    if objective == "Objective 1: llama3.1":
        return OllamaEmbeddings(model="nomic-embed-text")

    elif objective == "Objective 2: llama-3.1-8b-instant":
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    elif objective == "Objective 3: openai/gpt-oss-20b":
        return HuggingFaceEmbeddings(
            model_name="BAAI/bge-base-en-v1.5"
        )

    elif objective == "Objective 4: Comparison":
        return {
            "llama3.1": OllamaEmbeddings(model="nomic-embed-text"),
            "llama-3.1-8b-instant": HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            ),
            "openai/gpt-oss-20b": HuggingFaceEmbeddings(
                model_name="BAAI/bge-base-en-v1.5"
            )
        }


# ================= LLMs ================= #
def get_llm(objective):
    if objective == "Objective 1: llama3.1":
        return OllamaLLM(model="llama3.1")

    elif objective == "Objective 2: llama-3.1-8b-instant":
        return ChatGroq(
            model_name="llama-3.1-8b-instant",
            temperature=0.2,
            groq_api_key=GROQ_API_KEY
        )

    elif objective == "Objective 3: openai/gpt-oss-20b":
        return ChatGroq(
            model_name="openai/gpt-oss-20b",
            temperature=0.2,
            groq_api_key=GROQ_API_KEY
        )

    elif objective == "Objective 4: Comparison":
        return {
            "llama3.1": OllamaLLM(model="llama3.1"),
            "llama-3.1-8b-instant": ChatGroq(
                model_name="llama-3.1-8b-instant",
                temperature=0.2,
                groq_api_key=GROQ_API_KEY
            ),
            "openai/gpt-oss-20b": ChatGroq(
                model_name="openai/gpt-oss-20b",
                temperature=0.2,
                groq_api_key=GROQ_API_KEY
            )
        }


# ================= METRICS ================= #
def calculate_answer_accuracy(answer, docs, embeddings):
    if not docs:
        return 0.0
    context = " ".join(d.page_content for d in docs)
    sim = util.cos_sim(
        embeddings.embed_query(answer),
        embeddings.embed_query(context)
    )[0][0]
    return round(float(sim) * 100, 2)


def calculate_faithfulness(answer, docs, embeddings):
    if not answer or not docs:
        return 0.0

    sentences = [s for s in answer.split(".") if len(s.strip()) > 5]
    if not sentences:
        return 0.0

    chunk_embs = [embeddings.embed_query(d.page_content) for d in docs]

    supported = 0
    for sent in sentences:
        sent_emb = embeddings.embed_query(sent)
        max_sim = max(
            float(util.cos_sim(sent_emb, c)[0][0])
            for c in chunk_embs
        )
        if max_sim >= 0.30:
            supported += 1

    return round((supported / len(sentences)) * 100, 2)


def calculate_relevance(question, answer, embeddings):
    sim = util.cos_sim(
        embeddings.embed_query(question),
        embeddings.embed_query(answer)
    )[0][0]
    return round(float(sim) * 100, 2)


# ================= REFUSAL ================= #
REFUSAL_TEXT = "i cannot answer this question based on the provided documents."

def is_refusal(answer: str) -> bool:
    return answer.strip().lower() == REFUSAL_TEXT


# ================= RAG PIPELINE ================= #
def run_rag_pipeline(embeddings, llm, chunks, query, domain):

    embedding_dim = len(embeddings.embed_query("test"))
    embedding_name = embeddings.__class__.__name__

    persist_dir = f"./chroma_{embedding_name}_{embedding_dim}d"

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 8})

    prompt = ChatPromptTemplate.from_messages([
        ("system", f"""
You are a DOCUMENT-BOUND EXPLANATORY ASSISTANT.

TASK:
Produce a DETAILED explanation using ONLY the information provided.

RULES:
1. Use ONLY the provided information.
2. Write AT LEAST 5–7 sentences.
3. Elaborate ONLY on explicitly stated points.
4. Do NOT introduce new concepts.
5. If the answer is not derivable, reply EXACTLY:
"I cannot answer this question based on the provided documents."

DOMAIN: {domain}

CONTENT:
{{context}}
"""),
        ("human", "{input}")
    ])

    qa_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, qa_chain)

    response = rag_chain.invoke({"input": query})

    docs = response["context"]
    answer = response["answer"]

    acc = calculate_answer_accuracy(answer, docs, embeddings)
    faith = calculate_faithfulness(answer, docs, embeddings)
    rel = calculate_relevance(query, answer, embeddings)

    if is_refusal(answer):
        acc = faith = rel = 0.0

    return answer, acc, faith, rel


# ================= PDF UPLOAD ================= #
uploaded_files = st.file_uploader(
    "📂 Upload PDFs",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    docs = []
    for i, file in enumerate(uploaded_files):
        temp_path = f"temp_{i}.pdf"
        with open(temp_path, "wb") as f:
            f.write(file.getvalue())
        loader = PyPDFLoader(temp_path)
        docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(docs)

    st.success(f"Indexed {len(chunks)} chunks")

    user_query = st.text_input("Ask a question from PDFs")
    domain = "General"

    if user_query and objective != "Objective 4: Comparison":
        embeddings = get_embeddings(objective)
        llm = get_llm(objective)

        with st.spinner("🔍 Analyzing PDF and generating answer..."):
         answer, acc, faith, rel = run_rag_pipeline(
         embeddings, llm, chunks, user_query, domain
        )


        if is_refusal(answer):
            st.warning("⚠️ Question not related to PDF.")
            st.write(answer)
        else:
            st.success(answer)

        st.metric("Accuracy", f"{acc}%")
        st.metric("Faithfulness", f"{faith}%")
        st.metric("Relevance", f"{rel}%")

    if user_query and objective == "Objective 4: Comparison":
        st.subheader("🔍 Multi-Model Comparison")

        models = get_llm(objective)
        embeddings_set = get_embeddings(objective)

        assert models.keys() == embeddings_set.keys()

        cols = st.columns(len(models))

        for col, key in zip(cols, models.keys()):
            with col:
                st.markdown(f"### 🧠 {key.upper()}")

                with st.spinner(f"🧠 Running {key.upper()} model..."):
                    answer, acc, faith, rel = run_rag_pipeline(
                        embeddings_set[key],
                        models[key],
                        chunks,
                        user_query,
                        domain
                    )


                st.write(answer)
                st.metric("Accuracy", f"{acc}%")
                st.metric("Faithfulness", f"{faith}%")
                st.metric("Relevance", f"{rel}%")

else:
    st.info("⬆ Upload PDFs to start")
