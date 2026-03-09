from pinecone import Pinecone
import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableMap

load_dotenv()

st.title("📄 GenAI PDF Chatbot")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:

    # Save temporary file
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        file_path = tmp.name

    # Load PDF
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    # Split text
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    docs = splitter.split_documents(documents)

    # HuggingFace embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Pinecone setup
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index_name = "genai-doc-chat"
    
    vectorstore = PineconeVectorStore.from_documents(
        documents=docs,
        embedding=embeddings,
        index_name=index_name,
        pinecone_api_key=os.getenv("PINECONE_API_KEY")
    )

    # LLM - Using HuggingFacePipeline to run locally (no API token required)
    llm = HuggingFacePipeline.from_model_id(
        model_id="google/flan-t5-base",
        task="text-generation",
        pipeline_kwargs={"temperature": 0.5, "max_new_tokens": 512}
    )

    # Define prompt template
    prompt = ChatPromptTemplate.from_template("""Answer the following question based only on the provided context:

Context: {context}
Question: {question}

Provide a detailed answer based on the context.""")

    # Helper function to format documents
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    # Create the chain using LCEL (LangChain Expression Language)
    retrieve_and_answer = (
        RunnableMap({
            "context": lambda x: format_docs(vectorstore.as_retriever().invoke(x["question"])),
            "question": lambda x: x["question"]
        })
        | prompt
        | llm
    )

    query = st.text_input("Ask a question about the document")

    if query:
        result = retrieve_and_answer.invoke({"question": query})
        answer = result
        st.write("### Answer")
        st.write(answer)

