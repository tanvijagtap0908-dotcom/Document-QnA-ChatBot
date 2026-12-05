
from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from time import sleep

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_community.vectorstores import InMemoryVectorStore


# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="Document QnA ChatBot",
    page_icon="📄",
    layout="centered"
)

st.title("📄 Document QnA ChatBot")
st.caption("Upload a PDF and ask questions about its content.")


# ----------------------------------
# GEMINI MODEL
# ----------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)


# ----------------------------------
# SESSION STATE INITIALIZATION
# ----------------------------------

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "document_name" not in st.session_state:
    st.session_state.document_name = None


# ----------------------------------
# EXTRACT TEXT FROM GEMINI RESPONSE
# ----------------------------------

def extract_response_text(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        text_parts = []

        for item in content:

            if isinstance(item, str):
                text_parts.append(item)

            elif isinstance(item, dict):
                if item.get("type") == "text":
                    text_parts.append(item.get("text", ""))

        return "\n".join(text_parts)

    return str(content)


# ----------------------------------
# DOCUMENT PROCESSING
# ----------------------------------

def document_process(path):

    # Load PDF
    loader = PyPDFLoader(path)
    docs = loader.load()

    # Split document into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    docs = splitter.split_documents(docs)

    # Generate embeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )

    # Create vector database
    vector_db = InMemoryVectorStore.from_documents(
        documents=docs,
        embedding=embeddings
    )

    st.session_state.vector_db = vector_db
    st.session_state.document_uploaded = True


# ----------------------------------
# PDF UPLOAD SECTION
# ----------------------------------

st.subheader("Upload Your Document")

uploaded_file = st.file_uploader(
    "Select your PDF file",
    type=["pdf"]
)

if uploaded_file is not None:

    if (
        not st.session_state.document_uploaded
        or st.session_state.document_name != uploaded_file.name
    ):

        with open("uploaded_document.pdf", "wb") as f:
            f.write(uploaded_file.getvalue())

        try:
            with st.spinner("Processing your PDF..."):

                document_process("uploaded_document.pdf")

                st.session_state.document_name = uploaded_file.name
                st.session_state.messages = []

            st.success("Document processed successfully!")

        except Exception as e:
            st.error(f"Error processing document: {e}")
            st.stop()


# ----------------------------------
# CHATBOT SECTION
# ----------------------------------

if (
    st.session_state.document_uploaded
    and st.session_state.vector_db is not None
):

    st.divider()

    st.subheader("💬 Ask Questions About Your Document")

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    query = st.chat_input("Ask a question about the document")

    if query:

        # Display user question
        st.session_state.messages.append({
            "role": "user",
            "content": query
        })

        with st.chat_message("user"):
            st.markdown(query)

        try:

            # Search relevant document chunks
            documents = st.session_state.vector_db.similarity_search(
                query=query,
                k=2
            )

            # Prepare context
            context = "\n\n".join(
                doc.page_content for doc in documents
            )

            # Create prompt
            prompt = f"""
You are a helpful Document Question Answering Assistant.

Answer the user's question using only the information
available in the provided document context.

Instructions:
1. Give clear and accurate answers.
2. Do not invent information.
3. If the answer is not available in the context,
   say that the information is not available in the document.
4. Use simple and understandable language.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{query}

ANSWER:
"""

            # Generate response
            with st.chat_message("assistant"):

                with st.spinner("Generating answer..."):

                    response = llm.invoke(prompt)

                    # Extract clean text
                    answer = extract_response_text(
                        response.content
                    )

                    # Display answer
                    st.markdown(answer)

            # Save assistant response
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:

            st.error(f"Something went wrong: {e}")


# ----------------------------------
# SIDEBAR
# ----------------------------------

with st.sidebar:

    st.header("Document QnA Bot")

    st.write("Upload a PDF and interact with its content.")

    if st.session_state.document_uploaded:

        st.success("PDF uploaded and processed")

        st.write(
            f"Document: {st.session_state.document_name}"
        )

        if st.button("Clear Chat"):

            st.session_state.messages = []
            st.rerun()

    st.divider()

    st.caption("Powered by Streamlit, LangChain and Google Gemini")
