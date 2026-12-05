# 📄 Document QnA ChatBot

An AI-powered PDF Question Answering Chatbot built using
Streamlit, LangChain and Google Gemini.

## 🚀 Project Overview

This application allows users to upload PDF documents
and ask questions based on their content.

It uses document processing, text chunking, embeddings
and similarity search to retrieve relevant information
and generate contextual answers using Google Gemini.

## ✨ Features

- Upload PDF documents
- Extract and split document text into chunks
- Generate embeddings using Google Gemini
- Perform similarity search using an in-memory vector store
- Ask questions about uploaded documents
- Generate contextual AI-powered responses
- Interactive Streamlit interface

## 🛠️ Technologies Used

- Python
- Streamlit
- LangChain
- Google Gemini API
- Google Generative AI Embeddings
- PyPDF
- InMemory Vector Store

## 📂 Project Structure

Document-QnA-ChatBot/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore

## ⚙️ Installation and Setup

### 1. Clone the repository

git clone https://github.com/YOUR-USERNAME/Document-QnA-ChatBot.git

### 2. Navigate to the project folder

cd Document-QnA-ChatBot

### 3. Create a virtual environment

python -m venv venv

### 4. Activate the environment (Windows)

venv\Scripts\activate

### 5. Install dependencies

pip install -r requirements.txt

### 6. Configure your API key

Create a .env file in the project directory.

Add your Google Gemini API key:

GOOGLE_API_KEY=your_google_api_key_here

Never upload your .env file to GitHub.

### 7. Run the application

streamlit run app.py

## 🔍 How It Works

1. User uploads a PDF document.
2. The application extracts text from the PDF.
3. Text is divided into smaller chunks.
4. Google Gemini generates embeddings.
5. Relevant chunks are retrieved using similarity search.
6. Gemini generates answers based on the retrieved context.

## 👩‍💻 Author

Tanvi Chetan Jagtap

GitHub: https://github.com/tanvijagtap0908-dotcom

LinkedIn: https://www.linkedin.com/in/tanvijagtap/
