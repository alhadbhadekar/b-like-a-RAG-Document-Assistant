# 🔎 RAG Document Assistant

A simple interactive web app built with **Streamlit**, **LangChain**, and **Groq’s Llama-3.3-70B Versatile** model.
This app allows you to **upload PDF documents**, automatically **ingest and vectorize** them using **Hugging Face embeddings**, and then **ask natural-language questions** about their contents — powered by **Retrieval-Augmented Generation (RAG)**.

---

## 🚀 Features

* 📄 **PDF Ingestion:** Upload any PDF and automatically process it into a local **Chroma** vector database.
* 🔍 **Intelligent Q&A:** Ask questions related to your uploaded document and get context-aware answers.
* 🧠 **Hugging Face Embeddings:** High-quality semantic representation for efficient document retrieval.
* ⚙️ **LangChain + Groq Integration:** Combines RAG retrieval with Groq’s lightning-fast Llama-3.3-70B model.
* 🎨 **Elegant Streamlit UI:** Clean interface with custom color scheme, centered layout, and subtle footer.

---

## 🧹 Tech Stack

| Component                 | Purpose                                          |
| ------------------------- | ------------------------------------------------ |
| **Streamlit**             | Web UI framework for interactivity               |
| **LangChain**             | RAG orchestration and retrieval chain            |
| **Groq (Llama-3.3-70B)**  | Large Language Model for reasoning and answering |
| **HuggingFaceEmbeddings** | Text embedding generation                        |
| **Chroma**                | Local vector database for semantic search        |
| **UnstructuredPDFLoader** | Extracts text from PDF documents                 |
| **dotenv**                | Loads environment variables securely             |

---

## 🗂️ Project Structure

```
📦 rag_document_assistant
 ┣ 📜 app.py                   # Streamlit frontend for document upload and Q&A
 ┣ 📜 rag_utility.py           # Contains document processing & answering logic
 ┣ 📁 doc_vectorstore/         # Persisted Chroma vector database
 ┣ 🗋 .env                     # Environment variables (Groq API key, etc.)
 ┗ 📜 requirements.txt         # Dependencies list
```

---

## ⚙️ Installation & Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/<your-username>/rag-document-assistant.git
   cd rag-document-assistant
   ```

2. **Create and activate a virtual environment**

   ```bash
   python3 -m venv venv
   source venv/bin/activate     # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Add your environment variables**
   Create a `.env` file in the project root:

   ```bash
   GROQ_API_KEY=your_groq_api_key_here
   ```

5. **Run the Streamlit app**

   ```bash
   streamlit run app.py
   ```

6. Open your browser at:

   ```
   http://localhost:8501
   ```

---

## 🧠 How It Works

### `rag_utility.py`

```python
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA


# Load environment variables from .env file
load_dotenv()

working_dir = os.path.dirname(os.path.abspath(__file__))

# Load the embedding model
embedding = HuggingFaceEmbeddings()

# Load the Llama-3.3-70B model from Groq
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.9,
)

def process_document_to_chroma_db(file_name):
    # Load the PDF document using UnstructuredPDFLoader
    loader = UnstructuredPDFLoader(f"{working_dir}/{file_name}")
    documents = loader.load()

    # Split the text into chunks for embedding
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200,
    )
    texts = text_splitter.split_documents(documents)

    # Store the document chunks in Chroma vector database
    vectordb = Chroma.from_documents(
        documents=texts,
        embedding=embedding,
        persist_directory=f"{working_dir}/doc_vectorstore",
    )

    return 0

def answer_question(user_question):
    # Load the Chroma vector database
    vectordb = Chroma(
        persist_directory=f"{working_dir}/doc_vectorstore",
        embedding_function=embedding,
    )

    # Create a retriever for document search
    retriever = vectordb.as_retriever()

    # Create a RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever
    )

    response = qa_chain.invoke({"query": user_question})
    answer = response['result']

    return answer
```

---

## 💡 Example Usage

1. Upload a document (e.g., `MachineLearningBasics.pdf`).
2. Wait for the message:

   > “Document ‘MachineLearningBasics.pdf’ ingested successfully!”
3. Ask questions like:

   * “What are the main topics covered in this paper?”
   * “Who are the authors?”
   * “Summarize the section on neural networks.”

---

## 👨‍💻 Author

**Alhad Bhadekar**
💼 [LinkedIn](https://www.linkedin.com/in/alhadb/)
🧠 Developed Just For Fun ❤️

---

## 🩶 License

This project is released under the **MIT License** — feel free to use and modify it for your own learning or experiments.
