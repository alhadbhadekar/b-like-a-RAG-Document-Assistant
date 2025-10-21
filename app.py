import os
import streamlit as st

from rag_utility import process_document_to_chroma_db, answer_question

# set working directory
working_dir = os.path.dirname(os.path.abspath(__file__))

# set Streamlit page configuration
st.set_page_config(
    page_title="RAG Document Assistant",   # This sets the browser tab title
    page_icon="🔎",                        # optional: adds an emoji/icon to tab
    layout="centered"
)

st.markdown(
    "<h1 style='text-align: center; color: #B8860B; margin-bottom: 20px;'>📤 Document Ingestion and Question Answering with RAG</h1>",
    unsafe_allow_html=True
)

# file uploader widget
uploaded_file = st.file_uploader("Upload a PDF file you wish to study", type=["pdf"])

if uploaded_file is not None:
    # define save path
    save_path = os.path.join(working_dir, uploaded_file.name)
    # save the uploaded file
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    process_document = process_document_to_chroma_db(uploaded_file.name)
    st.warning(f"Document '{uploaded_file.name}' ingested successfully!")
    st.markdown("---")

# text widget to get user input
user_question = st.text_area("Ask a question about the document you uploaded:", height=150)

# --- Center the Answer button ---
button_center = """
    <style>
    div.stButton > button:first-child {
        display: block;
        margin: 0 auto;
        background-color: #B8860B;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        border: 2px solid #B8860B;
    }
    div.stButton > button:hover {
        background-color: #DAA520;
        border-color: #DAA520;
        color: white;
    }
    </style>
"""
st.markdown(button_center, unsafe_allow_html=True)

if st.button("Answer"):
    answer = answer_question(user_question)
    st.success("Here is the answer to your question:")
    st.info(answer)

footer = """
    <div style="
        position: fixed;
        bottom: 0;
        right: 0;
        width: 100%;
        text-align: right;
        padding: 10px 20px;
        color: grey;
        font-size: 14px;
        font-style: italic;
        background-color: rgba(255,255,255,0);
        z-index: 9999;
    ">
        Developed Just For Fun &#10084;
        <br>
        Author: Alhad Bhadekar
        <br>
        <a href="https://www.linkedin.com/in/alhadb/" target="_blank"
           style="color: grey; text-decoration: none; font-style: italic;">
           LinkedIn
        </a>
    </div>
"""
st.markdown(footer, unsafe_allow_html=True)