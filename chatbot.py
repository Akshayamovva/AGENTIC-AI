import os
import PyPDF2
import nltk
import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from google import genai  # New Google GenAI SDK

# Download necessary NLTK resources
nltk.download('punkt', quiet=True)

# Initialize embedding model and force CPU device to avoid errors
embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')

# Initialize Google GenAI client
client = genai.Client()

# Global variables
documents = []
faiss_index = None  # Initialize FAISS index globally

def extract_text_from_pdf(pdf_path):
    """Extract text chunks from a PDF file"""
    text_chunks = []
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                page_text = page.extract_text()
                if not page_text:
                    continue
                sentences = nltk.sent_tokenize(page_text)
                chunk_size = 3  # sentences per chunk
                for i in range(0, len(sentences), chunk_size):
                    chunk = ' '.join(sentences[i:i+chunk_size])
                    if len(chunk.split()) > 10:
                        text_chunks.append(chunk)
    except Exception as e:
        st.error(f"Error extracting text from PDF: {e}")
    return text_chunks

def add_pdf_documents(pdf_paths):
    """Add PDF documents to the RAG system"""
    global documents, faiss_index
    for pdf_path in pdf_paths:
        chunks = extract_text_from_pdf(pdf_path)
        if not chunks:
            continue
        
        chunk_embeddings = embedding_model.encode(chunks, convert_to_numpy=True)

        if faiss_index is None:
            d = chunk_embeddings.shape[1]
            faiss_index = faiss.IndexFlatL2(d)

        faiss_index.add(chunk_embeddings)
        documents.extend(chunks)

def retrieve_relevant_chunks(query, top_k=3):
    """Retrieve relevant document chunks"""
    global faiss_index
    if faiss_index is None:
        return ["No documents added yet. Please upload PDFs first."]
    
    query_embedding = embedding_model.encode([query], convert_to_numpy=True)
    distances, indices = faiss_index.search(query_embedding, top_k)
    return [documents[i] for i in indices[0]]

def generate_answer(query):
    """Generate answer using Gemini API (Google GenAI SDK) with retrieved context"""
    context_chunks = retrieve_relevant_chunks(query)
    context = "\n\n".join(context_chunks)
    prompt = f"""Context:
{context}

Query: {query}

Provide a precise and informative answer based strictly on the given context."""

    # Call the model to generate content directly
    response = client.models.generate_content(
        model="gemini-1.5-flash", 
        contents=prompt
    )

    return response.text


# Streamlit UI
st.title("PDF Chatbot using Gemini API")

uploaded_files = st.file_uploader("Upload PDF files", type=['pdf'], accept_multiple_files=True)

if uploaded_files:
    pdf_paths = []
    for uploaded_file in uploaded_files:
        with open(uploaded_file.name, "wb") as f:
            f.write(uploaded_file.getbuffer())
        pdf_paths.append(uploaded_file.name)

    with st.spinner("Processing PDFs..."):
        add_pdf_documents(pdf_paths)
    st.success("PDFs processed successfully!")

    query = st.text_input("Enter your question:")
    if query:
        with st.spinner("Generating answer..."):
            answer = generate_answer(query)
        st.subheader("Answer:")
        st.write(answer)
