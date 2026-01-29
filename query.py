"""
Query Knowledge Base Script

This module provides a command-line interface for querying the knowledge base.
It retrieves relevant documents using semantic search, reranks them for relevance using
a sentence transformer model, and generates context-aware responses using OpenAI's LLM.

The system supports both single-query mode and interactive multi-query mode.

Usage:
    # Single query
    python query.py "What is Dengue Fever?"
    
    # Interactive mode
    python query.py
"""

import os
import sys
from dotenv import load_dotenv, find_dotenv
import argparse
from tqdm import tqdm
import requests

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage
from sentence_transformers import SentenceTransformer
import numpy as np

# Load environment variables from .env file
_ = load_dotenv(find_dotenv())
OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY')

# Validate that OpenAI API key is available
if not OPENAI_API_KEY:
    print("Error: OPENAI_API_KEY not found in environment variables.")
    sys.exit(1)

# Configuration constants
CHROMA_PATH = "chroma"  # Path to the Chroma vector database
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # Sentence transformer for reranking
MODEL_PATH = f"./{MODEL_NAME}"  # Local path to save the model

# Prompt template for the LLM - constrains responses to use only provided context
PROMPT_TEMPLATE = """
Answer the question using only the following context:
{context}
-------------------------------------------------------------
Based on the above context, answer this question:
{question}
"""

# Section: Model initialization and download
def download_model():
    """
    Download and save the sentence transformer model locally if not already present.
    
    This function checks if the model exists locally. If not, it downloads the model
    from Hugging Face and saves it for future use.
    """
    # Check if model already exists to avoid redundant downloads
    if os.path.exists(MODEL_PATH):
        print(f"Model already exists at {MODEL_PATH}. Skipping download.")
        return

    # Download model from Hugging Face
    print(f"Downloading model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    model.save(MODEL_PATH)
    print(f"Model downloaded and saved to {MODEL_PATH}")

# Section: Initialize reranking model with error handling
try:
    download_model()
    rerank_model = SentenceTransformer(MODEL_PATH)
    print("Successfully loaded model.")
except Exception as e:
    print(f"Error occurred while loading the model: {str(e)}")
    sys.exit(1)

# Section: Utility functions for processing documents
def format_source_path(full_path):
    """
    Extract the filename from a full path for cleaner display.
    
    Args:
        full_path (str): Full path to the document
        
    Returns:
        str: Basename of the file
    """
    return os.path.basename(full_path)

def extract_relevant_excerpt(doc_content, query):
    """
    Extract a relevant excerpt from document content based on query keywords.
    
    Searches for query keywords in the document and returns a snippet around
    the first match. Falls back to the first 150 characters if no match found.
    
    Args:
        doc_content (str): The document content to extract from
        query (str): The query string to search for keywords
        
    Returns:
        str: A relevant excerpt from the document
    """
    lower_content = doc_content.lower()
    # Extract keywords from query (simple word splitting)
    query_keywords = query.lower().split()
    # Search for first matching keyword and extract surrounding context
    for keyword in query_keywords:
        if keyword in lower_content:
            start_pos = max(0, lower_content.find(keyword) - 100)
            end_pos = min(len(doc_content), lower_content.find(keyword) + 150)
            return doc_content[start_pos:end_pos].replace("\n", " ")
    return doc_content[:150].replace("\n", " ")

def rerank_documents(query, documents, top_k=4):
    """
    Rerank documents based on semantic similarity using sentence embeddings.
    
    Computes embeddings for both query and documents, calculates cosine similarity,
    and returns the top-k most similar documents.
    
    Args:
        query (str): The query string to use for reranking
        documents (List): List of documents to rerank
        top_k (int): Number of top documents to return (default: 4)
        
    Returns:
        List: Top-k documents sorted by relevance
    """
    # Encode query and documents using the sentence transformer model
    query_embedding = rerank_model.encode([query])[0]
    # Encode all documents
    doc_embeddings = rerank_model.encode([doc.page_content for doc in documents])
    
    # Compute cosine similarity between query and documents using dot product
    similarities = np.dot(doc_embeddings, query_embedding)
    # Get indices of top-k most similar documents
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    return [documents[i] for i in top_indices]

# Section: Main chatbot logic
def chatbot_response(query_text):
    """
    Generate a chatbot response to a user query using RAG architecture.
    
    Performs the following steps:
    1. Retrieves initial results using vector similarity search
    2. Reranks results using sentence transformer for better relevance
    3. Creates context from top documents
    4. Generates response using OpenAI's LLM
    5. Formats and displays answer with sources
    
    Args:
        query_text (str): The user's question
    """
    try:
        # Step 1: Initialize Chroma database with OpenAI embeddings
        # Prepare the database
        embedding_function = OpenAIEmbeddings()
        db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

        # Step 2: Retrieve initial candidates using vector similarity
        # Search for relevant text chunks in the database
        initial_results = db.similarity_search(query_text, k=20)

        # Step 3: Rerank initial results for better semantic relevance
        # Apply reranking
        reranked_results = rerank_documents(query_text, initial_results)

        # Handle case where no relevant documents are found
        if not reranked_results:
            print(f"Unable to find matching results for '{query_text}'")
            return

        # Step 4: Prepare context from top reranked documents
        # Create prompt for the chatbot
        context = "\n\n---\n\n".join([doc.page_content[:300] for doc in reranked_results])
        prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
        prompt = prompt_template.format(context=context, question=query_text)

        # Step 5: Generate response using OpenAI's language model
        # Use LLM to answer the question
        model = ChatOpenAI()
        response = model.invoke([HumanMessage(content=prompt)])
        response_text = response.content

        # Step 6: Format and display the answer
        # Format and print the answer
        print("\nQuestion:", query_text)
        print("\nAnswer:", response_text)
        print("\nSources:")

        # Step 7: Extract and display unique document sources
        # Format and print sources
        unique_sources = set()
        for doc in reranked_results:
            source = format_source_path(doc.metadata.get("source", "Unknown"))
            if source not in unique_sources:
                unique_sources.add(source)
                print(f"- {source}")
                relevant_excerpt = extract_relevant_excerpt(doc.page_content, query_text)
                print(f"  Excerpt: {relevant_excerpt[:200]}...")

    except Exception as e:
        print(f"An error occurred: {str(e)}")

# Entry point
def main():
    """
    Parse command-line arguments and run the chatbot in appropriate mode.
    
    Supports two modes:
    - Single query mode: python query.py "your question"
    - Interactive mode: python query.py (then enter queries interactively)
    """
    # Set up command-line argument parser
    parser = argparse.ArgumentParser(description="Query the Knowledge Base")
    parser.add_argument("query", nargs="?", type=str, help="The question to ask")
    args = parser.parse_args()

    # Handle single query mode if query is provided as argument
    if args.query:
        chatbot_response(args.query)
    else:
        # Enter interactive mode for continuous questioning
        print("Welcome to the Knowledge Base. Enter your question below, or type 'quit' to exit.")
        while True:
            query = input("\nEnter your question (or 'quit' to exit): ")
            # Exit on quit command
            if query.lower() == 'quit':
                break
            # Validate non-empty input
            elif not query.strip():
                print("Please enter a valid question.")
            else:
                # Process the query
                chatbot_response(query)

if __name__ == "__main__":
    main()
