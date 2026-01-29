"""
Build Knowledge Base Script

This module processes markdown and PDF documents into a vector database using embeddings.
It loads documents from specified directories, splits them into chunks, generates embeddings
using OpenAI's API, and stores them in a Chroma vector database for efficient retrieval
and semantic search.

Usage:
    python build_knowledge_base.py [--clean]

Options:
    --clean: Remove existing knowledge base before rebuilding
"""

import os
import logging
from typing import List
import argparse
from dotenv import load_dotenv, find_dotenv
import shutil
from tqdm import tqdm
import concurrent.futures
import time
import random

from langchain_community.document_loaders import UnstructuredMarkdownLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# Configure logging with timestamp, level, and message format
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Load environment variables from .env file
load_dotenv(find_dotenv())

class KnowledgeBase:
    """
    Manages the creation and maintenance of a vector database knowledge base.
    
    This class handles loading documents from markdown and PDF files, splitting them
    into manageable chunks, generating embeddings, and storing them in Chroma.
    """
    def __init__(self, data_path_md: str, data_path_pdf: str, chroma_path: str, chunk_size: int = 1000, chunk_overlap: int = 500):
        """
        Initialize the KnowledgeBase instance.
        
        Args:
            data_path_md (str): Path to directory containing markdown documents
            data_path_pdf (str): Path to directory containing PDF documents
            chroma_path (str): Path where the Chroma vector database will be stored
            chunk_size (int): Number of characters per chunk (default: 1000)
            chunk_overlap (int): Number of overlapping characters between chunks (default: 500)
            
        Raises:
            ValueError: If OPENAI_API_KEY is not set in environment variables
        """
        self.data_path_md = data_path_md
        self.data_path_pdf = data_path_pdf
        self.chroma_path = chroma_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.openai_api_key = os.getenv('OPENAI_API_KEY')
        if not self.openai_api_key:
            raise ValueError("No OpenAI API key found in environment variables")

    def generate_knowledge_base(self, clean: bool = False):
        """Generate the knowledge base from documents.
        
        Orchestrates the complete pipeline: loads documents, splits them into chunks,
        and saves them to the Chroma vector database.
        
        Args:
            clean (bool): If True, removes existing Chroma database before building (default: False)
        """
        # Step 1: Load all markdown and PDF documents
        logging.info("Loading documents...")
        documents = self.load_documents()
        logging.info(f"Loaded {len(documents)} documents.")
        # Step 2: Split documents into manageable chunks
        logging.info("Splitting text...")
        chunks = self.split_text(documents)
        # Step 3: Save chunks to Chroma vector database with embeddings
        logging.info("Saving to Chroma...")
        self.save_to_chroma(chunks, clean)

    def load_documents(self) -> List[Document]:
        """Load documents from the data path (both markdown and pdf).
        
        Uses parallel processing to load files concurrently for improved performance.
        
        Returns:
            List[Document]: List of loaded documents from markdown and PDF files
        """
        documents = []

        # Identify all markdown and PDF files in their respective directories
        md_files = [f for f in os.listdir(self.data_path_md) if f.endswith(".md")]
        pdf_files = [f for f in os.listdir(self.data_path_pdf) if f.endswith(".pdf")]

        # Use ThreadPoolExecutor for parallel file loading with progress bars
        with concurrent.futures.ThreadPoolExecutor() as executor:
            # Section: Load Markdown files in parallel
            future_to_md_file = {executor.submit(self.load_single_document, os.path.join(self.data_path_md, file), 'md'): file for file in md_files}
            for future in tqdm(concurrent.futures.as_completed(future_to_md_file), total=len(md_files), desc="Loading markdown documents"):
                file = future_to_md_file[future]
                try:
                    documents.extend(future.result())
                except Exception as e:
                    logging.error(f"Error loading markdown file {file}: {str(e)}")

            # Section: Load PDF files in parallel
            future_to_pdf_file = {executor.submit(self.load_single_document, os.path.join(self.data_path_pdf, file), 'pdf'): file for file in pdf_files}
            for future in tqdm(concurrent.futures.as_completed(future_to_pdf_file), total=len(pdf_files), desc="Loading PDF documents"):
                file = future_to_pdf_file[future]
                try:
                    documents.extend(future.result())
                except Exception as e:
                    logging.error(f"Error loading PDF file {file}: {str(e)}")

        return documents

    def load_single_document(self, file_path: str, file_type: str) -> List[Document]:
        """Load a single document based on its file type.
        
        Args:
            file_path (str): Path to the document file
            file_type (str): Type of file ('md' for markdown, 'pdf' for PDF)
            
        Returns:
            List[Document]: List containing the loaded document
            
        Raises:
            ValueError: If file_type is not 'md' or 'pdf'
        """
        if file_type == 'md':
            loader = UnstructuredMarkdownLoader(file_path)
        elif file_type == 'pdf':
            loader = PyPDFLoader(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
        return loader.load()

    def split_text(self, documents: List[Document]) -> List[Document]:
        """Split the documents into chunks for embedding.
        
        Uses RecursiveCharacterTextSplitter to break documents into overlapping chunks.
        This allows the model to maintain context while processing large documents.
        
        Args:
            documents (List[Document]): List of documents to split
            
        Returns:
            List[Document]: List of document chunks
        """
        # Initialize splitter with recursive character splitting for better semantic preservation
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            add_start_index=True
        )

        # Split each document and collect all chunks
        chunks = []
        for doc in tqdm(documents, desc="Splitting documents"):
            chunks.extend(text_splitter.split_documents([doc]))

        logging.info(f"Split {len(documents)} documents into {len(chunks)} chunks.")
        return chunks

    def save_to_chroma(self, chunks: List[Document], clean: bool = False):
        """Save the chunks to Chroma database with batch processing and retry logic.
        
        Processes chunks in batches to manage API rate limits and includes exponential
        backoff retry logic for robust error handling.
        
        Args:
            chunks (List[Document]): List of document chunks to save
            clean (bool): If True, remove existing Chroma database first (default: False)
        """
        # Section: Clean existing database if requested
        if clean and os.path.exists(self.chroma_path):
            shutil.rmtree(self.chroma_path)

        # Initialize embeddings using OpenAI API
        embeddings = OpenAIEmbeddings(openai_api_key=self.openai_api_key)

        batch_size = 100  # Define batch size to reduce the number of API calls
        retries = 5  # Max retries for API rate limit errors

        # Section: Process chunks in batches with retry logic
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]
            attempt = 0
            success = False

            # Retry logic with exponential backoff for handling rate limits
            while not success and attempt < retries:
                try:
                    # Generate embeddings and save batch to Chroma with progress tracking
                    with tqdm(total=len(batch), desc="Saving batch to Chroma") as pbar:
                        db = Chroma.from_documents(
                            batch,
                            embeddings,
                            persist_directory=self.chroma_path
                        )
                        db.persist()
                        pbar.update(len(batch))
                    success = True
                except Exception as e:
                    logging.error(f"Error saving batch: {str(e)}")
                    attempt += 1
                    # Calculate exponential backoff time with random jitter to avoid thundering herd
                    wait_time = 2 ** attempt + random.uniform(0, 1)
                    logging.info(f"Retrying in {wait_time:.2f} seconds...")
                    time.sleep(wait_time)

        logging.info(f"Saved {len(chunks)} chunks to knowledge base in {self.chroma_path}.")

# Entry point
def main():
    """
    Parse command-line arguments and orchestrate the knowledge base building process.
    """
    parser = argparse.ArgumentParser(description="Generate knowledge base from markdown and PDF documents")
    parser.add_argument("--clean", action="store_true", help="Clean existing knowledge base before saving")
    args = parser.parse_args()

    # Initialize KnowledgeBase with data paths and configuration
    knowledge_base = KnowledgeBase(
        data_path_md="data/md",  # Path to markdown documents
        data_path_pdf="data/pdf",  # Path to PDF documents
        chroma_path="chroma"  # Output path for Chroma vector database
    )
    # Generate the knowledge base
    knowledge_base.generate_knowledge_base(clean=args.clean)

if __name__ == "__main__":
    main()

