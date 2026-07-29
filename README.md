# PDF Question Generator - RAG with Ollama + ChromaDB

A Retrieval-Augmented Generation (RAG) system that extracts text from PDF files, creates vector embeddings, and generates educational questions using a local LLM.

## Overview

This project combines:
- **PDF Processing**: Extract and chunk text from PDF files
- **Vector Embeddings**: Convert text to embeddings using SentenceTransformer
- **Vector Database**: Store and retrieve embeddings using ChromaDB
- **Local LLM**: Generate questions using Ollama (qwen2.5-coder)
- **RAG Pipeline**: Retrieve relevant content and generate contextual questions

## Features

✅ Upload and index PDF files  
✅ Extract text from multi-page PDFs  
✅ Split text into chunks with overlap for better context  
✅ Store embeddings in ChromaDB vector database  
✅ Generate Multiple Choice Questions (MCQ)  
✅ Generate Descriptive Questions  
✅ Retrieve relevant content using semantic search  
✅ JSON output with proper formatting  
✅ Trailing comma cleanup for JSON parsing robustness  

## Project Structure

```
Leap-frog-rag/
├── rag_main.py                 # Main application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── pdfs/                       # Input PDF folder
├── db/                         # ChromaDB vector database storage
├── packages_backup.yaml        # Backup of dependencies
```

## Installation

### Prerequisites

- Python 3.8+
- Ollama installed and running locally
- Qwen 2.5 Coder model downloaded (or similar)

### Setup

1. **Clone/Create virtual environment**:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Ensure Ollama is running**:
```bash
ollama serve
# In another terminal: ollama pull qwen2.5-coder:1.5b
```

## Usage

### Run the Application

```bash
python rag_main.py
```

### Menu Options

**Option 1: Upload PDF**
- Place your PDF file in the `pdfs/` folder
- Enter the filename when prompted
- System extracts text, creates chunks, and stores embeddings in ChromaDB

**Option 2: Generate Questions**
- Select a previously uploaded PDF
- Specify number of questions to generate
- Choose question type: `mcq` or `descriptive`
- Questions are generated based on PDF content and displayed as JSON

**Option 3: Exit**
- Close the application

### Example Usage

```
📄 Welcome to PDF Question Generator (RAG with Ollama + ChromaDB)

Options:
1. Upload PDF
2. Generate Questions
3. Exit

Enter choice (1/2/3): 1
Enter PDF filename (place it inside 'pdfs/' folder): my_textbook.pdf
📄 Loading and processing PDF...
✅ 'my_textbook.pdf' uploaded and indexed successfully.
```

## How It Works

### 1. PDF Loading (`load_pdf_text`)
- Reads PDF file using PyPDF
- Extracts text from all pages
- Returns complete text content

### 2. Text Chunking (`split_text`)
- Splits text into 500-character chunks
- 50-character overlap between chunks (for context preservation)
- Returns list of text chunks

### 3. Vector Embedding (`add_pdf_to_vectorstore`)
- Uses `all-MiniLM-L6-v2` model to create embeddings
- Attaches metadata (source filename) to each chunk
- Stores in ChromaDB with persistent directory
- Creates separate database per PDF

### 4. Retrieval (`load_vectorstore`)
- Loads existing ChromaDB vector database
- Initializes embedding model for retrieval
- Returns vector database object

### 5. QA Chain (`build_qa_chain`)
- Creates retriever from vector database
- Initializes Ollama LLM (qwen2.5-coder:1.5b)
- Builds RetrievalQA chain combining retrieval + generation

### 6. Question Generation (`build_question_generation_prompt`)
- Creates detailed prompt for LLM
- Specifies JSON format requirements
- Includes constraints: MCQ with 4 options, difficulty levels, page references

### 7. JSON Parsing
- Extracts JSON from LLM response
- Uses regex to remove trailing commas: `,(\s*[}\]])`
- Parses cleaned JSON into Python objects

## Dependencies

| Package | Purpose |
|---------|---------|
| `pypdf` | PDF text extraction |
| `langchain` | RAG framework |
| `langchain-community` | Community integrations |
| `chromadb` | Vector database |
| `sentence-transformers` | Embedding generation |
| `ollama` | Local LLM inference |

See `requirements.txt` for exact versions.

## Question Generation Format

### MCQ Output
```json
{
  "type": "mcq",
  "textbookId": "filename.pdf",
  "question": "What is...?",
  "options": [
    {"label": "A", "value": "Option A"},
    {"label": "B", "value": "Option B"},
    {"label": "C", "value": "Option C"},
    {"label": "D", "value": "Option D"}
  ],
  "correctAnswers": ["A"],
  "difficultyLevel": "easy",
  "references": ["page_number"],
  "meta": ["explanation"]
}
```

### Descriptive Output
```json
{
  "type": "descriptive",
  "textbookId": "filename.pdf",
  "question": "Explain...?",
  "options": null,
  "correctAnswers": ["answer"],
  "difficultyLevel": "medium",
  "references": ["page_number"],
  "meta": ["explanation"]
}
```

## Known Issues

⚠️ **Deprecation Warnings** (Non-blocking):
- `SentenceTransformerEmbeddings` - migrate to `langchain-huggingface`
- `Chroma` from `langchain_community` - migrate to `langchain-chroma`
- `Ollama` - migrate to `langchain-ollama`
- `Chain.run()` method - replace with `.invoke()`

**Note**: These are LangChain v0.2+ deprecations. Current code works but should be updated for future compatibility.

## Limitations

- Questions can be repetitive (model dependent)
- LLM response quality depends on Ollama model and PDF content quality
- Trailing comma generation in JSON requires regex cleanup
- No deduplication of generated questions
- Single-threaded processing

## Future Improvements

- [ ] Fix deprecation warnings (migrate to newer LangChain packages)
- [ ] Add hybrid retrieval (MMR - Maximal Marginal Relevance)
- [ ] Implement PDF management (list, delete, update)
- [ ] Add configuration file support
- [ ] Export questions to CSV/Excel
- [ ] Batch processing for multiple PDFs
- [ ] Semantic chunking for better context preservation
- [ ] Web API using FastAPI
- [ ] Unit tests and validation
- [ ] Caching and performance optimization
- [ ] Question deduplication
- [ ] Improved error handling and logging

## Troubleshooting

### Issue: "No vector store found"
**Solution**: Make sure the PDF filename matches exactly. PDF filenames are case-sensitive.

### Issue: Ollama connection error
**Solution**: Ensure Ollama service is running and qwen2.5-coder model is downloaded:
```bash
ollama serve  # Run in background
ollama pull qwen2.5-coder:1.5b
```

### Issue: JSON parsing error
**Solution**: The regex cleanup handles most trailing commas. If issues persist, check Ollama model output quality.

## Configuration

Current hardcoded values (can be moved to config file):

```python
PDF_FOLDER = "pdfs"
CHROMA_DB_DIR = "db"
COLLECTION_NAME = "pdf_collection"
MODEL = "qwen2.5-coder:1.5b"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
```

## License

MIT

## Author

A S Vijayavitthala
