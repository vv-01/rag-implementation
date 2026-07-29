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
✅ **Export to CSV format** with metadata  
✅ **Export to Excel** with formatting and column widths  
✅ **Automatic question deduplication** with similarity detection  
✅ **Configurable settings** via YAML configuration file  
✅ List all indexed PDFs with database size  
✅ Centralized configuration management  

## Project Structure

```
Leap-frog-rag/
├── rag_main.py                 # Main application
├── config.yaml                 # Configuration file
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── pdfs/                       # Input PDF folder
├── db/                         # ChromaDB vector database storage
├── output/                     # Exported questions (CSV/Excel)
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
- **Automatic deduplication** removes similar questions
- **Export options**: Save to CSV, Excel, or both
- Files saved to `output/` folder with timestamp

**Option 3: List Indexed PDFs**
- View all indexed PDF files
- Shows database size for each PDF

**Option 4: Exit**
- Close the application

### Example Usage

```
📄 Welcome to PDF Question Generator (RAG with Ollama + ChromaDB)

Options:
1. Upload PDF
2. Generate Questions
3. List Indexed PDFs
4. Exit

Enter choice (1/2/3/4): 1
Enter PDF filename (place it inside 'pdfs/' folder): my_textbook.pdf
📄 Loading and processing PDF...
✅ 'my_textbook.pdf' uploaded and indexed successfully.

Enter choice (1/2/3/4): 2
Enter the filename (must be previously uploaded): my_textbook.pdf
How many questions to generate? (e.g. 5): 5
Type of questions? (mcq / descriptive): mcq

⏳ Generating questions...
🔄 Removed 1 duplicate question(s)

✅ Questions Generated:
[
  {
    "type": "mcq",
    "textbookId": "my_textbook.pdf",
    "question": "What is...?",
    ...
  }
]

📥 Export questions? (csv/excel/both/no): both
✅ Questions exported to CSV: output/questions_20240730_120530.csv
✅ Questions exported to Excel: output/questions_20240730_120530.xlsx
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
| `pyyaml` | Configuration file handling |
| `openpyxl` | Excel export functionality |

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

- Questions can be repetitive in some cases (model dependent)
- LLM response quality depends on Ollama model and PDF content quality
- Similarity threshold for deduplication (0.85) may need tuning for different domains
- Single-threaded processing (suitable for small to medium workloads)
- Vector database size grows with each PDF indexed

## Export Functionality

The application supports exporting generated questions to multiple formats:

### CSV Export
- Simple comma-separated format
- Compatible with Excel, Google Sheets, and other tools
- Includes: Question type, textbook, question text, options, correct answers, difficulty, references, metadata
- File format: `questions_YYYYMMDD_HHMMSS.csv`

### Excel Export
- Professional Excel workbook (.xlsx)
- Formatted headers with blue background and white text
- Auto-adjusted column widths for readability
- All metadata included
- File format: `questions_YYYYMMDD_HHMMSS.xlsx`

**Both formats saved to:** `output/` directory

## Deduplication

Automatically removes similar/duplicate questions from the generated set:

- **Algorithm**: Sequence matching (SequenceMatcher from difflib)
- **Configurable threshold**: Default 0.85 (85% similarity)
- **Status**: Shows count of removed duplicates
- **Can be disabled**: Set `enabled: false` in `config.yaml`

Example:
```
✅ Questions Generated:
🔄 Removed 2 duplicate question(s)
```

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

### Issue: Export file not created
**Solution**: Ensure the `output/` folder has write permissions. The folder is created automatically on first run.

### Issue: Deduplication removing too many questions
**Solution**: Lower the `similarity_threshold` in `config.yaml` (e.g., 0.75 instead of 0.85)

## Configuration

All settings are managed through `config.yaml`. Edit this file to customize the application:

```yaml
# Folder paths
folders:
  pdf_folder: "pdfs"
  db_folder: "db"
  output_folder: "output"

# Vector database settings
vectordb:
  collection_name: "pdf_collection"

# Embedding model
embedding:
  model_name: "all-MiniLM-L6-v2"

# LLM configuration
llm:
  model: "qwen2.5-coder:1.5b"

# Text processing
text_processing:
  chunk_size: 500
  chunk_overlap: 50

# Export settings
export:
  formats:
    - csv
    - excel
  include_metadata: true
  timestamp_filename: true

# Deduplication settings
deduplication:
  enabled: true
  similarity_threshold: 0.85  # 0-1, higher = stricter matching
```

### Configuration Options Explained

- **pdf_folder**: Directory where PDF files are placed for indexing
- **db_folder**: Where ChromaDB vector databases are stored
- **output_folder**: Where exported CSV/Excel files are saved
- **collection_name**: ChromaDB collection name for organizing embeddings
- **model_name**: Embedding model for text vectorization
- **llm.model**: Ollama model to use for question generation
- **chunk_size**: Characters per text chunk for embedding
- **chunk_overlap**: Overlap between chunks to preserve context
- **similarity_threshold**: How strict deduplication should be (0-1)
  - 0.85 = 85% similarity needed to consider as duplicate
  - Lower = more aggressive deduplication
  - Higher = more lenient (fewer duplicates removed)

## License

MIT

## Author

A S Vijayavitthala
