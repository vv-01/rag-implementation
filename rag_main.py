import os
import json
import re
import csv
import yaml
from datetime import datetime
from difflib import SequenceMatcher
import chromadb
from pypdf import PdfReader
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama

try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    EXCEL_AVAILABLE = True
except ImportError:
    EXCEL_AVAILABLE = False

# Load configuration
def load_config(config_path="config.yaml"):
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        print(f"⚠️ Warning: {config_path} not found. Using default values.")
        return {
            "folders": {"pdf_folder": "pdfs", "db_folder": "db", "output_folder": "output"},
            "vectordb": {"collection_name": "pdf_collection"},
            "embedding": {"model_name": "all-MiniLM-L6-v2"},
            "llm": {"model": "qwen2.5-coder:1.5b"},
            "text_processing": {"chunk_size": 500, "chunk_overlap": 50},
            "deduplication": {"enabled": True, "similarity_threshold": 0.85}
        }

# Load config
CONFIG = load_config()
PDF_FOLDER = CONFIG["folders"]["pdf_folder"]
CHROMA_DB_DIR = CONFIG["folders"]["db_folder"]
OUTPUT_FOLDER = CONFIG["folders"]["output_folder"]
COLLECTION_NAME = CONFIG["vectordb"]["collection_name"]

# Load and extract text from PDF
def load_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

# Split text into chunks
def split_text(text):
    chunk_size = CONFIG["text_processing"]["chunk_size"]
    chunk_overlap = CONFIG["text_processing"]["chunk_overlap"]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_text(text)

# Create or update vectorstore with PDF chunks + metadata
def add_pdf_to_vectorstore(chunks, source_name):
    embedding_model = CONFIG["embedding"]["model_name"]
    embeddings = SentenceTransformerEmbeddings(model_name=embedding_model)
    
    metadatas = [{"source": source_name} for _ in chunks]

    persist_directory = os.path.join(CHROMA_DB_DIR, source_name)
    os.makedirs(persist_directory, exist_ok=True)

    vectordb = None
    if os.path.exists(CHROMA_DB_DIR):
        vectordb = Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME
        )
        vectordb.add_texts(texts=chunks, metadatas=metadatas)
    else:
        vectordb = Chroma.from_texts(
            texts=chunks,
            embedding=embeddings,
            persist_directory=persist_directory,
            collection_name=COLLECTION_NAME,
            metadatas=metadatas
        )

    vectordb.persist()
    return vectordb

# Load existing vectorstore
def load_vectorstore(source_name):
    embedding_model = CONFIG["embedding"]["model_name"]
    embeddings = SentenceTransformerEmbeddings(model_name=embedding_model)

    persist_directory = os.path.join(CHROMA_DB_DIR, source_name)

    if not os.path.exists(os.path.join(persist_directory, "chroma.sqlite3")):
        # raise FileNotFoundError(f"No vector store found for '{source_name}'.")
        print("No vector store found.")
        return ""

    vectordb = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )
    return vectordb

# Build QA chain
def build_qa_chain(vectordb):
    retriever = vectordb.as_retriever()
    llm_model = CONFIG["llm"]["model"]
    llm = Ollama(model=llm_model)  # you can change to llama3 if preferred
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=False
    )
    return qa_chain

# Build the generation prompt
def build_question_generation_prompt(filename, question_type, number_of_questions):
    questionTypeText = "multiple choice questions" if question_type == "mcq" else "descriptive questions"
    
    prompt = f"""
You are an expert educational content creator. Generate {number_of_questions} {questionTypeText} based on the provided textbook content (PDF file).

IMPORTANT: Respond ONLY with a valid JSON array starting with '[' and ending with ']'. Do not include any additional text before or after the JSON array.

IMPORTANT: Consider ONLY the provided textbook content (PDF file) when generating questions.

Generate questions in this exact format:
[
  {{
    "type": "{question_type}",
    "textbookId": "{filename}",
    "question": "Random question?",
    "options": [
      {{
        "label": "A",
        "value": "Option A text"
      }},
      {{
        "label": "B",
        "value": "Option B text"
      }},
      {{
        "label": "C",
        "value": "Option C text"
      }},
      {{
        "label": "D",
        "value": "Option D text"
      }}
    ],
    "correctAnswers": ["A"],
    "difficultyLevel": "easy",
    "references": ["100"],
    "meta": [
      "Meta information 1",
      "Meta information 2"
    ]
  }}
]

Requirements:
1. Use name of the book as the textbookId for all questions
2. For MCQ questions: Provide exactly 4 options labeled A, B, C, D
3. For descriptive questions: Set "options" to null
4. Include realistic page numbers in references
5. Set appropriate difficulty levels: "easy", "medium", or "hard"
6. Provide detailed meta information explaining what each question tests
7. Ensure questions are educational and relevant to computer science/engineering topics
8. Make sure correct answers are accurate and well-justified
9. Use the same language as the textbook content
10. Create questions only from the provided textbook content (PDF file)
11. For descriptive questions: Set the correct answer or answers as array of strings
12. Do NOT include trailing commas after any object or array element
13. Ensure all JSON is valid and parseable - no trailing commas in arrays or objects

Generate {number_of_questions} questions now:
""".strip()
    
    return prompt

# Deduplication function
def deduplicate_questions(questions):
    if not CONFIG["deduplication"]["enabled"]:
        return questions
    
    threshold = CONFIG["deduplication"]["similarity_threshold"]
    deduplicated = []
    
    for question in questions:
        is_duplicate = False
        current_q = question.get("question", "").lower()
        
        for existing_q in deduplicated:
            existing_text = existing_q.get("question", "").lower()
            similarity = SequenceMatcher(None, current_q, existing_text).ratio()
            
            if similarity >= threshold:
                is_duplicate = True
                break
        
        if not is_duplicate:
            deduplicated.append(question)
    
    if len(deduplicated) < len(questions):
        print(f"🔄 Removed {len(questions) - len(deduplicated)} duplicate question(s)")
    
    return deduplicated

# Export to CSV function
def export_to_csv(questions, filename=None):
    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(OUTPUT_FOLDER, f"questions_{timestamp}.csv")
    
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    try:
        with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['Type', 'Textbook', 'Question', 'Options', 'Correct Answers', 
                         'Difficulty', 'References', 'Meta']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for q in questions:
                options_str = json.dumps(q.get('options', [])) if q.get('options') else 'N/A'
                meta_str = ' | '.join(q.get('meta', []))
                
                writer.writerow({
                    'Type': q.get('type', ''),
                    'Textbook': q.get('textbookId', ''),
                    'Question': q.get('question', ''),
                    'Options': options_str,
                    'Correct Answers': ', '.join(q.get('correctAnswers', [])),
                    'Difficulty': q.get('difficultyLevel', ''),
                    'References': ', '.join(map(str, q.get('references', []))),
                    'Meta': meta_str
                })
        
        print(f"✅ Questions exported to CSV: {filename}")
        return filename
    except Exception as e:
        print(f"❌ Error exporting to CSV: {e}")
        return None

# Export to Excel function
def export_to_excel(questions, filename=None):
    if not EXCEL_AVAILABLE:
        print("❌ openpyxl not installed. Install it with: pip install openpyxl")
        return None
    
    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(OUTPUT_FOLDER, f"questions_{timestamp}.xlsx")
    
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    try:
        wb = Workbook()
        ws = wb.active
        ws.title = "Questions"
        
        # Headers
        headers = ['Type', 'Textbook', 'Question', 'Options', 'Correct Answers', 
                  'Difficulty', 'References', 'Meta']
        ws.append(headers)
        
        # Style header
        header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF")
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
        
        # Data rows
        for q in questions:
            options_str = json.dumps(q.get('options', [])) if q.get('options') else 'N/A'
            meta_str = ' | '.join(q.get('meta', []))
            
            ws.append([
                q.get('type', ''),
                q.get('textbookId', ''),
                q.get('question', ''),
                options_str,
                ', '.join(q.get('correctAnswers', [])),
                q.get('difficultyLevel', ''),
                ', '.join(map(str, q.get('references', []))),
                meta_str
            ])
        
        # Adjust column widths
        ws.column_dimensions['A'].width = 12
        ws.column_dimensions['B'].width = 25
        ws.column_dimensions['C'].width = 50
        ws.column_dimensions['D'].width = 30
        ws.column_dimensions['E'].width = 20
        ws.column_dimensions['F'].width = 12
        ws.column_dimensions['G'].width = 20
        ws.column_dimensions['H'].width = 40
        
        wb.save(filename)
        print(f"✅ Questions exported to Excel: {filename}")
        return filename
    except Exception as e:
        print(f"❌ Error exporting to Excel: {e}")
        return None

def main():
    print("📄 Welcome to PDF Question Generator (RAG with Ollama + ChromaDB)")

    while True:
        print("\nOptions:")
        print("1. Upload PDF")
        print("2. Generate Questions")
        print("3. List Indexed PDFs")
        print("4. Exit")

        choice = input("\nEnter choice (1/2/3/4): ").strip()

        if choice == "1":
            filename = input("Enter PDF filename (place it inside 'pdfs/' folder): ").strip()
            pdf_path = os.path.join(PDF_FOLDER, filename)

            if not os.path.exists(pdf_path):
                print("❌ Error: File not found.")
                continue

            print("📄 Loading and processing PDF...")
            text = load_pdf_text(pdf_path)
            chunks = split_text(text)
            add_pdf_to_vectorstore(chunks, source_name=filename)
            print(f"✅ '{filename}' uploaded and indexed successfully.")

        elif choice == "2":
            if not os.path.exists(CHROMA_DB_DIR):
                print("⚠️ No indexed PDFs found. Please upload one first.")
                continue

            filename = input("Enter the filename (must be previously uploaded): ").strip()
            number = input("How many questions to generate? (e.g. 5): ").strip()
            qtype = input("Type of questions? (mcq / descriptive): ").strip().lower()

            if qtype not in ["mcq", "descriptive"]:
                print("❌ Invalid question type. Use 'mcq' or 'descriptive'.")
                continue

            vectordb = load_vectorstore(source_name=filename)
            if not vectordb:
                print("❌ Error: No vector store found for the provided filename.")
                continue
            qa_chain = build_qa_chain(vectordb)

            prompt = build_question_generation_prompt(
                filename,
                question_type=qtype,
                number_of_questions=number
            )

            print("\n⏳ Generating questions...")
            response = qa_chain.invoke({"query": prompt})["result"]

            # Try to parse the JSON safely
            try:
                json_data_start = response.find("[")
                json_data_end = response.rfind("]") + 1
                json_text = response[json_data_start:json_data_end]
                # Remove all trailing commas before closing braces/brackets using regex
                json_text = re.sub(r',(\s*[}\]])', r'\1', json_text)
                questions = json.loads(json_text)
                
                # Apply deduplication
                questions = deduplicate_questions(questions)

                print("\n✅ Questions Generated:\n")
                print(json.dumps(questions, indent=2))
                
                # Export options
                while True:
                    export_choice = input("\n📥 Export questions? (csv/excel/both/no): ").strip().lower()
                    
                    if export_choice == "csv":
                        export_to_csv(questions)
                        break
                    elif export_choice == "excel":
                        export_to_excel(questions)
                        break
                    elif export_choice == "both":
                        export_to_csv(questions)
                        export_to_excel(questions)
                        break
                    elif export_choice == "no":
                        break
                    else:
                        print("❌ Invalid choice. Enter 'csv', 'excel', 'both', or 'no'.")
                        
            except Exception as e:
                print("❌ Failed to parse JSON from model output.")
                print("Raw Response:\n", response)
                print("Error:", e)

        elif choice == "3":
            # List indexed PDFs
            if not os.path.exists(CHROMA_DB_DIR):
                print("⚠️ No indexed PDFs found.")
            else:
                pdfs = [d for d in os.listdir(CHROMA_DB_DIR) 
                       if os.path.isdir(os.path.join(CHROMA_DB_DIR, d))]
                if not pdfs:
                    print("⚠️ No indexed PDFs found.")
                else:
                    print("\n📚 Indexed PDFs:")
                    for i, pdf in enumerate(pdfs, 1):
                        db_path = os.path.join(CHROMA_DB_DIR, pdf)
                        size = sum(os.path.getsize(os.path.join(db_path, f)) 
                                  for f in os.listdir(db_path) 
                                  if os.path.isfile(os.path.join(db_path, f)))
                        print(f"  {i}. {pdf} ({size / 1024:.2f} KB)")

        elif choice == "4":
            print("👋 Exiting...")
            break

        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")

if __name__ == "__main__":
    os.makedirs(PDF_FOLDER, exist_ok=True)
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    main()
