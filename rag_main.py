import os
import json
import re
import chromadb
from pypdf import PdfReader
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama

# Constants
PDF_FOLDER = "pdfs"
CHROMA_DB_DIR = "db"
COLLECTION_NAME = "pdf_collection"

# Load and extract text from PDF
def load_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

# Split text into chunks
def split_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return splitter.split_text(text)

# Create or update vectorstore with PDF chunks + metadata
def add_pdf_to_vectorstore(chunks, source_name):
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    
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
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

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
    llm = Ollama(model="qwen2.5-coder:1.5b")  # you can change to llama3 if preferred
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

def main():
    print("📄 Welcome to PDF Question Generator (RAG with Ollama + ChromaDB)")

    while True:
        print("\nOptions:")
        print("1. Upload PDF")
        print("2. Generate Questions")
        print("3. Exit")

        choice = input("\nEnter choice (1/2/3): ").strip()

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
            response = qa_chain.run(prompt)

            # Try to parse the JSON safely
            try:
                json_data_start = response.find("[")
                json_data_end = response.rfind("]") + 1
                json_text = response[json_data_start:json_data_end]
                # Remove all trailing commas before closing braces/brackets using regex
                json_text = re.sub(r',(\s*[}\]])', r'\1', json_text)
                questions = json.loads(json_text)

                print("\n✅ Questions Generated:\n")
                print(json.dumps(questions, indent=2))
            except Exception as e:
                print("❌ Failed to parse JSON from model output.")
                print("Raw Response:\n", response)
                print("Error:", e)

        elif choice == "3":
            print("👋 Exiting...")
            break

        else:
            print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    os.makedirs(PDF_FOLDER, exist_ok=True)
    main()
