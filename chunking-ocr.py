import fitz  # PyMuPDF
import json
import os
import re
from typing import List, Dict, Any
import nltk
from PIL import Image
import pytesseract
import io

# --- IMPORTANT ---
# If you didn't add Tesseract to your system's PATH during installation (Windows),
# you'll need to specify the path to the executable here.
# For example: pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


def download_nltk_punkt():
    """Downloads the NLTK 'punkt' tokenizer if it's not already present."""
    try:
        nltk.data.find("tokenizers/punkt")
    except Exception as e:
        print("Downloading NLTK 'punkt' tokenizer (required for sentence splitting)...")
        nltk.download("punkt", quiet=True)


def clean_text(text: str) -> str:
    """
    Cleans the extracted text by removing null characters and extra whitespace.
    """
    # **FIX for Problem 2: Remove the null character**
    text = text.replace("\u0000", "")
    # Consolidate multiple spaces and newlines into a single space
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_text_with_ocr(page: fitz.Page) -> str:
    """
    Renders a PDF page as an image and uses Tesseract OCR to extract text.
    This bypasses font encoding issues.
    """
    # Render page to a high-resolution image (300 DPI)
    pix = page.get_pixmap(dpi=300)
    img_data = pix.tobytes("png")
    image = Image.open(io.BytesIO(img_data))

    # Use Tesseract to extract text from the image
    text = pytesseract.image_to_string(image, lang="eng")  # Set language to English
    return text


def create_sentence_chunks(
    text: str, max_words: int = 400, overlap_sentences: int = 2
) -> List[str]:
    """Splits text into chunks while respecting sentence boundaries."""
    sentences = nltk.sent_tokenize(text, language="english")
    if not sentences:
        return []

    chunks = []
    current_chunk_sentences = []
    word_count = 0
    for sentence in sentences:
        new_word_count = len(sentence.split())
        if word_count + new_word_count > max_words and current_chunk_sentences:
            chunks.append(" ".join(current_chunk_sentences))
            start_index = max(0, len(current_chunk_sentences) - overlap_sentences)
            current_chunk_sentences = current_chunk_sentences[start_index:]
            word_count = sum(len(s.split()) for s in current_chunk_sentences)
        current_chunk_sentences.append(sentence)
        word_count += new_word_count
    if current_chunk_sentences:
        chunks.append(" ".join(current_chunk_sentences))
    return chunks


def process_pdf_to_chunks(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Processes a PDF file using OCR for text extraction and creates sentence-aware chunks.
    """
    chunks_with_metadata = []
    try:
        doc = fitz.open(pdf_path)
        file_name = os.path.basename(pdf_path)

        for page_num, page in enumerate(doc):
            print(f"  - Processing page {page_num + 1}/{len(doc)} with OCR...")
            # **FIX for Problem 1: Use OCR for text extraction**
            raw_text = extract_text_with_ocr(page)

            if not raw_text.strip():
                print(f"    - No text found on page {page_num + 1}.")
                continue

            cleaned_text = clean_text(raw_text)
            text_chunks = create_sentence_chunks(cleaned_text)

            for i, chunk in enumerate(text_chunks):
                chunk_data = {
                    "source": file_name,
                    "page_number": page_num + 1,
                    "chunk_id": f"{file_name}-p{page_num + 1}-c{i + 1}",
                    "text": chunk,
                    "metadata": {"total_pages": len(doc), "file_path": pdf_path},
                }
                chunks_with_metadata.append(chunk_data)

    except Exception as e:
        print(f"Error processing file {pdf_path}: {e}")

    return chunks_with_metadata


def process_all_pdfs_in_folder(folder_path: str, output_json_path: str) -> None:
    """Iterates over all PDF files in a folder, processes them, and saves the result."""
    # Ensure NLTK data is ready
    download_nltk_punkt()

    all_chunks = []
    if not os.path.isdir(folder_path):
        print(f"Error: The path '{folder_path}' is not a valid directory.")
        return

    pdf_files = [f for f in os.listdir(folder_path) if f.lower().endswith(".pdf")]
    print(f"Found {len(pdf_files)} PDF file(s) to process.")

    for filename in pdf_files:
        pdf_path = os.path.join(folder_path, filename)
        print(f"Processing file: {pdf_path}...")
        all_chunks.extend(process_pdf_to_chunks(pdf_path))

    try:
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=4)
        print(
            f"\nProcessing complete. {len(all_chunks)} chunks saved to {output_json_path}"
        )
    except Exception as e:
        print(f"Error saving the JSON file: {e}")


# --- SCRIPT EXECUTION ---
if __name__ == "__main__":
    # Use a raw string (r"...") for Windows paths to avoid errors
    pdf_folder = r"C:\Users\rmaci\Downloads\ibrahim"

    output_json = "construction_plan_chunks_ocr.json"

    process_all_pdfs_in_folder(pdf_folder, output_json)
