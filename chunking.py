import fitz  # PyMuPDF
import json
import os
import re
from typing import List, Dict, Any
import nltk


def download_nltk_punkt():
    """
    Downloads the NLTK 'punkt' tokenizer if it's not already present.
    This is necessary for splitting text into sentences.
    """
    try:
        nltk.data.find("tokenizers/punkt")
    except Exception as e:
        print("Got the following exception: " + str(e))
        nltk.download("punkt")
        nltk.download("punkt_tab")


# Download necessary data when the script starts
download_nltk_punkt()


def clean_text(text: str) -> str:
    """Cleans the extracted text."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def create_sentence_chunks(
    text: str, max_words: int = 400, overlap_sentences: int = 2
) -> List[str]:
    """
    Splits text into chunks while respecting sentence boundaries.

    :param text: The text to be split.
    :param max_words: The approximate maximum number of words per chunk.
    :param overlap_sentences: The number of sentences to overlap between consecutive chunks.
    """
    # 1. Split the text into sentences using NLTK, now set for English
    sentences = nltk.sent_tokenize(text, language="english")

    if not sentences:
        return []

    chunks = []
    current_chunk_sentences = []
    word_count = 0

    # 2. Group sentences into chunks
    for sentence in sentences:
        new_word_count = len(sentence.split())

        # If adding the new sentence exceeds the limit, close the current chunk
        if word_count + new_word_count > max_words and current_chunk_sentences:
            chunks.append(" ".join(current_chunk_sentences))

            # 3. Start the new chunk with the overlap
            start_index = max(0, len(current_chunk_sentences) - overlap_sentences)
            current_chunk_sentences = current_chunk_sentences[start_index:]
            word_count = sum(len(s.split()) for s in current_chunk_sentences)

        # Add the current sentence to the new chunk
        current_chunk_sentences.append(sentence)
        word_count += new_word_count

    # 4. Add the last remaining chunk
    if current_chunk_sentences:
        chunks.append(" ".join(current_chunk_sentences))

    return chunks


def process_pdf_to_chunks(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Processes a single PDF file, extracts text from each page,
    and splits it into sentence-aware chunks.
    """
    chunks_with_metadata = []
    try:
        doc = fitz.open(pdf_path)
        file_name = os.path.basename(pdf_path)

        for page_num, page in enumerate(doc):
            raw_text = page.get_text("text")
            if not raw_text.strip():
                continue

            cleaned_text = clean_text(raw_text)

            # Use the sentence-aware chunking function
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
    """
    Iterates over all PDF files in a specified folder, processes them,
    and saves the final result into a single JSON file.
    """
    all_chunks = []
    if not os.path.isdir(folder_path):
        print(f"Error: The path '{folder_path}' is not a valid directory.")
        return

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".pdf"):
            pdf_path = os.path.join(folder_path, filename)
            print(f"Processing file: {pdf_path}...")
            all_chunks.extend(process_pdf_to_chunks(pdf_path))

    try:
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=4)
        print(
            f"Processing complete. {len(all_chunks)} chunks saved to {output_json_path}"
        )
    except Exception as e:
        print(f"Error saving the JSON file: {e}")


# --- SCRIPT EXECUTION ---
if __name__ == "__main__":
    # Define the folder containing your PDF construction plans
    # Be sure to change this path to your folder!
    pdf_folder = r"C:\Users\rmaci\Downloads\ibrahim"

    # Define the name for the output JSON file
    output_json = "construction_plan_chunks.json"

    process_all_pdfs_in_folder(pdf_folder, output_json)
