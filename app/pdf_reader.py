
from pypdf import PdfReader


def read_pdf(file_path):
    reader = PdfReader(file_path)

    extracted_text = ""

    for page in reader.pages:
        text = page.extract_text()

        if text:
            extracted_text += text + "\n"

    return extracted_text


def read_pdf_pages(file_path):
    reader = PdfReader(file_path)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text and text.strip():
            pages.append({
                "page_number": page_number,
                "text": text.strip()
            })

    return pages


if __name__ == "__main__":
    pdf_path = "data/sample.pdf"

    pages = read_pdf_pages(pdf_path)

    print("PDF successfully processed!")
    print(f"Total pages extracted: {len(pages)}")

    for page in pages:
        print(f"\nPage {page['page_number']}:")
        print(page["text"][:300])
