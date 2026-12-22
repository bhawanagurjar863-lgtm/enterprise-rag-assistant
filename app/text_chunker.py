def chunk_text(text, chunk_size=50, overlap=10):
    words = text.split()

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def chunk_pages(pages, chunk_size=100, overlap=20):
    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    chunks = []
    chunk_id = 1

    for page in pages:
        words = page["text"].split()
        start = 0

        while start < len(words):
            end = start + chunk_size
            chunk = " ".join(words[start:end])

            chunks.append({
                "chunk_id": chunk_id,
                "page_number": page["page_number"],
                "source": page.get("source", "unknown"),
                "text": chunk
            })

            chunk_id += 1
            start += chunk_size - overlap

    return chunks
