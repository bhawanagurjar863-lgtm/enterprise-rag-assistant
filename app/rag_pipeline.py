import os
from pdf_reader import read_pdf_pages
from text_chunker import chunk_pages
from embeddings import EmbeddingModel
from vector_store import VectorStore
from llm import LLM


def main():
    print("\n=== ENTERPRISE RAG ASSISTANT ===")

    # 1. Load all PDF documents
    pages = []
    document_inventory = []
    data_folder = "data"

    for filename in sorted(os.listdir(data_folder)):
        if filename.lower().endswith(".pdf"):
            file_path = os.path.join(data_folder, filename)

            print(f"\nProcessing: {filename}")

            document_pages = read_pdf_pages(file_path)

            document_inventory.append({
                "filename": filename,
                "pages": len(document_pages)
            })

            for page in document_pages:
                page["source"] = filename
                pages.append(page)

    # 2. Display document inventory
    print("\n=== DOCUMENT INVENTORY ===")

    for document in document_inventory:
        print(
            f"{document['filename']} "
            f"| Pages: {document['pages']}"
        )

    print(f"\nTotal documents loaded: {len(document_inventory)}")
    print(f"Total pages loaded: {len(pages)}")

    if not pages:
        print("No readable PDF documents found.")
        return

    # 3. Create page-aware chunks
    chunks = chunk_pages(
        pages,
        chunk_size=100,
        overlap=20
    )

    if not chunks:
        print("No chunks created.")
        return

    print(f"\nTotal chunks created: {len(chunks)}")

    # 4. Generate embeddings
    chunk_texts = [chunk["text"] for chunk in chunks]

    embedding_model = EmbeddingModel()
    embeddings = embedding_model.generate_embeddings(chunk_texts)

    # 5. Store in FAISS
    vector_store = VectorStore()
    vector_store.add_documents(chunk_texts, embeddings)

    print("Documents stored in FAISS.")

    # 6. Load LLM
    llm = LLM()

    # 7. Ask questions
    while True:
        question = input("\nAsk a question (type exit to quit): ")

        if question.strip().lower() == "exit":
            print("Closing assistant.")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        # 8. Retrieve relevant chunks
        query_embedding = embedding_model.generate_embeddings([question])

        results = vector_store.search(
            query_embedding,
            top_k=3,
            threshold=1.0
        )

        if not results:
            print("No relevant sources found.")
            continue

        # 9. Recover source metadata
        metadata_lookup = {
            chunk["text"]: chunk for chunk in chunks
        }

        retrieved_chunks = [
            metadata_lookup[result["text"]]
            for result in results
        ]

        context = "\n\n".join(
            chunk["text"] for chunk in retrieved_chunks
        )

        # 10. Generate answer
        answer = llm.generate_answer(question, context)

        print("\nAnswer:")
        print(answer)

        # 11. Display document-level citations
        print("\nSources:")

        for chunk in retrieved_chunks:
            print(
                f"Document: {chunk['source']} "
                f"| PDF Page: {chunk['page_number']} "
                f"| Chunk ID: {chunk['chunk_id']}"
            )
            print(chunk["text"])
            print("-" * 50)


if __name__ == "__main__":
    main()
