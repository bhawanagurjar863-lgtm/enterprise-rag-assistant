
\# Enterprise RAG Assistant



An AI-powered document question-answering application built using Retrieval-Augmented Generation (RAG). Users can upload multiple PDF documents, ask questions in natural language, and receive answers grounded in document content with source citations.



\## Features



\- Multiple PDF document uploads

\- PDF text extraction using PyPDF

\- Text chunking with overlapping sections

\- Semantic embeddings using Sentence Transformers

\- Vector similarity search using FAISS

\- Answer generation using FLAN-T5

\- Source citations with document names and page numbers

\- Rejection of questions when relevant information is not retrieved

\- Interactive Streamlit interface

\- Chat history and document inventory



\## Technology Stack



\- Python

\- Streamlit

\- Sentence Transformers

\- FAISS

\- Hugging Face Transformers

\- FLAN-T5

\- PyTorch

\- NumPy

\- PyPDF



\## Architecture



1\. User uploads PDF documents.

2\. PDF text is extracted with page metadata.

3\. Text is divided into overlapping chunks.

4\. Sentence Transformers generates embeddings.

5\. FAISS indexes and retrieves relevant chunks.

6\. FLAN-T5 generates answers using retrieved context.

7\. The application displays answers with source citations.



\## Project Structure



```text

enterprise-rag-assistant/

│

├── app/

│   ├── embeddings.py

│   ├── llm.py

│   ├── pdf\_reader.py

│   ├── rag\_pipeline.py

│   ├── streamlit\_app.py

│   ├── text\_chunker.py

│   └── vector\_store.py

│

├── data/

│   └── .gitkeep

│

├── evaluation/

├── tests/

├── .gitignore

├── requirements.txt

└── README.md

```



\## Installation



Clone the repository:



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd enterprise-rag-assistant

```



Create a virtual environment:



```bash

python -m venv .venv

```



Activate it on Windows:



```bash

.venv\\Scripts\\activate

```



Install dependencies:



```bash

pip install -r requirements.txt

```



\## Run the Application



```bash

streamlit run app/streamlit\_app.py

```



Open the local URL displayed by Streamlit.



\## Usage



1\. Upload one or more PDF documents.

2\. Click Process Documents.

3\. Enter a question in the chat interface.

4\. Review the generated answer.

5\. Expand the source section to inspect the retrieved document text.



\## Current Limitations



\- PDF text extraction does not currently provide OCR for scanned documents.

\- Retrieval uses a configurable L2-distance threshold.

\- The language model is a lightweight FLAN-T5 model.

\- Uploaded documents are processed in application memory and are not permanently stored.



\## Future Improvements



\- Add automated retrieval evaluation.

\- Improve answer faithfulness and relevance scoring.

\- Add persistent vector storage.

\- Support scanned PDFs through OCR.

\- Add authentication and document-level access controls.

\- Add Docker deployment.



\## Author



Bhawna Gurjar

M.Sc. Computer Science – Artificial Intelligence \& Machine Learning

# enterprise-rag-assistant
AI-powered document Q&A using RAG, FAISS, Transformers and Streamlit
 8979d1e3fc893b0565c0ac3c5819344b911a427c
