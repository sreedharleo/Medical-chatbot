# Medical Chatbot

A small Python project that sketches a retrieval-augmented medical question-answering application. Its source code is organized around a Flask app, PDF text extraction, chunking, Hugging Face sentence embeddings, Pinecone vector storage, and an OpenAI completion model.

> **Status:** The checked-in code is incomplete and is not runnable end to end as published. The architecture and setup below describe what the source files show; the known blockers are listed explicitly. This is an educational codebase, not a medical product.

## What the code is intended to do

The intended data and answer flow is:

1. Read a medical reference PDF with LangChain's `PyPDFLoader`.
2. Split extracted pages into overlapping text chunks (500 characters, 20-character overlap).
3. Embed each chunk with `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional embeddings).
4. Store vectors in a Pinecone index named `medicalbot` using cosine similarity.
5. For a question, retrieve the three most similar chunks and pass them as `{context}` to an OpenAI completion model.
6. Instruct the model to answer concisely, in no more than three sentences, and say it does not know when the context is insufficient.

The source does not establish that this complete flow currently works. In particular, it does not contain an implemented Flask endpoint that accepts a question or returns a response.

## Repository layout

| Path | Purpose shown by the source |
| --- | --- |
| `app.py` | Creates a Flask app and sets up the intended Pinecone retriever and OpenAI answer chain. |
| `src/helper.py` | Loads a PDF, splits documents, and creates Hugging Face embeddings. |
| `src/prompt.py` | Defines the system prompt and a prompt template. |
| `store_index.py` | Attempts to load the PDF, create a Pinecone index, and upload document vectors. |
| `Data/` | Contains the checked-in medical reference PDF. |
| `templates/chat.html`, `static/style.css` | A basic static chat page and stylesheet; they are not connected to a working route or client-side chat logic in the checked-in files. |
| `research/trials.ipynb` | Notebook file; it does not document a supported runtime workflow. |
| `template.py` | Utility that creates a list of project files/directories. It is not part of the chatbot request flow. |

## Architecture and dependencies

- **Web framework:** Flask.
- **PDF ingestion:** `PyPDFLoader` from LangChain Community / `pypdf`.
- **Chunking:** `RecursiveCharacterTextSplitter` from LangChain text splitters.
- **Embeddings:** `HuggingFaceEmbeddings` using `sentence-transformers/all-MiniLM-L6-v2`; the model is downloaded/loaded at runtime.
- **Vector database:** Pinecone, configured for AWS `us-east-1` in `store_index.py`; the index name is `medicalbot` and the configured dimension is 384.
- **Answer generation:** `langchain_openai.OpenAI`, with temperature `0.4` and `max_tokens=500` in `app.py`.
- **Configuration:** `python-dotenv` is listed and `store_index.py` calls `load_dotenv()`. `app.py` imports `load_dotenv` but does not call it.

`requirements.txt` lists `sentence-transformers==2.2.2`, `langchain`, `flask`, `pypdf`, `python-dotenv`, `pinecone[grpc]`, `langchain-pinecone`, `langchain_community`, `langchain_openai`, and `langchain_experimental`. Most dependencies are not version-pinned, and the repository does not provide a lockfile or a verified Python version.

## Configuration

The code expects these credentials:

```dotenv
PINECONE_API_KEY=your_pinecone_api_key
OPENAI_API_KEY=your_openai_api_key
```

Put them in a local `.env` file (which `.gitignore` excludes) or export them in the process environment. Do not commit real credentials. The OpenAI key is used by the answer-generation code; the Pinecone key is used for vector storage and retrieval.

## Setup (intended)

The commands below describe the likely environment preparation, not a verified successful launch. The checked-in code has the blockers listed in the next section.

```bash
git clone https://github.com/sreedharleo/Medical-chatbot.git
cd Medical-chatbot
python -m venv .venv
```

Activate the environment, then install the listed dependencies:

```bash
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create the `.env` file above and ensure Pinecone is configured for the AWS `us-east-1` region. The vector dimension must match the embedding model output (384). `store_index.py` is intended to perform ingestion and vector upsert, while `app.py` is intended to build a retriever and answer chain. There is no reliable run command until the code issues below are fixed; `flask run` alone does not provide a chat endpoint.

## Verified implementation gaps

These issues are visible in the checked-in source and prevent treating the project as a functioning app:

1. **`app.py` references `text_chunks` without defining or importing it.** It also does not call the PDF loader or text splitter.
2. **There are no Flask routes.** `app.py` creates `app = Flask(__name__)`, but defines no route to render the template, accept a question, or return a chain result.
3. **The chain import appears invalid.** It imports `create_stuff_documents` from `langchain.chains.combine_documents`, then calls `create_stuff_documents_chain`. The imported name and called name do not match; the standard LangChain helper is named `create_stuff_documents_chain`.
4. **Environment loading in `app.py` is incomplete.** It imports `load_dotenv` but does not call it before reading the keys. If either environment variable is missing, assigning `None` to `os.environ[...]` raises an error.
5. **`store_index.py` has multiple issues.** It hard-codes a Windows PDF path under the original author's account, aliases `PineconeGRPC` as lowercase `pinecone` but later calls `Pinecone(...)`, and does not show index-existence handling before creating the index. Its import of `text_chunks` into `app.py` is also absent.
6. **The HTML is only a static mockup.** It contains example messages and an input/button, but no form action or JavaScript to call a backend. The stylesheet is linked as `style.css`, although the file is under `static/`; Flask normally serves it via `url_for('static', filename='style.css')`.
7. **Dependency and API compatibility are unverified.** The requirements are largely unpinned and no tests, lockfile, deployment configuration, or documented successful run are present.

These are source observations, not guesses about how the author may have run the project locally. A working version would need the issues resolved and its environment tested.

## Limitations and safety

- The only configured knowledge source is the bundled PDF, and the prompt asks the model to use retrieved context. There is no implemented web search, medical database lookup, user account, patient record, or persistence layer in the checked-in app code.
- Retrieval is simple similarity search with `k=3`; no reranking, citation formatting, evaluation suite, or safeguards are implemented in the source shown.
- A prompt asking the model to say “I don't know” is not a guarantee against unsupported or incorrect answers.
- This project is not validated for clinical use. Do not use its output to diagnose, treat, or manage an emergency; consult a qualified health professional.

## License

The repository includes a `LICENSE` file. Review that file for the applicable terms before reuse or distribution.
