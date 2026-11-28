# Medically AI

**Document-grounded medical knowledge assistant using Retrieval-Augmented Generation (RAG).**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-1.41.1-FF4B4B?logo=streamlit&logoColor=white) ![FAISS](https://img.shields.io/badge/Retrieval-FAISS-347E76) ![Gemini](https://img.shields.io/badge/Generation-Gemini-4285F4)

[Architecture](#system-architecture) · [Metrics](#measured-results) · [Setup](#getting-started) · [Limitations](#limitations) · [Maintainer](#maintainer--acknowledgments)

## Overview

Medically AI is an educational question-answering application that retrieves relevant passages from a local collection of medical reference PDFs and uses Google Gemini to generate context-grounded responses. It separates offline knowledge-base construction from online inference, enabling repeated queries without reprocessing the source documents.

The application combines pretrained MiniLM embeddings, exact vector similarity search through FAISS, explicit prompt construction and a Streamlit interface with inspectable source excerpts. No custom model training or fine-tuning is performed.

> **Educational use only.** This application is not clinically validated and must not be used for diagnosis, treatment or emergency decisions. Do not submit private patient information.

## Key capabilities

- Local PDF ingestion and persistent semantic indexing.
- Configurable Top-K retrieval with MiniLM and FAISS.
- Gemini-based generation using numbered reference passages.
- Inspectable source excerpts, page metadata and request timing.

## Application showcase

| Medical question answering | Source inspection |
| --- | --- |
| ![Medical chat](screenshots/02-medical-chat.png) | ![Retrieved passages](screenshots/03-source-retrieval.png) |
| **Knowledge workspace** | **Out-of-domain refusal example** |
| ![Knowledge base](screenshots/04-knowledge-base.png) | ![Domain validation example](screenshots/06-domain-validation.png) |

Screenshots illustrate the existing workflow; refresh them after UI changes.

The interface supports suggested questions, configurable retrieval depth, session reset, response timing and numbered source excerpts with PDF page metadata. Chat history is displayed within the active session but is not supplied as conversational memory to the model.

## System architecture

```mermaid
flowchart TB
    subgraph OFF[Offline indexing - local CPU]
        direction LR
        PDF[Authorized medical PDFs] --> LOAD[PyPDF extraction]
        LOAD --> SPLIT[Recursive text splitting]
        SPLIT --> EMB[MiniLM embeddings]
        EMB --> BUILD[FAISS index construction]
        SPLIT --> BUILD
    end
    subgraph STORE[Local persistent storage]
        IDX[(index.faiss)]
        DOC[(index.pkl: text and metadata)]
    end
    BUILD --> IDX
    BUILD --> DOC
    subgraph ONLINE[Online inference - local application]
        UI[Streamlit workspace] --> QUERY[Question]
        QUERY --> QE[MiniLM query embedding]
        QE --> SEARCH[FAISS L2 similarity search]
        SEARCH --> TOP[Top-K passages]
        TOP --> PROMPT[Numbered context and safety prompt]
        QUERY --> PROMPT
        TOP --> REF[Source excerpts and page metadata]
        ANSWER[Generated answer] --> OUT[Response and latency display]
        REF --> OUT
    end
    IDX --> SEARCH
    DOC --> TOP
    subgraph CLOUD[External service]
        GEM[Google Gemini API]
    end
    PROMPT -->|Question and context over HTTPS| GEM
    GEM --> ANSWER
    classDef storage fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef cloud fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    classDef local fill:#ccfbf1,stroke:#347e76,color:#134e4a
    class IDX,DOC storage
    class GEM cloud
    class UI,OUT local
```

### Offline indexing

`create_memory_for_llm.py` discovers PDFs, extracts nonempty pages, splits text into overlapping chunks, embeds each chunk on CPU and persists the FAISS index and document metadata. If a PDF fails to load, the build aborts rather than silently omitting it.

### Online inference

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant R as MiniLM + FAISS
    participant G as Gemini API
    User->>UI: Submit question and select K
    UI->>R: Encode question and search
    R-->>UI: Top-K passages and metadata
    UI->>G: System instructions, numbered context, question
    G-->>UI: Generated answer
    UI-->>User: Answer, source excerpts, elapsed time
```

The vector store is cached using `st.cache_resource`. The application constructs the generation prompt explicitly instead of relying on a combined RetrievalQA chain. Gemini is accessed through its OpenAI-compatible API endpoint; the OpenAI SDK is a protocol client, not the generation model.

## Measured results

### Knowledge-base construction

The following results were recorded during one successful local indexing run on Windows using CPU embeddings. Hardware specifications and repeat-run variance were not recorded.

| Metric | Observed value |
| --- | ---: |
| Reference PDFs processed | 12 |
| Nonempty text pages | 904 |
| Text chunks generated | 7,871 |
| Vectors indexed | 7,871 |
| Embedding dimensions | 384 |
| Embedding batches | 246 |
| Embedding progress duration | approximately 335 s |
| Total index construction time | 369.65 s |
| Approximate embedding throughput | 23.5 chunks/s |
| End-to-end indexing throughput | 21.3 chunks/s |
| Estimated raw float32 vector storage | 11.53 MiB |

Throughput is calculated from the recorded chunk count and elapsed time. Raw vector storage is estimated as `7871 × 384 × 4` bytes; actual on-disk size includes additional index and document metadata overhead.

<details>
<summary>Reference collection breakdown</summary>

| Reference file | Extracted pages |
| --- | ---: |
| Anemia.pdf | 42 |
| Asthma.pdf | 2 |
| Cholesterol.pdf | 6 |
| Chronic_Kidney_Disease.pdf | 27 |
| Diabetes.pdf | 3 |
| Healthy_Nutrition.pdf | 1 |
| Healthy_Weight.pdf | 1 |
| Hypertension.pdf | 2 |
| Physical_Activity.pdf | 1 |
| Sleep_Disorders.pdf | 2 |
| The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND.pdf | 759 |
| WHO_Hypertension_2021.pdf | 58 |
| **Total** | **904** |

</details>

### Request performance

The application records elapsed request-processing time using `time.perf_counter()`, including retrieval, generation, source preparation and resource initialization when applicable. Browser rendering is excluded. A controlled latency benchmark has not yet been performed.

### Evaluation status

The indexing run verifies successful knowledge-base construction. Existing demonstration screenshots show answer generation, source display and an example out-of-domain refusal. Retrieval Recall@K, MRR, answer faithfulness, clinical correctness and refusal rates have not been formally measured. No accuracy percentage or production SLA is claimed.

## Technology stack

| Layer | Technology |
| --- | --- |
| Application and UI | Python, Streamlit |
| PDF ingestion and splitting | PyPDF, LangChain |
| Embeddings | Sentence Transformers, Hugging Face, PyTorch |
| Vector retrieval | FAISS CPU, LangChain Community |
| Generation | Google Gemini via OpenAI-compatible API |
| Configuration | python-dotenv |

## Technical configuration

| Parameter | Default |
| --- | --- |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding device | CPU |
| Chunk size / overlap | 500 / 50 characters |
| Embedding batch size | 32 |
| Retrieval | Top-3; UI range 1–5 |
| Search | FAISS flat L2 (squared Euclidean distance) |
| Generation model | `gemini-3.5-flash-lite` (configurable) |
| Temperature | 0.3 |
| Maximum output tokens | 1024 |
| API client timeout | 60 seconds |

## Engineering decisions

| Decision | Rationale and trade-off |
| --- | --- |
| RAG instead of fine-tuning | Refresh knowledge by rebuilding the index; retrieval quality limits answers. |
| MiniLM embeddings | Compact 384-dimensional representations and CPU inference; domain-specific retrieval quality remains unmeasured. |
| FAISS flat search | Exact nearest-neighbor retrieval with simple local persistence; search cost grows with vector count. |
| Overlapping chunks | Reduce loss of boundary context; introduce duplicated text. Chunk settings are inherited defaults, not experimentally optimized. |
| Explicit orchestration | Separates retrieval, prompt construction, generation and presentation for easier inspection. |
| Remote Gemini inference | Avoids local generative model hosting; introduces network, quota and privacy dependencies. |
| Streamlit | Rapid Python-first application development; limited frontend customization compared with a dedicated web stack. |

## Repository structure

```text
medically-ai-medical-assistant/
├── medibot.py                 # UI, retrieval, generation, session state
├── create_memory_for_llm.py   # PDF ingestion and index construction
├── config.py                  # Environment-based configuration
├── requirements.txt           # Direct dependency pins
├── requirements-locked.txt    # Recorded environment dependency pins
├── .env.example               # Configuration template
├── .gitignore                 # Local files and secret exclusions
├── .streamlit/
│   └── config.toml            # Theme and local server settings
├── screenshots/               # Application demonstrations
└── README.md
```

`data/` and `vectorstore/db_faiss/` are local runtime directories, not committed reference assets. The latter is generated by the indexing script.

## Getting started

### Prerequisites

Python 3.12 (development target), Git, authorized text-based medical PDFs, internet access for model downloads and Gemini inference, and a Google AI Studio API key with access to the configured model.

### 1. Install (Windows CMD)

```cmd
git clone https://github.com/Anmol-Mittal30/medically-ai-medical-assistant.git
cd medically-ai-medical-assistant
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The repository contains direct and recorded dependency pins. A clean installation has not been independently verified; resolve any package availability or compatibility errors before proceeding.

### 2. Configure

```cmd
copy .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY` using a key from [Google AI Studio](https://aistudio.google.com/apikey). Set `GEMINI_MODEL` to an available model if the default is unavailable.

| Environment variables | Purpose |
| --- | --- |
| `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_BASE_URL` | Remote inference configuration |
| `DATA_PATH`, `FAISS_INDEX_PATH` | Local input and index directories |
| `EMBEDDING_MODEL`, `BATCH_SIZE` | Embedding configuration |
| `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K` | Document splitting and retrieval |
| `LLM_TEMPERATURE`, `MAX_OUTPUT_TOKENS`, `REQUEST_TIMEOUT` | Generation settings |

### 3. Build the knowledge base

```cmd
mkdir data
```

Place authorized PDF files inside `data/`, then run:

```cmd
python create_memory_for_llm.py
```

This generates `index.faiss` and `index.pkl`. Rebuild the index after changing source documents, embedding model or chunk settings, then restart the application to clear cached resources.

### 4. Launch

```cmd
python -m streamlit run medibot.py
```

Open [http://localhost:8501](http://localhost:8501). The default Streamlit configuration binds to localhost.

## Functional verification

| Scenario | Expected behavior |
| --- | --- |
| Supported medical question | Context-grounded answer and source excerpts |
| New session | Clear displayed conversation |
| Missing API key or index | Configuration or index error message |
| API authentication or quota failure | User-facing error without exposing credentials |
| Unrelated question | Prompt-guided refusal |
| Insufficient evidence | Prompt-guided abstention |

These are manual verification scenarios, not automated test results. Refusal and abstention are prompt-guided rather than deterministic guarantees.

## Security and privacy

- Keep `.env`, API credentials and generated indexes out of source control.
- Only load trusted FAISS indexes: the metadata loader enables pickle deserialization.
- Questions and retrieved context are transmitted to Google's API; retrieval and embeddings run locally.
- Use authorized reference documents and respect their redistribution terms.
- Retrieved text is treated as evidence by prompt instructions, but prompt injection remains possible.

## Limitations

- No relevance threshold, reranker or independent citation validation is implemented. Top-K retrieval can return irrelevant passages.
- Generated answers may contain unsupported or outdated medical information. Source identifiers are model-generated and not independently validated.
- The Gale encyclopedia accounts for approximately 84% of extracted pages; corpus coverage is uneven.
- Text extraction does not provide an OCR pipeline for scanned PDFs.
- Chat history is not conversational model memory.
- Knowledge-base UI configuration values are hardcoded and may diverge from overridden environment settings; the file listing is not an index manifest.
- No formal clinical validation, automated evaluation suite or production load testing has been completed.

## Roadmap

- [ ] Build a labeled retrieval and generation evaluation dataset.
- [ ] Measure Recall@K, MRR, faithfulness and citation grounding.
- [ ] Compare chunk sizes and retrieval depths; introduce relevance filtering.
- [ ] Record cold/warm latency, P50/P95 and index metadata.
- [ ] Add automated tests, CI and reproducible dependency validation.

## Maintainer & Acknowledgments

**[Anmol Mittal](https://github.com/Anmol-Mittal30)** — Project development and maintenance.

Special thanks to [Aryaman Purohit](https://github.com/AryamanPurohit/) for the foundational implementation and technical guidance.

Upstream code and reference materials remain subject to their respective permissions and licensing terms.
