# Factory Assistant

A RAG-powered maintenance assistant for ABB variable frequency drives (VFDs). A technician selects a drive, enters a fault code or describes a symptom, and gets the **manual's own answer with the manual and page to check**.

> **Decision-support tool.** The technician still makes the call. Always follow the safety instructions in the official ABB manuals.

Built by **Victor SIX, Group 20** for the Samsung Innovation Campus Artificial Intelligence course.

---

## The Problem

When a drive trips, a technician has to find the right fault in hundreds of manual pages while the process is down. External benchmarks suggest technicians spend 30 minutes to 2 hours a day searching for technical information, and ABB reports a median cost of about $125,000 per hour of unplanned downtime.

Factory Assistant shortens that search.

## What It Does

- Covers three ABB drive families: **ACS580, ACH580, ACS880**
- Accepts a **fault code** ("fault 2310") or **plain-language symptoms** ("motor draws too much current")
- Returns the manual's documented cause and corrective action, with the **manual and page reference**
- Never mixes drives: each answer comes only from the selected drive's manual
- Says "not enough information" instead of guessing

## Data

| Item | Count |
|---|---|
| Official ABB firmware manuals | 3 |
| Manual pages | 2,108 |
| Fault and warning records | 764 |
| Faults / Warnings & events / LSU auxiliary | 358 / 335 / 71 |

One record per code entry (no text chunking), because a technician looks up a code, not a paragraph. Each record holds the code, name, cause, ABB documented action, and source page.

Data preparation: validated (unique IDs, valid 4-character codes, no empty text), edge cases flagged and kept (duplicate codes in ACS880, multi-page records, records with no documented action), and only light cleaning. The manual text itself is never rewritten.

Dataset file: `01_RAG_Knowledge.jsonl`

## How It Works

```
INDEXING (once)
ABB manuals -> 764 records -> bge-small-en-v1.5 embeddings -> one FAISS index per drive

QUERY
Question + selected drive
   |-- Fault code  -> exact match, selected drive only ------------\
   |-- Symptom     -> LLM rewrites query -> FAISS search            |-> Answer + manual page
                      -> LLM picks relevant records ---------------/
```

### Key design decisions

1. **One FAISS index per drive.** The same code (for example 2310) exists in several families. Separate indexes make cross-drive answers impossible.
2. **Exact match for fault codes.** A code is an identifier, not a meaning. Vector search is used only for symptoms.
3. **Embedding model: `BAAI/bge-small-en-v1.5`.** Small and fast, with normalized vectors so inner product equals cosine similarity.
4. **LLM: `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4, greedy decoding).** Runs on a single T4 GPU.
5. **The LLM selects records; it does not write the answer.** The answer is the manual's own wording, so the model cannot invent a fix.
6. **Citations come from metadata, not from the LLM.** Invalid citation tags are flagged, and a safety notice is appended.
7. **No model training.** Pretrained models and official manual data only.

Built with LangChain.

## Evaluation

115 test cases. Retrieval depth k = 5.

| Group | Test | Result |
|---|---|---|
| E1 | Exact fault-code lookup | **36 / 36** |
| E2 | Drive filtering (shared and wrong-family codes) | **15 / 15** |
| E3 | Symptom search, correct record in top 5 | **24 / 30** (Hit@5 = 0.80) |
| All | Cross-family leakage | **0** |
| E5 | Unsupported queries, automated abstention | 100% |

Symptom search detail: Hit@1 = 0.47, Hit@3 = 0.73, Hit@5 = 0.80, MRR = 0.60.

Latency: mean about 0.9 s, 99% of queries under 5 s (slowest 5.1 s).

Citations: all 159 source references match record metadata (automated).

### Still pending

- Two-reviewer scoring of full answers (E4/E5) and the manual safety assessment
- Verification of citations against the original ABB PDFs
- Independent review of E3 ground truth

Automated checks do not establish overall system safety.

## Limitations

- The data is a manufacturer **code reference**, not maintenance history
- Only three manuals and revisions; ACS880 covers the Primary Control Program manual only; no variant-level filtering
- Cross-references to other manuals (for example hardware manuals) are not included
- Symptom search depends on the user's wording, and many records have similar names
- A 4-bit 7B model can still paraphrase imperfectly

## Roadmap

- Finish answer review and run a supervised trial with technicians
- Add a private, on-premises knowledge layer (for example confidential maintenance logs) so sensitive data never leaves the facility

## Getting Started

**Requirements:** Python 3, a GPU runtime (a Colab T4 is enough).

```bash
pip install langchain langchain-core langchain-community langchain-huggingface \
    faiss-cpu sentence-transformers transformers accelerate bitsandbytes pandas tqdm
```

1. Open `ABB_VFD_RAG_Project.ipynb` (rename to match your file) in Colab with a GPU.
2. Place `01_RAG_Knowledge.jsonl` in the working directory.
3. Run the notebook top to bottom. Outputs are saved to `outputs/`.

### Ask a question

```python
result = answer_query("ACS580", "What does fault 2310 mean?")
print(result["answer"])
```

### API (optional)

The notebook can expose the pipeline as a small FastAPI service (`POST /api/chat`, `GET /api/health`).

```json
{ "family": "ACS880", "query": "What does fault 2310 mean?" }
```

Set your own API key as a secret. Never commit keys or tokens.

## Repository Structure

```
.
├── ABB_VFD_RAG_Project.ipynb   # full pipeline, evaluation, API
├── 01_RAG_Knowledge.jsonl      # 764 records
├── outputs/                    # embeddings, FAISS indexes, evaluation results
├── docs/                       # presentation slides
└── README.md
```

## Team

Victor SIX : Ruam Saleh, Khalid Alshahrani, Abdullah Alhamrani, Remas Alqahtani, Layla Kamal, Mishary Alghanmi

## Acknowledgements and Notice

Records are derived from official ABB firmware manuals. ABB manuals and trademarks belong to ABB. The original PDFs are not redistributed here. Please download them from ABB. This project is for education and is not affiliated with or endorsed by ABB.
