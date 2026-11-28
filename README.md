# Naive RAG: Question Answering over Space Exploration Articles

A from-scratch implementation of **Naive RAG (Retrieval-Augmented Generation)** in Python. It answers questions about space exploration using 16 Wikipedia articles, and shows each stage: document processing, indexing, retrieval, and generation.

Companion repository (Hybrid RAG): https://github.com/mahnoor-arch/rag-hybrid

## What is Naive RAG?

A language model only knows what it learned in training. RAG lets it "look things up" first:

1. **Process:** split documents into small chunks.
2. **Index:** convert each chunk into an embedding (a list of numbers capturing its meaning) and store it in a vector database.
3. **Retrieve:** convert the question into an embedding and fetch the top-k most similar chunks.
4. **Generate:** put the chunks and the question into a prompt and ask an LLM to answer using only that context.

"Naive" means a single pass: no query rewriting, no reranking, no keyword matching, and no check on retrieval quality.

```mermaid
flowchart LR
    A[Question] --> B[Embed question]
    B --> C[(Vector database<br/>ChromaDB)]
    C -->|top-4 chunks| D[Prompt builder]
    A --> D
    D --> E[LLM]
    E --> F[Answer + sources]
```

## Document collection

16 Wikipedia articles on space exploration: Apollo 11, Apollo 13, Sputnik 1, Yuri Gagarin, Voyager 1 and 2, Hubble, James Webb, the ISS, Curiosity, Perseverance, Skylab, Mir, the Columbia and Challenger disasters, and New Horizons. They were downloaded with `src/download_docs.py` and saved as text in `data/`. Wikipedia text is licensed CC BY-SA.

## Tech stack

| Part | Tool |
|---|---|
| Language | Python 3.12 |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`, 384 dimensions, runs locally) |
| Vector database | ChromaDB (cosine similarity) |
| LLM | `openai/gpt-oss-20b` via the Groq API (free tier) |
| Chunking | 1000 characters with 200 characters of overlap (1273 chunks in total) |
| Retrieval | top-4 chunks |

## Project structure

```
rag-naive/
├── data/                  # 16 Wikipedia articles (.txt)
├── src/
│   ├── download_docs.py   # downloads the articles
│   ├── ingest.py          # load, chunk, embed, store
│   ├── retrieve.py        # find the top-k chunks for a question
│   ├── generate.py        # build the prompt, call the LLM
│   └── evaluate.py        # run all test questions
├── questions.txt          # 10 test questions
├── results_naive.md       # saved output of evaluate.py
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

Python 3.12 is recommended (newer versions may lack compatible packages for ChromaDB).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your API key
cp .env.example .env               # then edit .env and paste your key
```

Get a free key at https://console.groq.com. Your `.env` should look like:

```
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

Model availability changes. If you get a "model not found" error, list the models your key can use and update `GROQ_MODEL`. Never commit `.env`; it is listed in `.gitignore`.

## How to run

```bash
python src/download_docs.py        # 1. download documents (optional: data/ is included)
python src/ingest.py               # 2. chunk, embed, and index (run once)
python src/retrieve.py "Why did the Challenger disaster happen?"   # 3. retrieval only
python src/generate.py "Why did the Challenger disaster happen?"   # 4. full pipeline
python src/evaluate.py             # 5. run all 10 questions -> results_naive.md
```

`generate.py` prints the full prompt sent to the LLM, so you can see exactly how the retrieved documents are used.

## Results

I ran 10 questions and compared each answer with the article text. Full output is in `results_naive.md`.

| Outcome | Count |
|---|---|
| Correct | 8 |
| "Could not find" (retrieval miss) | 2 |
| Wrong | 0 |

**Worked well:** meaning-based questions (the Challenger cause, Voyager 1, the Apollo 13 explosion, Hubble's mirror flaw, James Webb's purpose).

**Failed:** "What was the name of the Apollo 11 lunar module?" and "...command module?". The sentence naming both (*"The LM was named Eagle... the CM was named Columbia"*) sits in a chunk about the mission insignia. Its overall meaning is far from the question, so it never reached the top 4. Because the prompt says to answer only from the context, the model replied "I could not find it" instead of guessing.

**Weak spot:** "Who was the first human in space?" was answered correctly, but the Gagarin article ranked only 4th (score 0.50), so the model may have relied partly on its own knowledge.

## Limitations

- **Exact details can be missed.** Embeddings capture a chunk's overall meaning, so a single name inside a chunk about something else may not be retrieved. This is the gap Hybrid RAG addresses with keyword search.
- **Fixed top-k.** Four chunks are always returned, relevant or not. In one test, an Apollo 13 chunk was returned for an Apollo 11 question.
- **No reranking or query rewriting.** The first retrieval is final.
- **Fixed-size chunking** can split related sentences across chunks.
- **LLM output varies.** Answers were checked by hand, and sources cited by the model are not guaranteed to be the ones it actually used.
- **Free-tier rate limits.** `generate.py` retries when the API says "slow down", so `evaluate.py` can take a few minutes.

## Credits

Document text from Wikipedia (CC BY-SA). Built with sentence-transformers, ChromaDB, and the Groq API.