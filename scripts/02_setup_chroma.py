"""
STEP 2 — CHROMADB SETUP
========================
What this does:
- Takes the resolved tickets from chroma_data.csv
- Converts each ticket's description into a vector (embedding)
- Stores those vectors in ChromaDB

Why ChromaDB?
- It's a local vector database — no cloud needed
- When a new ticket arrives, we embed it and ask ChromaDB:
  "what past tickets are similar to this?"
- ChromaDB returns the top-K most similar ones (by meaning, not just keywords)
- Those chunks get fed into the LLM prompt so it has context to write a good summary

We use sentence-transformers (all-MiniLM-L6-v2) for embeddings.
It's small, fast, free — runs on CPU fine.

Run this AFTER step 1.
"""

import pandas as pd
import chromadb
from chromadb.config import Settings
import os
from tqdm import tqdm

DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/chroma_data.csv")
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "../chroma_store")
COLLECTION_NAME = "jira_tickets"
BATCH_SIZE = 500   # how many we insert into ChromaDB at once


def main():
    print("Loading resolved tickets...")
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["description"])
    df["description"] = df["description"].astype(str)
    print(f"  {len(df):,} resolved tickets loaded")

    # ── Connect to ChromaDB (persistent — saved to disk) ─────────────────────
    # persistent_client saves data to chroma_store/ folder
    # so it survives restarts — no re-embedding needed each time
    print(f"Connecting to ChromaDB at {CHROMA_DIR}...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Delete collection if re-running this script (fresh start)
    try:
        client.delete_collection(COLLECTION_NAME)
        print("  Deleted existing collection (fresh start)")
    except Exception:
        pass

    # Create the collection
    # ChromaDB has a built-in default embedding function (sentence-transformers)
    # but we specify it explicitly for clarity
    from chromadb.utils import embedding_functions
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
        # This model converts text → 384-dimensional vector
        # Small but captures meaning well
    )

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}  # cosine similarity = better for text
    )
    print(f"  Collection '{COLLECTION_NAME}' created")

    # ── Build documents for ChromaDB ──────────────────────────────────────────
    # Each document = the full text we want to search over
    # We combine key fields so retrieval picks up on project names, resolution info too
    def build_doc(row):
        parts = [str(row["description"])]
        if pd.notna(row.get("project_name")):
            parts.append(f"Project: {row['project_name']}")
        if pd.notna(row.get("resolution")):
            parts.append(f"Resolution: {row['resolution']}")
        return " | ".join(parts)

    docs = df.apply(build_doc, axis=1).tolist()

    # IDs must be strings and unique
    ids = [str(row["id"]) if pd.notna(row.get("id")) else f"row_{i}"
           for i, row in df.iterrows()]
    ids = [str(i) for i in ids]  # ensure strings

    # Metadata stored alongside each vector — retrieved with the result
    metadatas = []
    for _, row in df.iterrows():
        meta = {
            "priority": str(row.get("priority", "Unknown")),
            "priority_clean": str(row.get("priority_clean", "P3")),
            "issue_type": str(row.get("issue_type", "Bug")),
            "project_name": str(row.get("project_name", "Unknown")),
            "resolution": str(row.get("resolution", "Unknown")),
            "key": str(row.get("key", "")),
        }
        metadatas.append(meta)

    # ── Insert in batches ─────────────────────────────────────────────────────
    # ChromaDB can slow down if you insert 10k+ rows at once
    print(f"Inserting {len(docs):,} documents in batches of {BATCH_SIZE}...")
    for start in tqdm(range(0, len(docs), BATCH_SIZE)):
        end = min(start + BATCH_SIZE, len(docs))
        collection.add(
            documents=docs[start:end],
            ids=ids[start:end],
            metadatas=metadatas[start:end],
        )

    print(f"\nDone! ChromaDB now has {collection.count():,} vectors")
    print(f"Stored at: {CHROMA_DIR}")


if __name__ == "__main__":
    main()
