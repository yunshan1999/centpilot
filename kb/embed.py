"""
Embedding + ChromaDB storage for the centrality knowledge base.

Reads extracted JSON chunks from kb/extracted/, embeds them, and stores
in a ChromaDB persistent collection.

Usage:
    python3 -m kb.embed [--model MODEL] [--rebuild]

Deferred execution: run this after choosing an embedding model.
Default model: all-MiniLM-L6-v2 (sentence-transformers, local, free).
"""

import argparse
import hashlib
import json
from pathlib import Path


# ---------------------------------------------------------------------------
# Load chunks from extracted JSON
# ---------------------------------------------------------------------------

def load_all_chunks(extracted_dir: str | Path = "kb/extracted") -> list[dict]:
    """Load all chunk dicts from extracted JSON files."""
    extracted = Path(extracted_dir)
    if not extracted.exists():
        return []
    chunks = []
    for jf in sorted(extracted.glob("*.json")):
        with open(jf) as f:
            chunks.extend(json.load(f))
    return chunks


# ---------------------------------------------------------------------------
# Embed and store
# ---------------------------------------------------------------------------

def embed_and_store(chunks: list[dict],
                    store_dir: str | Path = "kb/store",
                    model_name: str = "all-MiniLM-L6-v2",
                    batch_size: int = 64):
    """Embed chunks and store in ChromaDB.

    Args:
        chunks: List of chunk dicts from ingest.py
        store_dir: ChromaDB persistent directory
        model_name: sentence-transformers model name
        batch_size: Embedding batch size
    """
    from sentence_transformers import SentenceTransformer
    import chromadb

    store_path = Path(store_dir)
    store_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading embedding model: {model_name}")
    embedder = SentenceTransformer(model_name)

    print(f"Creating ChromaDB collection at {store_path}")
    client = chromadb.PersistentClient(path=str(store_path))
    # Delete existing collection if rebuilding
    try:
        client.delete_collection("centrality_kb")
    except Exception:
        pass
    collection = client.create_collection(
        name="centrality_kb",
        metadata={"hnsw:space": "cosine"},
    )

    # Prepare data
    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:
        text = chunk.get("text", "")
        if not text or len(text.strip()) < 10:
            continue

        # Generate unique ID
        if chunk.get("granularity") == "document":
            chunk_id = f"{chunk['pdf_stem']}_doc"
        elif chunk.get("source") == "user":
            h = hashlib.md5(text.encode()).hexdigest()[:8]
            chunk_id = f"user_{h}"
        else:
            chunk_id = f"{chunk['pdf_stem']}_p{chunk['page']}"

        meta = {
            "pdf": chunk.get("pdf", ""),
            "pdf_stem": chunk.get("pdf_stem", ""),
            "page": chunk.get("page", 0),
            "energy": chunk.get("energy") or "",
            "step": chunk.get("step") or "",
            "source": chunk.get("source", "slide"),
            "granularity": chunk.get("granularity", "page"),
            "image_path": chunk.get("image_path") or "",
            "extraction": chunk.get("extraction", ""),
            "n_images": chunk.get("n_images", 0),
            "n_tables": chunk.get("n_tables", 0),
            "text_len": len(text),
        }

        ids.append(chunk_id)
        documents.append(text)
        metadatas.append(meta)

    # Batch embed + add
    print(f"Embedding {len(documents)} chunks...")
    for i in range(0, len(documents), batch_size):
        batch_docs = documents[i:i + batch_size]
        batch_ids = ids[i:i + batch_size]
        batch_meta = metadatas[i:i + batch_size]

        embeddings = embedder.encode(batch_docs, show_progress_bar=False).tolist()

        collection.add(
            ids=batch_ids,
            documents=batch_docs,
            embeddings=embeddings,
            metadatas=batch_meta,
        )
        print(f"  Added batch {i // batch_size + 1} ({len(batch_docs)} chunks)")

    print(f"Done. {len(documents)} chunks stored in {store_path}")


# ---------------------------------------------------------------------------
# Add user-saved chunk
# ---------------------------------------------------------------------------

def add_user_chunk(text: str, tags: list[str] | None = None,
                   energy: str | None = None, step: str | None = None,
                   store_dir: str | Path = "kb/store",
                   model_name: str = "all-MiniLM-L6-v2"):
    """Add a user-saved chunk to the KB."""
    from sentence_transformers import SentenceTransformer
    import chromadb

    store_path = Path(store_dir)
    if not store_path.exists():
        raise RuntimeError("KB store not found. Run `python3 -m kb.embed` first.")

    embedder = SentenceTransformer(model_name)
    client = chromadb.PersistentClient(path=str(store_path))
    collection = client.get_collection("centrality_kb")

    h = hashlib.md5(text.encode()).hexdigest()[:8]
    chunk_id = f"user_{h}"

    embedding = embedder.encode([text]).tolist()

    meta = {
        "pdf": "",
        "pdf_stem": "",
        "page": 0,
        "energy": energy or "",
        "step": step or "",
        "source": "user",
        "granularity": "page",
        "image_path": "",
        "extraction": "user",
        "tags": ",".join(tags) if tags else "",
    }

    collection.upsert(
        ids=[chunk_id],
        documents=[text],
        embeddings=embedding,
        metadatas=[meta],
    )

    return chunk_id


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Embed KB chunks into ChromaDB")
    parser.add_argument("--model", default="all-MiniLM-L6-v2",
                        help="Sentence-transformers model name")
    parser.add_argument("--rebuild", action="store_true",
                        help="Delete existing collection and rebuild")
    parser.add_argument("--extracted-dir", default="kb/extracted")
    parser.add_argument("--store-dir", default="kb/store")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    chunks = load_all_chunks(args.extracted_dir)
    if not chunks:
        print("No extracted chunks found. Run `python3 -m kb.ingest` first.")
        return

    print(f"Loaded {len(chunks)} chunks from {args.extracted_dir}")
    embed_and_store(
        chunks,
        store_dir=args.store_dir,
        model_name=args.model,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
