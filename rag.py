import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

ROOT = Path(__file__).resolve().parent
KB_FOLDER = ROOT / os.getenv("KB_FOLDER", "knowledge_base")
VECTOR_STORE_FILE = ROOT / os.getenv("VECTOR_STORE_FILE", "knowledge_base/vector_store.json")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))


@lru_cache(maxsize=128)
def get_embedding(text):
    response = client.embeddings.create(model=EMBED_MODEL, input=text)
    return response.data[0].embedding


def read_chunks():
    if not KB_FOLDER.is_dir():
        raise FileNotFoundError(KB_FOLDER)
    chunks = {}
    for path in sorted(KB_FOLDER.glob("*.txt")):
        paragraphs = path.read_text(encoding="utf-8").split("\n\n")
        for index, text in enumerate(filter(None, map(str.strip, paragraphs))):
            chunks[f"{path.name}#{index}"] = {
                "text": text,
                "metadata": {"source": path.name, "chunk_id": index},
            }
    return chunks


@lru_cache(maxsize=1)
def get_collection():
    db = chromadb.PersistentClient(path=str(ROOT / "chromadb_storage"))
    # Separate models can have incompatible vector dimensions.
    model_id = hashlib.sha256(EMBED_MODEL.encode()).hexdigest()[:16]
    collection = db.get_or_create_collection(
        name=f"zorvex_kb_{model_id}",
        metadata={"model": EMBED_MODEL},
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )
    chunks = read_chunks()
    stored = collection.get(include=["documents"])
    existing = dict(zip(stored["ids"], stored["documents"]))
    changed = [key for key, chunk in chunks.items() if existing.get(key) != chunk["text"]]

    if changed:
        vectors = {}
        # The original JSON index was built with nomic-embed-text.
        if EMBED_MODEL == "nomic-embed-text" and VECTOR_STORE_FILE.is_file():
            records = json.loads(VECTOR_STORE_FILE.read_text(encoding="utf-8"))
            vectors.update({row["text"]: row["vector"] for row in records})

        # Paragraphs can move to different IDs after an edit.
        moved = {text: key for key, text in existing.items()}
        reuse = [moved[chunks[key]["text"]] for key in changed if chunks[key]["text"] in moved]
        if reuse:
            rows = collection.get(ids=list(set(reuse)), include=["documents", "embeddings"])
            vectors.update(zip(rows["documents"], rows["embeddings"].tolist()))

        texts = [chunks[key]["text"] for key in changed]
        missing = list(dict.fromkeys(text for text in texts if text not in vectors))
        for start in range(0, len(missing), 100):
            batch = missing[start:start + 100]
            response = client.embeddings.create(model=EMBED_MODEL, input=batch)
            for item in response.data:
                vectors[batch[item.index]] = item.embedding

        collection.upsert(
            ids=changed,
            documents=texts,
            metadatas=[chunks[key]["metadata"] for key in changed],
            embeddings=[vectors[text] for text in texts],
        )

    removed = existing.keys() - chunks.keys()
    if removed:
        collection.delete(ids=list(removed))
    return collection


def search(query, top_k=3):
    collection = get_collection()
    limit = min(top_k, collection.count())
    if limit <= 0:
        return []
    results = collection.query(query_embeddings=[get_embedding(query)], n_results=limit)
    return [
        {**metadata, "text": text, "size": len(text), "score": 1.0 - distance}
        for metadata, text, distance in zip(
            results["metadatas"][0], results["documents"][0], results["distances"][0]
        )
    ]
