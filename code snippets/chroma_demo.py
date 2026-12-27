
import chromadb
import os
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv();

# Create ChromaDB client
storage = Path(__file__).resolve().parents[1] / "chromadb_storage"
chroma = chromadb.PersistentClient(path=str(storage))

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

def get_embedding(text):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )
    return response.data[0].embedding

chunks = {
    "c0": "Leave Policy - Casual Leave\nEvery employee at Zorvex Technologies gets 12 days of casual leave per year. Casual leave must be applied at least one day in advance and cannot be carried forward.",
    
    "c1":"Hiring Process - Interview Stages\nCandidates go through 5 stages: resume screening, technical round 1, technical round 2, managerial round and HR round.",
    
    "c2": "HR - Working Hours\nCore working hours at Zorvex are 10 AM to 4 PM. Employees must complete 8 hours a day, and the office is open Monday to Friday.",
    
    "c3": "Medical Policy - Health Insurance\nEvery employee and their family is covered under a family floater health insurance of 5 lakh rupees. Parents can be added at an extra cost."
}

zorvex_collection = chroma.get_or_create_collection(
    name="zorvax_technology",
    metadata={"description": "Zorvex Technologies HR Policies and Procedures"},
    configuration={
        "hnsw":{
            "space":"cosine"
        }
    }
)

# Existing demo records predate model tracking. Assume they use the current model.
if "model" not in zorvex_collection.metadata:
    zorvex_collection.modify(metadata={**zorvex_collection.metadata, "model": EMBED_MODEL})
if zorvex_collection.metadata["model"] != EMBED_MODEL:
    raise ValueError("Use a separate collection for a different embedding model.")

stored = zorvex_collection.get(include=["documents"])
existing = dict(zip(stored["ids"], stored["documents"]))
changed = [key for key, text in chunks.items() if existing.get(key) != text]

if changed:
    documents = [chunks[key] for key in changed]
    zorvex_collection.upsert(
        ids=changed,
        documents=documents,
        embeddings=[get_embedding(text) for text in documents],
    )

# Keep the last query separate so it never appears in document searches.
query = "How many casual leaves are allowed?"
cache = chroma.get_or_create_collection(name="zorvax_demo_query")
cached = cache.get(ids=["last"], include=["documents", "embeddings"])
if cached["documents"] == [query]:
    query_embeddings = cached["embeddings"]
else:
    query_embeddings = [get_embedding(query)]
    cache.upsert(ids=["last"], documents=[query], embeddings=query_embeddings)

# Search documents
results = zorvex_collection.query(
    query_embeddings=query_embeddings,
    n_results=1
)

print("Search Results:")
print(results["documents"])
print("Distances:")
print(results["distances"])
