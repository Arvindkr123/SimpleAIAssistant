
import chromadb
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv();

# Create ChromaDB client
chroma = chromadb.Client()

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

ids = list(chunks.keys())
documents = list(chunks.values())

# Create collection
# this is using the default embedding model, which is currently "text-embedding-3-large"
# zorvex_collection = chroma.create_collection(
#     name="zorvax_technology"
# )
zorvex_collection = chroma.create_collection(
    name="zorvax_technology",
    metadata={"description": "Zorvex Technologies HR Policies and Procedures"},
    configuration={
        "hnsw":{
            "space":"cosine"
        }
    }
)

embeddings = [get_embedding(document) for document in documents]

# Add documents
zorvex_collection.add(
    ids=ids,
    documents=documents,
    embeddings=embeddings
)

query_texts = ["How many casual leaves are allowed?"]
query_embeddings = [get_embedding(q) for q in query_texts]

# Search documents
results = zorvex_collection.query(
    query_embeddings=query_embeddings,
    n_results=1
)

print("Search Results:")
print(results["documents"])
print("Distances:")
print(results["distances"])
