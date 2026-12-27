
import chromadb

# Create ChromaDB client
chroma = chromadb.Client()

# Create collection
zorvex_collection = chroma.create_collection(
    name="zorvax_technology"
)

# Add documents
zorvex_collection.add(
    ids=["c0", "c1", "c2", "c3"],
    documents=[
        "Leave Policy - Casual Leave\nEvery employee at Zorvex Technologies gets 12 days of casual leave per year. Casual leave must be applied at least one day in advance and cannot be carried forward.",

        "Hiring Process - Interview Stages\nCandidates go through 5 stages: resume screening, technical round 1, technical round 2, managerial round and HR round.",

        "HR - Working Hours\nCore working hours at Zorvex are 10 AM to 4 PM. Employees must complete 8 hours a day, and the office is open Monday to Friday.",

        "Medical Policy - Health Insurance\nEvery employee and their family is covered under a family floater health insurance of 5 lakh rupees. Parents can be added at an extra cost."
    ]
)

# Search documents
results = zorvex_collection.query(
    query_texts=["How many casual leaves are allowed?"],
    n_results=1
)

print("Search Results:")
print(results["documents"])
print("Distances:")
print(results["distances"])
