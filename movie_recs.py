from dotenv import load_dotenv
import os
import pymongo
from sentence_transformers import SentenceTransformer

# Load environment variables
load_dotenv()

# MongoDB Setup
uri = os.getenv("MONGODB_URI")
client = pymongo.MongoClient(uri)
db = client.sample_mflix
collection = db.movies

# Load embedding model locally
model = SentenceTransformer("all-MiniLM-L6-v2")

# Embedding Function
def generate_embedding(text: str) -> list:
    embedding = model.encode(text)
    return embedding.tolist()

# Vector search query
query = "imaginary character from outer space at war"
query_vector = generate_embedding(query)

# Run $vectorSearch
results = collection.aggregate([
    {
        "$vectorSearch": {
            "queryVector": query_vector,
            "path": "sample_mflix",
            "numCandidates": 100,
            "limit": 4,
            "index": "PlotSemanticSearch"
        }
    }
])

# Display results
for document in results:
    print(f'Movie Name: {document["title"]}\nPlot: {document["plot"]}\n')
