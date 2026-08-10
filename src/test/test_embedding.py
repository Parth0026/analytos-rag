import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

client = OpenAI(
    api_key=api_key,
    base_url=endpoint
)

text = "This is a test document for our Analytos RAG system."

response = client.embeddings.create(
    model=deployment,
    input=text
)

embedding = response.data[0].embedding

print("Embedding generated successfully!")
print("Model:", deployment)
print("Vector dimensions:", len(embedding))
print("First 10 values:", embedding[:10])