import os

from dotenv import load_dotenv
from azure.core.credentials import AzureKeyCredential
from azure.search.documents.indexes import SearchIndexClient


load_dotenv()

endpoint = os.getenv("AZURE_SEARCH_ENDPOINT")
api_key = os.getenv("AZURE_SEARCH_API_KEY")

if not endpoint or not api_key:
    raise ValueError("Azure Search credentials are missing from .env")

client = SearchIndexClient(
    endpoint=endpoint,
    credential=AzureKeyCredential(api_key)
)

print("Connected to Azure AI Search!")
print(f"Endpoint: {endpoint}")

indexes = list(client.list_indexes())

print(f"Existing indexes: {len(indexes)}")

for index in indexes:
    print(f" - {index.name}")