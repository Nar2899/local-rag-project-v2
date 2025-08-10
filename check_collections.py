import chromadb
from chromadb.config import Settings

def main():
    client = chromadb.PersistentClient(path="./chroma_db")
    collections = client.list_collections()
    print("Collections found:")
    for c in collections:
        print(f" - {c.name}")

if __name__ == "__main__":
    main()
