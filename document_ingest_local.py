import os
import yaml
import hashlib
import argparse
from pathlib import Path
from pii_redactor import redact_text
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from PyPDF2 import PdfReader

# Load config.yaml
cfg = yaml.safe_load(open('config.yaml'))
EMB_MODEL = cfg['embeddings']['model']
CHROMA_DIR = cfg['chroma']['persist_directory']

# Use PersistentClient to enable explicit persist
client = chromadb.PersistentClient(path=CHROMA_DIR)
model = SentenceTransformer(EMB_MODEL)


def list_docs(folder):
    exts = ('.txt', '.md', '.pdf')
    return [p for p in Path(folder).rglob('*') if p.suffix.lower() in exts]

def read_text(path: Path) -> str:
    if path.suffix.lower() == '.pdf':
        reader = PdfReader(open(path, 'rb'))
        return '\n'.join(p.extract_text() or '' for p in reader.pages)
    return path.read_text(encoding='utf-8')

def chunk_text(text, size=400, overlap=50):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = ' '.join(words[i:i+size])
        chunks.append(chunk)
        i += size - overlap
    return chunks

def id_for(path, idx):
    return hashlib.sha256(f'{path}-{idx}'.encode()).hexdigest()

def ingest_folder(folder, namespace='project'):
    # Create or get collection
    collection = client.get_or_create_collection(name=namespace)
    docs = list_docs(folder)
    total = 0
    for path in docs:
        txt = read_text(path)
        red = redact_text(txt)
        chunks = chunk_text(red, size=cfg['ingestion']['chunk_size'], overlap=cfg['ingestion']['chunk_overlap'])
        ids, embeddings, metadatas, documents = [], [], [], []
        for i, chunk in enumerate(chunks):
            vec = model.encode(chunk).tolist()
            ids.append(id_for(path.name, i))
            embeddings.append(vec)
            metadatas.append({'source': path.name, 'chunk': i})
            documents.append(chunk)
        if ids:
            collection.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)
            total += len(ids)
            print(f'[+] Ingested {path.name} ({len(ids)} chunks)')
    #client.persist()
    print(f'[💾] Ingestion complete. Total chunks: {total}. Data persisted to {CHROMA_DIR}')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--folder', required=True)
    ap.add_argument('--namespace', default='project')
    args = ap.parse_args()
    ingest_folder(args.folder, args.namespace)
