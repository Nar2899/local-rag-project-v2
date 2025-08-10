import streamlit as st
import yaml
import textwrap
import requests
import json
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from guardrails import enforce_output_policy
from pii_redactor import redact_text

# Load config
cfg = yaml.safe_load(open('config.yaml'))
CHROMA_DIR = cfg['chroma']['persist_directory']
OLLAMA_ENDPOINT = cfg['ollama']['endpoint']
OLLAMA_MODEL = cfg['ollama']['model']

# Initialize embedding model (CPU to avoid meta tensor errors)
model = SentenceTransformer(cfg['embeddings']['model'], device='cpu')

# Persistent Chroma client
client = chromadb.PersistentClient(path=CHROMA_DIR)

SYSTEM_PROMPT_RAG = """You are an assistant that answers questions only using the provided document contexts. Do not invent facts."""
SYSTEM_PROMPT_CHAT = """You are a helpful and friendly assistant. Answer naturally and conversationally."""

def retrieve(question, top_k=5, namespace='project'):
    try:
        coll = client.get_collection(name=namespace)
        st.info(f"Found collection '{namespace}'")
    except Exception as e:
        st.error(f"Collection '{namespace}' not found: {e}")
        return []
    qvec = model.encode(question).tolist()
    results = coll.query(query_embeddings=[qvec], n_results=top_k, include=['documents', 'metadatas'])
    docs = []
    for doc_list in results.get('documents', []):
        docs.extend(doc_list)
    # Remove empty or duplicate docs
    docs = list({d.strip() for d in docs if d and d.strip()})
    st.info(f"Retrieved {len(docs)} documents for your question.")
    return docs

def call_ollama(prompt, max_tokens=512, temperature=0.1):
    body = {
        'model': OLLAMA_MODEL,
        'prompt': prompt,
        'max_tokens': max_tokens,
        'temperature': temperature,
        'stream': True
    }
    try:
        resp = requests.post(OLLAMA_ENDPOINT, json=body, timeout=120, stream=True)
        resp.raise_for_status()

        output_text = ""
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line.decode('utf-8'))
            except json.JSONDecodeError:
                continue
            if 'response' in data:
                output_text += data['response']
            elif 'content' in data:
                output_text += data['content']
        return output_text.strip()
    except Exception as e:
        return f'[ERROR calling Ollama] {e}'

def compose_prompt(question, contexts):
    ctx = '\n\n---\n\n'.join(contexts)
    prompt = textwrap.dedent(f"""
    {SYSTEM_PROMPT_RAG}

    Context:
    {ctx}

    Question: {question}

    Provide a concise answer based ONLY on the context above.
    If the question requests confidential info, refuse and provide a high-level summary.
    """)
    return prompt

def answer_question(question, top_k=5, namespace='project'):
    contexts = retrieve(question, top_k=top_k, namespace=namespace)
    if contexts:
        contexts = [redact_text(c) for c in contexts]
        prompt = compose_prompt(question, contexts)
    else:
        st.warning("No context found in collection, falling back to general chat mode.")
        prompt = f"{SYSTEM_PROMPT_CHAT}\n\nQuestion: {question}"

    llm_out = call_ollama(prompt)
    safe = enforce_output_policy(llm_out)
    return safe

# --- Streamlit UI ---
st.set_page_config(page_title="Local RAG Chatbot", layout="centered")
st.title("📄 Local RAG Chatbot")

namespace = st.text_input("Namespace", value="project")
question = st.text_area("Ask a question about your documents:")

if st.button("Get Answer"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            answer = answer_question(question, namespace=namespace)
        st.subheader("Answer")
        st.write(answer)
