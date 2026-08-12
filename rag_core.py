"""
Module RAG réutilisable : indexation de documents (PDF/DOCX/TXT/CSV/XLSX)
dans Chroma, retrieval, génération de réponses via un modèle Ollama local
ou une API cloud (Groq), et analyse d'images (vision).

Ce module ne contient aucune logique d'interface (terminal ou web) —
il est importé à la fois par rag.py (CLI) et app.py (interface Streamlit).
"""

import os
import tempfile
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.documents import Document
from ddgs import DDGS

PDF_PATH = "document.pdf"      # document par défaut si aucun fichier n'est uploadé (optionnel)
LLM_MODEL = os.environ.get("OLLAMA_LLM_MODEL", "phi3-local")  # phi3-local en dev ; "phi3" en Docker
EMBED_MODEL = "all-minilm"     # modèle utilisé pour les embeddings
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
CHROMA_DIR = "./chroma_db"
TOP_K = 5                      # nombre de chunks récupérés par question

# Modèles Groq (cloud, gratuit) — vérifiés en août 2026.
# llama-3.3-70b-versatile a été déprécié par Groq mi-juin 2026 ;
# openai/gpt-oss-120b est le remplacement recommandé.
GROQ_TEXT_MODEL = "openai/gpt-oss-120b"
GROQ_VISION_MODEL = "qwen/qwen3.6-27b"  # modèle vision, en preview chez Groq


# ---------------------------------------------------------------------------
# Chargement de fichiers (PDF, DOCX, TXT, CSV, XLSX)
# ---------------------------------------------------------------------------

def load_any_file(uploaded_file) -> list[Document]:
    """
    Charge un fichier uploadé (objet Streamlit UploadedFile, avec .name et
    .getvalue()) en détectant son format via l'extension, et retourne une
    liste de Document LangChain.
    """
    suffix = Path(uploaded_file.name).suffix.lower()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        if suffix == ".pdf":
            docs = PyPDFLoader(tmp_path).load()
        elif suffix == ".docx":
            docs = Docx2txtLoader(tmp_path).load()
        elif suffix == ".txt":
            docs = TextLoader(tmp_path, encoding="utf-8").load()
        elif suffix == ".csv":
            docs = CSVLoader(tmp_path, encoding="utf-8").load()
        elif suffix in (".xlsx", ".xls"):
            import pandas as pd
            df = pd.read_excel(tmp_path)
            text = df.to_string(index=False)
            docs = [Document(page_content=text, metadata={})]
        else:
            raise ValueError(f"Format non supporté : {suffix}")
    finally:
        os.unlink(tmp_path)

    for d in docs:
        d.metadata["source_file"] = uploaded_file.name
    return docs


def build_vectorstore_from_files(uploaded_files, progress_callback=print):
    """
    Construit une base Chroma en mémoire (non persistée sur disque) à partir
    d'une liste de fichiers uploadés. Utilisé pour le mode "Documents" quand
    l'utilisateur uploade ses propres fichiers plutôt que d'utiliser le PDF
    par défaut.
    """
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_HOST)
    all_docs = []
    for f in uploaded_files:
        progress_callback(f"Chargement de {f.name}...")
        all_docs.extend(load_any_file(f))

    progress_callback("Découpage en chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(all_docs)
    progress_callback(f"{len(chunks)} chunk(s) créé(s) à partir de {len(uploaded_files)} fichier(s).")

    progress_callback("Indexation dans Chroma...")
    vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings)
    progress_callback("Indexation terminée.")
    return vectorstore


def load_vectorstore(progress_callback=print):
    """
    Charge la base Chroma persistée existante (issue du PDF par défaut),
    ou l'indexe si elle n'existe pas encore. Si aucun PDF par défaut et
    aucune base persistée ne sont présents (cas normal pour le dépôt public
    — le document.pdf de l'utilisateur, confidentiel, n'y est pas inclus),
    retourne None : l'app fonctionnera uniquement via l'upload de fichiers.
    """
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_HOST)

    if os.path.exists(CHROMA_DIR) and os.listdir(CHROMA_DIR):
        progress_callback("Base Chroma existante détectée, réutilisation sans réindexation.")
        return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)

    if not os.path.exists(PDF_PATH):
        progress_callback("Aucun document par défaut trouvé — uploade tes fichiers pour commencer.")
        return None

    progress_callback("Chargement du PDF par défaut...")
    documents = PyPDFLoader(PDF_PATH).load()
    progress_callback(f"{len(documents)} page(s) chargée(s).")

    progress_callback("Découpage en chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    progress_callback(f"{len(chunks)} chunk(s) créé(s).")

    progress_callback("Indexation dans Chroma...")
    vectorstore = Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=CHROMA_DIR,
    )
    progress_callback("Indexation terminée.")
    return vectorstore


# ---------------------------------------------------------------------------
# Recherche web (DuckDuckGo)
# ---------------------------------------------------------------------------

def get_web_docs(question: str, max_results: int = 6):
    """
    Cherche sur le web via DuckDuckGo et retourne des Document compatibles
    avec le reste du pipeline. En cas d'échec réseau, retourne un message
    d'erreur au lieu de planter (connexion parfois instable).
    """
    docs = []
    try:
        with DDGS(timeout=20) as ddgs:
            results = list(ddgs.text(question, max_results=max_results, backend="lite"))
    except Exception as e:
        return [Document(
            page_content=f"[Erreur de recherche web : {e}]",
            metadata={"source": "", "title": "Erreur"},
        )]

    for r in results:
        content = f"{r.get('title', '')}\n{r.get('body', '')}"
        docs.append(Document(
            page_content=content,
            metadata={"source": r.get("href", ""), "title": r.get("title", "")},
        ))
    return docs


# ---------------------------------------------------------------------------
# Retrieval + génération de texte
# ---------------------------------------------------------------------------

def get_relevant_docs(question: str, vectorstore, k: int = TOP_K):
    """Retourne les documents pertinents pour une question (sans générer de réponse)."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(question)


def get_llm():
    """LLM local (Ollama/phi3-local) — utilisé pour le mode Documents (confidentialité)."""
    return OllamaLLM(model=LLM_MODEL, temperature=0.1, base_url=OLLAMA_HOST)


def get_web_llm(api_key: str):
    """
    LLM cloud (Groq) utilisé pour le mode Web : nettement plus performant que
    phi3-local, mais nécessite une clé API et envoie la requête à l'extérieur.
    """
    from langchain_groq import ChatGroq
    return ChatGroq(model=GROQ_TEXT_MODEL, temperature=0.3, api_key=api_key)


def stream_answer(question: str, docs, llm, mode: str = "pdf"):
    """
    Génère la réponse en streaming (mot par mot) à partir de documents déjà
    récupérés. mode="pdf" reste strict (pas d'invention, adapté à un document
    de référence) ; mode="web" autorise le modèle à compléter avec ses
    connaissances générales.
    """
    context = "\n\n".join(doc.page_content for doc in docs)
    prompt = _build_prompt(context, question, mode=mode)
    for chunk in llm.stream(prompt):
        # ChatGroq renvoie des AIMessageChunk (attribut .content),
        # OllamaLLM renvoie directement du texte brut.
        yield chunk.content if hasattr(chunk, "content") else chunk


def _build_prompt(context: str, question: str, mode: str = "pdf") -> str:
    if mode == "web":
        return f"""Résultats de recherche web :
{context}

En t'appuyant sur ces résultats et en les complétant avec tes connaissances générales si besoin, réponds en français à cette question de façon claire et complète : {question}"""
    else:
        return f"""Contexte :
{context}

En te basant uniquement sur ce contexte, réponds en français à cette question de façon claire et détaillée (2 à 4 phrases) : {question}"""


# ---------------------------------------------------------------------------
# Analyse d'images (vision) — cloud uniquement, aucun modèle vision local
# n'est utilisable correctement sur une machine sans GPU dédié.
# ---------------------------------------------------------------------------

def describe_image(image_bytes: bytes, question: str, api_key: str, mime_type: str = "image/jpeg") -> str:
    """
    Analyse une image via le modèle vision de Groq et répond à la question
    posée dessus. Modèle en preview chez Groq (pas garanti en production).
    """
    import base64
    from langchain_groq import ChatGroq
    from langchain_core.messages import HumanMessage

    b64 = base64.b64encode(image_bytes).decode("utf-8")
    vision_llm = ChatGroq(model=GROQ_VISION_MODEL, temperature=0.3, api_key=api_key)

    message = HumanMessage(content=[
        {"type": "text", "text": question},
        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
    ])
    response = vision_llm.invoke([message])
    return response.content