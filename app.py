"""
Interface web (Streamlit) façon ChatGPT pour le pipeline RAG.
Trois modes, dans la sidebar :
- 📁 Documents : PDF/DOCX/TXT/CSV/XLSX uploadés (ou le PDF par défaut si rien
  n'est uploadé) -> génération 100% locale avec Ollama/phi3-local (confidentialité)
- 🌐 Web : recherche DuckDuckGo en direct -> génération via Groq (cloud, gratuit,
  modèle plus performant), puisque ce n'est de toute façon pas confidentiel
- 🖼️ Image : upload d'une image + question -> analyse via le modèle vision Groq
  (aucun modèle vision ne peut tourner correctement sur cette machine sans GPU)

Lancer avec : streamlit run app.py
"""

import os
import streamlit as st
from rag_core import (
    load_vectorstore,
    build_vectorstore_from_files,
    get_llm,
    get_web_llm,
    get_relevant_docs,
    get_web_docs,
    stream_answer,
    describe_image,
    PDF_PATH,
)

st.set_page_config(page_title="Assistant RAG local", page_icon="💬", layout="centered")


def get_groq_api_key() -> str:
    """Clé Groq : fichier secrets.toml en local, variable d'environnement en Docker."""
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    return key or os.environ.get("GROQ_API_KEY", "")


groq_api_key = get_groq_api_key()

# --- Pipeline local (PDF par défaut si présent), mis en cache une seule fois ---
@st.cache_resource
def init_default_pipeline():
    vectorstore = load_vectorstore(progress_callback=lambda msg: None)
    local_llm = get_llm()
    return vectorstore, local_llm

with st.spinner("Chargement du pipeline RAG..."):
    default_vectorstore, local_llm = init_default_pipeline()

# --- LLM cloud (Groq), initialisé seulement si une clé API est disponible ---
@st.cache_resource
def init_web_llm():
    if not groq_api_key:
        return None
    return get_web_llm(groq_api_key)

web_llm = init_web_llm()

# --- Sidebar ---
with st.sidebar:
    st.header("💬 Assistant RAG local")
    st.divider()

    source_mode = st.radio(
        "Mode",
        options=["📁 Documents", "🌐 Web", "🖼️ Image"],
        index=0,
    )
    st.divider()

    if source_mode == "📁 Documents":
        st.caption("Génération 100% locale (Ollama) — tes fichiers ne sortent jamais de ta machine.")
        uploaded_files = st.file_uploader(
            "Uploader un ou plusieurs fichiers",
            type=["pdf", "docx", "txt", "csv", "xlsx", "xls"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            st.markdown(f"**{len(uploaded_files)} fichier(s) uploadé(s)**")
        elif default_vectorstore is not None:
            st.markdown(f"Aucun fichier uploadé — document par défaut : `{PDF_PATH}`")
        else:
            st.markdown("**Aucun document chargé** — uploade un ou plusieurs fichiers ci-dessus pour commencer.")
        st.markdown("**Modèle**\n\n🔒 `phi3-local` (100% local, Ollama)")

    elif source_mode == "🌐 Web":
        st.caption("Recherche DuckDuckGo en temps réel + génération cloud.")
        if web_llm:
            st.markdown("**Modèle**\n\n☁️ `gpt-oss-120b` via Groq (cloud, gratuit)")
        else:
            st.warning("Clé Groq absente — voir `.streamlit/secrets.toml`. Ce mode utilisera phi3-local en repli.")

    else:  # Image
        st.caption("Analyse d'image via un modèle vision cloud (aucun modèle vision ne tourne correctement en local sur cette machine).")
        if groq_api_key:
            st.markdown("**Modèle**\n\n☁️ `qwen3.6-27b` vision via Groq (preview)")
        else:
            st.warning("Clé Groq requise pour ce mode — voir `.streamlit/secrets.toml`.")

    st.divider()
    if st.button("🗑️ Nouvelle conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pop("uploaded_vectorstore", None)
        st.session_state.pop("uploaded_files_key", None)
        st.rerun()

# --- Historique de conversation ---
if "messages" not in st.session_state:
    st.session_state.messages = []

uploaded_files = uploaded_files if source_mode == "📁 Documents" else None

st.title("💬 Assistant RAG")


def render_sources(docs, is_web: bool):
    label = "🌐 source(s) web" if is_web else "📎 extrait(s) source(s)"
    with st.expander(f"{label} ({len(docs)})"):
        for i, doc in enumerate(docs, 1):
            if is_web:
                title = doc.metadata.get("title", "")
                url = doc.metadata.get("source", "")
                st.markdown(f"**{i}. [{title}]({url})**")
            else:
                source_file = doc.metadata.get("source_file")
                page = doc.metadata.get("page")
                label_str = source_file if source_file else "document.pdf"
                if page is not None:
                    label_str += f" (page {page})"
                st.markdown(f"**Extrait {i}** — {label_str}")
            st.text(doc.page_content)
            st.divider()


def get_active_document_vectorstore(uploaded_files):
    """
    Retourne la base vectorielle à utiliser pour le mode Documents :
    - si des fichiers sont uploadés, les indexe (en mémoire, mis en cache
      tant que la liste de fichiers ne change pas)
    - sinon, retombe sur le PDF par défaut (pipeline persistant)
    """
    if not uploaded_files:
        return default_vectorstore

    files_key = tuple((f.name, f.size) for f in uploaded_files)
    if st.session_state.get("uploaded_files_key") != files_key:
        with st.spinner("Indexation de tes fichiers..."):
            st.session_state["uploaded_vectorstore"] = build_vectorstore_from_files(
                uploaded_files, progress_callback=lambda msg: None
            )
            st.session_state["uploaded_files_key"] = files_key

    return st.session_state["uploaded_vectorstore"]


def generate_text_response(question: str, mode: str, uploaded_files=None):
    """Récupère les sources, génère la réponse en streaming, et l'affiche."""
    is_web = mode == "web"
    spinner_text = "Recherche sur le web..." if is_web else "Recherche dans le(s) document(s)..."
    with st.spinner(spinner_text):
        if is_web:
            docs = get_web_docs(question)
        else:
            vectorstore = get_active_document_vectorstore(uploaded_files)
            if vectorstore is None:
                message = "⚠️ Aucun document chargé — uploade un ou plusieurs fichiers dans la sidebar pour commencer."
                st.warning(message)
                return message, []
            docs = get_relevant_docs(question, vectorstore)

    active_llm = web_llm if (is_web and web_llm) else local_llm

    response_placeholder = st.empty()
    full_response = ""
    for chunk in stream_answer(question, docs, active_llm, mode=mode):
        full_response += chunk
        response_placeholder.markdown(full_response + "▌")
    response_placeholder.markdown(full_response)

    render_sources(docs, is_web)
    return full_response, docs


# Affiche l'historique existant
for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if message.get("image"):
            st.image(message["image"], width=250)
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            render_sources(message["sources"], message.get("is_web", False))

# --- Mode Image : interface dédiée (upload + question, pas de chat_input classique) ---
if source_mode == "🖼️ Image":
    uploaded_image = st.file_uploader("Uploader une image", type=["png", "jpg", "jpeg"])
    image_question = st.text_input("Ta question sur cette image :", placeholder="Ex. : que représente cette image ?")

    if uploaded_image:
        st.image(uploaded_image, width=250)

    if st.button("Analyser l'image", disabled=not (uploaded_image and image_question)):
        if not groq_api_key:
            st.error("Clé Groq requise pour ce mode. Configure `.streamlit/secrets.toml`.")
        else:
            st.session_state.messages.append({
                "role": "user", "content": image_question, "image": uploaded_image.getvalue(),
            })
            with st.chat_message("user"):
                st.image(uploaded_image, width=250)
                st.markdown(image_question)

            with st.chat_message("assistant"):
                with st.spinner("Analyse de l'image..."):
                    mime_type = uploaded_image.type or "image/jpeg"
                    answer = describe_image(
                        uploaded_image.getvalue(), image_question, groq_api_key, mime_type=mime_type
                    )
                st.markdown(answer)

            st.session_state.messages.append({"role": "assistant", "content": answer})

# --- Modes Documents / Web : zone de saisie façon ChatGPT ---
else:
    mode_key = "pdf" if source_mode == "📁 Documents" else "web"

    if question := st.chat_input("Écris ta question ici..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            files_for_mode = uploaded_files if source_mode == "📁 Documents" else None
            full_response, docs = generate_text_response(question, mode_key, uploaded_files=files_for_mode)

        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "sources": docs,
            "is_web": mode_key == "web",
        })
        st.rerun()