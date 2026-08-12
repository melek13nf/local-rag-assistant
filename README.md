# 💬 Local RAG Assistant

Assistant conversationnel RAG (Retrieval-Augmented Generation) multimodal, tournant principalement en local avec **Ollama**, avec bascule vers le cloud (**Groq**, gratuit) pour la recherche web et l'analyse d'images.

Interface façon ChatGPT : historique de conversation, réponses en streaming, sources citées, régénération.

## Contexte

Ce projet a été développé pour explorer l'ingénierie LLM/RAG de bout en bout — indexation de documents, base vectorielle, retrieval, génération, et interface conversationnelle complète — dans le cadre du renforcement d'un portfolio data science.

Le document utilisé initialement pour les tests (un rapport de fin d'études, confidentiel) **n'est pas inclus dans ce dépôt**. L'outil fonctionne avec n'importe quel document uploadé via l'interface.

## Fonctionnalités

| Mode | Description | Génération |
|---|---|---|
| 📁 **Documents** | Upload de PDF, DOCX, TXT, CSV, XLSX — question-réponse sur le contenu | 100% local (Ollama / phi3) |
| 🌐 **Web** | Recherche en direct (DuckDuckGo) + synthèse | Cloud gratuit (Groq / Llama) |
| 🖼️ **Image** | Upload d'une image + question dessus | Cloud gratuit (Groq Vision) |

- Aucune donnée du mode Documents ne quitte la machine — confidentialité totale pour des fichiers sensibles
- Réponses en streaming mot par mot, historique de conversation, boutons Régénérer / Copier
- Architecture hybride assumée : local pour la confidentialité, cloud pour la puissance

## Architecture

```mermaid
flowchart LR
    subgraph Local["100% local — Ollama"]
        U[Fichiers uploadés] --> E[Embeddings<br/>all-minilm]
        E --> C[(ChromaDB)]
        C --> R[Retrieval]
        R --> L1[phi3<br/>génération]
    end

    subgraph Cloud["Cloud — Groq (gratuit)"]
        W[Recherche web<br/>DuckDuckGo] --> L2[gpt-oss-120b]
        IMG[Image] --> L3[Vision<br/>qwen3.6]
    end

    L1 --> UI[Interface Streamlit]
    L2 --> UI
    L3 --> UI
```

## Stack technique

- **LLM local** : Ollama (phi3, all-minilm)
- **LLM cloud** : Groq API (gpt-oss-120b, vision qwen3.6 — gratuit)
- **Orchestration RAG** : LangChain
- **Base vectorielle** : ChromaDB
- **Recherche web** : DuckDuckGo Search (ddgs)
- **Interface** : Streamlit
- **Conteneurisation** : Docker / docker-compose

## Installation

### Option A — Local

```bash
# 1. Installer Ollama : https://ollama.com
ollama pull phi3
ollama pull all-minilm

# 2. Environnement Python
python -m venv venv
source venv/bin/activate   # Windows : venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. (Optionnel) clé Groq pour les modes Web et Image — gratuite sur console.groq.com
# Créer .streamlit/secrets.toml avec : GROQ_API_KEY = "ta_cle"

# 4. Lancer
streamlit run app.py
```

### Option B — Docker

```bash
cp .env.example .env
# renseigner GROQ_API_KEY dans .env (optionnel, pour les modes Web/Image)

docker compose up --build
```

Ouvre `http://localhost:8501`. Le premier démarrage télécharge automatiquement les modèles Ollama nécessaires (~2,5 Go), ce qui peut prendre quelques minutes.

## Captures d'écran

**Mode Documents** (100% local)

![Mode Documents](screenshots/documents-mode.png)

**Mode Web** (recherche + génération cloud)

![Mode Web](screenshots/web-mode.png)

## Limites connues

- Génération plus lente en mode Documents (CPU uniquement, pas de GPU dédié) — compromis assumé pour la confidentialité
- Le modèle vision Groq utilisé est en version *preview*, non garanti stable en production
- `phi3` (3,8 milliards de paramètres) reste nettement moins capable qu'un grand modèle cloud — choix délibéré pour ce mode, où la confidentialité prime sur la performance

## Lessons learned

Ce projet a impliqué beaucoup de débogage réel, riche d'enseignements :

- **Téléchargements réseau peu fiables** : `ollama pull` échouait de façon répétée (progression qui régressait, timeouts TLS) sur une connexion instable. Contournement : téléchargement manuel du fichier `.gguf` via navigateur (meilleure gestion de la reprise) puis import via un `Modelfile` Ollama.
- **Piège des variables d'environnement Windows** : après avoir redirigé le stockage Ollama vers un autre disque (`OLLAMA_MODELS`), les applications lancées depuis le menu Démarrer ne récupèrent pas la nouvelle variable sans redémarrage complet de la session — un simple redémarrage de l'application ne suffit pas.
- **Bug de duplication silencieuse** : chaque relance du script réindexait le document dans la même base Chroma sans la vider, dupliquant les chunks et faisant dominer du texte répétitif (en-têtes) dans le retrieval. Corrigé en détectant une base existante avant réindexation.
- **Dépréciation de modèle en cours de route** : le modèle Groq utilisé pour le mode Web a été déprécié par le fournisseur en pleine phase de développement — bascule vers le modèle de remplacement recommandé, bon rappel de ne jamais coder en dur un nom de modèle sans plan de migration.
- **Limites réelles des petits modèles locaux** : un prompt trop directif (plusieurs règles) faisait que le modèle recopiait les instructions au lieu d'y répondre — un prompt minimaliste s'est avéré plus fiable pour un modèle de cette taille.
- **API LangChain mouvantes** : plusieurs classes utilisées (`langchain.chains`, `langchain_community.embeddings.OllamaEmbeddings`) ont été dépréciées ou buguées entre versions — migration vers les packages officiels dédiés (`langchain-ollama`) pour plus de stabilité.

## Confidentialité et sécurité

- Le mode Documents ne transmet aucune donnée à l'extérieur (tout tourne sur Ollama, en local)
- Les clés API (Groq) sont gérées via `.env` / `.streamlit/secrets.toml`, explicitement exclus du dépôt (`.gitignore`)
- Aucun document utilisateur n'est inclus dans ce dépôt
