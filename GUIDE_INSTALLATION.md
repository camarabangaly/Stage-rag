# Guide d'installation — TechNova Knowledge Assistant

Ce guide permet à n'importe qui de récupérer ce projet depuis GitHub et de le
faire tourner en local, de zéro.

## Prérequis

- Python 3.11 ou plus récent
- [Ollama](https://ollama.com) (moteur LLM local)
- Git

## 1. Environnement virtuel

```bash
python3 -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\Activate.ps1       # Windows (PowerShell)
```

## 2. Dépendances Python

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Ollama

Si Ollama n'est pas déjà installé :

```bash
curl -fsSL https://ollama.com/install.sh | sh      # Linux
```
Sur Windows/macOS, télécharger l'installeur depuis https://ollama.com/download

Télécharger le modèle :

```bash
ollama pull llama3.2:3b
```

> **Machine avec peu de RAM (< 8 Go)** : préférer `ollama pull llama3.2:1b`
> et l'indiquer dans `.env` — voir étape suivante. Le modèle 3b peut échouer
> au chargement par manque de mémoire (`out-of-memory during startup`).

## 4. Configuration (.env)

Ce fichier n'est **pas** versionné sur GitHub (il est dans `.gitignore`),
il faut le recréer à chaque nouvelle installation :

```bash
cat > .env << 'EOF'
OLLAMA_MODEL=llama3.2:3b
OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
VECTORDB_PATH=./data/vectordb
DOCUMENTS_PATH=./data/documents
EOF
```

(Remplacer `llama3.2:3b` par `llama3.2:1b` si besoin, voir étape 4.)

## 5. Documents à indexer

Deux cas de figure :

**A. Pas de vrais documents d'entreprise sous la main (démo/test)** :
```bash
python generate_test_data.py
```
Génère un jeu de données fictif (entreprise "TechNova").

**B. Vrais documents d'entreprise** :
Déposer les fichiers PDF/DOCX/JSON/Markdown dans `data/documents/`.
Optionnel : renseigner `data/documents/document_dates.json` (mapping
nom de fichier → date d'événement) pour activer un rattrapage par période
précis si cette fonctionnalité est réactivée.

## 6. Indexation

```bash
python -m app.rag.vectorstore
```

`data/vectordb/` (la base vectorielle) n'est **pas** versionnée sur GitHub
non plus — elle est régénérée localement par cette commande, à chaque poste.

## 7. Lancer l'API

```bash
uvicorn main:app --reload
```

Attendre `Pipeline RAG prêt.` puis `Application startup complete.`
Documentation interactive : http://localhost:8000/docs

## 8. Ouvrir l'interface

Ouvrir `frontend/index.html` dans un navigateur (double-clic, ou
`xdg-open frontend/index.html` sous Linux). L'API doit tourner en parallèle
sur le port 8000.

---

## Vérifications utiles

```bash
# Tester qu'Ollama répond
ollama run llama3.2:3b "dis bonjour en une phrase"

# Voir les modèles téléchargés
ollama list

# Voir la RAM disponible (Linux)
free -h

# Lancer l'évaluation automatisée du système
python -m app.evaluation.evaluate
```

## En cas de modification du modèle d'embedding ou des métadonnées

Toujours réindexer après un tel changement :
```bash
rm -rf data/vectordb
python -m app.rag.vectorstore
```
