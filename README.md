# 🔊 Phonetic Similarity Search System

An NLP-based search system that finds phonetically similar words using Sentence Transformers, FAISS, CMU Pronouncing Dictionary and G2P neural model — built with Flask.

## 🚀 What This Project Does

- Converts words to phonetic representations using CMU Pronouncing Dictionary
- Uses G2P Neural Model as fallback for words not found in CMU dictionary
- Generates semantic embeddings using Sentence Transformers (all-MiniLM-L6-v2)
- Builds a FAISS vector index for ultra-fast similarity search
- Returns phonetically similar words in milliseconds
- Serves results via a Flask web interface

## 🛠️ Technologies Used

- Python
- CMU Pronouncing Dictionary — Primary phonetic source
- G2P Neural Model — Fallback for out-of-vocabulary words
- Sentence Transformers (all-MiniLM-L6-v2) — Semantic Embeddings
- FAISS — Vector Similarity Search
- Flask — Web Interface
- Matplotlib — Visualizations

## 📁 Project Structure

| File | Description |
|------|-------------|
| app.py | Flask web application |
| phase1_test.py | Data preparation & CMU dictionary processing |
| phase2_embeddings.py | Generating sentence embeddings |
| phase3_search.py | FAISS search implementation |
| graphs.py | Visualization & analysis |
| savediagram.py | Diagram generation |

## ⚙️ How It Works

```
Input Word
    ↓
CMU Pronouncing Dictionary
    ↓ (if word not found)
G2P Neural Model
    ↓
Phonetic Representation
    ↓
Sentence Transformer Embeddings
    ↓
FAISS Vector Search
    ↓
Similar Words Output
```

## 👩‍💻 Author

**Maryam Fatima**  
Computer Engineering Student @ UET Taxila  
Python | Machine Learning | NLP | Web Scraping | Data Analysis
