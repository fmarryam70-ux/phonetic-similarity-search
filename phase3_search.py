from sentence_transformers import SentenceTransformer
from nltk.corpus import cmudict
import numpy as np
import faiss
import pickle
import phonetics

# Load saved data
print("Loading index and words...")
index = faiss.read_index("phonetic_index.faiss")
with open("words_list.pkl", "rb") as f:
    valid_words = pickle.load(f)

cmu = cmudict.dict()
model = SentenceTransformer('all-MiniLM-L6-v2')

def search_similar(query_word, top_k=10):
    query_word = query_word.lower()
    
    # CMU dict mein hai to uski phones lo
    if query_word in cmu:
        phones = cmu[query_word][0]
    else:
        # Nahi hai to Metaphone use karo
        phones = list(phonetics.metaphone(query_word))
    
    phone_str = " ".join(phones)
    
    # Embedding banao
    query_embed = model.encode([phone_str]).astype('float32')
    
    # FAISS search
    distances, indices = index.search(query_embed, top_k)
    
    print(f"\nQuery: '{query_word}'")
    print(f"Phonetic: {phone_str}")
    print(f"\nTop {top_k} similar words:")
    print("-" * 30)
    for i, (idx, dist) in enumerate(zip(indices[0], distances[0])):
        print(f"{i+1}. {valid_words[idx]:<20} (distance: {dist:.4f})")

# Test karo
search_similar("smith")
search_similar("catherine")
search_similar("ahmad")
search_similar("steven")