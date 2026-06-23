import nltk
from nltk.corpus import cmudict
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import pickle

print("Loading CMU Dictionary...")
cmu = cmudict.dict()

# Sirf pehle 5000 words lo (test ke liye, baad mein sab load karenge)
words = list(cmu.keys())

# Har word ki phone string banao
print("Creating phonetic strings...")
phone_strings = []
valid_words = []

for word in words:
    phones = cmu[word][0]  # pehla pronunciation lo
    phone_str = " ".join(phones)
    phone_strings.append(phone_str)
    valid_words.append(word)

# Embeddings banao
print("Generating embeddings (thoda time lagega)...")
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(phone_strings, show_progress_bar=True)

# FAISS index banao
print("Building FAISS index...")
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings).astype('float32'))

# Save karo
faiss.write_index(index, "phonetic_index.faiss")
with open("words_list.pkl", "wb") as f:
    pickle.dump(valid_words, f)
with open("phone_strings.pkl", "wb") as f:
    pickle.dump(phone_strings, f)

print(f"Done! {len(valid_words)} words indexed.")