from flask import Flask, render_template, request, jsonify
from sentence_transformers import SentenceTransformer
from nltk.corpus import cmudict
import numpy as np
import faiss
import pickle
import phonetics
import webbrowser
from g2p_en import G2p

app = Flask(__name__)

print("Loading model and index...")
index = faiss.read_index("phonetic_index.faiss")
with open("words_list.pkl", "rb") as f:
    valid_words = pickle.load(f)

cmu = cmudict.dict()
g2p = G2p()
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Ready!")

def get_phones(word):
    # Pehle CMU check karo
    if word in cmu:
        return cmu[word][0], "CMU Dictionary"
    # Nahi mila to G2P use karo
    phones = g2p(word)
    phones = [p for p in phones if p != ' ']
    return phones, "G2P Model"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    data = request.get_json()
    query_word = data['word'].lower().strip()

    phones, source = get_phones(query_word)
    phone_str    = " ".join(phones)
    soundex_code = phonetics.soundex(query_word)
    meta_code    = phonetics.metaphone(query_word)

    query_embed = model.encode([phone_str]).astype('float32')
    distances, indices = index.search(query_embed, 10)

    results = []
    for idx, dist in zip(indices[0], distances[0]):
        results.append({
            "word": valid_words[idx],
            "distance": round(float(dist), 4)
        })

    return jsonify({
        "query":     query_word,
        "arpabet":   phone_str,
        "soundex":   soundex_code,
        "metaphone": meta_code,
        "source":    source,
        "results":   results
    })

if __name__ == '__main__':
    webbrowser.open('http://127.0.0.1:5000')
    app.run(debug=True)