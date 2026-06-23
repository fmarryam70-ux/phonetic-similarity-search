import nltk
from nltk.corpus import cmudict
import phonetics

# CMU Dictionary load karo
cmu = cmudict.dict()

# Test words
test_words = ["smith", "catherine", "ahmad", "python"]

for word in test_words:
    phones = cmu.get(word, ["NOT FOUND"])
    soundex = phonetics.soundex(word)
    meta = phonetics.metaphone(word)
    print(f"Word: {word}")
    print(f"  ARPAbet : {phones}")
    print(f"  Soundex : {soundex}")
    print(f"  Metaphone: {meta}")
    print()