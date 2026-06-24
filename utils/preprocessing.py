import re
import nltk
from nltk.stem import PorterStemmer

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

stemmer = PorterStemmer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def stem_text(text):
    words = text.split()
    words = [stemmer.stem(w) for w in words if len(w) > 2]
    return " ".join(words)

def preprocess(text):
    cleaned = clean_text(text)
    stemmed = stem_text(cleaned)
    return stemmed
