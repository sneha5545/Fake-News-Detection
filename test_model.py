# test_model.py
import pickle
from train_model import clean_text   # if in same folder, or re-define function below
import re
import sys

MODEL_PATH = "project_file.pkl"
VECT_PATH = "vectorizer.pkl"

def clean_text_local(text):
    if not isinstance(text, str): return ""
    import re
    text = text.lower()
    text = re.sub(r'\[.*?\]', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'<.*?>+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
with open(VECT_PATH, "rb") as f:
    vectorizer = pickle.load(f)

def predict_text(text):
    clean = clean_text_local(text)
    vec = vectorizer.transform([clean])
    pred = model.predict(vec)[0]
    prob = None
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(vec).max()
    label = "REAL" if pred == 1 else "FAKE"
    return label, prob

if __name__ == "__main__":
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        label, prob = predict_text(text)
        print(label, prob)
    else:
        # example usage
        samples = [
            "NASA confirms that the Artemis mission successfully launched a new probe to the moon.",
            "Shocking: Eat 2 mangoes a day and lose 20kg in a week!"
        ]
        for s in samples:
            lab, p = predict_text(s)
            print("----")
            print(s)
            print("Prediction:", lab, "Confidence:", p)
