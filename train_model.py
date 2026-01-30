# train_model.py
import pandas as pd
import numpy as np
import pickle
import re
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------- Config ----------
DATA_PATH = "data/train.csv"   # combine_data.py should produce this
MODEL_PATH = "project_file.pkl"
VECT_PATH = "vectorizer.pkl"
RANDOM_STATE = 42

# ---------- Text cleaning (use same function in app.py) ----------
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'\[.*?\]', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'<.*?>+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)      # keep words and spaces
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'\s+', ' ', text)         # collapse multiple spaces
    text = text.strip()
    return text

# ---------- Load dataset ----------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Please create {DATA_PATH} first (run combine_data.py).")

df = pd.read_csv(DATA_PATH)

# Try to combine columns if dataset has 'title' and 'text'
if 'title' in df.columns and 'text' in df.columns:
    df['content'] = df['title'].fillna('') + " " + df['text'].fillna('')
elif 'text' in df.columns:
    df['content'] = df['text'].fillna('')
elif 'content' in df.columns:
    df['content'] = df['content'].fillna('')
else:
    # fallback: combine all string columns
    text_cols = df.select_dtypes(include=['object']).columns.tolist()
    df['content'] = df[text_cols].fillna('').agg(' '.join, axis=1)

# Ensure label column exists
if 'label' not in df.columns:
    raise ValueError("data/train.csv must contain a 'label' column (0=fake, 1=real).")

# Clean text
df['content_clean'] = df['content'].apply(clean_text)

# Remove empty rows
df = df[df['content_clean'].str.strip() != ''].reset_index(drop=True)

X = df['content_clean']
y = df['label'].astype(int)

print(f"Dataset size: {len(df)}  (Fake: {sum(y==0)}  Real: {sum(y==1)})")

# ---------- Train / Test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# ---------- Vectorizer ----------
vectorizer = TfidfVectorizer(
    stop_words='english',
    ngram_range=(1,2),      # unigrams + bigrams
    max_df=0.85,
    min_df=5
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ---------- Model training with simple hyperparameter tuning ----------
lr = LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear')

# small grid for C (regularization) — fast but effective
param_grid = {'C': [0.01, 0.1, 1, 5]}

cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(lr, param_grid, cv=cv, scoring='accuracy', n_jobs=-1, verbose=1)
print("Training model (GridSearchCV)... This may take a minute.")
grid.fit(X_train_vec, y_train)

best_model = grid.best_estimator_
print("Best params:", grid.best_params_)

# ---------- Evaluation ----------
y_pred = best_model.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ---------- Save model & vectorizer ----------
with open(MODEL_PATH, "wb") as f:
    pickle.dump(best_model, f)
print(f"\nSaved model to {MODEL_PATH}")

with open(VECT_PATH, "wb") as f:
    pickle.dump(vectorizer, f)
print(f"Saved vectorizer to {VECT_PATH}")

print("\n✅ Training finished. Restart your Flask server (app.py) to use the new model.")
