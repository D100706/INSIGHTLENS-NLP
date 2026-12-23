from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from nlp_core import clean_text

ROOT = Path(__file__).resolve().parent

def train():
    df = pd.read_csv(ROOT / 'data/articles.csv').dropna(subset=['text', 'category'])
    x = df.text.map(clean_text)
    y = df.category
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)
    model = Pipeline([('tfidf', TfidfVectorizer(ngram_range=(1, 2), stop_words='english', sublinear_tf=True)),
                      ('classifier', LogisticRegression(max_iter=1000, random_state=42))])
    model.fit(xtr, ytr)
    pred = model.predict(xte)
    labels = list(model.classes_)
    results = {'accuracy': float(accuracy_score(yte, pred)), 'labels': labels,
               'report': classification_report(yte, pred, labels=labels, output_dict=True, zero_division=0),
               'confusion_matrix': confusion_matrix(yte, pred, labels=labels).tolist(),
               'train_count': len(xtr), 'test_count': len(xte), 'random_state': 42}
    (ROOT / 'models').mkdir(exist_ok=True)
    joblib.dump(model, ROOT / 'models/model.joblib')
    (ROOT / 'models/evaluation.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))
    return results

if __name__ == '__main__':
    train()
