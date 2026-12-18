"""Trains and compares Logistic Regression and SVM. Run: python train.py"""
import pathlib, joblib, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from nlp import preprocess
from data.make_sample import build

ROOT = pathlib.Path(__file__).parent

def load():
    df = pd.read_csv(build())
    uci = ROOT / "data" / "SMSSpamCollection"      # optional UCI dataset
    if uci.exists():
        extra = pd.read_csv(uci, sep="\t", names=["label", "text"], quoting=3)
        extra["label"] = extra.label.map({"ham": "Legitimate", "spam": "Scam"})
        df = pd.concat([df, extra])
    return df.dropna().drop_duplicates("text")

def train():
    df = load()
    clean = df.text.map(preprocess)
    xtr, xte, ytr, yte = train_test_split(clean, df.label, test_size=.25, stratify=df.label, random_state=42)
    results, pipes = {}, {}
    for name, clf in {"Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
                      "SVM": CalibratedClassifierCV(LinearSVC(class_weight="balanced"))}.items():
        pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 3))), ("clf", clf)]).fit(xtr, ytr)
        pred = pipe.predict(xte)
        p, r, f, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
        results[name] = dict(Accuracy=accuracy_score(yte, pred), Precision=p, Recall=r, F1=f,
                             matrix=confusion_matrix(yte, pred, labels=pipe.classes_).tolist())
        pipes[name] = pipe
    best = max(results, key=lambda n: results[n]["Recall"])
    scams = df[df.label != "Legitimate"].text.tolist()
    model = dict(pipeline=pipes[best], best=best, results=results, labels=list(pipes[best].classes_),
                 scams=scams, size=len(df),
                 scam_matrix=pipes[best].named_steps["tfidf"].transform([preprocess(s) for s in scams]))
    try:                                            # optional Word2Vec
        from gensim.models import Word2Vec
        model["w2v"] = Word2Vec([c.split() for c in clean], vector_size=50, min_count=2, seed=42).wv
    except ImportError:
        pass
    joblib.dump(model, ROOT / "model.joblib")
    return model

if __name__ == "__main__":
    m = train()
    for name, r in m["results"].items():
        print(name, {k: round(v, 3) for k, v in r.items() if k != "matrix"})
    print("Selected:", m["best"])
