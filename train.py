"""Trains and compares Logistic Regression and SVM. Run: python train.py"""
import itertools, pathlib, joblib, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from nlp import preprocess

ROOT = pathlib.Path(__file__).parent

LEGIT = ["Hi, are we still meeting at {} today?", "Your order has been delivered. Thank you for shopping.",
 "Class is moved to {}, please be on time.", "Can you send me the notes before {}?",
 "Your OTP is 4821. Never share it with anyone.", "Mom says dinner is ready at {}.",
 "Your appointment is confirmed for {}.", "Happy birthday! Have a lovely day.",
 "The assignment deadline is {}. Let me know if you need help.", "I will call you after the lecture."]
PHISH = ["Your bank account will be blocked {}! Verify your account now by sharing your password: http://secure-bank.xyz",
 "Security alert: unusual login. Confirm your password {} at http://login-check.top",
 "Your parcel is on hold. Pay the fee {} at http://courier-pay.click",
 "Your card is suspended. Reply with your OTP and PIN {}.",
 "Tax department: verify your identity {} or face legal action http://gov-refund.xyz",
 "Your email storage is full. Sign in {} to avoid account closure http://mail-fix.top"]
SCAM = ["Congratulations! You won a cash prize of Rs 500,000. Claim {} by calling 03001234567",
 "You are selected for a free iPhone. Send the registration fee {}.",
 "Earn Rs 5000 daily from home. Limited seats, join {} on WhatsApp.",
 "Dear winner, your lottery number won. Send processing charges {} to receive money.",
 "Get an instant loan with no documents. Pay advance fee {}.",
 "Double your investment in 3 days. Guaranteed profit, deposit {}."]
SLOTS = ["today", "tomorrow", "immediately", "now", "within 24 hours"]

def build():
    """Small demo dataset written for this project (kept in memory)."""
    rows = {(t.format(s), label) for label, group in
            (("Legitimate", LEGIT), ("Phishing", PHISH), ("Scam", SCAM))
            for t, s in itertools.product(group, SLOTS)}
    return pd.DataFrame(sorted(rows), columns=["text", "label"])

def load():
    df = build()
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
