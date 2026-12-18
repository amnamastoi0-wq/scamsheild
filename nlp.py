"""Preprocessing, rules, entities and risk scoring."""
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stemmer = PorterStemmer()
try:
    import spacy
    SPACY = spacy.load("en_core_web_sm")
except Exception:          # optional: the app still works without spaCy
    SPACY = None

URGENCY = r"immediately|urgent(ly)?|right now|now|today|within \d+ hours?|limited (time|seats)|expires?|last chance"
THREAT = r"blocked|suspended|legal action|account closure|arrest|penalty|terminated"
BAIT = r"congratulations|you (have )?won|cash prize|lottery|free \w+|guaranteed|claim|double your|instant loan"
ASK = r"password|otp|pin|cvv|card number|cnic|verify your \w+|registration fee|advance fee|processing charges"
LINK = r"https?://\S+|www\.\S+"

def preprocess(text):
    text = re.sub(LINK, " urllink ", text.lower())
    tokens = re.findall(r"[a-z]+", text)
    return " ".join(stemmer.stem(t) for t in tokens if t not in ENGLISH_STOP_WORDS)

def find(pattern, text):
    return [m for m in re.finditer(rf"\b({pattern})\b", text, re.I)]

def asks_secret(text):
    """Ignore warnings such as 'never share your OTP'."""
    return [m for m in find(ASK, text)
            if not re.search(r"(never|do not|don't)\s+(share|send)[^.!?]*$", text[:m.start()], re.I)
            and not re.match(r"[^.!?]*[.!?]\s*(never|do not|don't)\s+share\s+it\b", text[m.end():], re.I)]

def entities(text):
    found = [("URL", u) for u in re.findall(LINK, text)]
    found += [("Email", e) for e in re.findall(r"[\w.+-]+@[\w-]+\.\w+", text)]
    found += [("Phone", p) for p in re.findall(r"(?<!\d)(?:\+92|0)3\d{9}(?!\d)", text)]
    found += [("Money", m) for m in re.findall(r"(?:Rs\.?|PKR|\$)\s?\d[\d,]*", text, re.I)]
    if SPACY:
        found += [(e.label_, e.text) for e in SPACY(text).ents if e.label_ in {"ORG", "PERSON", "GPE", "DATE"}]
    return found

def pos_tags(text):
    return [(t.text, t.pos_, t.lemma_) for t in SPACY(text) if not t.is_punct] if SPACY else []

def analyze(text, model):
    pipe = model["pipeline"]
    probs = dict(zip(pipe.classes_, pipe.predict_proba([preprocess(text)])[0]))
    spam_p = 1 - probs.get("Legitimate", 0)
    urgency, threat, bait = find(URGENCY, text), find(THREAT, text), find(BAIT, text)
    secret, links = asks_secret(text), find(LINK, text)
    vec = pipe.named_steps["tfidf"].transform([preprocess(text)])
    sims = (model["scam_matrix"] @ vec.T).toarray().ravel()
    best = int(sims.argmax())
    parts = {
        "Model prediction": round(40 * spam_p),
        "Suspicious phrases": min(20, 7 * len(bait + threat + links)),
        "Urgency or threat": min(15, 8 * len(urgency + threat)),
        "Sensitive request": 15 if secret else 0,
        "Similar known scam": round(10 * float(sims[best])),
    }
    score = min(100, sum(parts.values()))
    level = "Low" if score <= 30 else "Medium" if score <= 60 else "High"
    if score <= 30:
        label = "Legitimate"
    else:
        label = "Phishing" if (secret or links) else "Scam"
    reasons = []
    if secret: reasons.append("It asks for private details or an upfront payment.")
    if links: reasons.append("It contains a link that you should not trust without checking.")
    if threat: reasons.append("It uses a threat to scare you.")
    if urgency: reasons.append("It pushes you to act fast.")
    if bait: reasons.append("It offers a prize or reward to attract you.")
    if spam_p > .5: reasons.append("Its wording is close to scam messages the model learned from.")
    spans = [(m.start(), m.end()) for m in urgency + threat + bait + secret + links]
    return dict(label=label, score=score, level=level, parts=parts, reasons=reasons, spans=spans,
                urgency="High" if len(urgency + threat) > 1 else "Medium" if urgency or threat else "Low",
                similar=model["scams"][best], similarity=float(sims[best]), entities=entities(text))
