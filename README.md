# ScamShield AI

## Run in VS Code
1. Unzip, then **File > Open Folder** and pick `ScamShield`. Install the Python extension.
2. Open **Terminal > New Terminal**.
3. `python -m venv .venv`
4. Windows: `.venv\Scripts\activate` (Mac/Linux: `source .venv/bin/activate`)
5. `pip install -r requirements.txt`
6. `python train.py`
7. `streamlit run app.py`

## Optional (spaCy NER/POS and Word2Vec)
    pip install -r requirements-extra.txt
    python -m spacy download en_core_web_sm
    python train.py

## Real dataset
Download "SMS Spam Collection" from the UCI repository, put the file `SMSSpamCollection` in `data/`, then run `python train.py`.

## Files
- `app.py` screens and design
- `nlp.py` preprocessing, phrase detection, entities, risk score
- `train.py` TF-IDF with n-grams, Logistic Regression vs SVM
- `data/make_sample.py` demo dataset

## Limits
English only. Phishing and Scam are separated by rules (link or private request). A high score is a warning, not proof. Transformers/BERT is not included.
