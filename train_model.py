import os
import pdfplumber
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

TRAIN_FOLDER = "train_data"

texts = []
labels = []

def extract_text(pdf_path):
    text = ""

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + " "

    except:
        pass

    return text


for category in os.listdir(TRAIN_FOLDER):

    category_path = os.path.join(
        TRAIN_FOLDER,
        category
    )

    if not os.path.isdir(category_path):
        continue

    for file in os.listdir(category_path):

        if file.lower().endswith(".pdf"):

            pdf_path = os.path.join(
                category_path,
                file
            )

            text = extract_text(pdf_path)

            if text.strip():
                texts.append(text)
                labels.append(category)

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X = vectorizer.fit_transform(texts)

model = LogisticRegression(
    max_iter=1000
)

model.fit(X, labels)

joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model trained successfully")