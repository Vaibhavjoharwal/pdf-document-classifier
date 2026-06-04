import os
import pdfplumber
import pandas as pd
import joblib

INPUT_FOLDER = "incoming_pdfs"

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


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


results = []

for file in os.listdir(INPUT_FOLDER):

    if not file.lower().endswith(".pdf"):
        continue

    pdf_path = os.path.join(
        INPUT_FOLDER,
        file
    )

    text = extract_text(pdf_path)

    if not text.strip():

        results.append({
            "filename": file,
            "category": "Unknown",
            "confidence": 0
        })

        continue

    X = vectorizer.transform([text])

    prediction = model.predict(X)[0]

    confidence = round(
        max(model.predict_proba(X)[0]) * 100,
        2
    )

    results.append({
        "filename": file,
        "category": prediction,
        "confidence": confidence
    })

df = pd.DataFrame(results)

df.to_csv(
    "classification_results.csv",
    index=False
)

print(df)