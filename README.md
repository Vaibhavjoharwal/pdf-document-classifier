# PDF Document Classification System using NLP and Machine Learning

## Overview

This project automatically classifies PDF documents into predefined categories using Natural Language Processing (NLP) and Machine Learning techniques. The system extracts text from PDF files, converts the text into numerical features using TF-IDF vectorization, and predicts the document category using a Logistic Regression model.

## Features

* Automated PDF text extraction using pdfplumber
* NLP-based text preprocessing and feature extraction
* TF-IDF Vectorization
* Logistic Regression Classification
* Confidence Score Prediction
* CSV Output Generation
* Support for Multiple Document Categories
* Reusable Trained Model using Joblib

## Technologies Used

* Python
* pdfplumber
* scikit-learn
* pandas
* joblib

## Project Structure

train_data/

incoming_pdfs/

train_model.py

classify.py

model.pkl

vectorizer.pkl

classification_results.csv

## Workflow

PDF Documents

↓

Text Extraction

↓

TF-IDF Vectorization

↓

Logistic Regression Model

↓

Category Prediction

↓

Confidence Score

## Installation

pip install pdfplumber pandas scikit-learn joblib

## Model Training

python train_model.py

## Prediction

python classify.py

## Output

The system generates a CSV file containing:

* File Name
* Predicted Category
* Confidence Score

## Supported Categories

* Invoice
* Resume
* Bank Statement
* Medical Report

## Future Improvements

* OCR support for scanned PDFs
* Advanced NLP preprocessing
* Web-based interface using Streamlit
* Deep Learning-based document classification
