# Final summary: FinDocGPT (AkashX.ai hackathon challenge)

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the code, the challenge PDF, and the commit history in this repo.

## 1. Summary

- **Challenge:** "AkashX.ai: FinDocGPT", a hackathon track. Build an AI tool that reads financial reports, predicts trends, and gives buy or sell advice. The brief is in this repo.
- **What I built:** A set of notebooks with 4 AI parts (question answering, sentiment, search, anomaly detection) and a Streamlit web app with 3 stages.
- **Data:** FinanceBench (questions and answers about the financial reports of 40+ companies).
- **Time:** About 24 hours (from my hackathon report, not in this repo).
- **Honest status:** The notebooks use the real AI models. The web app does not call them yet (see section 7).

## 2. Final algorithm and model

| Part | Model or method |
|---|---|
| Question answering | `deepset/roberta-base-squad2`. A RoBERTa model trained on the SQuAD 2.0 question set. It finds the answer span inside a text passage. I did not fine-tune it on finance data. |
| Search (retrieval) | `sentence-transformers/all-MiniLM-L6-v2` turns text chunks into number lists (embeddings). FAISS (`IndexFlatIP`) finds the closest chunks to the question. |
| Sentiment | `ProsusAI/finbert`. A BERT model trained on financial text. It gives positive, negative or neutral. |
| Anomaly detection | Isolation Forest (contamination 0.1) and a Z-score rule (values more than 3 standard deviations from the mean). |
| Buy / sell advice (app) | A rule-based score: 40% technical score (price vs 20-day and 50-day averages, volatility, Sharpe ratio), 30% sentiment, 30% Sharpe ratio. Score above 0.8 = strong buy, above 0.65 = buy, above 0.45 = hold. |

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | A question in plain English, a company name, financial report text (FinanceBench), and stock prices from Yahoo Finance. |
| **Output** | An answer with a confidence score, a sentiment label, a list of unusual values, price charts, and a buy / hold / sell label. |

## 4. Libraries and frameworks

- Python, PyTorch, Hugging Face Transformers, Sentence Transformers
- FAISS (fast vector search)
- scikit-learn (Isolation Forest), SciPy (Z-score)
- NLTK (sentence splitting for chunks), PyMuPDF and PyPDF2 (PDF text)
- Streamlit and Plotly (web app and charts), Flask (API in a notebook)
- yfinance (stock prices), pandas, NumPy

## 5. Pipeline

1. Read the FinanceBench files (`data/*.jsonl`) and the report PDFs.
2. Split each document into chunks of up to 512 tokens with overlap. The models accept only 512 tokens at a time.
3. Make an embedding for each chunk and store it in a FAISS index.
4. For a question, find the top chunks with FAISS.
5. Join the top chunks into 1 passage. RoBERTa finds the answer span in it and gives a confidence.
6. Run FinBERT on the text for sentiment. Run Isolation Forest and Z-score on the financial numbers.
7. Show the results in the Streamlit app.

There is no model training. All models are pre-trained.

## 6. What I tried

| What I tried | Result | What it taught me |
|---|---|---|
| 4 separate notebooks, 1 for each AI part | Each part runs alone | Small parts are easy to test. |
| Shared wrapper classes for all models | One way to call every model | Different model formats are easier to join. |
| Flask API for the system | `/initialize` and `/ask` endpoints | A web app can call the models through an API. |
| Streamlit app with 3 stages (Q&A, forecast, strategy) | The app runs | The demo was ready, but the model connection was not. |
| Accuracy on the FinanceBench answers | Not measured | No score exists for the question answering. |

## 7. Problems and fixes

| Problem | Fix |
|---|---|
| BERT-type models read only 512 tokens. Reports have hundreds of pages. | Cut the reports into overlapping chunks. Search first, then answer. |
| Each model had its own input and output format. | Wrap each model in 1 class with the same methods. |
| Speed vs accuracy. | Use FAISS for fast search and cache the loaded models. |
| **The Streamlit app does not call the AI models.** Its Q&A gives fixed sample answers (Apple 2023 numbers for every company) with a random confidence. Its sentiment counts keywords. Its forecast is a simple formula. | **Not fixed yet.** Connect the app to the notebook classes. |
| `CODE/market_data_integration.py` is empty. | Not fixed yet. |

## 8. My own contribution

All commits in this repo are mine. My hackathon report says "we". The team members and the split of work are not recorded in the repo.

## 9. Impact and results

| Result | Value | Source |
|---|---|---|
| Hackathon name and rank | Not recorded in the repo | - |
| Question-answer accuracy | Not measured | - |
| Working parts | 4 AI notebooks, 1 Streamlit app, 1 Flask API notebook | This repo |

## 10. Lessons learned

- Measure the answer accuracy on the ground-truth questions. Without a score, I cannot prove quality.
- Connect the real models to the demo before I add more screens.
- Do not show a confidence number that does not come from a model.
- Search first, then read. It solves the 512-token limit.
