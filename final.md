# Final summary: FinDocGPT (AkashX.ai hackathon challenge)

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the code, the challenge PDF, and the commit history in this repo.

## 1. Summary

- **Challenge:** "AkashX.ai: FinDocGPT", a hackathon track. Build an AI tool that reads financial reports, predicts trends, and gives buy or sell advice. The brief is in this repo.
- **What I built:** 4 notebooks with 4 AI parts (question answering, sentiment, search, unusual-value detection), a Flask API, and a Streamlit web app with 3 stages. The work took about 24 hours.
- **Data:** FinanceBench: questions and true answers about the financial reports of 40+ companies.
- **Honest status:** The notebooks use the real AI models. The web app does not call them yet (see section 8).

## Words used in this file

| Word | Meaning |
|---|---|
| **Question answering (QA)** | A model reads a text passage and marks the words that answer a question. |
| **Chunk** | A short piece of a long report (up to 512 tokens, about 400 words). |
| **Embedding** | A list of numbers that stands for the meaning of a text. Similar texts get similar lists. |
| **FAISS** | A library that quickly finds the chunks with the closest embeddings to a question. |
| **Sentiment** | Whether a text sounds positive, negative, or neutral. |
| **Anomaly** | An unusual value, for example a sudden jump in a financial number. |
| **Sharpe ratio** | The return of a stock divided by its risk. Higher is better. |
| **Pre-trained** | A public model that already learned from other data. I did not train it again. |

## 2. Final algorithm and model

| Part | Model or method |
|---|---|
| Question answering | `deepset/roberta-base-squad2`: a RoBERTa model trained on the SQuAD 2.0 question set. Not trained again on finance data. |
| Search | `sentence-transformers/all-MiniLM-L6-v2` makes the embeddings. FAISS (`IndexFlatIP`) finds the closest chunks. |
| Sentiment | `ProsusAI/finbert`: a BERT model trained on financial text. |
| Unusual values | Isolation Forest (it marks the 10% most isolated points) and a Z-score rule (values more than 3 standard deviations from the mean). |
| Buy / sell advice (app) | A rule-based score (see the example in section 3). |

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | A question in plain English, a company name, report text (FinanceBench), and stock prices from Yahoo Finance. |
| **Output** | An answer with a confidence score, a sentiment label, a list of unusual values, price charts, and a buy / hold / sell label. |

**Example 1: a question (real data, from `data/financebench_open_source.jsonl`)**

- **Input:** "What is the FY2018 capital expenditure amount (in USD millions) for 3M?", company "3M", `top_k = 5`.
- **Inside:** FAISS finds the 5 closest chunks from the 3M 2018 report. The chunks are joined into 1 passage. RoBERTa marks the answer words in it.
- **Output format:** `{"answer": "...", "confidence": 0 to 1}`. The true answer in the data is "$1577.00".

**Example 2: how the app picks buy, hold, or sell (made-up numbers)**

The app calculates 1 score and compares it with fixed limits:

`score = (0.4 x technical + 0.3 x sentiment + 0.3 x Sharpe part) x risk factor`, with the risk factor 0.7, 1.0, or 1.3 for a "Conservative", a "Moderate", or an "Aggressive" investor.

- technical = 0.85 (start at 0.5; +0.2 because the price is above its 20-day average; +0.15 because the 20-day average is above the 50-day average)
- sentiment = 0.6 (a sentiment value of +0.2, moved to a 0-to-1 scale)
- Sharpe part = 0.3 (a Sharpe ratio of 1.0, divided by 2, and capped at 0.3)
- risk factor = 1.0 ("Moderate" investor)

Score = 0.34 + 0.18 + 0.09 = 0.61. The limits are: above 0.8 = strong buy, above 0.65 = buy, above 0.45 = hold, else sell. So the app says **hold**.

## 4. Libraries and frameworks

- Python, PyTorch, Hugging Face Transformers, Sentence Transformers
- FAISS (fast vector search), scikit-learn (Isolation Forest), SciPy (Z-score)
- NLTK (sentence splitting), PyMuPDF and PyPDF2 (PDF text)
- Streamlit and Plotly (web app and charts), Flask (API)
- yfinance (stock prices), pandas, NumPy

## 5. Pipeline

1. Read the FinanceBench files (`data/*.jsonl`) and the report PDFs.
2. Split each document into overlapping chunks of up to 512 tokens. The models accept only 512 tokens at a time.
3. Make an embedding for each chunk and store it in a FAISS index.
4. For a question, find the top 5 chunks with FAISS.
5. Join the chunks into 1 passage. RoBERTa finds the answer and gives a confidence.
6. Run FinBERT on the text for sentiment. Run Isolation Forest and the Z-score rule on the numbers.
7. Show the results in the Streamlit app.

There is no model training. All models are pre-trained.

## 6. How I checked the system

- **Data split:** None, because nothing is trained. FinanceBench gives true answers, so it can serve as a test set.
- **Answer check:** `CODE/test_api.ipynb` sends the first 10 FinanceBench questions to the API. It counts an answer as correct if the true answer text is inside the model answer, or the other way round. The result of this run is not saved, so the answer accuracy is unknown.
- **Weak points of that check:** 10 questions are very few. A text match misses correct answers in another format (for example "1,577" vs "$1577.00").
- **Error analysis (from the code):**
  - The app gives every company the same Apple 2023 sample answer, with a random confidence from 0.85 to 0.95.
  - The app's buy rule cannot say "buy" for a "Conservative" investor. Its score is at most about 0.83 x 0.7 = 0.58, which is below the 0.65 limit.

## 7. What I tried

| What I tried | What it is | Result | What I learned |
|---|---|---|---|
| 4 separate notebooks | 1 notebook for each AI part | Each part runs alone | Small parts are easy to test. |
| Shared wrapper classes | 1 class with the same methods for each model | 1 way to call every model | Different model formats are easier to join. |
| Flask API | `/initialize` and `/ask` endpoints | The API answers questions | A web app can call the models through an API. |
| Streamlit app | 3 stages: Q&A, forecast, strategy | The app runs | The demo was ready, but the model connection was not. |

## 8. Problems and fixes

| Problem | Fix |
|---|---|
| BERT-type models read only 512 tokens. Reports have hundreds of pages. | Cut the reports into overlapping chunks. Search first, then answer. |
| Each model had its own input and output format. | Wrap each model in 1 class with the same methods. |
| Speed vs accuracy. | Use FAISS for fast search and keep the loaded models in memory. |
| **The Streamlit app does not call the AI models.** Its Q&A gives fixed sample answers with a random confidence. Its sentiment counts keywords. Its forecast is a simple formula. | **Not fixed yet.** Connect the app to the notebook classes. |
| `CODE/market_data_integration.py` is empty. | Not fixed yet. |

## 9. How to repeat the result

| Item | What the repo has |
|---|---|
| Random seed | 42 for Isolation Forest. The app's confidence uses random numbers with no seed. |
| Library versions | `requirements.txt` gives only lowest versions (for example `transformers>=4.30.0`), so a new install can get newer versions. |
| Data | The FinanceBench question files are in [data/](data/). The report PDFs are not in the repo. |
| Tests | No unit tests. `CODE/test_api.ipynb` is a manual check of the API. |
| How to run | `pip install -r requirements.txt`, then `streamlit run enhanced_streamlit_app.py` in the `CODE` folder. The notebooks use folder paths on my Mac, so change them first. |

## 10. Impact and results

| Result | Value | Source |
|---|---|---|
| Working parts | 4 AI notebooks, 1 Streamlit app, 1 Flask API notebook | This repo |
| Answer accuracy | Not measured (the check script exists, but no result is saved) | `CODE/test_api.ipynb` |

## 11. Lessons learned

- Measure the answer accuracy on the true answers, and save the result. Without a score, I cannot prove quality.
- Connect the real models to the demo before I add more screens.
- Do not show a confidence number that does not come from a model.
- Test each decision rule at its limits (for example, can each investor type get each label?).
- Search first, then read. It solves the 512-token limit.
