# InsightLens NLP

An offline English document intelligence demo built with Python and Streamlit. Classifies text into Business, Health, Sports and Technology, extracts a short summary, lists keywords and highlights potential named entities.

## Run on Windows (PowerShell)

Open the extracted folder in VS Code, then run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

If PowerShell blocks activation, use these commands from the project folder without activation:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Internet is needed to install dependencies, but not to run the app after installation. Python 3.11 or 3.12 is recommended. If `py` is unavailable, install Python or use `python -m venv .venv`.

## Features
- Paste English text or upload a UTF-8 TXT file.
- TF-IDF word and bigram features with logistic regression.
- Extractive sentence ranking, keyword frequencies, and capitalization-based potential entity extraction.
- Topic probabilities, preprocessing preview, downloadable JSON analysis.
- Held-out accuracy, precision, recall, F1 and confusion matrix.
- Dataset browser and CSV download.

## Data and evaluation
`data/articles.csv` contains 64 original illustrative news-style sentences, 16 per category. They are curated examples, not scraped real-world articles. For a stronger submission, replace or expand with a licensed real-world labeled corpus, document its source and license, and retrain. Do not claim these samples are real news. The fixed stratified split uses 48 training and 16 test examples (seed 42). `models/evaluation.json` records the actual results from training. The small test set makes results unstable; the demo is not a production-grade classifier. Probability estimates are not calibrated. The summary is extractive, not generative. Entity detection is a simple heuristic, not trained NER, and may miss or misidentify names.

## Architecture
Input text → cleaning → TF-IDF → logistic regression → topic probabilities. In parallel, cleaned text → sentence ranking and keyword counts; original text → capitalization heuristic. Training data → stratified split → model + evaluation JSON → Streamlit dashboard.

## Files
- `app.py`: Streamlit dashboard
- `nlp_core.py`: preprocessing, summarization, keywords, entity heuristic
- `train.py`: training and evaluation
- `data/articles.csv`: labeled sample data
- `models/`: trained model and evaluation results
- `tests/test_core.py`: unit tests

## Retrain and test
```powershell
python train.py
python -m unittest discover -s tests
```

Only load trusted joblib model files. Retrain after changing the dataset. The app trains automatically if model artifacts are absent.

## Demo and submission
Run the app, analyze a sample, then capture screenshots of the analysis, evaluation and dataset tabs. Add your own screenshots to a `screenshots` folder and link them here before publishing. Upload the project to a new GitHub repository; do not upload `.venv` or secrets. The included model and evaluation were generated using the included training script.
