from pathlib import Path
import json
import pandas as pd
import streamlit as st
import joblib
from nlp_core import clean_text, summarize, entities, keywords
from train import train

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='InsightLens NLP', page_icon='🔎', layout='wide')
st.title('🔎 InsightLens')
st.caption('NLP document intelligence • Classification, summarization & text insights')

@st.cache_resource
def load_model():
    if not (ROOT / 'models/model.joblib').exists() or not (ROOT / 'models/evaluation.json').exists():
        train()
    return joblib.load(ROOT / 'models/model.joblib')

model = load_model()
results = json.loads((ROOT / 'models/evaluation.json').read_text(encoding='utf-8'))
analysis, evaluation, data = st.tabs(['Document analysis', 'Model evaluation', 'Dataset'])
with analysis:
    st.subheader('Analyze a document')
    uploaded = st.file_uploader('Upload a UTF-8 TXT file (optional)', type=['txt'])
    sample = 'The company launched a cloud computing platform for developers. The software provides tools for machine learning. Engineers tested the system before release.'
    text = st.text_area('Enter English text', value=sample, height=180)
    if uploaded is not None:
        try:
            text = uploaded.getvalue().decode('utf-8-sig')
            st.caption('Using uploaded file: ' + uploaded.name)
        except UnicodeDecodeError:
            st.error('Please upload a UTF-8 encoded text file.')
            text = ''
    if st.button('Analyze document', type='primary'):
        if not text.strip():
            st.warning('Enter text or upload a file first.')
        else:
            cleaned = clean_text(text)
            if not cleaned:
                st.warning('No usable text remains after preprocessing.')
            else:
                probs = model.predict_proba([cleaned])[0]
                idx = int(probs.argmax())
                a, b, c = st.columns(3)
                a.metric('Predicted topic', model.classes_[idx])
                b.metric('Model probability', f'{probs[idx]:.1%}')
                c.metric('Word count', len(cleaned.split()))
                st.subheader('Topic probabilities')
                st.bar_chart(pd.DataFrame({'Probability': probs}, index=model.classes_))
                st.subheader('Extractive summary')
                st.write(summarize(cleaned))
                st.subheader('Keywords')
                kw = keywords(cleaned)
                st.write(', '.join(w for w, _ in kw) or 'No keywords found')
                st.subheader('Potential named entities')
                st.write(', '.join(entities(text)) or 'No capitalized multiword spans found')
                st.caption('Entity detection uses a capitalization heuristic, not a trained NER model. Probabilities are not calibrated confidence scores.')
                with st.expander('Preprocessed text'):
                    st.write(cleaned)
                report = {'topic': str(model.classes_[idx]), 'probability': float(probs[idx]), 'summary': summarize(cleaned), 'keywords': kw, 'potential_entities': entities(text)}
                st.download_button('Download analysis JSON', json.dumps(report, indent=2), 'analysis.json', 'application/json')
with evaluation:
    st.subheader('Held-out evaluation')
    a, b, c = st.columns(3)
    a.metric('Accuracy', f"{results['accuracy']:.1%}")
    b.metric('Macro F1', f"{results['report']['macro avg']['f1-score']:.3f}")
    c.metric('Test examples', results['test_count'])
    st.write('Stratified 75/25 split; small curated dataset, not a production benchmark.')
    labels = results['labels']
    st.write('Confusion matrix (rows = actual, columns = predicted)')
    st.dataframe(pd.DataFrame(results['confusion_matrix'], index=labels, columns=labels))
    st.write('Per-class metrics')
    st.dataframe(pd.DataFrame({k:v for k,v in results['report'].items() if isinstance(v, dict)}).T)
with data:
    st.subheader('Curated sample dataset')
    df = pd.read_csv(ROOT / 'data/articles.csv')
    st.write(f'{len(df)} labeled English samples across {df.category.nunique()} categories.')
    st.caption('Original illustrative sample sentences; not scraped news or a validated benchmark.')
    st.dataframe(df, use_container_width=True)
    st.download_button('Download dataset', df.to_csv(index=False), 'articles.csv', 'text/csv')
