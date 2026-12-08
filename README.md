# Resume–Job Matcher

A small Streamlit prototype that compares resume text with a job description.
It returns a model prediction alongside skill matches and requirement
assessments. It is an experiment, not a hiring decision tool.

## Run locally

Use Python 3.11 in a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python retrain.py
streamlit run app.py
```

`retrain.py` creates the synthetic training data, evaluates the candidate
pipelines, and saves the selected model under `models/`. The app needs that
model artifact to make predictions.

## Use

Choose a PDF resume or paste resume text, enter the job description, and select
**Assess match**. Text-based PDFs are supported; scanned documents without an
embedded text layer are not.

The Python entry point is `src.predict.predict(resume, job_description)`.
It returns a JSON-serializable dictionary with a score, suitability class,
matched skills, requirement states, assessments, explanation, and confidence.

## How to read the result

The 0–100 score is the model's confidence in its selected class, scaled to a
percentage. It is not a calibrated probability of being hired. A requirement
absent from the resume is reported as unknown, not as a confirmed mismatch.
Review the explanation and assessments rather than relying on the score alone.

## Data and evaluation

Training currently uses a reproducible synthetic dataset because no labeled
resume/job-description data was supplied. Results in
`experiments/latest_metrics.json` measure performance on that synthetic
corpus only and should not be interpreted as expected real-world accuracy.
Details and limitations are in [DATA_CARD.md](DATA_CARD.md).

## Assumptions and limitations

- The input text is expected to be English.
- Skill extraction uses a small vocabulary and can miss synonyms or unfamiliar
  skills.
- Experience and qualification assessments use simple text matching.
- PDF parsing requires selectable text.
- Synthetic data does not represent the diversity or complexity of real
  recruitment data; the model has not been validated for hiring decisions.

## AI usage

AI-assisted tools were used during development. The prediction itself runs
locally and does not call an external LLM or paid API. See
[AI_USAGE.md](AI_USAGE.md) for the disclosure.
