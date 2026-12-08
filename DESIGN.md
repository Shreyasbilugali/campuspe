# Design notes

## Flow

1. `app.py` accepts pasted resume text or extracts text from an uploaded PDF.
2. `src.parsing` finds known skills and estimates requirement states.
3. `src.features` builds a combined-text TF-IDF representation and a small set
   of structured features. The transformer is fitted inside each model
   pipeline, using the training fold only.
4. `src.evaluate` compares a TF-IDF cosine baseline with logistic regression,
   random forest, and LightGBM using GroupKFold splits by role.
5. `src.predict` loads the saved model and returns the class prediction and
   related assessments.

The model determines the suitability class. Text-matching rules supply
additional skill, experience, and qualification details; they do not replace
the classifier's output.

## Data and deployment

`src.data_prep` generates the current synthetic dataset. It supports repeatable
pipeline tests, but its results should not be treated as estimates of
real-world hiring performance. The prototype is intended to run locally and
does not require a hosted inference service.
