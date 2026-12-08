# Evaluation questions

## How would I check a reported 98% accuracy?

I would first check how the test examples were separated from training. Near
duplicates, shared job descriptions, or examples from the same role in both
sets can make a score look better than it is. I would then look at per-class
precision and recall, macro-F1, the confusion matrix, ROC-AUC, calibration,
class support, and confidence intervals. The current GroupKFold-by-role
evaluation is a useful safeguard, but its results are still based on
synthetic data and do not establish real-world reliability.

## How would I investigate wrong predictions?

For each error, I would review the resume and job description, check what the
parser extracted, and compare those features with the model's predicted
probabilities. I would group errors by role, input length, and requirement
state to see whether a specific kind of profile is failing. The current
public-resume check is only a smoke test; it is not a labeled error-analysis
set. A proper report still needs at least five independently labeled
challenging examples.

## What can improve performance without collecting more data?

I would start with data and evaluation quality: remove template shortcuts,
inspect label ambiguity, and tune the models inside the existing group-aware
validation. Other options include better requirement parsing, a carefully
evaluated local embedding model, and probability calibration. Any synthetic
examples should be used as stress tests, not presented as new real-world
evidence.

## How should the system handle new skills or roles?

The current model can process unfamiliar text through its TF-IDF vocabulary,
but a new term may contribute little if it was never seen during training.
Known-skill extraction has the same limitation. Missing evidence should stay
UNKNOWN; it should not be converted into a confirmed mismatch. This behavior
needs broader testing before claiming reliable support for unseen roles.

## How would I monitor a deployed model?

I would track input length and language, prediction confidence, unknown
requirement rates, and changes in role and feature distributions. A sample of
cases should be reviewed by people, with outcomes compared against model
predictions over time. The current prototype does not implement deployment
monitoring.

## What are the main limitations?

The largest limitations are synthetic training data, narrow lexical skill
coverage, and basic PDF/text parsing. Real, appropriately licensed and
independently labeled examples are needed to measure performance. Broader
skill coverage and improved document parsing should then be evaluated against
that data, including bias and subgroup performance.
