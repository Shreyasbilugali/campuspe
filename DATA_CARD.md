# Dataset and Data Preparation

## Source

The initial dataset is reproducibly generated synthetic data because CampusPe
did not provide a training dataset. It is intended for pipeline validation,
not as evidence of real hiring outcomes.

## Labels and generation

Each example receives a randomly sampled suitability class. Resume wording,
skills, and years of experience are then generated conditionally on that
class. This creates a learnable signal by design; it does not provide
independent ground truth about candidate suitability. The reported scores
therefore measure how well models recover patterns in this synthetic
generator, not how well they assess real candidates.

For a real dataset, labels should be established independently through a
documented review process. Feature construction must not simply encode the
labeling rule.

## Quality and Bias

- Synthetic resumes and descriptions repeat templates and role names; eight
  duplicate resume/job pairs are present in the current generated file.
- Each of the 12 roles has 40 examples. The current label counts are 175
  Suitable, 144 Partially Suitable, and 161 Unsuitable.
- Missing experience is kept unknown rather than inferred as a mismatch.
- The data may encode Western-style degree and role assumptions.
- Protected attributes are not included.
- Future real data must be documented, de-duplicated, audited for bias, and
  approved for appropriate use.
