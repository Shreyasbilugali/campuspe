# Initial data review

These observations describe the generated file at `data/raw/synthetic_pairs.csv`
with the default seed. They are checks of the data generator, not findings
about real candidates.

- There are 480 rows across 12 roles, with 40 examples for each role.
- The label counts are 175 Suitable, 144 Partially Suitable, and 161
  Unsuitable. The classes are close in size but not exactly balanced.
- Resume experience ranges from 0 to 10 years; the median is 5 years.
- Eight resume/job-description pairs are duplicates, despite having separate
  row IDs. They should be deduplicated before treating any evaluation as
  independent.
- The generator creates resume profiles conditionally on the assigned class.
  Models can learn those synthetic correlations, which explains why these
  scores should not be read as real-world performance.

The current `01_eda.ipynb` only loads and previews the CSV. It does not yet
produce the visualizations required for a complete exploratory analysis.
