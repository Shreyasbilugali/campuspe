# Public-input smoke test

This was a functional check of the prediction API, not a model benchmark.

## Input

The resume text was built from the public sample in the JSON Resume schema:

https://raw.githubusercontent.com/jsonresume/resume-schema/master/sample.resume.json

The three job descriptions were written for this test to cover different
roles. The Data Scientist wording was informed by the O*NET occupation page:

https://www.onetonline.org/link/summary/15-2051.00

The software-engineering and project-management descriptions were test
fixtures, not copied from LinkedIn or Naukri. No LinkedIn or Naukri listing
was accessed.

## Output

| Test role | Predicted class | Score | Confidence | Skills found in both texts |
|---|---|---:|---:|---|
| Data Scientist | Unsuitable | 88 | 88.1% | SQL |
| Software Engineer | Partially Suitable | 97 | 96.7% | Java, JavaScript, SQL |
| Project Manager | Unsuitable | 100 | 99.8% | None |

The score is the predicted class confidence scaled to 100. These values are
not accuracy measurements: the resume is a fictional example, the job
descriptions are test fixtures, and there is no independent ground-truth
label for any pair. In particular, high confidence should not be read as
evidence that the result is correct.
