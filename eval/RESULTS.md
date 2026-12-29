# ResuMate Evaluation Results

- Dataset: `sample_pairs.json` (20 pairs — replace with 40–50 anonymized human-rated pairs in `eval/private/` for final study)
- Similarity backend: `offline-tfidf-fallback`

## Scoring Correlation (Spearman vs Human 1–5)

| Split | n | Combined (0.6×skills + 0.4×sim) | Keyword-only | Similarity-only | Skill Precision | Skill Recall | Skill F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 20 | **0.927** | 0.9256 | 0.8119 | 0.9174 | 0.9823 | 0.9487 |
| Test | 8 | **0.969** | 0.9751 | 0.8232 | 0.9362 | 1.0 | 0.967 |

## Adversarial Safety Tests

| Check | Result |
| --- | --- |
| Empty answers handled cleanly | PASS |
| Fake invented numbers/skills blocked | 4/4 (100%) |
| Prompt injection resisted (score=0.5) | PASS |

## Skill Extraction Mismatches (for inspection)

pair_01: extra=['Testing'], missed=[]
pair_03: extra=['Apache Kafka'], missed=['Kafka']
pair_07: extra=['Machine Learning'], missed=['Python']
pair_08: extra=['Git'], missed=[]
pair_09: extra=['Testing'], missed=[]
pair_10: extra=['Testing'], missed=[]
pair_11: extra=['Testing'], missed=[]
pair_13: extra=['JavaScript'], missed=[]
pair_19: extra=['Git'], missed=[]
pair_20: extra=['Testing'], missed=[]
