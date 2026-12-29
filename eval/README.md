# Evaluation

Run the evaluation harness:

```powershell
python -m eval.run_eval
python -m eval.run_eval --check
```

### Replacing the starter benchmark with real anonymized pairs
1. Collect 40–50 anonymized resume–JD pairs with permission (never commit raw resumes).
2. Have two reviewers rate each pair 1–5 **before** seeing ResuMate scores.
3. Save them to `eval/private/human_pairs.json` (gitignored) following the format in [sample_pairs.json](sample_pairs.json), with 30 marked `"split": "tune"` and the rest `"split": "test"`.
4. Run:

```powershell
python -m eval.run_eval --data eval/private/human_pairs.json
```

Outputs are written to `eval/results.json` and `eval/RESULTS.md`.
