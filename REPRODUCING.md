# Reproducing the Analysis

From the full private/local research repository, rebuild this package with:

```bash
python3 classical_error_survey/build_reproducibility_package.py
```

From a reconstructed full repository containing the restricted source/reference files, regenerate the paper tables with:

```bash
python3 classical_error_survey/analyze_results.py
```

The copied script at `code/analyze_results.py` is included for transparency and reuse, but it expects the same reconstructed full-repository layout and will not run against the public package alone. The public package itself contains sanitized analysis outputs under `results/analysis/`, so readers can inspect the reported aggregate tables without reconstructing the restricted full benchmark.
