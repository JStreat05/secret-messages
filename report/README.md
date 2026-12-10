# Final report (IEEE conference format)

`main.tex` uses the IEEEtran conference class; `main.pdf` is the compiled report.

Rebuild the figures and PDF from the repo root:

```bash
python -m experiments.run_robustness
python -m experiments.run_strength
python report/make_figures.py
cd report && pdflatex main && pdflatex main
```
