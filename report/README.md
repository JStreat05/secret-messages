# Final report (IEEE conference format)

`main.tex` uses the IEEEtran conference class; `main.pdf` is the compiled draft.
Red `[TODO: ...]` notes mark text that depends on Amir's results. Set
`\showtodosfalse` in `main.tex` to hide them once they are filled in.

Rebuild figures and PDF from the repo root:

```bash
python -m experiments.run_robustness
python -m experiments.run_strength
python report/make_figures.py
cd report && pdflatex main && pdflatex main
```
