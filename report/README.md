# From Data to Dynamics

Jackson McKinley and Grant Lawley · Mathematical Methods for Engineers · Johns Hopkins University

- [Course paper PDF](../output/pdf/dmdc_final_paper.pdf) and [authoritative LaTeX source](dmdc_final_paper.tex)
- [Presentation revision outline and speaker notes](../research/presentation_outline.md)
- [Joint author study guide](../research/author_study_guide.md)
- [Citation, implementation, and evidence audit](../research/citation_audit.md)

## Compile

Use TeX Live or MacTeX with pdfLaTeX, latexmk, Biber, and the APA style for biblatex. From the repository root:

```bash
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir=../output/pdf report/dmdc_final_paper.tex
```

The author–date citations and bibliography are generated from [references.bib](references.bib). The custom style and figure files resolve relative to the LaTeX source directory. The GitHub Pages site serves the same PDF from `web/public/assets/dmdc_final_paper.pdf`.

## Overleaf

From the repository root, run `python experiments/export_overleaf.py`. Upload `output/overleaf_export.zip` as a new project, select `main.tex`, and use pdfLaTeX. Overleaf runs Biber through latexmk. The archive includes the referenced figures, bibliography, source manifest, and versioned reproduction materials. The PDF is the compiled course-review copy. Submission format approval is pending.

## Full-length archive and supplementary studies

The [33-page PDF](archive/dmdc_full_33_pages.pdf) and [matching LaTeX](archive/dmdc_full_33_pages.tex) preserve the manuscript at commit `38fdb1a`, with the extended synthetic and mechanical diagnostics, structural-mismatch model selection and transfer, noise experiments, five-step fitting, and physical disturbances. For an archival rebuild:

```bash
mkdir -p tmp/full-paper
(cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../tmp/full-paper archive/dmdc_full_33_pages.tex)
```

The condensed paper uses the saved synthetic spectra, nominal held-out forecasts, measured CartPole regulation, and factorial suitability map. The new vector CartPole LQR figure combines seed-100 saved trajectories with costs across the ten matched seeds. [The figure renderer](../experiments/render_manuscript_figures.py) reads saved outputs. See the [repository README](../README.md) for experiment entry points.
