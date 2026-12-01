# Paper

AAAI-format paper: `main.tex` and `references.bib`. Methods and Results come from `results/partN_SUMMARY.md` and the CSVs; every figure is a PDF from `figures/` (draft captions in `figures/CAPTIONS.md`).

## Build (Overleaf)
1. Open the AAAI Press LaTeX template on Overleaf (or upload the AAAI author kit).
2. Upload `main.tex`, `references.bib`, and a `figures/` folder with these PDFs from the repo's `figures/`: `pipeline_overview`, `part1_roles`, `part1_triads`, `part2_hostility`, `part2_hostility_time`, `part3_curves`.
3. If the kit's style file is not `aaai25.sty` (e.g. `aaai2026.sty`), change `\usepackage{aaai25}` and `\bibliographystyle{aaai25}` to match.
4. Compile with pdfLaTeX + BibTeX. The target is 7–8 pages plus references (course limit 6–10).

LaTeX build files are git-ignored. Every number in the paper must match `results/`; if results change, rerun `run_all.sh` and update the numbers here.
