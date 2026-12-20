---
name: latex-scientific-thesis
description: >-
  Best practices for building, illustrating, and visually auditing LaTeX
  scientific theses and papers using Docker TeXLive. Activate when converting
  SVG figures to PDF, compiling LaTeX documents in Docker, fixing table/figure
  float placement, or visually inspecting rendered PDF pages.
---

# LaTeX Scientific Thesis Build & Visual Audit Protocol

## 1. Lossless Vector SVG-to-PDF Conversion
- **Never use macOS `qlmanage`** to rasterize or convert wide SVGs (it crops wide figures to a 1:1 square).
- Always convert SVGs to lossless, native-aspect-ratio vector PDFs using **`rsvg-convert`** (inside Docker or locally):
  ```bash
  rsvg-convert -f pdf -o figure.pdf figure.svg
  ```

## 2. Docker TeXLive Build (`texlive/texlive:latest-medium`)
- Avoid relying on optional packages not present in `texlive:latest-medium` (e.g., `placeins`). Use built-in `\clearpage` or `[H]` (`\usepackage{float}`) to anchor critical tables and figures inside their intended sections.
- Run a clean `pdflatex → bibtex → pdflatex → pdflatex` pass and confirm `0` undefined citations/references before declaring success.

## 3. Mandatory Visual PDF Inspection
- After every major layout or table/figure edit, render pages to PNG via `pdftoppm -png -r 150 main.pdf page` and visually inspect affected pages to verify:
  - No tables or figures drifted into the wrong subsection.
  - No clipped axes, overlapping labels, or overfull boxes.
  - All figure captions and table numbers match in-text references.
