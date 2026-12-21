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
- Avoid relying on optional packages not present in `texlive:latest-medium` (e.g., `placeins`, `tcolorbox`, `cleveref`). Use pre-installed built-ins (`\clearpage`, `[H]` via `float`, `\fcolorbox` + `\parbox` for callout boxes, and `hyperref`'s `\autoref`) so `--docker` builds 100% offline and matches Overleaf cleanly.
- Run a clean `pdflatex → bibtex → pdflatex → pdflatex` pass and confirm `0` undefined citations/references and `0` table overfull boxes before declaring success.

## 3. Mandatory Visual PDF Inspection
- After every major layout or table/figure edit, visually inspect rendered pages (via `pdftoppm -png -r 150 main.pdf page` or directly via `read_file` with `DocumentOptions: { ContentLayers: ["page_image"] }`) to verify:
  - No tables or figures drifted into the wrong subsection.
  - No clipped axes, overlapping labels, or overfull boxes.
  - All figure captions and table numbers match in-text references.
