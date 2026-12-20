#!/usr/bin/env bash
# ==============================================================================
# Build Script for LaTeX Feasibility Thesis (Local pdflatex / Docker / Overleaf)
# ==============================================================================
# Usage:
#   ./build.sh           # Compiles main.pdf via local pdflatex (or tectonic)
#   ./build.sh --docker  # Compiles main.pdf inside texlive/texlive Docker image
#   ./build.sh --zip     # Creates thesis_overleaf.zip ready for Overleaf upload
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")"

if [[ "${1:-}" == "--zip" ]]; then
    zip -r thesis_overleaf.zip main.tex references.bib chapters/ figures/*.pdf figures/*.png -x "figures/*.svg"
    echo "[OK] Created $(pwd)/thesis_overleaf.zip — upload directly to Overleaf!"
    exit 0
fi

if [[ "${1:-}" == "--docker" ]]; then
    docker run --rm --platform linux/arm64 -v "$(pwd):/work" -w /work texlive/texlive:latest-medium \
        bash -c "tlmgr install tcolorbox cleveref eurosym enumitem environ trimspaces pgf caption subcaption >/dev/null 2>&1 || true; \
        pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex"
    echo "[OK] Compiled main.pdf via Docker!"
    exit 0
fi

if command -v pdflatex >/dev/null 2>&1; then
    pdflatex -interaction=nonstopmode main.tex
    bibtex main
    pdflatex -interaction=nonstopmode main.tex
    pdflatex -interaction=nonstopmode main.tex
    echo "[OK] Compiled main.pdf!"
elif command -v tectonic >/dev/null 2>&1; then
    tectonic main.tex
    echo "[OK] Compiled main.pdf via tectonic!"
else
    echo "No local pdflatex or tectonic found."
    echo "Options:"
    echo "  1. Upload to Overleaf:  ./build.sh --zip"
    echo "  2. Compile via Docker:  ./build.sh --docker"
    echo "  3. Install tectonic:    brew install tectonic && ./build.sh"
    exit 1
fi
