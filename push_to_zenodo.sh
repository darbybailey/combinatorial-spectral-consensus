#!/usr/bin/env bash
set -euo pipefail

PUBLISH_FLAG="${1:-}"
ZENODO_API="https://zenodo.org/api/deposit/depositions"
BUNDLE_NAME="combinatorial-spectral-consensus-v1.0.0.zip"

echo "[1/5] Running deterministic verification & frontier suites..."
python3 scripts/generate_paper_assets.py
python3 scripts/frontier_signed_consensus.py

echo "[2/5] Compiling camera-ready PDF if pdflatex is installed..."
if command -v pdflatex >/dev/null 2>&1; then
  (
    cd paper
    pdflatex -interaction=nonstopmode Combinatorial_Spectral_Consensus_v1.tex >/dev/null
    bibtex Combinatorial_Spectral_Consensus_v1 >/dev/null || true
    pdflatex -interaction=nonstopmode Combinatorial_Spectral_Consensus_v1.tex >/dev/null
    pdflatex -interaction=nonstopmode Combinatorial_Spectral_Consensus_v1.tex >/dev/null
  )
  echo "  Compiled paper/Combinatorial_Spectral_Consensus_v1.pdf"
else
  echo "  pdflatex not found; uploading .tex + vector figures (compile locally or via Overleaf)."
fi

echo "[3/5] Regenerating paper_assets/SHA256SUMS.txt and clean release archive..."
python3 - <<'EOF'
import hashlib
from pathlib import Path
root = Path("paper_assets")
entries = []
for p in sorted(root.iterdir()):
    if p.is_file() and p.name != "SHA256SUMS.txt":
        entries.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
(root / "SHA256SUMS.txt").write_text("\n".join(entries) + "\n", encoding="utf-8")
EOF

rm -f "$BUNDLE_NAME"
zip -r "$BUNDLE_NAME" \
  README.md LICENSE CITATION.cff requirements.txt .zenodo.json zenodo_metadata.json \
  push_to_zenodo.sh .github/ scripts/ paper/ paper_assets/ \
  -x "*.aux" "*.bbl" "*.blg" "*.log" "*.out" "*/__pycache__/*"

if [[ -z "${ZENODO_TOKEN:-}" ]]; then
  echo "[INFO] ZENODO_TOKEN not set; built verified local bundle $BUNDLE_NAME without uploading."
  exit 0
fi

echo "[4/5] Creating Zenodo draft deposition..."
DEP_JSON=$(curl -sS --fail -X POST "$ZENODO_API" \
  -H "Authorization: Bearer $ZENODO_TOKEN" \
  -H "Content-Type: application/json" \
  -d @zenodo_metadata.json)

DEP_ID=$(python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])' <<< "$DEP_JSON")
BUCKET_URL=$(python3 -c 'import sys,json; print(json.load(sys.stdin)["links"]["bucket"])' <<< "$DEP_JSON")
DRAFT_URL=$(python3 -c 'import sys,json; print(json.load(sys.stdin)["links"]["html"])' <<< "$DEP_JSON")

echo "  Created draft ID: $DEP_ID"
for f in "$BUNDLE_NAME" "paper/Combinatorial_Spectral_Consensus_v1.tex" "paper_assets/SHA256SUMS.txt"; do
  fname=$(basename "$f")
  curl -sS --fail -X PUT "$BUCKET_URL/$fname" \
    -H "Authorization: Bearer $ZENODO_TOKEN" \
    --upload-file "$f" >/dev/null
  echo "  Uploaded: $fname"
done

if [[ -f "paper/Combinatorial_Spectral_Consensus_v1.pdf" ]]; then
  curl -sS --fail -X PUT "$BUCKET_URL/Combinatorial_Spectral_Consensus_v1.pdf" \
    -H "Authorization: Bearer $ZENODO_TOKEN" \
    --upload-file "paper/Combinatorial_Spectral_Consensus_v1.pdf" >/dev/null
  echo "  Uploaded: Combinatorial_Spectral_Consensus_v1.pdf"
fi

echo "[5/5] Finalizing..."
if [[ "$PUBLISH_FLAG" == "--publish" ]]; then
  PUB_JSON=$(curl -sS --fail -X POST "$ZENODO_API/$DEP_ID/actions/publish" \
    -H "Authorization: Bearer $ZENODO_TOKEN")
  DOI=$(python3 -c 'import sys,json; print(json.load(sys.stdin)["doi"])' <<< "$PUB_JSON")
  RECORD_URL=$(python3 -c 'import sys,json; print(json.load(sys.stdin)["links"]["record_html"])' <<< "$PUB_JSON")
  echo "PUBLISHED! DOI: $DOI | URL: $RECORD_URL"
else
  echo "Draft uploaded safely (not published yet). Review at: $DRAFT_URL"
fi
