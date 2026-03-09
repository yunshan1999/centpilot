"""
PDF/PPTX extraction pipeline for the centrality knowledge base.

Hybrid approach:
  1. pymupdf (fitz) for text extraction — free, gets all embedded text
  2. Gemini 2.5-flash vision on ALL pages with figures — captures figure descriptions
     - Text-sparse pages: vision replaces pymupdf text
     - Text-rich pages with figures: pymupdf text + vision descriptions merged

Usage:
    python3 -m kb.ingest [--rebuild] [--dry-run]
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import fitz  # pymupdf

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_TEXT_CHARS = 50  # below this (no images) → text too sparse, skip vision
DPI = 150

# Energy label normalisation
_ENERGY_PATTERNS = [
    (re.compile(r"(?:Au\+?Au|AuAu)?\s*(?:@|at)?\s*(\d+(?:\.\d+)?)\s*GeV", re.I), None),
    (re.compile(r"(\d+)p(\d+)\s*GeV", re.I), None),
    (re.compile(r"(\d+p\d+)", re.I), None),
    (re.compile(r"(\d+(?:\.\d+)?)\s*GeV", re.I), None),
    (re.compile(r"FXT\s*(\d+(?:\.\d+)?)", re.I), "fxt"),
]

_KNOWN_ENERGIES = {
    "3.0": "3p0", "3.2": "3p2", "3.85": "3p85", "3.9": "3p9",
    "7.2": "7p2", "7.7": "7p7", "9.2": "9p2",
    "11.5": "11p5", "14.5": "14p5", "14.6": "14p6",
    "17.3": "17p3", "19.6": "19p6", "27": "27", "27.0": "27",
    "39": "39", "39.0": "39", "54": "54p4", "54.4": "54p4",
    "62.4": "62p4", "200": "200", "200.0": "200",
}

# Step classification keywords
_STEP_KEYWORDS = {
    "pileup": ["pileup", "pile-up", "pile up", "tofmatch", "tof match",
                "nbtofmatch", "ntofmatch", "two-nbd", "two nbd"],
    "lumi_correction": ["luminosity", "lumi corr", "bbc rate", "zdc rate",
                        "refmult vs run", "run-by-run"],
    "vz_correction": ["vz correction", "vz corr", "vertex correction",
                       "h ratio", "h(vz)", "h vs vz", "erf fit",
                       "vz dependence", "vz-dependence"],
    "glauber": ["glauber", "npart", "ncoll", "nbd fit", "mc fit",
                "monte carlo", "chi2/ndf", "chi²/ndf", "mcmc",
                "woods-saxon", "wood-saxon"],
    "centrality": ["centrality bin", "centrality cut", "centrality table",
                    "centrality definition", "refmult cut",
                    "trigger efficiency", "trig eff"],
}


# ---------------------------------------------------------------------------
# Energy / step classification (heuristic, no LLM)
# ---------------------------------------------------------------------------

def classify_energy(text: str, filename: str = "") -> str | None:
    """Extract energy label from text or filename. Returns e.g. '7p7' or None."""
    combined = text + " " + filename
    for pat, mode in _ENERGY_PATTERNS:
        m = pat.search(combined)
        if m:
            raw = m.group(1)
            if "p" in raw and not "." in raw:
                # Already in XpY form
                raw_dot = raw.replace("p", ".")
            else:
                raw_dot = raw
            label = _KNOWN_ENERGIES.get(raw_dot)
            if label:
                return label
    # Fallback: scan filename for known labels
    fn_lower = filename.lower()
    for dot_str, label in _KNOWN_ENERGIES.items():
        p_str = dot_str.replace(".", "p")
        if p_str in fn_lower or dot_str in fn_lower:
            return label
    return None


def classify_step(text: str) -> str | None:
    """Match text to analysis step via keywords. Returns step name or None."""
    text_lower = text.lower()
    scores = {}
    for step, keywords in _STEP_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > 0:
            scores[step] = score
    if not scores:
        return None
    return max(scores, key=scores.get)


def classify_page_metadata(text: str, filename: str = "") -> dict:
    """Heuristic: extract energy label + step from text keywords."""
    return {
        "energy": classify_energy(text, filename),
        "step": classify_step(text),
    }


# ---------------------------------------------------------------------------
# PDF rendering + text extraction
# ---------------------------------------------------------------------------

def render_pdf_pages(pdf_path: Path, images_dir: Path) -> list[Path]:
    """Render each page of a PDF to PNG at DPI resolution. Returns list of image paths."""
    stem = pdf_path.stem
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    doc = fitz.open(pdf_path)
    for i in range(len(doc)):
        out_path = images_dir / f"{stem}_p{i + 1}.png"
        if not out_path.exists():
            page = doc[i]
            mat = fitz.Matrix(DPI / 72, DPI / 72)
            pix = page.get_pixmap(matrix=mat)
            pix.save(str(out_path))
        paths.append(out_path)
    doc.close()
    return paths


def render_pptx_pages(pptx_path: Path, images_dir: Path) -> list[Path]:
    """Export PPTX slides as PNGs. Requires python-pptx for dimensions, pymupdf for rendering.

    Strategy: convert each slide to a minimal PDF via pymupdf, then render.
    Fallback: save a placeholder image with slide text.
    """
    from pptx import Presentation
    from pptx.util import Emu

    images_dir.mkdir(parents=True, exist_ok=True)
    stem = pptx_path.stem
    prs = Presentation(str(pptx_path))
    paths = []

    for i, slide in enumerate(prs.slides):
        out_path = images_dir / f"{stem}_p{i + 1}.png"
        if not out_path.exists():
            # Extract text as fallback (PPTX rendering without libreoffice is hard)
            texts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    texts.append(shape.text_frame.text)
            # Create a simple text image using pymupdf
            w = int(prs.slide_width / Emu(1)) * DPI // 914400
            h = int(prs.slide_height / Emu(1)) * DPI // 914400
            w = max(w, 800)
            h = max(h, 600)
            doc = fitz.open()
            page = doc.new_page(width=w, height=h)
            text_content = f"[Slide {i + 1}]\n\n" + "\n".join(texts)
            # Insert text block
            rect = fitz.Rect(20, 20, w - 20, h - 20)
            page.insert_textbox(rect, text_content, fontsize=11, fontname="helv")
            pix = page.get_pixmap()
            pix.save(str(out_path))
            doc.close()
        paths.append(out_path)

    return paths


def extract_text_pymupdf(pdf_path: Path, page_num: int) -> str:
    """Extract text from a single PDF page using pymupdf. page_num is 0-indexed."""
    doc = fitz.open(pdf_path)
    if page_num >= len(doc):
        doc.close()
        return ""
    text = doc[page_num].get_text()
    doc.close()
    return text.strip()


def extract_text_pptx(pptx_path: Path, slide_idx: int) -> str:
    """Extract text from a single PPTX slide."""
    from pptx import Presentation
    prs = Presentation(str(pptx_path))
    slides = list(prs.slides)
    if slide_idx >= len(slides):
        return ""
    texts = []
    for shape in slides[slide_idx].shapes:
        if shape.has_text_frame:
            texts.append(shape.text_frame.text)
    return "\n".join(texts).strip()


def _page_has_images(pdf_path: Path, page_num: int) -> bool:
    """Check if a PDF page contains embedded images."""
    doc = fitz.open(pdf_path)
    if page_num >= len(doc):
        doc.close()
        return False
    images = doc[page_num].get_images()
    doc.close()
    return len(images) > 0


def _count_page_figures(pdf_path: Path, page_num: int) -> int:
    """Count embedded images/figures on a PDF page."""
    doc = fitz.open(pdf_path)
    if page_num >= len(doc):
        doc.close()
        return 0
    n = len(doc[page_num].get_images())
    doc.close()
    return n


def _count_tables(text: str) -> int:
    """Heuristic: count likely tables in extracted text.

    Looks for patterns common in table data:
    - Lines with multiple tab/pipe separators
    - Lines with 3+ consecutive numbers separated by spaces
    - Lines matching "X | Y | Z" or "X\tY\tZ" patterns
    """
    if not text:
        return 0
    count = 0
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        # Tab-separated or pipe-separated with 3+ columns
        if line.count("\t") >= 2 or line.count("|") >= 2:
            count += 1
        # Lines with 3+ numbers (e.g. "0-5%  201  339.2  774.1")
        elif len(re.findall(r"[\d.]+", line)) >= 3 and len(line) > 10:
            count += 1
    # Return number of table-like rows, capped as table count
    if count >= 3:
        return max(1, count // 3)  # ~1 table per 3 data rows
    return 0


# ---------------------------------------------------------------------------
# Gemini vision fallback
# ---------------------------------------------------------------------------

def extract_text_gemini(image_path: Path, pdf_name: str, page_num: int) -> dict:
    """Use Gemini 2.5-flash vision to extract text from a page image.

    Returns {"text": str, "extraction": "gemini"}.
    """
    import google.generativeai as genai

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return {"text": f"[Gemini API key not set — skipped vision for {pdf_name} p{page_num}]",
                "extraction": "skipped"}

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.5-flash")

    # Read image
    img_data = image_path.read_bytes()
    import base64
    b64 = base64.b64encode(img_data).decode()

    prompt = (
        "Extract ALL text from this slide image. Include:\n"
        "- All axis labels, titles, legends from plots\n"
        "- All table values and headers\n"
        "- All bullet points and annotations\n"
        "- Describe what each plot/figure shows (type of plot, variables, trends)\n"
        "Return as plain text, well-structured with line breaks."
    )

    response = model.generate_content([
        {"mime_type": "image/png", "data": b64},
        prompt,
    ])

    text = response.text.strip() if response.text else ""
    return {"text": text, "extraction": "gemini"}


# ---------------------------------------------------------------------------
# Document-level summary
# ---------------------------------------------------------------------------

def summarize_document(page_chunks: list[dict]) -> dict:
    """Create a document-level summary by concatenating first and last page text."""
    if not page_chunks:
        return {}

    pdf = page_chunks[0]["pdf"]
    stem = page_chunks[0]["pdf_stem"]

    # Grab first 2 and last page texts
    texts = []
    for chunk in page_chunks[:2]:
        if chunk.get("text"):
            texts.append(chunk["text"][:500])
    if len(page_chunks) > 2:
        texts.append(page_chunks[-1]["text"][:500])

    summary_text = "\n---\n".join(texts)

    # Determine dominant energy across pages
    energies = [c["energy"] for c in page_chunks if c.get("energy")]
    energy = max(set(energies), key=energies.count) if energies else None

    return {
        "pdf": pdf,
        "pdf_stem": stem,
        "page": 0,
        "text": summary_text,
        "energy": energy,
        "step": None,
        "source": "slide",
        "granularity": "document",
        "image_path": None,
        "extraction": "concat",
    }


# ---------------------------------------------------------------------------
# Per-file ingestion
# ---------------------------------------------------------------------------

def _page_count(path: Path) -> int:
    """Get total page count for PDF or PPTX."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        doc = fitz.open(path)
        n = len(doc)
        doc.close()
        return n
    elif suffix in (".pptx", ".ppt"):
        from pptx import Presentation
        prs = Presentation(str(path))
        return len(list(prs.slides))
    return 0


def ingest_one(path: Path, images_dir: Path, extracted_dir: Path,
               index: dict, force: bool = False) -> list[dict]:
    """Ingest a single PDF or PPTX file. Returns list of chunk dicts."""
    stem = path.stem
    suffix = path.suffix.lower()

    # Skip if already indexed (unless force)
    if stem in index and not force:
        return []

    # Skip unsupported formats
    if suffix == ".xlsx":
        print(f"  [skip] {path.name} — Excel files not supported")
        return []
    if suffix not in (".pdf", ".pptx", ".ppt"):
        print(f"  [skip] {path.name} — unsupported format")
        return []

    print(f"  Processing {path.name}...")

    # Render pages
    if suffix == ".pdf":
        image_paths = render_pdf_pages(path, images_dir)
    else:
        image_paths = render_pptx_pages(path, images_dir)

    n_pages = len(image_paths)
    chunks = []
    n_gemini = 0

    for i in range(n_pages):
        # Extract text
        if suffix == ".pdf":
            text = extract_text_pymupdf(path, i)
        else:
            text = extract_text_pptx(path, i)

        extraction = "pymupdf"

        # Gemini vision for ALL pages with figures — captures figure descriptions
        # For text-sparse pages: vision replaces pymupdf text entirely
        # For text-rich pages with figures: merge pymupdf text + vision descriptions
        if suffix == ".pdf" and _page_has_images(path, i):
            result = extract_text_gemini(image_paths[i], path.name, i + 1)
            if result["extraction"] == "gemini" and result["text"]:
                if len(text) < MIN_TEXT_CHARS:
                    # Sparse text: vision is primary source
                    text = result["text"]
                    extraction = "gemini"
                else:
                    # Rich text + figures: merge pymupdf text with vision description
                    text = text + "\n\n[Figure descriptions]\n" + result["text"]
                    extraction = "pymupdf+gemini"
                n_gemini += 1

        # Classify
        meta = classify_page_metadata(text, path.name)

        # Count figures and tables
        n_images = _count_page_figures(path, i) if suffix == ".pdf" else 0
        n_tables = _count_tables(text)

        chunk = {
            "pdf": path.name,
            "pdf_stem": stem,
            "page": i + 1,
            "text": text,
            "energy": meta["energy"],
            "step": meta["step"],
            "source": "slide",
            "granularity": "page",
            "image_path": str(image_paths[i]),
            "extraction": extraction,
            "n_images": n_images,
            "n_tables": n_tables,
        }
        chunks.append(chunk)

    # Document-level summary
    doc_summary = summarize_document(chunks)
    if doc_summary:
        chunks.append(doc_summary)

    # Save extracted JSON
    extracted_dir.mkdir(parents=True, exist_ok=True)
    out_path = extracted_dir / f"{stem}.json"
    with open(out_path, "w") as f:
        json.dump(chunks, f, indent=2)

    # Update index
    index[stem] = {
        "file": path.name,
        "pages": n_pages,
        "gemini_vision": n_gemini,
        "chunks": len(chunks),
    }

    print(f"    → {n_pages} pages, {n_gemini} Gemini vision, {len(chunks)} chunks")
    return chunks


# ---------------------------------------------------------------------------
# Manifest — tracks which files have been ingested (git-committed)
# ---------------------------------------------------------------------------

def _load_manifest(manifest_path: Path) -> dict[str, str]:
    """Load MANIFEST.md5 → {filename: md5hash}."""
    result = {}
    if not manifest_path.exists():
        return result
    for line in manifest_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            md5, fname = parts
            result[fname] = md5
    return result


def _save_manifest(manifest_path: Path, rag_dir: Path):
    """Regenerate MANIFEST.md5 from current rag directory contents."""
    import hashlib
    entries = []
    for p in sorted(rag_dir.iterdir()):
        if p.suffix.lower() in (".pdf", ".pptx", ".ppt", ".xlsx"):
            h = hashlib.md5(p.read_bytes()).hexdigest()
            entries.append(f"{h}  {p.name}")
    manifest_path.write_text("\n".join(entries) + "\n")
    print(f"Manifest updated: {manifest_path} ({len(entries)} files)")


def _find_new_files(rag_dir: Path, manifest: dict[str, str]) -> list[Path]:
    """Return files in rag_dir that are not in the manifest (new or changed)."""
    import hashlib
    new_files = []
    for p in sorted(rag_dir.iterdir()):
        if p.suffix.lower() not in (".pdf", ".pptx", ".ppt", ".xlsx"):
            continue
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if p.name not in manifest or manifest[p.name] != h:
            new_files.append(p)
    return new_files


# ---------------------------------------------------------------------------
# Batch ingestion
# ---------------------------------------------------------------------------

def ingest_all(rag_dir: str = "rag", kb_dir: str = "kb",
               rebuild: bool = False, dry_run: bool = False,
               new_only: bool = False, update_manifest: bool = False):
    """Ingest all PDFs/PPTXs from rag_dir into kb_dir.

    Args:
        rag_dir: Directory containing source PDF/PPTX files
        kb_dir: Output directory for extracted data
        rebuild: Re-process all files even if already indexed
        dry_run: Process only first 3 files, print stats
        new_only: Only process files not in MANIFEST.md5
        update_manifest: Update MANIFEST.md5 after ingestion
    """
    rag_path = Path(rag_dir)
    kb_path = Path(kb_dir)
    images_dir = kb_path / "images"
    extracted_dir = kb_path / "extracted"
    index_path = kb_path / "index.json"
    manifest_path = rag_path / "MANIFEST.md5"

    # Load existing index
    if index_path.exists() and not rebuild:
        with open(index_path) as f:
            index = json.load(f)
    else:
        index = {}

    # Find files to process
    if new_only:
        manifest = _load_manifest(manifest_path)
        files = _find_new_files(rag_path, manifest)
        if not files:
            print("No new or changed files found (compared to MANIFEST.md5).")
            return
        print(f"Found {len(files)} new/changed files (vs manifest)\n")
        rebuild = True  # force re-process for new/changed files
    else:
        files = sorted(
            p for p in rag_path.iterdir()
            if p.suffix.lower() in (".pdf", ".pptx", ".ppt", ".xlsx")
        )

    if not files:
        print(f"No PDF/PPTX files found in {rag_dir}/")
        return

    if dry_run:
        files = files[:3]
        print(f"[dry-run] Processing first {len(files)} files only\n")
    elif not new_only:
        print(f"Found {len(files)} files in {rag_dir}/\n")

    total_pages = 0
    total_gemini = 0
    total_chunks = 0

    for path in files:
        chunks = ingest_one(path, images_dir, extracted_dir, index, force=rebuild)
        if chunks:
            total_pages += sum(1 for c in chunks if c["granularity"] == "page")
            total_gemini += sum(1 for c in chunks if c.get("extraction") == "gemini")
            total_chunks += len(chunks)

    # Save index
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)

    print(f"\nDone. Total: {total_pages} pages, {total_gemini} Gemini vision, "
          f"{total_chunks} chunks. Index: {index_path}")
    if dry_run:
        print("[dry-run] Only first 3 files processed. Run without --dry-run for full batch.")

    # Update manifest after successful ingestion
    if update_manifest:
        _save_manifest(manifest_path, rag_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Ingest PDFs/PPTXs into knowledge base")
    parser.add_argument("--rebuild", action="store_true",
                        help="Re-process all files even if already indexed")
    parser.add_argument("--dry-run", action="store_true",
                        help="Process only first 3 files, print stats")
    parser.add_argument("--new-only", action="store_true",
                        help="Only ingest files not in MANIFEST.md5 (new or changed)")
    parser.add_argument("--update-manifest", action="store_true",
                        help="Update MANIFEST.md5 after ingestion")
    parser.add_argument("--rag-dir", default="rag",
                        help="Source directory (default: rag/)")
    parser.add_argument("--kb-dir", default="kb",
                        help="Output directory (default: kb/)")
    args = parser.parse_args()

    ingest_all(rag_dir=args.rag_dir, kb_dir=args.kb_dir,
               rebuild=args.rebuild, dry_run=args.dry_run,
               new_only=args.new_only, update_manifest=args.update_manifest)


if __name__ == "__main__":
    main()
