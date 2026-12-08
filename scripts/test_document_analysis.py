import json
from pathlib import Path
from src.document_analysis.document_loader import load_document
from src.document_analysis.document_analyzer import analyze_document

ROOT = Path(__file__).resolve().parents[1]

SAMPLE_PDF = (
    ROOT
    / "data"
    / "raw"
    / "resumes"
    / "INFORMATION-TECHNOLOGY"
    / "18067556.pdf"
)

OUTPUT_DIR = ROOT / "reports" / "document_analysis"


def main():
    print("\nNEMOTRON DOCUMENT ANALYSIS TEST")
    print("=" * 60)

    print("\n1. Loading resume...")
    document = load_document(SAMPLE_PDF)

    print(f"Filename: {document.source_file}")
    print(f"Pages: {len(document.pages)}")
    print(f"Characters: {document.total_characters}")

    print("\n2. Sending document to NVIDIA Nemotron...")

    analysis = analyze_document(
        document=document,
        job_criteria=None,
    )

    print("\n3. Pydantic validation successful")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "resume_analysis.json"

    output_file.write_text(
        analysis.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved JSON: {output_file.relative_to(ROOT)}")

    print("\n4. ANALYSIS SUMMARY")
    print("=" * 60)

    print(f"Candidate: {analysis.candidate_name}")
    print(f"Skills extracted: {len(analysis.skills)}")
    print(f"Education records: {len(analysis.education)}")
    print(f"Experience records: {len(analysis.experience)}")
    print(f"Certifications: {len(analysis.certifications)}")

    print("\nExtracted skills:")
    for skill in analysis.skills[:20]:
        print(f"- {skill}")

    print("\nSummary:")
    print(analysis.summary)

    print("\nHuman review required:")
    print(analysis.human_review_required)

    print("\nDOCUMENT ANALYSIS TEST COMPLETED")


if __name__ == "__main__":
    main()