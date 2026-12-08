import json
from pathlib import Path
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESUME_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "resumes"
    / "INFORMATION-TECHNOLOGY"
    / "18067556.pdf"
)

REPORT_DIRECTORY = (
    PROJECT_ROOT
    / "reports"
    / "document_analysis"
)

REPORT_PATH = (
    REPORT_DIRECTORY
    / "resume_analysis_api.json"
)

API_URL = "http://127.0.0.1:8000/analyze/document"

print("DOCUMENT ANALYSIS API TEST")
print("=" * 50)

if not RESUME_PATH.exists():
    raise FileNotFoundError(
        f"Resume not found: {RESUME_PATH}"
    )

print("\n1. Resume found")
print("Filename:", RESUME_PATH.name)

print("\n2. Sending resume to FastAPI...")

job_criteria = [
    "Experience in SQL and database management",
    "Experience in Python",
    "Experience in cloud infrastructure",
    "Experience in project management",
]

try:
    with open(RESUME_PATH, "rb") as resume_file:

        files = {
            "file": (
                RESUME_PATH.name,
                resume_file,
                "application/pdf",
            )
        }

        response = requests.post(
            API_URL,
            files=files,
            data={
                "job_criteria": json.dumps(job_criteria)
            },
            timeout=300,
        )

except requests.RequestException as exc:
    raise RuntimeError(
        f"Could not connect to the API: {exc}"
    ) from exc

print("\n3. API status code:", response.status_code)

if not response.ok:
    print("API ERROR RESPONSE:")
    print(response.text)
    response.raise_for_status()

analysis = response.json()

REPORT_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True,
)

with REPORT_PATH.open(
    "w",
    encoding="utf-8",
) as output_file:

    json.dump(
        analysis,
        output_file,
        indent=4,
        ensure_ascii=False,
    )

print("\n4. ANALYSIS RESULTS")
print("=" * 50)

print("Candidate:", analysis.get("candidate_name"))
print("Skills:", len(analysis.get("skills", [])))
print("Education records:", len(analysis.get("education", [])))
print("Experience records:", len(analysis.get("experience", [])))
print("Certifications:", len(analysis.get("certifications", [])))
print("Evidence records:", len(analysis.get("criterion_evidence", [])))
print("Human review required:", analysis.get("human_review_required"))

print("\n5. JSON REPORT SAVED")
print(REPORT_PATH)

print("\nDOCUMENT ANALYSIS API TEST COMPLETED")
