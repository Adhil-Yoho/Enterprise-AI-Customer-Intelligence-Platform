from pathlib import Path
from collections import Counter
import pymupdf
import spacy

from src.nlp.skill_extractor import (
    build_skill_matcher,
    extract_skills,
)


ROOT_DIR = Path(__file__).resolve().parents[1]

PDF_PATH = (
    ROOT_DIR
    / "data"
    / "raw"
    / "resumes"
    / "INFORMATION-TECHNOLOGY"
    / "18067556.pdf"
)

REPORT_DIR = ROOT_DIR / "reports" / "nlp"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


print("Reading selected resume...")

if not PDF_PATH.exists():
    raise FileNotFoundError(
        f"Resume not found: {PDF_PATH}"
    )

text_parts = []

with pymupdf.open(PDF_PATH) as document:

    for page in document:
        text_parts.append(page.get_text())

resume_text = "\n".join(text_parts)

if not resume_text.strip():
    raise ValueError("No extractable PDF text found")

print("Resume loaded:", PDF_PATH.name)
print("Characters:", len(resume_text))


print("\nLoading NLP model...")

nlp = spacy.load("en_core_web_sm")

matcher, skill_categories = build_skill_matcher(nlp)

print("Skill matcher created.")
print("Canonical skills configured:", len(skill_categories))


print("\nExtracting technical skills...")

skills = extract_skills(
    resume_text,
    nlp,
    matcher,
    skill_categories,
)

print("Total skill mentions:", len(skills))


print("\n" + "=" * 65)
print("EXTRACTED SKILLS")
print("=" * 65)

if not skills:

    print("No configured skills detected.")

else:

    for item in skills:
        print(
            f"{item['skill']:30}"
            f" | {item['category']:25}"
            f" | Matched: {item['matched_text']}"
        )


skill_counts = Counter(
    item["skill"] for item in skills
)

summary_rows = []

print("\n" + "=" * 65)
print("UNIQUE SKILL SUMMARY")
print("=" * 65)

for skill, count in skill_counts.most_common():

    category = next(
        item["category"]
        for item in skills
        if item["skill"] == skill
    )

    print(f"{skill:30} | {category:25} | {count}")

    summary_rows.append({
        "skill": skill,
        "category": category,
        "mention_count": count,
    })


import pandas as pd

details_path = REPORT_DIR / "resume_skill_matches.csv"
summary_path = REPORT_DIR / "resume_skill_summary.csv"

pd.DataFrame(skills).to_csv(
    details_path,
    index=False,
)

pd.DataFrame(summary_rows).to_csv(
    summary_path,
    index=False,
)

print("\nSaved detailed results:", details_path)
print("Saved skill summary:", summary_path)

print("\nCustom skill extraction completed")
