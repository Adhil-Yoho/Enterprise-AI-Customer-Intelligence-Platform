from pathlib import Path

import fitz
import spacy


ROOT_DIR = Path(__file__).resolve().parents[1]

RESUME_DIR = (
    ROOT_DIR
    / "data"
    / "raw"
    / "resumes"
    / "INFORMATION-TECHNOLOGY"
)

REPORT_DIR = ROOT_DIR / "reports" / "nlp"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


print("Loading spaCy NER model...")

nlp = spacy.load("en_core_web_sm")

print("NER model loaded successfully.")
print("Pipeline:", nlp.pipe_names)


def extract_pdf_text(pdf_path):
    text_parts = []

    try:
        with fitz.open(pdf_path) as document:
            for page in document:
                text_parts.append(page.get_text())

    except Exception as error:
        print(f"Could not read {pdf_path.name}: {error}")
        return ""

    return "\n".join(text_parts).strip()

print("\nScanning resume PDFs...")

pdf_files = sorted(RESUME_DIR.glob("*.pdf"))

if not pdf_files:
    raise FileNotFoundError(
        f"No PDF resumes found in: {RESUME_DIR}"
    )

candidates = []

for pdf_path in pdf_files:

    text = extract_pdf_text(pdf_path)

    if len(text) < 500:
        continue

    doc = nlp(text[:100000])

    entities = [
        entity
        for entity in doc.ents
        if entity.label_ in {
            "PERSON",
            "ORG",
            "GPE",
            "LOC",
            "DATE",
            "MONEY",
            "PRODUCT",
            "NORP",
        }
    ]

    unique_labels = len(set(
        entity.label_ for entity in entities
    ))

    score = (
        len(entities)
        + min(len(text) / 1000, 20)
        + (unique_labels * 5)
    )

    candidates.append({
        "path": pdf_path,
        "text": text,
        "entities": entities,
        "score": score,
        "text_length": len(text),
    })


if not candidates:
    raise ValueError(
        "No readable text-based resumes found. "
        "The PDFs may be scanned images and require OCR."
    )


candidates.sort(
    key=lambda item: item["score"],
    reverse=True,
)

best = candidates[0]

print("\n" + "=" * 65)
print("SELECTED RESUME")
print("=" * 65)

print("Filename:", best["path"].name)
print("Text characters:", best["text_length"])
print("Detected entities:", len(best["entities"]))
print("Selection score:", round(best["score"], 2))

print(
    "\nNote: This is an automatic selection for an NER "
    "demonstration, not a judgement of candidate quality."
)


print("\n" + "=" * 65)
print("NAMED ENTITY RECOGNITION RESULTS")
print("=" * 65)

if not best["entities"]:
    print("No supported named entities were detected.")

else:
    for entity in best["entities"]:
        print(
            f"Text: {entity.text}"
            f" | Label: {entity.label_}"
            f" | Description: {spacy.explain(entity.label_)}"
        )


entity_counts = {}

for entity in best["entities"]:
    label = entity.label_

    entity_counts[label] = (
        entity_counts.get(label, 0) + 1
    )

print("\n" + "=" * 65)
print("ENTITY CATEGORY SUMMARY")
print("=" * 65)

for label, count in sorted(entity_counts.items()):
    print(
        f"{label:12} "
        f"{spacy.explain(label):30} "
        f"{count}"
    )


summary_path = REPORT_DIR / "resume_ner_entity_summary.txt"

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("Resume NER Summary\n")
    file.write("==================\n\n")

    file.write(f"Selected filename: {best['path'].name}\n")
    file.write(f"Text characters: {best['text_length']}\n")
    file.write(f"Total entities: {len(best['entities'])}\n\n")

    file.write("Entity category counts:\n")

    for label, count in sorted(entity_counts.items()):
        file.write(f"{label}: {count}\n")

print("\nSaved summary:", summary_path)
print("\nResume NER demonstration completed")
