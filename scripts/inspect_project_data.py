from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
REPORT_DIR = BASE_DIR / "reports"

EXPECTED_DATASETS = [
    "telco/telco_churn.csv",
    "hr/hr_attrition.csv",
    "sales/Train.xlsx",
    "sales/Test.xlsx",
    "tickets/support_tickets.csv",
]

EXPECTED_RAG_FILES = [
    "01_PTO_and_Leave_Policy.pdf",
    "02_New_Hire_Onboarding_Guide.pdf",
    "03_Remote_Work_Policy.pdf",
    "04_Employee_Benefits_Overview.pdf",
    "05_Code_of_Conduct.pdf",
]

RESUME_CATEGORIES = [
    "BPO",
    "BUSINESS-DEVELOPMENT",
    "DIGITAL-MEDIA",
    "FINANCE",
    "HR",
    "INFORMATION-TECHNOLOGY",
]


def main():

    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Raw data folder not found: {RAW_DIR}"
        )

    inventory = []

    for file_path in RAW_DIR.rglob("*"):

        if file_path.is_file():

            relative_path = file_path.relative_to(
                BASE_DIR
            )

            inventory.append({
                "file_name": file_path.name,
                "relative_path": str(relative_path),
                "extension": file_path.suffix.lower(),
                "size_kb": round(
                    file_path.stat().st_size / 1024,
                    2
                )
            })

    df = pd.DataFrame(inventory)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = REPORT_DIR / "data_inventory.csv"

    df.to_csv(output_path, index=False)

    print("\n========== PROJECT DATA INVENTORY =============")

    print("Total files found:", len(df))

    print("\nFiles by extension:")
    print(
        df["extension"]
        .value_counts()
        .to_string()
    )

    root_documents = [
        path for path in RAW_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in [".docx", ".pdf", ".txt"]
    ]

    print("\nRoot-level company documents:", len(root_documents))

    root_df = pd.DataFrame([
        {"extension": path.suffix.lower()}
        for path in root_documents
    ])

    if not root_df.empty:
        print("\nRoot-level document breakdown:")
        print(root_df["extension"].value_counts().to_string())

    print("\n============ STRUCTURED DATASETS ==========")

    for relative_path in EXPECTED_DATASETS:

        file_path = RAW_DIR / relative_path

        if file_path.exists():
            print("[FOUND]", relative_path)
        else:
            print("[MISSING]", relative_path)

    print("\n========== RAG DOCUMENTS ==========")

    rag_dir = RAW_DIR / "rag_documents"

    for file_name in EXPECTED_RAG_FILES:

        file_path = rag_dir / file_name

        if file_path.exists():
            print("[FOUND]", file_name)
        else:
            print("[MISSING]", file_name)

    print("\n============ RESUME DATA ==========")

    resumes_dir = RAW_DIR / "resumes"

    total_resume_pdfs = 0

    for category in RESUME_CATEGORIES:

        category_dir = resumes_dir / category

        if category_dir.exists():

            pdf_count = sum(
                1 for path in category_dir.rglob("*")
                if path.is_file()
                and path.suffix.lower() == ".pdf"
            )

            total_resume_pdfs += pdf_count

            print(
                f"[FOUND] {category}: {pdf_count} PDF files"
            )

        else:
            print(f"[MISSING] {category}")

    print("\nTotal resume PDFs:", total_resume_pdfs)

    print("\nInventory report saved to:")
    print(output_path)


if __name__ == "__main__":
    main()