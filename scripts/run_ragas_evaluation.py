from __future__ import annotations
import json
import os
from pathlib import Path
import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from ragas import evaluate

from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.run_config import RunConfig
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from src.rag.document_loader import SUPPORTED_EXTENSIONS, load_file
from src.rag.text_splitter import split_documents
from src.rag.embedding_model import (
    load_embedding_model,
    generate_embeddings,
)
from src.rag.qdrant_store import (
    COLLECTION_NAME,
    create_qdrant_client,
)
from src.rag.hybrid_retriever import (
    build_bm25_index,
    search_hybrid,
)
from src.rag.context_builder import build_context
from src.rag.answer_generator import generate_rag_answer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw"

GOLDEN_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "rag_golden_dataset.json"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "rag"

EXCLUDED_DIRECTORIES = {
    "resumes",
    "hr",
    "sales",
    "tickets",
    "telco",
}

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

METRIC_NAMES = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]

load_dotenv(PROJECT_ROOT / ".env")


def find_corpus_files() -> list[Path]:
    """Find supported corpus files, excluding unrelated datasets."""

    files = []

    for path in RAW_ROOT.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        relative_parts = path.relative_to(RAW_ROOT).parts

        if any(
            part.lower() in EXCLUDED_DIRECTORIES
            for part in relative_parts[:-1]
        ):
            continue

        files.append(path)

    return sorted(files)


def load_corpus():
    """Load source documents and split them into chunks."""

    documents = []

    for file_path in find_corpus_files():
        documents.extend(load_file(file_path, RAW_ROOT))

    chunks = split_documents(documents)

    return documents, chunks


def load_golden_questions() -> list[dict]:
    """Load and validate the golden evaluation dataset."""

    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(
            f"Golden dataset not found: {GOLDEN_PATH}"
        )

    with open(GOLDEN_PATH, "r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list):
        raise ValueError("Golden dataset must contain a JSON list.")

    if len(questions) != 20:
        raise ValueError(
            f"Expected 20 golden questions, found {len(questions)}"
        )

    required_fields = {
        "id",
        "question",
        "ground_truth",
        "source_file",
    }

    seen_ids = set()

    for index, item in enumerate(questions, start=1):
        if not isinstance(item, dict):
            raise ValueError(
                f"Golden question {index} must be a JSON object."
            )

        missing = required_fields - item.keys()

        if missing:
            raise ValueError(
                f"Golden question {index} is missing: {sorted(missing)}"
            )

        for field in required_fields:
            if not isinstance(item[field], str) or not item[field].strip():
                raise ValueError(
                    f"Golden question {index} has an empty or invalid "
                    f"'{field}' value."
                )

        if item["id"] in seen_ids:
            raise ValueError(
                f"Duplicate golden question ID: {item['id']}"
            )

        seen_ids.add(item["id"])

    return questions


def build_llm():
    """Create the NVIDIA-compatible evaluation LLM."""

    api_key = os.getenv("NVIDIA_API_KEY")
    base_url = os.getenv(
        "NVIDIA_BASE_URL",
        "https://integrate.api.nvidia.com/v1",
    )
    model = os.getenv("NVIDIA_MODEL")

    if not api_key:
        raise ValueError("NVIDIA_API_KEY is missing from .env")

    if not model:
        raise ValueError("NVIDIA_MODEL is missing from .env")

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        max_retries=0,
        timeout=180,
    )


def build_ragas_embeddings():
    """Create CPU embeddings for RAGAS evaluation."""

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 16,
        },
        show_progress=False,
    )


def prepare_evidence(results: list[dict]) -> dict:
    """Convert retrieved chunks into the context-builder format."""

    selected_evidence = []

    for result in results:
        metadata = result.get("metadata", {})

        selected_evidence.append({
            "source_file": metadata.get(
                "source_file",
                "Unknown source",
            ),
            "page_number": metadata.get("page_number"),
            "text": result.get("text", ""),
        })

    return {
        "status": (
            "EVIDENCE_FOUND"
            if selected_evidence
            else "NO_RELEVANT_EVIDENCE"
        ),
        "conflict_detected": False,
        "selected_evidence": selected_evidence,
    }


def evaluate_questions(
    questions: list[dict],
    chunks: list,
    bm25_index,
    embedding_model,
    qdrant_client,
) -> list[dict]:
    """Retrieve evidence and generate one answer per golden question."""

    evaluation_rows = []

    for index, item in enumerate(questions, start=1):
        question = item["question"]

        print(
            f"\n[{index}/{len(questions)}] "
            f"{item['id']}: {question}"
        )

        try:
            query_embedding = generate_embeddings(
                [question],
                embedding_model,
            )[0]

            retrieved = search_hybrid(
                query=question,
                query_embedding=query_embedding,
                bm25_index=bm25_index,
                chunks=chunks,
                qdrant_client=qdrant_client,
                candidate_limit=10,
                result_limit=5,
            )

            evidence_result = prepare_evidence(retrieved)

            context_result = build_context(
                evidence_result,
                max_context_chars=12000,
            )

            answer_result = generate_rag_answer(
                question=question,
                context_result=context_result,
                max_tokens=1200,
            )

            answer = answer_result.get("answer", "")

            contexts = [
                result.get("text", "")
                for result in retrieved
                if isinstance(result.get("text"), str)
                and result["text"].strip()
            ]

            sources = list(dict.fromkeys(
                result.get("metadata", {}).get(
                    "source_file",
                    "Unknown source",
                )
                for result in retrieved
            ))

            expected_source = item["source_file"]

            citation_validation = answer_result.get(
                "citation_validation",
                {},
            )

            row = {
                "id": item["id"],
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": item["ground_truth"],
                "expected_source": expected_source,
                "retrieved_sources": sources,
                "expected_source_retrieved": (
                    expected_source in sources
                ),
                "retrieved_count": len(retrieved),
                "answer_status": answer_result.get("status"),
                "citation_valid": citation_validation.get(
                    "valid",
                    False,
                ),
                "allowed_citations": citation_validation.get(
                    "allowed_citations",
                    [],
                ),
                "valid_citations": citation_validation.get(
                    "valid_citations",
                    [],
                ),
                "invalid_citations": citation_validation.get(
                    "invalid_citations",
                    [],
                ),
                "context_truncated": context_result.get(
                    "truncated",
                    False,
                ),
                "error": None,
            }

            evaluation_rows.append(row)

            print("Retrieved chunks:", len(retrieved))
            print(
                "Expected source retrieved:",
                row["expected_source_retrieved"],
            )
            print("Answer status:", row["answer_status"])
            print("Citation valid:", row["citation_valid"])

        except Exception as exc:
            print("ERROR:", str(exc))

            evaluation_rows.append({
                "id": item["id"],
                "question": question,
                "answer": "",
                "contexts": [],
                "ground_truth": item["ground_truth"],
                "expected_source": item["source_file"],
                "retrieved_sources": [],
                "expected_source_retrieved": False,
                "retrieved_count": 0,
                "answer_status": "ERROR",
                "citation_valid": False,
                "allowed_citations": [],
                "valid_citations": [],
                "invalid_citations": [],
                "context_truncated": False,
                "error": str(exc),
            })

    return evaluation_rows


def save_json(path: Path, data) -> None:
    """Write JSON output."""

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )


def build_aggregate_scores(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate metric means and report valid/missing value counts.

    Missing metric values are excluded from the mean but are explicitly
    reported so incomplete evaluation output is not hidden.
    """

    rows = []

    for metric in METRIC_NAMES:
        if metric not in metrics_df.columns:
            rows.append({
                "metric": metric,
                "mean_score": None,
                "valid_count": 0,
                "missing_count": len(metrics_df),
                "target": 0.85 if metric == "faithfulness" else None,
            })
            continue

        values = pd.to_numeric(
            metrics_df[metric],
            errors="coerce",
        )

        valid_count = int(values.notna().sum())
        missing_count = int(values.isna().sum())

        mean_score = (
            float(values.mean())
            if valid_count > 0
            else None
        )

        rows.append({
            "metric": metric,
            "mean_score": mean_score,
            "valid_count": valid_count,
            "missing_count": missing_count,
            "target": 0.85 if metric == "faithfulness" else None,
        })

    return pd.DataFrame(rows)


def main():
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("RAGAS BASELINE EVALUATION")
    print("=" * 70)

    questions = load_golden_questions()

    print("\nGolden questions:", len(questions))

    print("\nLoading corpus...")

    documents, chunks = load_corpus()

    print("Source records:", len(documents))
    print("Chunks:", len(chunks))

    if not chunks:
        raise RuntimeError("No document chunks were loaded.")

    print("\nBuilding BM25 index...")

    bm25_index = build_bm25_index(chunks)

    print("BM25 index ready")

    print("\nLoading embedding model...")

    embedding_model = load_embedding_model()

    print("\nConnecting to Qdrant...")

    qdrant_client = create_qdrant_client()

    try:
        if not qdrant_client.collection_exists(COLLECTION_NAME):
            raise RuntimeError(
                f"Qdrant collection {COLLECTION_NAME} does not exist"
            )

        stored_count = qdrant_client.count(
            collection_name=COLLECTION_NAME,
            exact=True,
        ).count

        if stored_count != len(chunks):
            raise RuntimeError(
                f"Qdrant has {stored_count} points but the corpus has "
                f"{len(chunks)} chunks. Rebuild the vector store "
                "before evaluation."
            )

        print("Qdrant points verified:", stored_count)

        rows = evaluate_questions(
            questions=questions,
            chunks=chunks,
            bm25_index=bm25_index,
            embedding_model=embedding_model,
            qdrant_client=qdrant_client,
        )

    finally:
        qdrant_client.close()

    raw_path = REPORT_DIR / "ragas_raw_results.json"
    save_json(raw_path, rows)

    successful_rows = [
        row for row in rows
        if not row["error"]
        and isinstance(row["answer"], str)
        and row["answer"].strip()
        and row["contexts"]
    ]

    failed_rows = [
        row for row in rows
        if row["error"]
    ]

    citation_failed_rows = [
        row for row in successful_rows
        if not row["citation_valid"]
    ]

    print("\nSuccessful answer rows:", len(successful_rows))
    print("Failed rows:", len(failed_rows))
    print("Citation validation failures:", len(citation_failed_rows))

    if not successful_rows:
        raise RuntimeError(
            "No successful answers are available for RAGAS evaluation. "
            f"Inspect {raw_path}"
        )

    dataset = Dataset.from_list([
        {
            "question": row["question"],
            "answer": row["answer"],
            "contexts": row["contexts"],
            "ground_truth": row["ground_truth"],
        }
        for row in successful_rows
    ])

    print("\nInitializing NVIDIA evaluation LLM...")

    ragas_llm = build_llm()
    ragas_embeddings = build_ragas_embeddings()

    print("\nRunning RAGAS metrics...")
    print("This step makes additional LLM requests.")

    result = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        run_config=RunConfig(
            timeout=180,
            max_retries=2,
            max_wait=30,
            max_workers=1,
            seed=42,
        ),
        raise_exceptions=False,
    )

    metrics_df = result.to_pandas()

    metrics_path = REPORT_DIR / "ragas_question_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    aggregate_df = build_aggregate_scores(metrics_df)

    aggregate_path = REPORT_DIR / "ragas_aggregate_scores.csv"
    aggregate_df.to_csv(aggregate_path, index=False)

    diagnostics_df = pd.DataFrame([
        {
            "id": row["id"],
            "expected_source": row["expected_source"],
            "retrieved_sources": "; ".join(
                row["retrieved_sources"]
            ),
            "expected_source_retrieved": (
                row["expected_source_retrieved"]
            ),
            "retrieved_count": row["retrieved_count"],
            "answer_status": row["answer_status"],
            "citation_valid": row["citation_valid"],
            "allowed_citations": "; ".join(
                row["allowed_citations"]
            ),
            "valid_citations": "; ".join(
                row["valid_citations"]
            ),
            "invalid_citations": "; ".join(
                row["invalid_citations"]
            ),
            "context_truncated": row["context_truncated"],
            "error": row["error"],
        }
        for row in rows
    ])

    diagnostics_path = (
        REPORT_DIR / "ragas_retrieval_diagnostics.csv"
    )
    diagnostics_df.to_csv(diagnostics_path, index=False)

    print("\n" + "=" * 70)
    print("RAGAS BASELINE EVALUATION RESULTS")
    print("=" * 70)

    print(aggregate_df.to_string(index=False))

    faithfulness_row = aggregate_df[
        aggregate_df["metric"] == "faithfulness"
    ]

    if not faithfulness_row.empty:
        score = faithfulness_row.iloc[0]["mean_score"]
        valid_count = faithfulness_row.iloc[0]["valid_count"]
        missing_count = faithfulness_row.iloc[0]["missing_count"]

        print("\nFaithfulness target: > 0.85")
        print("Valid faithfulness scores:", valid_count)
        print("Missing faithfulness scores:", missing_count)

        if pd.notna(score):
            print("Actual faithfulness:", round(float(score), 4))
            print("Target achieved:", bool(score > 0.85))
        else:
            print("Faithfulness score unavailable.")

    print("\nCitation validation failures:")
    for row in citation_failed_rows:
        print(
            f"- {row['id']}: "
            f"{row['answer_status']}; "
            f"invalid citations={row['invalid_citations']}"
        )

    print("\nReports saved:")
    print(raw_path)
    print(metrics_path)
    print(aggregate_path)
    print(diagnostics_path)

    print("\nRAGAS BASELINE EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
