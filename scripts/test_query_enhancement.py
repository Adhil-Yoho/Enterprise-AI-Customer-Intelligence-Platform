from src.rag.query_enhancer import (
    rewrite_query,
    generate_hypothetical_document,
)


def main():
    original_query = (
        "How many days of annual leave do employees receive?"
    )

    print("=" * 65)
    print("QUERY REWRITING AND HYDE TEST")
    print("=" * 65)

    print("\n1. ORIGINAL QUESTION")
    print(original_query)

    print("\n2. QUERY REWRITING")
    rewritten_query = rewrite_query(original_query)
    print(rewritten_query)

    print("\n3. HYDE HYPOTHETICAL PASSAGE")
    hypothetical_document = generate_hypothetical_document(
        original_query
    )
    print(hypothetical_document)

    print("\n4. VALIDATION")
    print("Original query:", bool(original_query))
    print("Rewritten query:", bool(rewritten_query))
    print("Hypothetical passage:", bool(hypothetical_document))

    print("\nIMPORTANT")
    print(
        "The hypothetical passage is only a retrieval aid "
        "It is not factual evidence"
    )

    print("\nQUERY ENHANCEMENT TEST COMPLETED")


if __name__ == "__main__":
    main()
