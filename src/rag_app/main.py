from rag_app.ingestion import ingest_documents
from rag_app.generator import generate_answer
from rag_app.database import get_collection

def main():
    print("\n===== RAG APPLICATION =====")
    while True:
        print("\n1. Ingest Documents")
        print("2. Ask Question")
        print("3. Show Database Statistics")
        print("4. Exit")
        choice = input("\nSelect option: ").strip()
        if choice == "1":
            ingest_documents()
        elif choice == "2":
            question = input(
                "\nEnter your question: "
            ).strip()
            if not question:
                print("Please enter a question.")
                continue
            result = generate_answer(question)
            print("\n===== ANSWER =====")
            print(result["answer"])
            print("\n===== SOURCES =====")
            for source in result["sources"]:
                print(
                    f"File: {source['source']} | "
                    f"Page: {source['page']}"
                )
        elif choice == "3":
            collection = get_collection()
            print(
                "\nTotal stored chunks:",
                collection.count()
            )
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid option.")


if __name__ == "__main__":
    main()
