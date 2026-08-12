"""
Interface terminal du pipeline RAG : pose des questions sur document.pdf
en boucle, dans la console.
"""

from rag_core import load_vectorstore, get_llm, answer_question


def main():
    vectorstore = load_vectorstore()
    llm = get_llm()

    print("\n--- Pipeline RAG prêt. Tape 'exit' pour quitter. ---\n")
    while True:
        question = input("Ta question : ")
        if question.lower() in ("exit", "quit"):
            break

        answer, docs = answer_question(question, vectorstore, llm)

        print("\n--- Extraits utilisés ---")
        for i, doc in enumerate(docs, 1):
            print(f"[{i}] {doc.page_content[:200]}...")
        print("--------------------------\n")

        print("Réponse :", answer)
        print(f"\n(Sources utilisées : {len(docs)} extrait(s) du document)\n")


if __name__ == "__main__":
    main()