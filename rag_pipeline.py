
from typing import TypedDict

from langgraph.graph import StateGraph, START, END


class GraphState(TypedDict):
    question: str
    context: str
    answer: str
    language: str


def build_rag_graph(vectorstore, llm):

    # Retrieve content separately from every uploaded PDF
    def retrieve(state: GraphState):

        all_data = vectorstore.get(
            include=["metadatas"]
        )

        sources = set()

        for metadata in all_data["metadatas"]:
            source = metadata.get("source")

            if source:
                sources.add(source)

        context_parts = []

        for source in sources:

            docs = vectorstore.similarity_search(
                state["question"],
                k=5,
                filter={"source": source}
            )

            for doc in docs:

                page = doc.metadata.get("page", 0) + 1

                context_parts.append(
                    f"PDF: {source}\n"
                    f"Page: {page}\n"
                    f"Content:\n{doc.page_content}"
                )

        return {
            "context": "\n\n".join(context_parts)
        }

    # Generate answer using Groq
    def generate_answer(state: GraphState):

        if not state["context"].strip():
            return {
                "answer": "I don't know based on the provided PDFs."
            }

        prompt = f"""
You are an advanced AI Multi-PDF Assistant.

Answer using ONLY the information in the PDF context.

Answer in {state['language']}.

Instructions:
1. Check information from every uploaded PDF.
2. Combine relevant information from multiple PDFs.
3. Compare similarities and differences when asked.
4. Do not invent information.
5. Mention PDF filename and page number.
6. If information is unavailable, say:
   "I don't know based on the provided PDFs."
7. Use headings and bullet points where useful.
8. Keep technical terms in English where appropriate.

PDF CONTEXT:

{state['context']}

USER QUESTION:

{state['question']}

ANSWER:
"""

        response = llm.invoke(prompt)

        return {
            "answer": response.content
        }

    workflow = StateGraph(GraphState)

    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate_answer", generate_answer)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "generate_answer")
    workflow.add_edge("generate_answer", END)

    return workflow.compile()
