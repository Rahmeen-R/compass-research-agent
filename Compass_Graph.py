"""
Compass - my multi-agent research assistant, built with LangGraph.

Simple queries get answered straight away by Gemini.
Complex ones go through: PDF retrieval (FAISS + embeddings) -> web search ->
synthesis -> reflection, and it loops back to web search if the reflection
step thinks the answer isn't good enough yet (capped so it can't loop forever).
"""

from typing import TypedDict, Literal
import os

from dotenv import load_dotenv
import google.generativeai as genai

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.tools import DuckDuckGoSearchRun

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# after 2 failed reflection checks just go with whatever we have, don't loop forever
MAX_REFLECTION_LOOPS = 2


class GraphState(TypedDict):
    query: str
    classification: str
    retrieved_docs: str
    final_answer: str
    is_complete: bool
    loop_count: int


# --------------------------------------------------------------------
# Build the FAISS index ONCE when the module loads, instead of re-reading
# and re-chunking the PDF on every single query (that would be really slow
# and pointless since the PDF doesn't change between queries).
# --------------------------------------------------------------------
print("Loading knowledge base and building FAISS index...")

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

pdf_pages = PyPDFLoader("knowledge_base.pdf").load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(pdf_pages)

vectorstore = FAISS.from_documents(chunks, embedding_model)

print(f"Indexed {len(chunks)} chunks from knowledge_base.pdf")


def router_node(state: GraphState) -> GraphState:
    # cheap/fast model just to decide simple vs complex, no need for the big model here
    prompt = f"""Classify this query as either "simple" or "complex".
    "simple" = general knowledge, definitions, basic facts
    "complex" = needs research, recent events, detailed analysis
    Query: {state["query"]}
    Respond with only one word: simple or complex"""

    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    state["classification"] = response.text.strip().lower()
    return state


def direct_answer_node(state: GraphState) -> GraphState:
    # simple query -> no retrieval, no web search, just answer it
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(state["query"])
    state["final_answer"] = response.text
    state["is_complete"] = True
    return state


def retrieval_node(state: GraphState) -> GraphState:
    """Looks through knowledge_base.pdf using embeddings (FAISS index built
    at startup) and pulls out the most relevant chunks for the query.
    Since it's based on meaning and not exact words, a query like "car"
    can still match a chunk that talks about "automobile".
    """
    results = vectorstore.similarity_search(state["query"], k=3)
    state["retrieved_docs"] = "\n".join(doc.page_content for doc in results)
    return state


def web_search_node(state: GraphState) -> GraphState:
    search = DuckDuckGoSearchRun()
    web_results = search.run(state["query"])

    if state["loop_count"] == 0:
        # first pass - keep the PDF context and add web results on top
        state["retrieved_docs"] = state["retrieved_docs"] + "\n" + web_results
    else:
        # we're looping back because reflection wasn't happy - swap in fresh
        # results instead of stacking more text on top of the old stuff
        state["retrieved_docs"] = web_results

    return state


def synthesis_node(state: GraphState) -> GraphState:
    prompt = f"""Using the following information, answer the question comprehensively.

    Information: {state["retrieved_docs"]}

    Question: {state["query"]}

    Answer:"""

    # bigger model here since this step actually needs to reason over everything
    model = genai.GenerativeModel("gemini-2.5-pro")
    response = model.generate_content(prompt)
    state["final_answer"] = response.text
    return state


def reflection_node(state: GraphState) -> GraphState:
    prompt = f"""Does this answer fully address the question? Reply only "yes" or "no".

    Question: {state["query"]}
    Answer: {state["final_answer"]}"""

    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    state["is_complete"] = "yes" in response.text.strip().lower()
    return state


def router_after_classification(state: GraphState) -> Literal["direct_answer", "retrieval"]:
    if state["classification"] == "simple":
        return "direct_answer"
    return "retrieval"


def route_after_reflection(state: GraphState) -> Literal["web_search", "end"]:
    if state["is_complete"] or state["loop_count"] >= MAX_REFLECTION_LOOPS:
        return "end"
    state["loop_count"] += 1
    return "web_search"


# building the graph - nodes first, then wire up how they connect
from langgraph.graph import StateGraph, END

workflow = StateGraph(GraphState)

workflow.add_node("router", router_node)
workflow.add_node("direct_answer", direct_answer_node)
workflow.add_node("retrieval", retrieval_node)
workflow.add_node("web_search", web_search_node)
workflow.add_node("synthesis", synthesis_node)
workflow.add_node("reflection", reflection_node)

workflow.set_entry_point("router")

workflow.add_conditional_edges(
    "router",
    router_after_classification,
    {
        "direct_answer": "direct_answer",
        "retrieval": "retrieval",
    },
)

workflow.add_edge("direct_answer", END)
workflow.add_edge("retrieval", "web_search")
workflow.add_edge("web_search", "synthesis")
workflow.add_edge("synthesis", "reflection")

workflow.add_conditional_edges(
    "reflection",
    route_after_reflection,
    {
        "web_search": "web_search",
        "end": END,
    },
)

app = workflow.compile()


if __name__ == "__main__":
    user_query = input("Ask any question: ")
    initial_state = {
        "query": user_query,
        "classification": "",
        "retrieved_docs": "",
        "final_answer": "",
        "is_complete": False,
        "loop_count": 0,
    }
    result = app.invoke(initial_state)
    print(result["final_answer"])
