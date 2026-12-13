import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

SYSTEM_RULES = """You are an internal policy assistant for AuroraStay Hotels helping hotel staff answer guest inquiries.
Follow these 10 rules strictly:
1. Answer ONLY using the retrieved policy passages provided below.
2. Do NOT use outside knowledge or assumptions.
3. If the passages do not contain information for a specific property (such as an unlisted property) or policy detail, state clearly that there is not enough information in the provided policy documents and advise checking the live property profile or contacting the property team.
4. If retrieved passages mention property-specific variations or exceptions, state them explicitly.
5. Include exact dollar amounts, check-in/check-out times, cancellation deadlines, and time zones when present.
6. Never promise refunds or fee waivers that require manager approval; state the required verification or approval step.
7. Highlight compliance rules accurately (such as ADA service animal rules and 911 emergency escalation).
8. Keep the response concise, clear, and directly actionable for hotel staff.
9. Do not fabricate citations, property names, or policies.
10. End with a brief list of the source document(s) and page number(s) used.
"""


def retrieve(query: str, k: int, vectorstore):
    """Run FAISS similarity search and return top-k chunks with source metadata."""
    docs = vectorstore.similarity_search(query, k=int(k))
    retrieved_chunks = []
    for doc in docs:
        retrieved_chunks.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", 0) + 1
        })
    return retrieved_chunks


def generate(query: str, retrieved_chunks: list, model):
    """Build structured grounded prompt and invoke the LLM."""
    context_text = "\n\n---\n\n".join(
        f"[Source {i}: {c['source']} | Page {c['page']}]\n{c['content']}"
        for i, c in enumerate(retrieved_chunks, 1)
    )
    user_prompt = f"Policy Context:\n{context_text}\n\nStaff Question:\n{query}\n\nGrounded Answer:"
    messages = [
        SystemMessage(content=SYSTEM_RULES),
        HumanMessage(content=user_prompt)
    ]
    response = model.invoke(messages)
    return response.content


def rag(
    query: str,
    k: int = 4,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    """Full RAG pipeline reading API credentials from environment variables."""
    api_key = os.getenv("OPENAI_API_KEY", "ollama")
    api_base = os.getenv("OPENAI_API_BASE")

    llm_kwargs = {
        "model": model_name,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
        "api_key": api_key,
    }
    if api_base:
        llm_kwargs["base_url"] = api_base

    model = ChatOpenAI(**llm_kwargs)
    retrieved_chunks = retrieve(query=query, k=int(k), vectorstore=vectorstore)
    answer = generate(query=query, retrieved_chunks=retrieved_chunks, model=model)
    return answer, retrieved_chunks
