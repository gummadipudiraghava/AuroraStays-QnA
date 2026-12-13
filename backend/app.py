import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from rag_utils import retrieve, rag

app = Flask(__name__)

EMBEDDING_MODEL_NAME = "HarishMaths/Hotel-Policy-Embedding"
FAISS_INDEX_DIR = os.getenv("FAISS_INDEX_DIR", "faiss_index")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL_NAME", "gpt-4o-mini")

embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

vectorstore = FAISS.load_local(
    FAISS_INDEX_DIR,
    embedding_model,
    allow_dangerous_deserialization=True
)


@app.route("/", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "service": "AuroraStay QnA Backend API",
        "indexed_vectors": int(vectorstore.index.ntotal)
    }), 200


@app.route("/v1/relevant_chunks", methods=["POST"])
def relevant_chunks_endpoint():
    data = request.get_json(silent=True) or {}
    query = str(data.get("query", "")).strip()
    k = int(data.get("k", 3))
    if not query:
        return jsonify({"error": "Missing 'query' field."}), 400
    try:
        chunks = retrieve(query=query, k=k, vectorstore=vectorstore)
        return jsonify({"query": query, "k": k, "relevant_chunks": chunks}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/v1/answer_with_relevant_chunks", methods=["POST"])
def answer_with_relevant_chunks_endpoint():
    data = request.get_json(silent=True) or {}
    query = str(data.get("query", "")).strip()
    if not query:
        return jsonify({"error": "Missing 'query' field."}), 400
    k = int(data.get("k", 3))
    model_name = str(data.get("model_name", DEFAULT_MODEL))
    temperature = float(data.get("temperature", 0.0))
    top_p = float(data.get("top_p", 1.0))
    max_tokens = int(data.get("max_tokens", 512))
    try:
        answer, chunks = rag(
            query=query,
            k=k,
            model_name=model_name,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            vectorstore=vectorstore
        )
        return jsonify({
            "query": query,
            "answer": answer,
            "relevant_chunks": chunks,
            "parameters": {
                "k": k,
                "model_name": model_name,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens
            }
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/v1/answer", methods=["POST"])
def answer_only_endpoint():
    data = request.get_json(silent=True) or {}
    query = str(data.get("query", "")).strip()
    if not query:
        return jsonify({"error": "Missing 'query' field."}), 400
    k = int(data.get("k", 3))
    model_name = str(data.get("model_name", DEFAULT_MODEL))
    temperature = float(data.get("temperature", 0.0))
    top_p = float(data.get("top_p", 1.0))
    max_tokens = int(data.get("max_tokens", 512))
    try:
        answer, _ = rag(
            query=query,
            k=k,
            model_name=model_name,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            vectorstore=vectorstore
        )
        return jsonify({
            "query": query,
            "answer": answer,
            "parameters": {
                "k": k,
                "model_name": model_name,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens
            }
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
