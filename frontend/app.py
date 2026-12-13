import os
import requests
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="AuroraStays QnA - Staff Policy Assistant",
    layout="wide"
)

DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:7860").rstrip("/")

st.title("AuroraStays QnA - Staff Policy Assistant")
st.caption("Ask natural-language policy questions grounded strictly in AuroraStay hotel documentation.")

with st.sidebar:
    st.header("RAG Configuration")
    backend_url = st.text_input("Backend API URL", value=DEFAULT_BACKEND_URL).rstrip("/")
    k_val = st.slider("Number of Chunks (k)", min_value=1, max_value=10, value=4, step=1)
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1)
    top_p = st.slider("Top-p", min_value=0.1, max_value=1.0, value=1.0, step=0.05)
    max_tokens = st.slider("Max Tokens", min_value=128, max_value=1024, value=512, step=64)
    model_name = st.text_input("LLM Model Name", value="gpt-4o-mini")
    response_mode = st.radio(
        "Response Mode",
        options=["Answer + Relevant Chunks", "Answer only"]
    )
    st.markdown("---")
    st.markdown("**Author:** Gummadipudi Raghava")
    st.markdown("**Project:** AuroraStays QnA (POC)")

tab_single, tab_batch = st.tabs(["Single Query", "Batch Query"])

with tab_single:
    st.subheader("Single Policy Query")
    query = st.text_area(
        "Enter your question:",
        placeholder="Example: What is the pet charge at ASH-CHI Loop?",
        height=100
    )
    if st.button("Submit", type="primary"):
        if not query.strip():
            st.warning("Please enter a question.")
        else:
            endpoint = "/v1/answer_with_relevant_chunks" if response_mode == "Answer + Relevant Chunks" else "/v1/answer"
            payload = {
                "query": query.strip(),
                "k": k_val,
                "model_name": model_name,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens
            }
            with st.spinner("Querying AuroraStay backend..."):
                try:
                    resp = requests.post(f"{backend_url}{endpoint}", json=payload, timeout=90)
                    if resp.status_code == 200:
                        data = resp.json()
                        st.markdown("### Answer")
                        st.success(data.get("answer", ""))
                        if response_mode == "Answer + Relevant Chunks":
                            st.markdown("### Supporting Source Chunks")
                            for idx, ch in enumerate(data.get("relevant_chunks", []), 1):
                                with st.expander(f"Source {idx}: {ch['source']} (Page {ch['page']})"):
                                    st.write(ch["content"])
                    else:
                        st.error(f"Backend returned HTTP {resp.status_code}: {resp.text}")
                except requests.exceptions.ConnectionError:
                    st.error("Connection failed. Verify the backend container is running and the Backend API URL is correct.")
                except Exception as e:
                    st.error(f"Unexpected error: {e}")

with tab_batch:
    st.subheader("Batch Policy Queries (CSV / Excel)")
    uploaded_file = st.file_uploader("Upload CSV or Excel containing a 'question' column", type=["csv", "xlsx"])
    if uploaded_file is not None:
        df_in = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
        st.write(f"Loaded {len(df_in)} rows.")
        st.dataframe(df_in.head(), use_container_width=True)

        q_col = next((c for c in df_in.columns if "question" in c.lower() or "query" in c.lower()), None)
        if q_col is None:
            st.error("No 'question' or 'query' column found in uploaded file.")
        elif st.button("Run Batch Inference", type="primary"):
            out_rows = []
            progress = st.progress(0)
            questions = df_in[q_col].dropna().astype(str).tolist()
            for i, q in enumerate(questions):
                payload = {
                    "query": q.strip(),
                    "k": k_val,
                    "model_name": model_name,
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_tokens": max_tokens
                }
                try:
                    r = requests.post(f"{backend_url}/v1/answer_with_relevant_chunks", json=payload, timeout=90)
                    if r.status_code == 200:
                        d = r.json()
                        srcs = "; ".join(f"{c['source']} (p.{c['page']})" for c in d.get("relevant_chunks", []))
                        out_rows.append({"Question": q, "Answer": d.get("answer", ""), "Sources": srcs})
                    else:
                        out_rows.append({"Question": q, "Answer": f"HTTP {r.status_code}", "Sources": ""})
                except Exception as e:
                    out_rows.append({"Question": q, "Answer": f"Error: {e}", "Sources": ""})
                progress.progress((i + 1) / len(questions))

            out_df = pd.DataFrame(out_rows)
            st.success(f"Processed {len(out_df)} queries.")
            st.dataframe(out_df, use_container_width=True)
            st.download_button(
                "Download Batch Results CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="aurorastay_batch_results.csv",
                mime="text/csv"
            )
