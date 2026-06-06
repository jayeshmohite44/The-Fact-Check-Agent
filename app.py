import streamlit as st
import pandas as pd

from fact_check import (
    extract_claims,
    extract_text_from_pdf,
    read_key,
    verify_claims,
)

st.set_page_config(page_title="Fact Check Agent", layout="wide")
st.title("Fact Check Agent")
st.caption("Upload a PDF, extract claims, and verify them with web evidence.")

with st.sidebar:
    st.header("API Configuration")
    llm_api_key = st.text_input("LLM API Key", type="password")
    llm_base_url = st.text_input("LLM Base URL", value="https://api.openai.com")
    llm_model = st.text_input("LLM Model", value="gpt-4o-mini")

    search_provider = st.selectbox("Search Provider", ["Serper", "Tavily"])
    search_api_key = st.text_input(f"{search_provider} API Key", type="password")

uploaded = st.file_uploader("Upload PDF", type=["pdf"])

if st.button("Verify Claims", type="primary"):
    if not uploaded:
        st.error("Please upload a PDF file.")
        st.stop()

    llm_key = read_key(llm_api_key, "LLM_API_KEY") or read_key(llm_api_key, "OPENAI_API_KEY")
    if search_provider == "Serper":
        search_key = read_key(search_api_key, "SERPER_API_KEY")
    else:
        search_key = read_key(search_api_key, "TAVILY_API_KEY")

    if not llm_key:
        st.error("Missing LLM API key (input or env: LLM_API_KEY / OPENAI_API_KEY).")
        st.stop()
    if not search_key:
        env_var = "SERPER_API_KEY" if search_provider == "Serper" else "TAVILY_API_KEY"
        st.error(f"Missing {search_provider} API key (input or env: {env_var}).")
        st.stop()

    with st.spinner("Extracting text from PDF..."):
        text = extract_text_from_pdf(uploaded.read())
    if not text:
        st.error("No readable text found in PDF.")
        st.stop()

    with st.spinner("Extracting factual claims with LLM..."):
        claims = extract_claims(text, llm_key, llm_model, llm_base_url)

    if not claims:
        st.warning("No factual claims were extracted.")
        st.stop()

    with st.spinner("Searching web evidence and verifying claims..."):
        rows = verify_claims(
            claims=claims,
            provider=search_provider,
            search_key=search_key,
            llm_key=llm_key,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
        )

    st.subheader("Verification Results")
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
