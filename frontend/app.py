"""Chat UI for the ESG compliance assistant.

A separate process from the FastAPI backend -- talks to it over HTTP,
same as the curl commands used to test /ask directly.
"""

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.title("ESG Compliance Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if prompt := st.chat_input("Ask a question about the ingested documents"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    response = requests.post(f"{API_URL}/ask", json={"question": prompt, "top_k": 5})
    data = response.json()
    answer = data["answer"]
    citations = data["citations"]

    with st.chat_message("assistant"):
        st.write(answer)
        if citations:
            with st.expander("Citations"):
                for c in citations:
                    st.write(f"**{c['document_title']}**: {c['cited_text']}")

    st.session_state.messages.append({"role": "assistant", "content": answer})
