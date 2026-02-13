import streamlit as st
import requests
import os

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Chat System", page_icon="🤖")

st.title("🤖 RAG Chat System")

with st.sidebar:
    st.header("📄 Upload Document")
    uploaded_file = st.file_uploader("Choose a file", type=['pdf', 'txt'])
    
    if uploaded_file and st.button("Index Document"):
        with st.spinner("Indexing..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
            response = requests.post(f"{API_URL}/index", files=files)
            
            if response.status_code == 200:
                result = response.json()
                st.success(f"✅ Indexed {result['chunks_indexed']} chunks from {result['filename']}")
            else:
                st.error(f"❌ Error: {response.text}")

st.header("💬 Chat")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if query := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = requests.post(
                f"{API_URL}/chat",
                json={"query": query, "top_k": 3}
            )
            
            if response.status_code == 200:
                result = response.json()
                answer = result["answer"]
                st.markdown(answer)
                
                with st.expander("📚 Sources"):
                    for i, source in enumerate(result["sources"], 1):
                        st.text(f"{i}. Score: {source['score']:.3f}")
                        st.text(source["text"])
                        st.divider()
                
                st.session_state.messages.append({"role": "assistant", "content": answer})
            else:
                st.error(f"❌ Error: {response.text}")
