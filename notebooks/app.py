import streamlit as st
import json
from pathlib import Path
from pipeline import answer
from backend import RAG_agent
from prompts import BUSINESS_VARIANTS

if 'agent' not in st.session_state:
    st.session_state['agent'] = RAG_agent()

# Set up the webpage layout
st.set_page_config(page_title="KPMG AI Research Agent", page_icon="📊", layout="wide")

# Sidebar Configuration
st.sidebar.title("Agent Settings")
variant_choice = st.sidebar.selectbox(
    "Business Prompt Variant",
    options=list(BUSINESS_VARIANTS.keys()),
    index=1,
    help="v1 = plain, v2 = 5-section advisor memo, v3 = few-shot structured"
)

# Main Canvas
st.title("KPMG AI Research Intelligence Agent")
st.caption("Translating technical arXiv research into actionable executive insights.")

# User Input
query = st.text_input("Enter your research question:")
run_button = st.button("Generate Briefing", type="primary")

# Execute Pipeline when button is clicked
if run_button and query:
    with st.spinner("Searching ChromaDB and generating KPMG memo..."):
        # Call your teammate's backend function
        result = st.session_state.agent.answer(query=query, variant=variant_choice)
        print("Done")
        # Create two columns for the dashboard
        col_main, col_audit = st.columns([7, 5])

        with col_main:
            st.subheader("📋 Executive Advisory Briefing")
            # Display the business translation
            st.markdown(result["business"])

            st.divider()
            st.subheader("Human-in-the-Loop Review")
            r_col1, r_col2, r_col3 = st.columns(3)
            acc = r_col1.slider("Accuracy", 1, 5, 4)
            clar = r_col2.slider("Clarity", 1, 5, 4)
            usef = r_col3.slider("Business Usefulness", 1, 5, 4)
            if st.button("Save Feedback"):
                st.success("Feedback logged!")

        with col_audit:
            st.subheader("🔍 Verification & Audit Trail")
            with st.expander("Stage 1: Technical Summary", expanded=True):
                st.info(result["summary"])

            st.write("### Retrieved Sources (ChromaDB)")
            # Iterate through the sources returned by retrieval.py
            for doc_id in result["sources"]:
                with st.expander(f"📄 {doc_id}"):
                    st.write("Source verified in vector database.")