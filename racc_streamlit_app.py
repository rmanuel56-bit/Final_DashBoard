"""RACC Decision Tree Graph App.
Run with: streamlit run racc_streamlit_app.py
"""
from datetime import date
import hashlib
import pandas as pd
import streamlit as st

from part_2_data import REQUIRED, prepare_data
from part_3_models import classification_analysis

def main():
    st.set_page_config(page_title="RACC Decision Tree", page_icon="🌳", layout="wide")
    st.title("🌳 RACC Decision Tree Analysis")
    st.write("Upload the RACC accident-record CSV file to generate a visual decision tree.")

    st.markdown("""
    <style>
    .upload-panel {
        border: 2px dashed #1685d5; border-radius: 14px;
        padding: 22px 24px; background: rgba(22,133,213,.08);
        margin: 12px 0 18px 0;
    }
    .upload-heading {font-size: 1.25rem; font-weight: 700; margin-bottom: 5px;}
    div[data-testid="stFileUploader"] {
        border: 2px solid #1685d5; border-radius: 12px;
        padding: 14px; background: rgba(22,133,213,.06);
    }
    div[data-testid="stFileUploader"] button {
        background: #0878c9; color: white; font-weight: 700;
        border: 0; border-radius: 8px; padding: .55rem 1rem;
    }
    div[data-testid="stFileUploader"] button:hover {
        background: #005a9c; color: white;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="upload-panel"><div class="upload-heading">Step 1 — Upload your dataset</div><div>Choose your RACC CSV file below. The upload area is highlighted for easy access.</div></div>', unsafe_allow_html=True)
    upload = st.file_uploader("Browse and upload CSV dataset", type=["csv"], key="racc_upload")

    with st.expander("Optional CSV settings"):
        apply_fixes = st.checkbox("Apply documented provisional date corrections", True)
        encoding = st.selectbox("File encoding", ["utf-8-sig", "utf-8", "cp1252", "latin-1"])
        separator_label = st.selectbox("CSV separator", ["Comma (,)", "Semicolon (;)", "Tab"])
        separator = {"Comma (,)": ",", "Semicolon (;)": ";", "Tab": "\t"}[separator_label]

    if upload is None:
        st.info("Upload a CSV file to continue.")
        with st.expander("Required CSV columns"):
            st.code(", ".join(REQUIRED))
        return

    signature = hashlib.sha256(upload.getvalue() + str((apply_fixes, encoding, separator)).encode()).hexdigest()
    cached = st.session_state.get("racc_tree_result")
    if st.session_state.get("racc_signature") != signature:
        st.session_state.pop("racc_tree_result", None)
        try:
            with st.spinner("Reading and preparing the dataset..."):
                prepared = prepare_data(upload.getvalue(), apply_fixes, encoding, separator)
            st.session_state["racc_prepared"] = prepared
            st.session_state["racc_signature"] = signature
        except Exception as exc:
            st.error(f"Could not read this dataset: {exc}")
            return

    prepared = st.session_state["racc_prepared"]
    clean = prepared["clean"]
    st.success(f"Dataset uploaded: {upload.name} · {len(clean):,} records")
    st.caption("The tree classifies records into minor/no injury and major/fatal groups. It is an exploratory model, not a substitute for verified road-safety assessment.")

    if st.button("🌳 Generate Decision Tree Graph", type="primary", use_container_width=True):
        try:
            with st.spinner("Training the decision tree and creating the graph..."):
                st.session_state["racc_tree_result"] = classification_analysis(clean)
        except Exception as exc:
            st.error(f"Decision tree could not be generated: {exc}")
            with st.expander("Error details"):
                st.exception(exc)
            return

    result = st.session_state.get("racc_tree_result")
    if result:
        st.divider()
        st.subheader("Decision Tree Graph")
        st.caption("Each box is a decision node. Follow the True/False branches to reach a predicted injury-severity class.")
        st.graphviz_chart(result["tree_dot"], use_container_width=True)
        st.caption("The displayed tree is a shallow reference tree (maximum depth 3) trained on the eligible development records.")

if __name__ == "__main__":
    main()
