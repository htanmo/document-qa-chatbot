import streamlit as st

from pdf_loader import load_pdf
from rag import create_qa_chain


def main():
    st.set_page_config(page_title="AI Document Assistant", layout="wide")
    st.title("AI Document Assistant")

    uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")
    if uploaded_file is not None:
        documents = load_pdf(uploaded_file)
        qa_chain = create_qa_chain(documents)

        question = st.text_input("Ask a question about the document:")
        if st.button("Ask"):
            if question:
                result = qa_chain.invoke(question)
                st.subheader("Answer:")
                st.write(result.content)


if __name__ == "__main__":
    main()
