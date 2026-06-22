import streamlit as st
import json
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama

st.set_page_config(page_title="AI PDF Quiz Generator")
st.title("AI PDF Quiz Generator")


def process_pdf(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(docs)

    return docs, chunks


uploaded_file = st.file_uploader(
    "Upload a PDF", type="pdf"
)

if uploaded_file is not None:

    pdf_path = uploaded_file.name

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success(f"Uploaded: {uploaded_file.name}")

    if st.button("Generate Quiz"):

        docs, chunks = process_pdf(pdf_path)

        st.write(f"Pages: {len(docs)}")
        st.write(f"Chunks: {len(chunks)}")

        context = "\n\n".join(
            [chunk.page_content for chunk in chunks[:5]]
        )

        llm = ChatOllama(
            model="llama3.2",
            temperature=0.3
        )

        prompt = f"""
Generate 5 multiple choice questions.
Rules:
- Exactly 4 options per question
- Return ONLY valid JSON
- Answer should be A, B, C or D

Format:
[
  {{
    "question": "...",
    "options": ["...", "...", "...", "..."],
    "answer": "A"
  }}
]

Content:
{context}
"""

        response = llm.invoke(prompt)

        try:
            raw_text = response.content

            if "```json" in raw_text:
                raw_text = raw_text.replace("```json", "")
                raw_text = raw_text.replace("```", "")

            start = raw_text.find("[")
            end = raw_text.rfind("]") + 1

            json_text = raw_text[start:end]

            quiz_data = json.loads(json_text)

            st.session_state["quiz_data"] = quiz_data

            st.success("Quiz Generated Successfully")

        except Exception as e:
            st.error(f"JSON Parsing Error: {e}")


if "quiz_data" in st.session_state:

    quiz_data = st.session_state["quiz_data"]

    st.subheader("Quiz")

    user_answers = []

    for i, q in enumerate(quiz_data):

        options_with_placeholder = ["Select an answer"] + q["options"]

        answer = st.radio(
            f"Q{i+1}. {q['question']}",
            options_with_placeholder,
            index=0,
            key=f"question_{i}"
        )

        user_answers.append(answer)

    if st.button("Submit Quiz"):

        if "Select an answer" in user_answers:
            st.warning("Please answer all questions before submitting.")
        else:
            score = 0

            for q, user_ans in zip(quiz_data, user_answers):

                correct_option = ord(q["answer"]) - ord("A")
                correct_text = q["options"][correct_option]

                if user_ans == correct_text:
                    score += 1

            st.success(f"Your Score: {score}/{len(quiz_data)}")

            st.subheader("Results")

            for q, user_ans in zip(quiz_data, user_answers):

                correct_option = ord(q["answer"]) - ord("A")
                correct_text = q["options"][correct_option]

                if user_ans == correct_text:
                    st.success(f"✔ {q['question']}")
                else:
                    st.error(f"✘ {q['question']}")
                    st.write(f"Your Answer: {user_ans}")
                    st.write(f"Correct Answer: {correct_text}")