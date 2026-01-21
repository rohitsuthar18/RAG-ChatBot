# app.py
# from utils.retriever import DocumentRetriever
from langchain_huggingface import ChatHuggingFace
from langchain_huggingface import HuggingFaceEndpoint
# retriever = DocumentRetriever()
# retriever.load_documents()
# retriever.create_index()
import getpass
import os

os.environ["HUGGINGFACEHUB_API_TOKEN"] = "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"
# generator = ChatHuggingFace("text-generation", model="mistralai/Mistral-7B-Instruct-v0.1")
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    max_new_tokens=512,
    do_sample=False,
    repetition_penalty=1.03,
    provider="auto",  # let Hugging Face choose the best provider for you
)

chat_model = ChatHuggingFace(llm=llm)
def answer_query(query):
    docs = retriever.retrieve(query)
    context = "\n\n".join(docs)
    prompt = f"""Answer the question based on the context:\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"""

    result = generator(prompt, max_new_tokens=200)[0]['generated_text']
    return result.split("Answer:")[-1].strip()

    # while True:
    #     user_input = input("Ask a question (type 'exit' to quit): ")
    #     if user_input.lower() == "exit":
    #         break
    #     answer = answer_query(user_input)
    #     print("Answer:", answer)
res = chat_model.invoke("How do I install the SmartHome Thermostat?.")
print(res.content)
