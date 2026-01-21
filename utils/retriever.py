# utils/retriever.py
from sentence_transformers import SentenceTransformer
import os, pickle
import faiss

class DocumentRetriever:
    def __init__(self, index_path="vector_store/index.faiss"):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")  # Lightweight embedding model
        self.index_path = index_path
        self.index = None
        self.documents = []

    def load_documents(self, folder_path="data"):
        for filename in os.listdir(folder_path):
            with open(os.path.join(folder_path, filename), "r", encoding="utf-8") as file:
                self.documents.append(file.read())

    def create_index(self):
        embeddings = self.model.encode(self.documents)
        self.index = faiss.IndexFlatL2(embeddings.shape[1])
        self.index.add(embeddings)
        faiss.write_index(self.index, self.index_path)

        # Save documents too
        with open("vector_store/docs.pkl", "wb") as f:
            pickle.dump(self.documents, f)

    def retrieve(self, query, k=3):
        if self.index is None:
            self.index = faiss.read_index(self.index_path)
            with open("vector_store/docs.pkl", "rb") as f:
                self.documents = pickle.load(f)

        query_embedding = self.model.encode([query])
        _, indices = self.index.search(query_embedding, k)
        return [self.documents[i] for i in indices[0]]
