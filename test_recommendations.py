import pandas as pd
import numpy as np
from dotenv import load_dotenv

import gradio as gr
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

load_dotenv()

books = pd.read_csv("books_with_categories.csv")
books["large_thumbnail"] = books["thumbnail"] + "&fife=w800"
books["large_thumbnail"] = np.where(
    books["large_thumbnail"].isna(),
    "cover-not-found.jpg",
    books["large_thumbnail"],
)

# Load book descriptions as individual documents
documents = []
with open("tagged_description.txt", "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            documents.append(Document(page_content=line))

# Create HuggingFace embeddings
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": False}
)

# Create Chroma vector store
print("Creating Chroma vector store...")
db_books = Chroma.from_documents(documents, embedding_model)
print("Chroma vector store created.")

def retrieve_semantic_recommendations(
        query: str,
        category: str = None,
        tone: str = None,
        initial_top_k: int = 50,
        final_top_k: int = 16,
) -> pd.DataFrame:

    recs = db_books.similarity_search(query, k=initial_top_k)
    print(f"Similarity search returned {len(recs)} results")
    if recs:
        print(f"First rec: {recs[0].page_content[:100]}")
    books_list = [int(rec.page_content.strip('"').split()[0]) for rec in recs]
    print(f"Extracted ISBNs: {books_list[:5]}")
    book_recs = books[books["isbn13"].isin(books_list)].head(initial_top_k)
    print(f"Books found in CSV: {len(book_recs)}")

    if category != "All":
        book_recs = book_recs[book_recs["simple_categories"] == category].head(final_top_k)
        print(f"After category filter: {len(book_recs)}")
    else:
        book_recs = book_recs.head(final_top_k)

    if tone == "Happy":
        book_recs.sort_values(by="joy", ascending=False, inplace=True)
    elif tone == "Surprising":
        book_recs.sort_values(by="surprise", ascending=False, inplace=True)
    elif tone == "Angry":
        book_recs.sort_values(by="anger", ascending=False, inplace=True)
    elif tone == "Suspenseful":
        book_recs.sort_values(by="fear", ascending=False, inplace=True)
    elif tone == "Sad":
        book_recs.sort_values(by="sadness", ascending=False, inplace=True)

    return book_recs

# Test the function
if __name__ == "__main__":
    result = retrieve_semantic_recommendations("A story about forgiveness", "All", "All")
    print(f"Final recommendations: {len(result)}")
    print(result.head())
