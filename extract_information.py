from pymongo import MongoClient
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import MongoDBAtlasVectorSearch
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.document_loaders import DirectoryLoader
import gradio as gr
from dotenv import load_dotenv
import os
from gradio.themes.base import Base

load_dotenv()

# MongoDB Atlas Connection
client=MongoClient(os.getenv("MONGODB_ATLAS_URI"))
db = client[os.getenv("MONGODB_ATLAS_DB_NAME")]
collectionName="collection_name"
collection = db[collectionName]


embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
vectorstore = MongoDBAtlasVectorSearch.from_documents(
    embedding=embeddings,
    collection=collection
)

def query_data(query):
    docs= vectorstore.similarity_search(query,k=1)
    as_output=docs[0].page_content if docs else "No relevant documents found."

    llm = OpenAI(openai_api_key=os.getenv("OPENAI_API_KEY"))
    retiever = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever()
    )
    return retiever.run(query)

