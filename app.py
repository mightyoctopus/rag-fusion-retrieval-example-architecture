
### WORKFLOW:

# <Load Docs>
# 1. load docs
# 2. split text
# 3. embed the split text

# <Set Vector DB>
# 1. set DB
# 2. load docs into DB
# 3. Make retriever

# <Launch LLM>
# 1. Launch LLM

#------------------- Fusion Retrieval Process ----------------#
# 1. Generate multiple queries based on the original question(query)
# 2. retrieve the related chunks for each query
# 3. fuse the chunks(results) and rank them
# 4. slice only the top ranked chunks  (Build context)
# 5. ASK LLM to provide the final answer

import os
from dotenv import load_dotenv
from collections import defaultdict
import json
from typing import List, Dict
from langchain.schema import Document

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.schema.runnable import RunnablePassthrough

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai_client = "gpt-5-mini"

### Load Docs and Set VectorDB
loader = DirectoryLoader(
    path="./docs",
    glob="**/*.txt",
    loader_cls=TextLoader
)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = splitter.split_documents(docs)

embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

retriever = db.as_retriever(search_kwargs={"k": 3})


### Set up LLM
llm = ChatOpenAI(model=openai_client, temperature=0.5, api_key=OPENAI_API_KEY)


### Multi Query Generation
multi_query_prompt = ChatPromptTemplate.from_template(
"""You are a helpful assistant expanding search queries.
Given the user’s question below, generate 4 semantically different search queries
that capture alternative phrasings, related terms, or subtopics.

Original Question: {question}

Return only 4 bullet-pointed queries, each unique and diverse.
"""
)

def generate_queries(question: str) -> List[str]:
    chain = multi_query_prompt | llm
    raw_multi_queries = chain.invoke({"question": question}).content
    # print("RAW: ", raw_multi_queries)
    queries = [q.strip("-.1234").strip() for q in raw_multi_queries.split("\n") if q.strip()]
    # print("Processed: ", queries)
    return queries

### Reciprocal Rank Fusion
def process_reciprocal_rank_fusion(results: List[List[Document]], k: int = 60):
    fused_scores = {}
    for documents in results:
        for rank, doc in enumerate(documents, start=1):
            doc_str = json.dumps({"text": doc.page_content, "meta": doc.metadata})
            if doc_str not in fused_scores:
                fused_scores[doc_str] = 0
            fused_scores[doc_str] += 1 / (rank + k)

        reranked = sorted(
            fused_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return [json.loads(doc) for doc, _ in reranked]


### Fusion Chain
answer_prompt = PromptTemplate.from_template(
"""
Answer the question based ONLY on the context below.
If the context is insufficient, reply with: "I don't know."

Question: {question}

Context:
{context}

Answer:'YOUR ANSWER HERE'
"""
)

def control_rag_fusion(question: str):
    ### Step 1: Generate multiple queries
    queries = generate_queries(question)
    queries.append(question) ### Also, include the original query into the multi query list

    ### Step 2: Retrieve docs for each query
    results: List[List[Document]] = [retriever.get_relevant_documents(q) for q in queries]
    # print("RESULTS: ", results)

    ### Step 5: Fuse results
    fused_docs = process_reciprocal_rank_fusion(results)

    ### Step 4: Build context (top 3 docs)
    context = "\n\n---\n\n".join(doc["text"] for doc in fused_docs[:5])

    ### Step 5: Ask LLM
    chain = answer_prompt | llm
    return chain.invoke({"question": question, "context": context}).content


### Command Line UI:
if __name__ == "__main__":
    print("Fusion RAG (RAG-Fusion) with GPT-5 mini. Type 'exit' to quit.\n")
    while True:
        q = input("You: ")
        if q.lower() == "exit":
            break
        ans = control_rag_fusion(q)
        print("Assistant: ", ans, "\n")






























































