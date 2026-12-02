import os
from operator import itemgetter
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

print("Initializing... components...")

embeddings = OpenAIEmbeddings(openai_api_key=os.environ["OPENAI_API_KEY"])
# llm with model gpt-5-nano
llm=ChatOpenAI(model="gpt-5-nano")

vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"],
    embedding=embeddings,
)

retriever= vectorstore.as_retriever(search_kwargs={"k":3})

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the follwing context:
{context}

Question: {question}

Provide a detailed answer:
    """
)

def format_docs(docs):
    """
    Format the documents into a single string.
    """
    return "\n\n".join(doc.page_content for doc in docs)

def retrieval_chain_without_lcel(query: str):
    """
    Simple retrieval chain without LECL.
    Manually retrieves documens, formats them and generates a response.
    """
    # Step 1: retrieve relavent documents
    docs = retriever.invoke(query)
    
    # Step 2: format docuemnts into context string
    context=format_docs(docs)
    
    # step 3: format the prompt with context and question
    messages = prompt_template.format_messages(context=context, question=query)
    
    # step 4: invoke llm
    response = llm.invoke(messages)
    
    # step 5: return result
    return response.content

# Implementation-2: With LCEL
def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain with LCEL
    """
    retrieval_chain=(
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs 
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retrieval_chain
    

if __name__ == "__main__":
    print("Retrieving...")
    
    # Query
    query="Tell me if you know about Sujit?"
    
    
    # Option-0 Without RAG
    print("\n" + "=" * 70)
    print("Option-0: Using the retriever directly without RAG")
    print("=" * 70)
    result_raw=llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_raw.content)
    
    # Option-1 with rag but without lcel
    print("\n" + "=" * 70)
    print("Option-1 with rag but without lcel")
    print("=" * 70)
    result_without_lcel=retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_without_lcel)
    
    # Option-2 with rag but and lcel
    print("\n" + "=" * 70)
    print("Option-2 with rag and lcel")
    print("=" * 70)
    chain_with_lcel = create_retrieval_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question": query})
    print("\nAnswer:")
    print(result_with_lcel)
    