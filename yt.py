import os
from dotenv import load_dotenv

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# Load API Key
load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# Step 1: Get YouTube Transcript

video_id = "Gfr50f6ZBvo"

video_id = "Gfr50f6ZBvo" # only the ID, not full URL
try:
    # If you don’t care which language, this returns the “best” one
    transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])

    # Flatten it to plain text
    transcript = " ".join(chunk["text"] for chunk in transcript_list)
    print(transcript)

except TranscriptsDisabled:
    print("No captions available for this video.")

# Step 2: Split Transcript

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])

# Step 3: Create Embeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = FAISS.from_documents(chunks, embeddings)

# Step 4: Create Retriever

retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

# Step 5: Prompt

prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)

# Step 6: LLM

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

# Step 7: Format Retrieved Docs

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Step 8: Build RAG Chain

parallel_chain = RunnableParallel(
    {
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    }
)

parser = StrOutputParser()
main_chain = parallel_chain | prompt | llm | parser

# Step 9: Chat Loop

print("\nYouTube Transcript Chatbot Ready!")
print("Type 'exit' to stop.\n")

while True:
    question = input("You: ")
    if question.lower() == "exit":
        break

    answer = main_chain.invoke(question)

    print("\nAssistant:", answer)
    print("-"*80)      