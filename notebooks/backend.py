from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_google_genai import ChatGoogleGenerativeAI

from prompts import SUMMARY_SYSTEM, SUMMARY_TEMPLATE, BUSINESS_VARIANTS

DATA_PATH = "./data"

from dotenv import load_dotenv
import os
load_dotenv()
if os.environ["GOOGLE_API_KEY"] == None:
    raise Exception("Please provide a google API Key for inference in .env file")

SECTION_NAMES = [
    "Abstract",
    "Introduction",
    "Related work",
    "Related Work",
    "Background",
    "Method",
    "Methodology",
    "Approach",
    "Experiment",
    "Experiments",
    "Results",
    "Evaluation",
    "Discussion",
    "Conclusion",
    "Conclusions",
    "Future work",
    "Future Work",
    "Limitations"
]

DEFAULT_SPLITTERS = ["\n\n", "\n", " ", ""]



class RAG_agent():
    def __init__(self, buisness_variant="v2", summary_instruction=SUMMARY_TEMPLATE):
        print("Building Chunks & Embeddings...")
        documents = PyPDFDirectoryLoader(path=DATA_PATH, mode="single").load()
        separators = SECTION_NAMES + DEFAULT_SPLITTERS
        chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, separators=separators).split_documents(documents)
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings)
        retriever=vectorstore.as_retriever(search_type="similarity", search_kwargs={"k":20})
        cross_encoder = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L6-v2")
        reranker = CrossEncoderReranker(model=cross_encoder, top_n=4)
        self.compression_retriever = ContextualCompressionRetriever(
            base_compressor=reranker,
            base_retriever=retriever,
        )
        self.summary_prompt = ChatPromptTemplate(
            [
                ("system", SUMMARY_SYSTEM),
                ("human", summary_instruction)
            ]
        )
        self.selected_buisness_variant = buisness_variant
        self.buisness_prompt = ChatPromptTemplate.from_template(BUSINESS_VARIANTS[self.selected_buisness_variant])
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            max_output_tokens=4096,
            temperature=0.1,
            thinking_level="low", #minimal
            max_retries = 5
        )
        self.rag_chain = RunnableParallel(
            context = self.compression_retriever | self.format_docs, sources = self.compression_retriever | self.extract_sources, query = RunnablePassthrough()
            ) | RunnableParallel(
                summary = ({"context": lambda x: x["context"], "query": lambda x: x["query"]} | self.summary_prompt | self.llm | StrOutputParser()), sources = lambda x: x["sources"]
            ) | RunnableParallel(
                business = ({"summary": lambda x: x["summary"], "citations": lambda x: self.format_citations(x["sources"])}| self.buisness_prompt | self.llm | StrOutputParser()), summary = lambda x: x["summary"], sources = lambda x: x["sources"]
            )
        print("Completed Agent Initialization")
        
    def format_docs(self, documents):
        return "\n\n".join([i.page_content for i in documents])
    
    def extract_sources(self, sources):
        res = set()
        for i in sources:
            res.add(f"{i.metadata['title']}, {i.metadata['arxivid']}")
        return list(res)
    
    def format_citations(self, sources):
        return ", ".join(sources) if sources else "(none)"
    
    #wrapper for invoke
    def answer(self, query, variant):
        if variant == self.selected_buisness_variant:
            return self.rag_chain.invoke(query)
        self.selected_buisness_variant = variant
        self.buisness_prompt = ChatPromptTemplate.from_template(BUSINESS_VARIANTS[self.selected_buisness_variant])
        self.rag_chain = RunnableParallel(
            context = self.compression_retriever | self.format_docs, sources = self.compression_retriever | self.extract_sources, query = RunnablePassthrough()
            ) | RunnableParallel(
                summary = ({"context": lambda x: x["context"], "query": lambda x: x["query"]} | self.summary_prompt | self.llm | StrOutputParser()), sources = lambda x: x["sources"]
            ) | RunnableParallel(
                business = ({"summary": lambda x: x["summary"], "citations": lambda x: self.format_citations(x["sources"])}| self.buisness_prompt | self.llm | StrOutputParser()), summary = lambda x: x["summary"], sources = lambda x: x["sources"]
            )
        return self.rag_chain.invoke(query)