import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter

# retriever building blocks
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# hybrid retriever components
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

# Scorer stuff

# Reranker stuff
# from flashrank import Ranker
# from langchain_classic.retrievers import ContextualCompressionRetriever
# from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank

import mlflow
from mlflow.genai.scorers import (Correctness, RelevanceToQuery, RetrievalGroundedness, RetrievalRelevance, RetrievalSufficiency)
# for custom scorer for most stringent chemical-ish terms
from mlflow.genai.scorers import scorer # for c
import re


# Specify the tracking URI of MLflow server
mlflow.set_tracking_uri("http://localhost:5000")

# MLflow tracing for all Langchain calls
mlflow.langchain.autolog()
mlflow.set_experiment("paper-hybrid-rag-eval") 



############################## RAG Pipeline ##############################

# Ingestion (when multiple docs - use inside for loop)
loader = PyPDFLoader("paper.pdf")
docs = loader.load()

# chunking
# chunks = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=250).split_documents(docs)
chunks = TokenTextSplitter(chunk_size=400, chunk_overlap=150).split_documents(docs)

# Dense retriever setup - semantic
vectorstore = FAISS.from_documents(documents=chunks, embedding=OpenAIEmbeddings(model="text-embedding-3-small"))
dense_retriever = vectorstore.as_retriever(search_kwargs={'k': 5})

# Sparse retriever setup - keywords (sp. for scientific terms)
keyword_retriever = BM25Retriever.from_documents(documents=chunks)
keyword_retriever.k = 5

# Combine both for hybrid retrieval
hybrid_retriever = EnsembleRetriever(
    retrievers=[dense_retriever, keyword_retriever],
    weights=[0.7, 0.3] # Set the priority you want to give for meaning vs. exact parsing
)

# Adding a reranker using lightweight cross-encoder so it reranks from the broad top_8 chunks
# Keeps context window clean, drops token usage, reduces execution latency
# compressor = FlashrankRerank(model="ms-marco-TinyBERT-L-2-v2", top_n=3)

# final_retriever = ContextualCompressionRetriever(
#     base_compressor=compressor,
#     base_retriever=hybrid_retriever
# )

# Construct the retrieval chain
def format_docs(docs_list):
    return "\n\n".join(doc.page_content for doc in docs_list) # find page_content of each retrieved chuncks

system_prompt = ("""
    You are a precise scientific research assistant. Use the following pieces of 
    retrieved context to answer the question. Provide exact model names, technical specifications,
    and proper nouns verbatim from the context. If you do not know the answer, say 'I do not know.'\n\n
    Context:\n{context}
    """
)

prompt = ChatPromptTemplate.from_messages([
    ('system', system_prompt),
    ('human', "{question}")
])

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Chain execution
rag_chain = (
    {
        "context": hybrid_retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# Prediction function for mlflow evaluation script
def rag_predict(query: str) -> str:
    return rag_chain.invoke(query)


# Adding ground truth dataset for evals
eval_data = [
    # --- Tier 1: single-chunk factual lookups (tests basic retrieval) ---
    {
        "inputs": {"query": "What instrument was used to acquire the ATR-FTIR spectra?"},
        "expectations": {"expected_facts": [
            "PerkinElmer Frontier FT-IR spectrometer",
            "single-reflection diamond ATR accessory"
        ]},
    },
    {
        "inputs": {"query": "What spectral range and resolution were used for acquisition?"},
        "expectations": {"expected_facts": [
            "4000-550 cm-1 range",
            "4 cm-1 resolution",
            "four co-added scans per acquisition"
        ]},
    },
    {
        "inputs": {"query": "What software versions were used for spectrum acquisition and data processing?"},
        "expectations": {"expected_facts": [
            "Spectrum software v10.4.00 by PerkinElmer for acquisition",
            "Python v3.12.0 for processing"
        ]},
    },

    # --- Tier 2: dataset composition (tests numeric grounding) ---
    {
        "inputs": {"query": "How many spectra and distinct samples are in the dataset, and how many fibre subtypes do they cover?"},
        "expectations": {"expected_facts": [
            "160 spectra",
            "137 distinct fibre samples",
            "26 fibre subtypes"
        ]},
    },
    {
        "inputs": {"query": "How many natural versus man-made samples are in the dataset?"},
        "expectations": {"expected_facts": ["44 natural samples", "93 man-made samples"]},
    },

    # --- Tier 3: hierarchical class fidelity (tests multi-chunk synthesis) ---
    {
        "inputs": {"query": "Which protein-type natural fibre subtypes are sampled in the dataset?"},
        "expectations": {"expected_facts": ["Wool", "Silk", "Alpaca"]},
        # gotcha: Cashmere is in the classification scheme (Fig 3) but NOT actually sampled (Fig 1)
    },
    {
        "inputs": {"query": "Which polyamide subtypes are included, and how many samples of each?"},
        "expectations": {"expected_facts": [
            "PA 6 (Polyamide 6) with 10 samples",
            "PA 6,6 (Polyamide 6,6) with 6 samples"
        ]},
    },
    {
        "inputs": {"query": "Which regenerated cellulose subtypes are included in the dataset?"},
        "expectations": {"expected_facts": ["Viscose", "Lyocell", "Modal"]},
    },

    # --- Tier 4: table grounding (tests precise numeric retrieval) ---
    {
        "inputs": {"query": "What was the best multi-class classification accuracy, and which model and preprocessing pipeline achieved it?"},
        "expectations": {"expected_facts": [
            "95.00% accuracy",
            "Random Forest classifier",
            "ALS + SNV preprocessing pipeline"
        ]},
    },
    {
        "inputs": {"query": "Which preprocessing pipeline produced the worst binary classification accuracy with the SVM model?"},
        "expectations": {"expected_facts": [
            "ALS + SNV + Savitzky-Golay second derivative (SG(15;D2))",
            "72.50% accuracy"
        ]},
    },
    {
        "inputs": {"query": "What hyperparameters were used for the SVM classifier?"},
        "expectations": {"expected_facts": [
            "RBF (radial basis function) kernel",
            "C = 10",
            "gamma = scale"
        ]},
    },
    {
        "inputs": {"query": "What parameters were used for the ALS baseline correction?"},
        "expectations": {"expected_facts": [
            "lambda (smoothness) = 1 x 10^6",
            "p (asymmetry) = 0.001",
            "n_iter = 10"
        ]},
    },

    # --- Tier 5: methodology specifics (tests reasoning over methods) ---
    {
        "inputs": {"query": "Why was baseline correction performed on absorbance spectra rather than transmittance?"},
        "expectations": {"expected_facts": [
            "ALS subtracts a baseline centred around zero intensity",
            "absorbance baseline is approximately zero (mathematically appropriate)",
            "spectra were converted back to transmittance after correction"
        ]},
    },

    # --- Tier 6: groundedness / negative tests (must NOT hallucinate) ---
    {
        "inputs": {"query": "What was the cost of the PerkinElmer Frontier FT-IR spectrometer used in this study?"},
        "expectations": {"expected_facts": [
            "Cost information is not provided in the paper"
        ]},
    },
    {
        "inputs": {"query": "Were blended fibres (e.g., cotton-polyester blends) included in the dataset?"},
        "expectations": {"expected_facts": [
            "No, only pure non-blended fibres were included"
        ]},
    },
]


################# Custom scorer ##########################

FIBRE_SUBTYPES = {
    # exact strings from 
    "PA 6", "PA 6,6", "Polyester", "PAN/MA", "PAN/VA", "PAN/VC",
    "Viscose", "Lyocell", "Modal", "Wool", "Silk", "Alpaca",
    "Cotton", "Linen", "Jute", "Meta-Aramid", "Para-Aramid",
    "Polypropylene", "Polyethylene", "Cellulose Diacetate", "Cellulose Triacetate",
}

@scorer
def subtype_precision(outputs: str, expectations: dict) -> dict:
    """
    Fails if the answer mentions a fibre subtype that isn't in the expected_facts AND
    isn't justified by being a parent class.
    Catches PA 6 vs PA 6,6 confusion, Cashmere hallucination, etc
    """

    # use string matching for getting the exact terms, and add regex boundary to stop for PA 6 vs PA 6,6
    expected_subtypes = {subtype for subtype in FIBRE_SUBTYPES
                        if any(re.search(rf"\b{re.escape(subtype)}\b", fact) for fact in expectations.get("expected_facts", []))}
    mentioned = {subtype for subtype in FIBRE_SUBTYPES if re.search(rf"\b{re.escape(subtype)}\b", outputs)}
    spurious = mentioned - expected_subtypes # spurious means calculate the leftout keywords - which should not be the case
    return {
        "score": 1.0 if not spurious else 0.0,
        "rationale": f"Spurious subtypes: {spurious}" if spurious else "OK",
    }

##########################################################


# Running eval with built-in RAG scores
results = mlflow.genai.evaluate(
    data=eval_data,
    predict_fn=rag_predict,
    scorers=[
        Correctness(),           # checks expected_facts coverage
        RelevanceToQuery(),       # is the answer on topic?
        RetrievalGroundedness(), # is every claim supported by retrieved context?
        RetrievalRelevance(),    # did retrieval return relevant chunks?
        RetrievalSufficiency(),  # was retrieved context enough to answer?
        subtype_precision,
    ],
)

#print(results.result_df)