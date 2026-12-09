# Retrieval-Augmented Generation (RAG)

## Overview
Retrieval-augmented generation, or RAG, is a technique that improves language model answers by retrieving relevant documents at query time and passing them to the model as context. It grounds answers in up-to-date or private data without retraining the model, and it makes it possible to cite the sources an answer was based on.

## How RAG works
A retrieval-augmented generation (RAG) pipeline has two phases. During indexing, documents are split into chunks, converted into embeddings or keyword indexes, and stored. During querying, the user question is used to retrieve the most relevant chunks, which are inserted into the prompt so the model can generate an answer grounded in them.

## Retrieval methods
Sparse retrieval such as BM25 ranks documents by term frequency and inverse document frequency and works well for exact keywords and names. Dense retrieval uses embedding vectors and a vector database to find semantically similar passages even when wording differs. Hybrid retrieval combines both, and a re-ranker can reorder the top results for higher precision.

## Benefits
RAG reduces hallucination, keeps answers current, works with private company data, and provides traceable citations. It is usually cheaper and faster to update than fine-tuning a model.

## Limitations
RAG quality depends on retrieval quality: if the right chunk is not retrieved, the model cannot use it. Poor chunking, outdated documents and limited context windows all reduce accuracy. Evaluating RAG requires measuring both retrieval relevance and answer faithfulness.
