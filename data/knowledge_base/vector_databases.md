# Vector Databases

## Overview
A vector database stores high-dimensional embedding vectors and retrieves the nearest neighbours of a query vector. Embeddings are numeric representations of text, images or other data produced by a model, where similar meaning results in nearby vectors.

## How vector databases work
To answer a similarity query quickly, vector databases build approximate nearest neighbour indexes such as HNSW graphs or IVF partitions. These trade a small amount of accuracy for large speed gains. Most systems also store metadata alongside each vector so results can be filtered, for example by document type or date.

## Popular options
Common choices include Pinecone, Weaviate, Milvus, Qdrant and Chroma, as well as the pgvector extension for PostgreSQL. Lightweight libraries such as FAISS run in-process without a server.

## Use cases
Vector databases power semantic search, retrieval-augmented generation, recommendation systems, duplicate detection and long-term memory for AI agents.

## Limitations
Embedding quality limits retrieval quality, and pure vector search can miss exact keyword matches such as part numbers. Hosting large indexes adds cost, and embeddings must be regenerated when the embedding model changes.
