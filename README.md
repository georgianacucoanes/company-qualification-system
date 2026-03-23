# Company Qualification System - Veridion Challenge

This project aims to build a smart filtering and ranking system that matches company profiles with specific user queries. 
## 🏗️ Architecture Approach: The "Hybrid Cascade"
To balance **Accuracy, Speed, and Cost**, the system uses a three-tier approach:

1. **Hard Filters (Rule-Based):** Instant filtering using location, employee count, and revenue to eliminate non-matching candidates.
2. **Semantic Scoring (Embeddings):** Ranking candidates using vector similarity to find companies that are contextually relevant.
3. **LLM Validation (The Judge):** A final, intelligent check for complex queries, applied only to the top candidates to keep costs low.
## 🚀 Future Scalability
- **Vector Database:** For millions of companies, I would implement a solution like Qdrant or Milvus.
- **Async Processing:** Handling multiple queries in parallel to reduce latency.
