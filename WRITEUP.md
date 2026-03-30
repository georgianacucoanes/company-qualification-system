# WRITEUP — Company Qualification System

## 3.1 Approach

The system is built around two core mechanisms that work together in a cascade.

The first mechanism handles **exact filtering** — extracting clear, objective criteria directly from the query: country, number of employees, revenue, founding year, and public status. These filters eliminate the majority of companies instantly before any heavier processing happens.

The second mechanism handles **semantic matching** — checking whether a company's description is conceptually similar to the query. I chose this over simple keyword search because a keyword approach would miss companies that do the same thing but describe it differently. For example, a logistics company might describe itself as "supply chain management" or "freight forwarding" without ever using the word "logistics". Semantic search captures this by converting text into numerical vectors — if two vectors are close, the texts are similar in meaning.

The two mechanisms interact in a three-tier cascade:

- **Tier 1 — Hard Filters** (`query_parser.py` + `processor.py`): parse the query with regex to extract structured filters, then apply them to the dataset. A query like *"Pharmaceutical companies in Switzerland"* reduces 449 companies to ~43 in milliseconds.
- **Tier 2 — Semantic Scoring** (`processor.py` + `main.py`): encode the remaining candidates as vectors using `sentence-transformers`, rank them by cosine similarity to the query, return top 5.
- **Tier 3 — Validation Layer** (`llm_judge.py`): send the top 5 candidates to Claude with their full profiles. Claude validates each one and rejects false positives before returning the final top 3.

I chose this design because each tier compensates for the weakness of the previous one. Hard filters are fast but can only handle objective criteria. Semantic search handles nuance but sometimes sees similarity where there is none. The Validation Layer catches what the embedding model misses, but is only applied to a small number of candidates to keep cost low.

## 3.2 Tradeoffs

I optimized primarily for **accuracy**, accepting some tradeoffs in speed and simplicity.

The main tradeoff with embeddings is computational cost. Converting all company descriptions into vectors takes ~16 seconds at startup for 449 companies. To mitigate this, embeddings are computed once and reused across all queries rather than recalculated each time. At larger scale this approach breaks down — which is addressed in section 3.4.

I also chose a small embedding model (`all-MiniLM-L6-v2`) which runs locally with no API cost and is fast enough for this dataset size. The tradeoff is lower semantic precision compared to larger models. For a production system I would evaluate whether the accuracy gain from a better model justifies the cost.

For the query parser I used regex over an LLM-based approach. This is faster and fully deterministic, but brittle — it only recognizes countries and patterns it was explicitly programmed for. A query phrased in an unexpected way will not extract filters correctly.

The threshold of 0.25 for semantic scores was chosen to avoid empty results on difficult queries. The downside is that low-confidence matches can pass through when Tier 3 is not active.

## 3.3 Error Analysis

**Query #1 — "Logistic companies in Romania"**

Results: Bunge Romania (0.56), METRO România (0.49), CBRE Romania (0.48)

None of these are logistics companies. Bunge is an agri-commodity trader, METRO is retail, CBRE is real estate. The hard filter correctly narrows to Romania (25 companies), but the embedding model matches on shared concepts like transport, distribution, and operations — terms that appear in many business descriptions. The model is too broad and cannot distinguish between a company that *uses* logistics and one that *is* a logistics company. The Validation Layer would reject all three.

**Query #8 — "Clean energy startups founded after 2018 with fewer than 200 employees"**

Results: Norhybrid Renewables (0.37), Fred. Olsen 1848 (0.36), visusta (0.34)

All scores are low. The word "startup" is a cultural concept not encoded in the data — a company founded in 2019 with 10 employees could be a genuine startup or a small subsidiary of a large corporation, and the model cannot tell the difference. Fred. Olsen 1848 is particularly suspicious given the name implies an 1848 founding, yet it passes the `founded_after=2018` filter, likely due to a restructuring recorded in the dataset.

**Query #10 — "E-commerce companies using Shopify or similar platforms"**

Results: Coles (0.39), Aurelo Packaging Co (0.39), Walmart (0.38)

The dataset contains no information about the technology stack companies use. Coles and Walmart are e-commerce companies in a broad sense, but have nothing to do with Shopify. No hard filters apply to this query, so all 449 companies are ranked semantically — with predictably weak results. This query cannot be answered correctly without additional data.

## 3.4 Scaling

The current approach has two bottlenecks that break at 100,000 companies:

1. **Encoding at startup** — computing embeddings for all companies takes ~16s for 449. At 100K it would take hours and the vectors would not fit in RAM.
2. **Brute-force similarity search** — comparing the query vector against every candidate is O(n). At 100K this is still manageable, but at millions it becomes too slow.

The solution to both is a **vector database** such as Qdrant or Milvus. Embeddings are pre-computed once and stored on disk. At query time, hard filters are applied as payload filters inside the database, and similarity search runs only on the filtered subset using approximate nearest neighbor (ANN) algorithms — reducing search from O(n) to O(log n).

Additional changes for scale:
- Embeddings are updated incrementally as new companies are added, not recomputed from scratch
- Multiple queries processed in parallel using async
- For bulk workloads (thousands of queries per day), the Anthropic Batch API reduces Validation Layer cost by 50%

## 3.5 Failure Modes

**Missing data produces silent false negatives.** When a company's `employee_count` or `revenue` field is null, it is excluded by hard filters even if it would otherwise qualify. For example, a query for "companies with more than 1000 employees" will silently drop a company with 5000 employees if that field is empty in the dataset. The system appears to work correctly but has missed a valid match.

**The embedding model produces confident but wrong scores.** A company that mentions "logistics" once in passing may score higher than a dedicated logistics company with a more technical description. The score reflects surface-level textual similarity, not actual business relevance. Without Tier 3 active, these reach the user as validated results.

**Data quality issues bypass all filters.** If a company has an incorrect country code, founding year, or revenue figure in the source data, it will be misclassified at Tier 1. No downstream component can correct bad source data.

**The Validation Layer can hallucinate.** Claude may incorrectly validate or reject a company based on a misreading of a short or ambiguous description. This is a low-frequency failure but hard to detect automatically.

In production I would monitor:
- **Validation Layer rejection rate per query** — a rate above 60% means Tier 2 is returning poor candidates and the threshold should be raised
- **Queries returning zero matches** — indicates either the query is too specific or the dataset lacks coverage for that category
- **Null rate per filter field** — high null rates in `employee_count` or `revenue` make those filters unreliable
- **Average semantic score over time** — a drop indicates vocabulary drift between queries and company descriptions
