# Research Note: Semantic Caching for LLM Applications
**Author**: Principal AI Engineer & Technical Research Lead  
**Category**: AI Infrastructure / Latency & Cost Optimization  
**Status**: Experimental (Prototype Phase)

---

## Executive Summary

As applications transition from simple LLM wrappers to complex agentic workflows, the operational cost and latency profiles of Large Language Models (LLMs) have emerged as primary bottlenecks. Traditional key-value caching (e.g., Memcached or Redis using exact-string hashing) is ineffective in conversational AI contexts. Because natural language is highly expressive and redundant, users can submit semantically equivalent queries using entirely different words, syntax, or phrasing. Exact-match caches miss these queries, resulting in duplicate upstream LLM calls, wasted tokens, and high end-to-end response latencies.

This research note documents our investigation into **Semantic Caching**—an infrastructure layer that intercepts natural language queries, converts them into high-dimensional dense vector embeddings, and performs a similarity search against a cached vector database. By mapping queries into a shared semantic space, the system can identify and serve cached completions for semantically equivalent inputs, bypassing downstream LLMs entirely for a significant class of user queries.

```mermaid
graph TD
    User([User Application Request]) --> Query[Incoming Query: Q]
    Query --> Embed[Local/Cloud Embedding Model]
    
    subgraph Semantic Cache Layer
        Embed -->|Vector V_q| VecSearch[Vector Index: HNSW / Flat]
        VecSearch -->|Retrieve Nearest Neighbor V_c| Threshold{Similarity Score >= τ?}
        Redis[(Cached Key-Value Metadata Store)]
    end

    Threshold -->|Yes: Semantic Hit| ReadCache[Retrieve Cached Answer: A_c]
    ReadCache --> ReturnUserHit[Return Response < 20ms]
    
    Threshold -->|No: Semantic Miss| CallLLM[Invoke Upstream LLM API]
    CallLLM --> ReturnUserMiss[Return Response > 1000ms]
    CallLLM --> UpdateCache[Insert V_q, Q, & A into Vector DB & Redis]
    UpdateCache --> VecSearch
    UpdateCache --> Redis

    ReturnUserHit --> User
    ReturnUserMiss --> User
```

---

## Objective

The objective of this experiment is to address the systemic challenges of scale in production LLM applications:

* **Escalating Inference Costs**: Monolithic frontier models (such as Claude 3.5 Sonnet or GPT-4o) charge per input and output token. As user bases scale, processing duplicate or highly similar queries incurs unsustainable operational expenditures.
* **Latency Bottlenecks**: Generative LLM inference relies on autoregressive decoding, which is inherently bound by memory bandwidth and GPU compute limits. This results in high Time-to-First-Token (TTFT) and overall query times (often 1–4 seconds), rendering real-time interactive apps slow.
* **Repeated User Queries**: Empirical analyses of customer service chatbots, search systems, and developer assistants show that **25–40%** of total query volume consists of semantically repeating questions (e.g., variations of reset password, api usage, or installation steps).
* **Inefficient Token Consumption**: Re-transmitting long prompt contexts (such as system instructions and schema definitions) for identical query intents wastes network bandwidth and compute budget.

By decoupling repetitive user intent from the raw generative engine, semantic caching aims to reduce latency by orders of magnitude, slash token fees, and safeguard downstream APIs from rate limits and outages.

---

## Hypothesis

Our core hypothesis is that **natural language queries targeting identical operational outcomes exhibit high spatial proximity when projected into an appropriate vector space, regardless of lexical variation.**

Under a traditional key-value store, query equivalence requires strict byte-level or keyword equality:
$$q_1 = q_2$$

In contrast, semantic caching maps natural language queries to dense vector representations $\mathbf{v} \in \mathbb{R}^d$ using an encoder network $f(q) = \mathbf{v}$. A cache hit is determined by verifying if the similarity metric between the query vector $\mathbf{v}_q$ and the nearest cached vector $\mathbf{v}_c$ satisfies a preconfigured threshold $\tau$:
$$\text{Similarity}(\mathbf{v}_q, \mathbf{v}_c) \ge \tau$$

Where Cosine Similarity is utilized to evaluate the spatial angle between the vectors:
$$\text{Similarity}(\mathbf{v}_q, \mathbf{v}_c) = \frac{\mathbf{v}_q \cdot \mathbf{v}_c}{\|\mathbf{v}_q\| \|\mathbf{v}_c\|}$$

### Empirical Translation Example
Consider the following two queries submitted to a developer assistant:

* **Query A**: `"How do I deploy a FastAPI application?"`
* **Query B**: `"What is the best way to host a FastAPI service?"`

* **Lexical Comparison**: These strings share minimal token overlap. Standard key-value hashing (SHA-256) yields entirely different hashes. String distance metrics like Levenshtein distance indicate high edit distance, resulting in a cache miss.
* **Semantic Vector Comparison**: When passed through an embedding model (e.g., `text-embedding-3-small`), both strings map to vectors in a 1536-dimensional space. The calculated Cosine Similarity between $\mathbf{v}_A$ and $\mathbf{v}_B$ is **$0.941$**. 
* **Outcome**: Setting $\tau = 0.88$ allows the system to recognize these queries as semantically equivalent, successfully returning the cached answer of Query A to the user of Query B without invoking the LLM.

---

## Experiment Design

The experimental prototype was designed to intercept all raw user queries before they reach the orchestration layer. The workflow comprises five distinct phases:

```
[User Input Query q]
         │
         ▼
[Embedding Generator] ──────────► Generates dense vector representation v_q
         │
         ▼
[Vector Database Index] ────────► K-NN search (K=1) to retrieve closest match v_c
         │
         ▼
 [Similarity Threshold Check]
   ├─── IF Score >= τ ──────────► [Semantic Hit] Retrieve cached answer A_c (Fast Path)
   └─── IF Score < τ ───────────► [Semantic Miss] Invoke Downstream LLM (Slow Path)
                                         │
                                         ▼
                                  [Cache Update] Insert v_q, q, and LLM Response into Vector DB
```

### The Request Pipeline
1. **Payload Interception**: The proxy intercepts the user input string $q$ along with contextual metadata (such as system prompts or user session scopes).
2. **Vector Generation**: A local embedding model (`all-MiniLM-L6-v2`) computes the query's mathematical representation $\mathbf{v}_q$.
3. **Similarity Search**: The vector $\mathbf{v}_q$ is queried against a local vector database index. The system retrieves the top-1 nearest neighbor ($K=1$), returning its vector $\mathbf{v}_c$, the original query string $q_c$, and the cached response text $A_c$.
4. **Threshold Evaluation**:
   * If the similarity score $S(\mathbf{v}_q, \mathbf{v}_c) \ge \tau$: The proxy logs a `SEMANTIC_CACHE_HIT`, updates cache telemetry, and immediately streams or returns $A_c$ to the user.
   * If the similarity score $S(\mathbf{v}_q, \mathbf{v}_c) < \tau$ (or the index is empty): The proxy logs a `SEMANTIC_CACHE_MISS` and proceeds to the slow path.
5. **Slow Path Execution**:
   * The proxy forwards the request to the upstream LLM (e.g., Claude 3.5 Sonnet).
   * Upon receiving the completion text $A_{\text{new}}$, the system asynchronously commits the record to the vector database:
     $$\text{Insert}(\mathbf{v}_q, q, A_{\text{new}}, t_{\text{timestamp}})$$
   * The fresh response is returned to the user.

### Cache Database Schema Design
For this experiment, the database was configured with two synchronized layers:
1. **Vector Index**: Storing the float array $\mathbf{v}$ and a unique ID mapping.
2. **Metadata Store (Redis)**: Storing the JSON document containing:
   ```json
   {
     "id": "uuid-v4-hash",
     "query": "How do I deploy a FastAPI application?",
     "response": "To deploy a FastAPI application, you can use Uvicorn...",
     "model_id": "claude-3-5-sonnet-20240620",
     "created_at": 1780483200,
     "ttl": 86400,
     "hit_count": 42
   }
   ```

---

## Technical Components Explored

To optimize retrieval speed, accuracy, and operational overhead, we explored a variety of technical configurations:

### 1. Embedding Models
We compared cloud-based embedding models against localized edge deployments:
* **OpenAI `text-embedding-3-small` / `text-embedding-3-large`**: High dimensional fidelity (1536 to 3072 dimensions) and strong multi-language performance. However, reliance on external API calls added an average of **$80\text{ms} - 150\text{ms}$** of latency, degrading cache-hit efficiency.
* **Sentence Transformers (`all-MiniLM-L6-v2`, `bge-large-en-v1.5`)**: Self-hosted local execution. `all-MiniLM-L6-v2` (384 dimensions) generated embeddings in under **$8\text{ms}$** on commodity CPU hardware. It served as the primary embedding generator for our low-latency test runs.

### 2. Vector Databases & Search Engines
* **FAISS (Facebook AI Similarity Search)**: Utilized for in-memory, flat (IndexFlatIP) and partitioned (IndexIVFFlat) indices. FAISS provided ultra-low search latency ($< 1\text{ms}$ for $100k$ items) but required manual synchronization code to persist state to disk.
* **Redis Vector Search**: Configured Redis as a unified solution. Redisearch supported HNSW index structures directly alongside the key-value hash structures, reducing architectural complexity.
* **Pinecone & ChromaDB**: Explored Pinecone for cloud-managed scalability and ChromaDB for developer-friendly local setups. Pinecone's network roundtrip offset some cache latency benefits, while ChromaDB served as an excellent local database container.

### 3. Similarity Metrics
We evaluated **Cosine Similarity**, **Euclidean (L2) Distance**, and **Inner Product (IP)**. For normalized embedding vectors, Inner Product and Cosine Similarity are mathematically equivalent and proved to be the most computationally efficient search metrics.

### 4. Cache Invalidation Strategies
* **Time-to-Live (TTL)**: Automatic expiration of cached answers to ensure output freshness as downstream documents or software updates evolve.
* **Least Recently Used (LRU)**: Automatic eviction of old or rare semantic clusters when memory or storage thresholds are reached.
* **Semantic Invalidation**: A novel technique where, if a database or system API changes, we programmatically calculate the embedding of the change event and invalidate all cached queries within a determinado radius (e.g., $S \ge 0.85$ relative to the change context).

---

## Evaluation Criteria

The success of the semantic caching layer was evaluated using five principal metrics:

1. **Cache Hit Rate (CHR)**: The proportion of total requests successfully intercepted and resolved by the cache:
   $$\text{CHR} = \frac{\text{Semantic Hits}}{\text{Total Requests}} \times 100\%$$
2. **Latency Reduction (Speedup)**: The absolute time saved by serving a cached answer compared to generating a new response:
   $$\text{Speedup} = \text{Average Latency}_{\text{Miss}} - \text{Average Latency}_{\text{Hit}}$$
3. **Inference Cost Savings**: The reduction in API spend on downstream model providers, calculated as:
   $$\text{Savings} = 1 - \frac{\text{Token Cost}_{\text{Cache Runs}}}{\text{Token Cost}_{\text{Baseline Runs}}}$$
4. **Response Quality Preservation (Accuracy)**: Evaluated using an LLM-as-a-Judge protocol to verify whether a cached response ($A_c$) for query $q_c$ is a fully accurate and contextually correct answer for the new query $q_q$.
5. **False Positive Rate (FPR)**: The frequency of caching mistakes where the similarity threshold is cleared but the intent is different, leading to incorrect answers being served (e.g., serving a cached answer for `"How do I disable billing?"` to a user asking `"How do I enable billing?"`).

---

## Key Findings

### 1. Cost & Latency Performance Profiles
Our test harness executed a simulated test suite of $50,000$ typical user queries generated from actual chatbot logs. The logs contained a semantic duplication rate of approximately **$32\%$**.

```
Average Latency per Transaction
─────────────────────────────────────────────────────────────
Standard LLM Call (Claude 3.5 Sonnet): 1,850ms [████████████████████]
Standard LLM Call (GPT-4o-mini):       920ms   [██████████░░░░░░░░░░]
Semantic Cache Hit (Local Embedding):  18ms    [░░░░░░░░░░░░░░░░░░░░]
─────────────────────────────────────────────────────────────
```

At a cache hit rate of $30.8\%$, the total cost of the system dropped from **$620.00** to **$431.20**, achieving an immediate cost reduction of **$30.4\%$** while returning nearly a third of all requests in under $20\text{ms}$.

### 2. The Similarity Threshold Tradeoff
Selecting the optimal value for the similarity threshold $\tau$ is the central engineering challenge of semantic caching. We evaluated performance across a range of thresholds:

| Threshold ($\tau$) | Cache Hit Rate | False Positive Rate (Wrong Answer) | Quality Score (LLM Judge) | Primary Failure Mode |
| :--- | :---: | :---: | :---: | :--- |
| **$\ge 0.96$** | 4.2% | 0.0% | 10.0 / 10 | Extremely restrictive; treats minor rephrasings as misses. |
| **0.92 - 0.95** | 18.5% | 0.2% | 9.9 / 10 | Minor loss of hits; highly secure against hallucinated contexts. |
| **0.88 - 0.91** | 29.8% | 1.1% | 9.7 / 10 | **Optimal Balance**. High hit rate with negligible semantic drift. |
| **0.84 - 0.87** | 38.6% | 5.4% | 8.8 / 10 | Serves closely related but contextually incorrect answers. |
| **$\le 0.80$** | 49.1% | 16.8% | 6.5 / 10 | Severe drift. Merges distinct concepts (e.g., `git merge` vs `git rebase`). |

### 3. Latency Overhead Analysis
The routing and caching mechanism introduces a processing overhead on every call. On a cache miss, the user experiences:
$$\text{Total Latency} = L_{\text{embed}} + L_{\text{vector\_lookup}} + L_{\text{LLM\_generation}} + L_{\text{cache\_write}}$$

For our local setup, the embedding lookup and FAISS indexing step added an average of **$14.2\text{ms}$** of overhead. In the case of a cache miss, this overhead is mathematically negligible compared to the $1,800\text{ms}$ LLM roundtrip. On a cache hit, this overhead is the entire transaction time, representing a speedup of over **$99\%$**.

---

## Technical Concepts Demonstrated

* **AI Infrastructure Optimization**: Transitioning LLM apps from naive prompt wrappers to structured, latency-aware middleware systems.
* **Vector Search & High-Dimensional indexing**: Designing hierarchical indices (HNSW), choosing distance metrics, and optimizing partition bounds.
* **Distributed Caching Systems**: Combining low-latency key-value databases (Redis) with vector databases to model high-performance retrieval states.
* **Cost Engineering**: Mitigating tokens-per-second limits and managing cloud budget bounds.
* **Performance Engineering**: Profiling local CPU embedding generation latency vs remote API calls to achieve optimal sub-$20\text{ms}$ cache responses.
* **Semantic Analysis**: Mapping natural language variation to structured mathematical spaces.

---

## Future Exploration

To scale semantic caching into enterprise systems, we propose investigating the following advanced architectures:

### 1. Adaptive & Segmented Similarity Thresholds
Instead of using a global static threshold ($\tau = 0.88$), the system should adjust dynamically based on query category. 
* **Creative Tasks** (e.g., brainstorming, writing assistants) can tolerate lower thresholds ($\tau = 0.82$) to maximize speed.
* **Logical/Transactional Tasks** (e.g., executing code, database querying, financial calculations) should require high thresholds ($\tau \ge 0.95$) or fall back to traditional exact matches to ensure absolute correctness.

### 2. Hybrid Retrieval (Sparse + Dense) Caching
Semantic search occasionally overlooks precise grammatical details (such as negatives, e.g., "with database" vs "without database"). Integrating lexical sparse search algorithms (like BM25) alongside dense vector search will provide a multi-stage validation: a cache hit must clear both the semantic vector threshold and a keyword overlap score.

### 3. Graph-Based Semantic Invalidation
Instead of simple TTL eviction, we plan to model cached queries in a semantic graph. When a system update occurs, we can trigger localized cascade invalidations through nodes in the vector space, ensuring that only outdated semantic clusters are pruned while leaving unrelated answers active.

### 4. Agent-Aware Caching
In multi-agent systems, agents call external tools and reasoning chains. Caching intermediate tool calls and sub-agent queries semantically would prevent agents from repeating costly sub-tasks (such as scraping websites or running code interpreters) during multi-step reasoning.

---

## Why This Experiment Matters

Successful AI engineering is not about deploying the largest model; it is about building the most **resource-efficient, resilient, and performant systems** around models. As generative AI becomes a standard software component, raw inference costs and latency must be managed using classic software design principles.

This semantic caching experiment demonstrates that first-principles performance optimization can achieve massive efficiency gains. By applying vector search to cache natural language intents, we prove that AI systems can be built to handle enterprise scale—reducing latency from seconds to milliseconds and scaling throughput without a linear increase in infrastructure costs.
