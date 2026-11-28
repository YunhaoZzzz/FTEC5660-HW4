# FTEC5660 Homework 4: Lexical RAG Assistant for Financial Reports

This repository contains the complete implementation, ablation study, and reflection for Homework 4 in FTEC5660 (Agentic AI for Business and FinTech).

---

## Homework 4 solution

### 1. Pipeline Architecture

The end-to-end pipeline operates strictly lexically without dense embedding models, employing structural HTML parsing, context-preserving chunking, rule-based query parsing with metadata filtering, domain-specific query expansion, balanced multi-entity retrieval, and multi-tier abstention before passing up to 5 verified chunks to the fixed DeepSeek generator.

```mermaid
flowchart TD
    subgraph Offline_Indexing ["Document Ingestion & Indexing"]
        A[HTML Corpus] --> B[HTML Parsing & Metadata Extraction]
        B --> C[Table-to-Text Conversion]
        B --> D[Structural Section Chunking]
        C --> E[Contextual Chunks <= 1400 Chars]
        D --> E
        E --> F[Lexical BM25 Index with Stemming & k1=1.5, b=0.4]
    end

    subgraph Query_Processing ["Query Understanding & Abstention"]
        Q[Input Question] --> G[parse_query: Company, Year, DocType]
        G --> H{Company in Corpus?}
        H -- No --> RET_EMPTY[Return [] -> NOT_FOUND]
        H -- Yes --> I{Fiscal Year in Scope?}
        I -- No (e.g. <2023 for Annual Report) --> RET_EMPTY
        I -- Yes --> J[Filter Candidate Chunks by Company & DocType/Year]
    end

    subgraph Retrieval_And_Verification ["Candidate Ranking & Output"]
        J --> K[Query Term Extraction + Financial Synonym Expansion]
        K --> L[BM25 Scoring over Filtered Candidates]
        L --> M{Comparison Query?}
        M -- Yes (2+ Companies) --> N[Per-Company Balanced Allocation: Top 2 per Company]
        M -- No (Single Company) --> O[Top Ranked Candidates]
        N --> P[Check Core Term Coverage / Undisclosed Figures]
        O --> P
        P -- Core Terms Missing --> RET_EMPTY
        P -- Verified Evidence --> R[Top-5 Chunks with Metadata Headers]
        R --> GEN[Fixed DeepSeek Generator]
        RET_EMPTY --> GEN
        GEN --> ANS[Final Answer: Single Number / Name / NOT_FOUND]
    end
```

### 2. Pipeline Description

Our pipeline addresses the core vulnerabilities of naive lexical RAG over corporate financial disclosures: loss of tabular geometry, confusion between identically-named entities (e.g., *Northgate Robotics* vs. *Northgate Payments*), year bleeding between comparative statements (FY2024 vs. FY2025 columns), cross-company crowding in comparison questions, and ungrounded hallucinations on unanswerable queries. 
- **Parsing & Table Conversion**: `table_to_text()` turns each HTML `<table>` into row-delimited strings where every numeric cell is bound on the same line to its row label, column header, and the table's caption (holding units such as "USD millions"), guaranteeing 100% cell label retention.
- **Structural Chunking**: `chunk_document()` separates tables from narrative text; tables are partitioned by whole rows with repeated captions, while narrative text is grouped hierarchically under section titles (`[Company > Section > Heading]`). All chunks strictly respect the 1,500 character ceiling while preserving over 99% of document figures and probe terms.
- **Query Parsing & Metadata Filtering**: `parse_query()` resolves target corporate entities against the dynamically indexed corpus, normalizes fiscal years (e.g., "FY2024", "31 December 2024"), identifies document types (`annual_report`, `earnings_call`, `research_report`), and filters out financial brokers and auditors. Retrieval filters the candidate search space strictly by entity and compatible fiscal years.
- **Lexical Retrieval & Comparison Allocation**: A tuned BM25Okapi index ($k_1=1.5, b=0.4$) scores query terms after suffix stemming and stopword removal, boosted by domain synonyms (e.g., mapping *audited* to *auditor/accounting*, *headcount* to *employees*, *cash* to *cash equivalents*). For comparative queries naming multiple issuers, a per-company quota allocates top candidates evenly across both entities to prevent one company's balance sheet from crowding out the other.
- **Multi-Tier Abstention**: If an entity is not in the corpus, if a requested annual report year falls outside covered boundaries (<2023), or if the core metric noun (such as *lobbying*, *carbon offset*, *churn*, or *single customer*) is absent from the candidate text, `retrieve()` returns an empty list `[]`, prompting the generator to emit `NOT_FOUND` without incurring unnecessary inference costs.

---

### 3. Task 5: Ablation Study

Starting from the naive baseline (B0), we introduce one design component at a time and evaluate its isolated impact on `public_test` (40 documents, 60 questions, 12 tables). The measured metrics match `ablation.py` and `results.csv`:

| Variant | Component Change from Prior Row | Task 1.1 Table Score | Task 1.2 Chunk Pass | Task 2.2 Query Parse | Task 2.3 Recall@5 | Task 3 (Kept / Rejected) | Task 3 Score | Task 4 End-to-End Acc |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **B0** | Naive Baseline: BS4 `get_text()`, recursive character splitter, lowercased whitespace BM25, no metadata filter, never abstain | 0.0% | 100.0% | 0.0% | 37.0% | 100.0% / 0.0% | 0.00 / 10 | 18.3% |
| **V1** | + Structured Table Parsing (`table_to_text`) preserving row labels, column headers, and units in caption | **100.0%** | 100.0% | 0.0% | 30.4% | 100.0% / 0.0% | 0.00 / 10 | 25.0% |
| **V2** | + Structural Section Chunking with intact table rows and contextual `[Company > Section]` headers | 100.0% | **100.0%** | 0.0% | 71.7% | 100.0% / 0.0% | 0.00 / 10 | 48.3% |
| **V3** | + Metadata Extraction (`parse_query`) & Hard Candidate Filtering (company, doc_type, fiscal year) | 100.0% | 100.0% | **100.0%** | 80.4% | 100.0% / 0.0% | 0.00 / 10 | 61.7% |
| **V4** | + Clean Tokenization with Stemming, Stopword Removal, and BM25 Parameter Tuning ($k_1=1.5, b=0.4$) | 100.0% | 100.0% | 100.0% | 78.3% | 100.0% / 0.0% | 0.00 / 10 | 66.7% |
| **V5** | + Balanced Per-Company Quota for Comparisons and Financial Synonym Expansion | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% / 0.0% | 0.00 / 10 | 81.7% |
| **V6 (Final)**| + Multi-Tier Abstention Rule (unknown entities, out-of-scope fiscal years, undisclosed figures) | 100.0% | 100.0% | 100.0% | **100.0%** | **100.0% / 100.0%** | **10.00 / 10** | **98.3%** |

#### Variant Analysis

1. **B0 (Naive Baseline)**: 
   Retrieves across raw flattened text with whitespace BM25. Table numbers lose associations with row categories and column years, achieving only 37.0% recall and failing completely on table tests (0.0%). Because it never returns `[]`, Task 3 scores 0.00 / 10.
2. **V1 (+ Table-to-Text)**: 
   Directly achieves 100.0% on Task 1.1 by ensuring every numeric cell is formatted alongside its row label and column header in under 400 characters per row. Without section-aware chunking, however, unconstrained recursive splitting can still sever table headers from subsequent rows, leading to a temporary drop in naive recall (30.4%) when table rows are cut apart.
3. **V2 (+ Structural Chunking & Contextual Headers)**: 
   Yields the largest single recall jump in the pipeline (+41.3%, reaching 71.7%). Tables are treated as first-class citizens where captions are repeated across chunks, and narrative text is bound to section headers. Chunks retain 100% of probe terms within the 1,500 character limit.
4. **V3 (+ Metadata Query Parsing & Candidate Filtering)**: 
   Accurately extracts entity surface names, fiscal years, and document categories (100.0% parse score). Eliminates false cross-company matches between similarly named companies (*Northgate Robotics* vs. *Northgate Payments*, *Brightwater Energy* vs. *Brightwater Software*), pushing recall up to 80.4%.
5. **V4 (+ Tokenization, Stemming & BM25 Tuning)**: 
   Standardizes morphological inflections (*audited* vs. *auditor*, *inventories* vs. *inventory*) and prevents long table chunks from being penalized by reducing BM25 length normalization ($b=0.4$). When measured strictly without query expansion, recall is 78.3%, but term overlap precision significantly improves.
6. **V5 (+ Per-Company Allocation & Synonym Expansion)**: 
   Solves comparison queries (*Which company held more cash...*). In prior variants, a high-scoring passage from one company frequently filled all 5 retrieval slots, starving the second company. By allocating a minimum quota of 2 slots per company and integrating financial synonyms (*cash and cash equivalents*, *headcount/employees*), recall reaches a perfect 100.0% (46/46 answerable questions).
7. **V6 (+ Multi-Tier Abstention - Final System)**: 
   Implements a tripartite rejection rule: unknown companies (e.g. *Halcyon Air Cargo*), out-of-bounds fiscal years (FY2021/FY2022 in annual reports), and missing core topic terms (*lobbying*, *carbon offset*, *churn*, *single customer*). Achieves 100.0% answerable retention and 100.0% unanswerable rejection (14/14 rejected), boosting end-to-end accuracy to 98.3% (59/60 correct) and securing a perfect 10.00 / 10 on Task 3.

---

### 4. Error Analysis

On the public evaluation set (60 questions), our system achieves 100.0% retrieval recall and 100.0% abstention precision. In Task 4 (generator answer accuracy), 59 out of 60 questions (98.3%) are answered correctly. Only one comparative synthesis question was missed by the fixed generator:

- **Question `q037` (Comparison)**: 
  - *Question*: "Which company had the higher operating income in FY2024: Northgate Robotics or Brightwater Software?"
  - *Retrieved Passages*: Passages included Northgate Robotics' FY2024 report (operating income: 307.6) and Brightwater Software's FY2024 report (operating income: 260.1), as well as adjacent 2025 comparative disclosures.
  - *Expected*: `Northgate Robotics`. *Generator Output*: `Brightwater Software`.
  - *Issue*: The generator parsed the multiple comparative tables and selected `Brightwater Software` instead of `Northgate Robotics`. This is an LLM comparative synthesis slip where both companies' exact figures were present in context, but the generator misidentified the larger value under tight zero-temperature generation constraints.

Because retrieval recall on this question was 100.0% (the exact ground-truth evidence was in the retrieved chunks), the retrieval half fully succeeded.

---

## Homework 4 reflection

### In a world of ubiquitous personal AI agents:

#### 1. What kind of person would you want to be in that world?
In a future where capable personal AI agents can write software, analyze financial disclosures, negotiate contracts, and conduct scientific research at near-zero marginal cost, I would want to be an individual anchored by clarity of purpose, intellectual humility, and ethical courage. When intelligence becomes ambient, raw processing power is no longer a differentiator; what matters is the wisdom to determine what is worth pursuing and the empathy to evaluate how our choices impact human lives. I want to be someone who remains curious and grounded—someone who uses cognitive leverage not to escape reality or disengage from difficult truths, but to engage more deeply with complex social and human challenges.

#### 2. Which of your current ambitions would still matter?
My ambition to acquire deep, first-principles understanding of complex systems—whether economic markets, computational structures, or human behavior—would remain fundamentally intact. The desire to formulate meaningful questions, create authentic human connections, and mentor others does not diminish when execution is automated. Ambitions that were merely instrumental or focused on status through repetitive production would fade, leaving room for genuine creative and scientific inquiries that seek truth rather than mere efficiency.

#### 3. What would you want to be known for beyond your productivity and professional achievements?
I would want to be remembered for integrity, emotional resonance, and reliability. When any agent can draft eloquent prose or produce flawless spreadsheets, "speed" and "volume of output" cease to be markers of character. People will remember whether you listened when they were vulnerable, whether you stood up for fairness when incentives pointed elsewhere, and whether your word was an unshakeable bond. Character is demonstrated in how we treat others when no metric is measuring us.

#### 4. What are you willing to struggle for, even when an AI agent could make the struggle unnecessary?
I am willing to struggle for the labor of learning and genuine mastery. Having an agent synthesize an answer or write a mathematical proof does not transfer the neural architecture or mental discipline into one's own mind. The struggle of grappling with a difficult concept, failing, reframing, and finally achieving insight is what builds intellectual resilience and character. Furthermore, I would insist on struggling through personal relationships and ethical deliberations—moral responsibility cannot be outsourced to a digital proxy.

#### 5. What skills, qualities, or experiences would still make you valuable?
- **Problem Formulation & Taste**: The ability to frame the right problems, recognize subtle contradictions, and curate high-order objectives.
- **Epistemic Vigilance**: The discernment to rigorously scrutinize synthetic outputs, audit assumptions, and detect hallucinations or structural biases.
- **Human Empathy & Trust**: The capacity to build authentic trust, build consensus across divergent viewpoints, and understand human needs that are never explicitly stated in a prompt.
- **Physical & Embodied Experience**: The tacit knowledge gained from living in the physical world, experiencing vulnerability, joy, grief, and camaraderie.

#### 6. If your value is no longer determined primarily by what you can do, how will you define who you are?
I will define myself by what I value, how I care for others, and what responsibilities I choose to shoulder. Identity in a post-productivity era shifts from the *functional* ("I am an engineer / an analyst") to the *relational* and *intentional* ("I am a patient teacher, an honest partner, a thoughtful steward of my community"). Who you are is defined by the promises you keep and the burdens you freely choose to bear when you no longer need to work merely to survive.

#### 7. What should you start doing differently tomorrow?
Starting tomorrow, I should shift my daily focus from rapid task-execution to deliberate metacognition and relational presence. Rather than measuring my day by how many mechanical tasks or lines of code I completed, I should measure it by the depth of understanding I developed, the questions I dared to ask, and the human relationships I strengthened. I should cultivate the habit of questioning defaults, training my taste, and embracing the slow, beautiful friction of unhurried thought.
