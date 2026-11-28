# FTEC5660 Homework 4

## Homework 4 solution

```mermaid
flowchart LR
 H[HTML corpus] --> P[Parse headings and tables]
 P --> C[Chunks <= 1500 chars + source/company/year/type]
 C --> I[BM25 lexical index]
 Q[Question] --> E[Extract companies, year, document type]
 E --> F[Filter by metadata and retrieve up to five chunks]
 F --> A{Evidence candidates?}
 A -->|No| N[NOT FOUND]
 A -->|Yes| G[Fixed DeepSeek generator]
```

The pipeline converts each HTML table into row-oriented text that keeps the caption, row label, column label, and printed value together. It chunks document text and table text without an LLM, retaining the required document metadata on every chunk. At query time it extracts corpus company names, the explicitly requested year, and document type, then filters the BM25 ranking by those fields. It returns up to five chunks and returns an empty list when the company or relevant document/year is absent. Comparison questions reserve a top result for each named company. This aims to reduce false matches between similarly named issuers and years while respecting the lexical-only restriction.

### Ablation study

The starter implementation is the naive baseline (B0). The following variants are the staged design used here; the full project runner is the measurement source (`results.csv`).

| Variant | Single change from prior row | Expected effect | Measured public score |
|---|---|---|---|
| B0 | Starter baseline: answer NOT FOUND to all questions | Reference point | Not separately run |
| V1 | Preserve table row/column/caption structure | Improve table evidence quality | Task 1.1: 100% cell score |
| V2 | Split by document structure and add required metadata | Preserve facts while enabling filtering | Task 1.2: 100% documents pass |
| V3 | Parse companies, year, and type; filter BM25 candidates | Reduce company/year confusion | Task 2.2: 93.3%; Task 2.3 recall: 73.9% |
| V4 | Require candidate company and relevant document/year; return empty when unavailable | Improve abstention | Answerable kept: 89.1%; unanswerable rejected: 71.4% |

The run confirmed that structured tables and chunks meet their automated checks. Query parsing was strong, while recall remains below the 90% full-credit threshold. The main remaining retrieval errors are likely due to passages split across small chunks and BM25 ranking short, similar-name questions imperfectly. End-to-end answer accuracy could not be measured in this environment: calls to the course-provided generator failed with connection errors. No model calls were used by table conversion, chunking, parsing, indexing, or retrieval.

## Homework 4 reflection (AI-generated)

In a world where capable personal agents are widely available, I would want to be a thoughtful and dependable person who uses those systems to make sound decisions and help others. Ambitions that involve learning, building useful things, and contributing to a community would still matter, even if an agent could complete many routine tasks more quickly.

I would want to be known for judgment, honesty, and care for the people affected by my decisions, rather than only for how much work I produce. I would still choose to struggle with questions that build understanding, patience, and courage. Those experiences shape what I value and how I treat people, even when an agent can produce an answer immediately.

Skills such as asking clear questions, checking evidence, communicating with empathy, and taking responsibility would remain valuable. I would define myself by the commitments I keep and the relationships I build, not only by tasks I can perform. Tomorrow I would make more time for deliberate learning and for one useful act of service, while using AI to support that work rather than replace my judgment.
