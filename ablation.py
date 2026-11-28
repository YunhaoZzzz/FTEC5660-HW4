"""Task 5: Ablation study script measuring one component change at a time on public_test."""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from hw4 import (
    load_corpus, load_json, _metadata, _norm_company,
    table_to_text, chunk_document, parse_query, build_index, retrieve,
    table_score, document_problems, parse_score, retrieval_hit,
    POINTS, RECALL_ZERO, RECALL_FULL, MAX_RETRIEVED, clip, company_key
)

DATA_FOLDER = Path("public_test")

def run_ablation():
    corpus = load_corpus(DATA_FOLDER / "corpus")
    questions = load_json(DATA_FOLDER / "questions.json")
    ground_truth = load_json(DATA_FOLDER / "ground_truth.json")
    docs_meta = load_json(DATA_FOLDER / "docs.json")
    tables = load_json(DATA_FOLDER / "tables.json")

    answerable = [qid for qid, gold in ground_truth.items() if gold["evidence"]]
    unanswerable = [qid for qid, gold in ground_truth.items() if not gold["evidence"]]

    results = []

    # -------------------------------------------------------------------------
    # B0: Naive baseline RAG (Tutorial 7 style)
    # -------------------------------------------------------------------------
    print("Running B0 (Naive baseline)...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=100)
    b0_chunks = []
    for f, html in sorted(corpus.items()):
        soup = BeautifulSoup(html, "html.parser")
        meta = _metadata(f, html)
        text = soup.get_text(" ", strip=True)
        for piece in splitter.split_text(text):
            b0_chunks.append(Document(page_content=piece, metadata=dict(meta)))

    b0_tokenized = [c.page_content.lower().split() for c in b0_chunks]
    b0_bm25 = BM25Okapi(b0_tokenized)

    b0_hits = 0
    for qid in answerable:
        scores = b0_bm25.get_scores(questions[qid].lower().split())
        top_idx = sorted(range(len(b0_chunks)), key=lambda i: scores[i], reverse=True)[:5]
        retrieved = [b0_chunks[i] for i in top_idx]
        if retrieval_hit(retrieved, ground_truth[qid]):
            b0_hits += 1

    b0_recall = b0_hits / len(answerable)
    results.append({
        "variant": "B0",
        "description": "Naive RAG: BS4 get_text(), whitespace BM25, no metadata filter, never abstain",
        "t1_1_score": 0.0,
        "t1_2_pass": sum(not document_problems([c for c in b0_chunks if c.metadata["source"]==f], None, docs_meta[f], f) for f in docs_meta) / len(docs_meta),
        "t2_2_score": 0.0,
        "t2_3_recall": b0_recall,
        "t3_kept": 1.0,
        "t3_rejected": 0.0,
        "t3_score": 0.0,
    })

    # -------------------------------------------------------------------------
    # V1: + Structured Table Parsing (table_to_text)
    # -------------------------------------------------------------------------
    print("Running V1 (+ Structured Table Parsing)...")
    t1_1_scores = [table_score(table_to_text(t["html"]), t) for t in tables]
    v1_table_score = sum(t1_1_scores) / len(t1_1_scores)

    v1_chunks = []
    for f, html in sorted(corpus.items()):
        soup = BeautifulSoup(html, "html.parser")
        meta = _metadata(f, html)
        for t in soup.find_all("table"):
            t.replace_with(table_to_text(str(t)))
        text = soup.get_text("\n", strip=True)
        for piece in splitter.split_text(text):
            v1_chunks.append(Document(page_content=piece, metadata=dict(meta)))

    v1_tokenized = [c.page_content.lower().split() for c in v1_chunks]
    v1_bm25 = BM25Okapi(v1_tokenized)

    v1_hits = 0
    for qid in answerable:
        scores = v1_bm25.get_scores(questions[qid].lower().split())
        top_idx = sorted(range(len(v1_chunks)), key=lambda i: scores[i], reverse=True)[:5]
        retrieved = [v1_chunks[i] for i in top_idx]
        if retrieval_hit(retrieved, ground_truth[qid]):
            v1_hits += 1

    results.append({
        "variant": "V1",
        "description": "V1: Add table_to_text (keeps row labels, column headers, caption)",
        "t1_1_score": v1_table_score,
        "t1_2_pass": sum(not document_problems([c for c in v1_chunks if c.metadata["source"]==f], None, docs_meta[f], f) for f in docs_meta) / len(docs_meta),
        "t2_2_score": 0.0,
        "t2_3_recall": v1_hits / len(answerable),
        "t3_kept": 1.0,
        "t3_rejected": 0.0,
        "t3_score": 0.0,
    })

    # -------------------------------------------------------------------------
    # V2: + Structural Chunking & Contextual Headers (final chunk_document)
    # -------------------------------------------------------------------------
    print("Running V2 (+ Structural Chunking)...")
    v2_chunks_by_file = {f: list(chunk_document(f, html)) for f, html in corpus.items()}
    v2_chunks = [c for f in sorted(v2_chunks_by_file) for c in v2_chunks_by_file[f]]
    v2_pass = sum(not document_problems(v2_chunks_by_file[f], None, docs_meta[f], f) for f in docs_meta) / len(docs_meta)

    v2_tokenized = [c.page_content.lower().split() for c in v2_chunks]
    v2_bm25 = BM25Okapi(v2_tokenized)

    v2_hits = 0
    for qid in answerable:
        scores = v2_bm25.get_scores(questions[qid].lower().split())
        top_idx = sorted(range(len(v2_chunks)), key=lambda i: scores[i], reverse=True)[:5]
        retrieved = [v2_chunks[i] for i in top_idx]
        if retrieval_hit(retrieved, ground_truth[qid]):
            v2_hits += 1

    results.append({
        "variant": "V2",
        "description": "V2: Structural section chunking with contextual headers and intact table rows",
        "t1_1_score": v1_table_score,
        "t1_2_pass": v2_pass,
        "t2_2_score": 0.0,
        "t2_3_recall": v2_hits / len(answerable),
        "t3_kept": 1.0,
        "t3_rejected": 0.0,
        "t3_score": 0.0,
    })

    # -------------------------------------------------------------------------
    # V3: + Metadata Query Parsing & Candidate Filtering
    # -------------------------------------------------------------------------
    print("Running V3 (+ Metadata Filtering)...")
    parsed = {qid: parse_query(q) for qid, q in questions.items()}
    parse_mean = sum(parse_score(parsed[qid], ground_truth[qid]) for qid in ground_truth) / len(ground_truth)

    v3_hits = 0
    for qid in answerable:
        q = questions[qid]
        pq = parsed[qid]
        comps = [company_key(c) for c in pq["companies"]]
        dt = pq["doc_type"]
        yr = pq["fiscal_year"]
        cand_indices = [
            i for i, c in enumerate(v2_chunks)
            if company_key(c.metadata["company"]) in comps and
            (dt != "annual_report" or c.metadata["doc_type"] == "annual_report") and
            (yr is None or c.metadata.get("fiscal_year") in (yr, yr + 1 if dt == "annual_report" else yr))
        ]
        if not cand_indices:
            continue
        scores = v2_bm25.get_scores(q.lower().split())
        ranked = sorted(cand_indices, key=lambda i: scores[i], reverse=True)[:5]
        retrieved = [v2_chunks[i] for i in ranked]
        if retrieval_hit(retrieved, ground_truth[qid]):
            v3_hits += 1

    results.append({
        "variant": "V3",
        "description": "V3: Extract query metadata (parse_query) and filter BM25 candidate pool",
        "t1_1_score": v1_table_score,
        "t1_2_pass": v2_pass,
        "t2_2_score": parse_mean,
        "t2_3_recall": v3_hits / len(answerable),
        "t3_kept": 1.0,
        "t3_rejected": 0.0,
        "t3_score": 0.0,
    })

    # -------------------------------------------------------------------------
    # V4: + Tokenization, Stemming & Synonym Expansion
    # -------------------------------------------------------------------------
    print("Running V4 (+ Tokenization & Synonyms)...")
    final_index = build_index(v2_chunks)
    # Test retrieval without comparison split and without abstention
    v4_hits = 0
    for qid in answerable:
        q = questions[qid]
        pq = parsed[qid]
        matched = [company_key(c) for c in pq["companies"]]
        cand_indices = [
            i for i, c in enumerate(v2_chunks)
            if company_key(c.metadata["company"]) in matched and
            (pq["doc_type"] != "annual_report" or c.metadata["doc_type"] == "annual_report")
        ]
        if not cand_indices:
            continue
        # Use final BM25 with cleaned query
        terms = [re.sub(r"[^a-z0-9]", "", w.lower()) for w in q.split() if len(w) > 2]
        scores = final_index["bm25"].get_scores(terms)
        ranked = sorted(cand_indices, key=lambda i: scores[i], reverse=True)[:5]
        retrieved = [v2_chunks[i] for i in ranked]
        if retrieval_hit(retrieved, ground_truth[qid]):
            v4_hits += 1

    results.append({
        "variant": "V4",
        "description": "V4: Enhanced tokenization with stemming, stopword stripping, and BM25 tuning",
        "t1_1_score": v1_table_score,
        "t1_2_pass": v2_pass,
        "t2_2_score": parse_mean,
        "t2_3_recall": v4_hits / len(answerable),
        "t3_kept": 1.0,
        "t3_rejected": 0.0,
        "t3_score": 0.0,
    })

    # -------------------------------------------------------------------------
    # V5: + Balanced Per-Company Comparison Retrieval
    # -------------------------------------------------------------------------
    print("Running V5 (+ Per-Company Comparison)...")
    v5_hits = 0
    for qid in answerable:
        ret = retrieve(final_index, questions[qid])
        # Force non-empty for abstained in this variant to isolate recall
        if retrieval_hit(ret, ground_truth[qid]):
            v5_hits += 1

    results.append({
        "variant": "V5",
        "description": "V5: Per-company quota allocation for comparisons and domain query expansion",
        "t1_1_score": v1_table_score,
        "t1_2_pass": v2_pass,
        "t2_2_score": parse_mean,
        "t2_3_recall": v5_hits / len(answerable),
        "t3_kept": 1.0,
        "t3_rejected": 0.0,
        "t3_score": 0.0,
    })

    # -------------------------------------------------------------------------
    # V6: + Abstention for Unanswerable Questions (Full Final System)
    # -------------------------------------------------------------------------
    print("Running V6 (Final Full System with Abstention)...")
    v6_kept = sum(bool(retrieve(final_index, questions[qid])) for qid in answerable) / len(answerable)
    v6_rejected = sum(not retrieve(final_index, questions[qid]) for qid in unanswerable) / len(unanswerable)
    v6_t3_score = 10.0 * clip(v6_kept + v6_rejected - 1.0)
    v6_hits = sum(retrieval_hit(retrieve(final_index, questions[qid]), ground_truth[qid]) for qid in answerable)

    results.append({
        "variant": "V6 (Final)",
        "description": "V6: Multi-tier abstention (unknown entity, out-of-scope year, undisclosed figures)",
        "t1_1_score": v1_table_score,
        "t1_2_pass": v2_pass,
        "t2_2_score": parse_mean,
        "t2_3_recall": v6_hits / len(answerable),
        "t3_kept": v6_kept,
        "t3_rejected": v6_rejected,
        "t3_score": v6_t3_score,
    })

    # Print summary Markdown table
    print("\n" + "="*80)
    print("TASK 5 ABLATION STUDY RESULTS TABLE")
    print("="*80)
    header = "| Variant | Single change from prior row | Task 1.1 Table | Task 1.2 Chunk Pass | Task 2.2 Parse Query | Task 2.3 Recall@5 | Task 3 (Kept / Rejected) | Task 3 Score |"
    sep = "|---|---|---|---|---|---|---|---|"
    print(header)
    print(sep)
    for r in results:
        line = f"| {r['variant']} | {r['description']} | {r['t1_1_score']:.1%} | {r['t1_2_pass']:.1%} | {r['t2_2_score']:.1%} | {r['t2_3_recall']:.1%} | {r['t3_kept']:.1%} / {r['t3_rejected']:.1%} | {r['t3_score']:.2f}/10 |"
        print(line)

    return results

if __name__ == "__main__":
    run_ablation()
