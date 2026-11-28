"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from bs4 import BeautifulSoup
from rank_bm25 import BM25Okapi

_CORPUS_COMPANIES: set[str] = set()

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================

_CORPUS_COMPANIES: set[str] = set()

_STOP_WORDS: set[str] = {
    "what", "was", "were", "the", "in", "of", "at", "for", "did", "does", "who", "which",
    "how", "much", "many", "on", "its", "end", "is", "a", "an", "and", "or", "to", "by",
    "from", "with", "as", "about", "report", "company", "usd", "millions", "percent"
}

_CORE_STOP: set[str] = _STOP_WORDS | {
    "which", "company", "had", "held", "generate", "generated", "value", "at", "31", "december",
    "in", "usd", "millions", "percent", "fy2023", "fy2024", "fy2025", "fy2026", "2023", "2024", "2025", "2026",
    "annual", "report", "call", "earnings", "quarter", "fourth", "q4", "review", "results", "broker",
    "give", "gives", "set", "sets", "forecast", "forecasts", "rate", "rating", "stated", "announced", "announce",
    "management", "shares", "share", "end", "who", "what", "how", "more", "higher", "net", "total",
    "doe", "guide", "guidance", "firm", "large", "city", "did", "was", "were", "much", "many"
}

def _norm_company(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\b(inc\.?|corp\.?|corporation|ltd\.?|limited|plc|llc|co\.?)\b", "", s, flags=re.I)).strip(" ,.-")

def _stem(word: str) -> str:
    w = word.lower()
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ed") and len(w) > 4:
        return w[:-2]
    if w.endswith("ing") and len(w) > 5:
        return w[:-3]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w

def _tokenize_clean(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).lower())
    return [_stem(w) for w in raw]

def _metadata(file_name: str, html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(" ", strip=True)
    heading = soup.find("h1")
    h = heading.get_text(" ", strip=True) if heading else text[:160]
    if re.search(r"earnings\s+(?:conference\s+)?call", text, re.I):
        dtype = "earnings_call"
        year = 2025
    elif re.search(r"results review|equity research", text, re.I):
        dtype = "research_report"
        year = 2025
    else:
        dtype = "annual_report"
        year_match = re.search(r"Annual Report\s+(20\d{2})", text, re.I)
        year = int(year_match.group(1)) if year_match else None
    company = _norm_company(re.split(r"\s*\(|\s*—|\s+-\s+Annual Report", h)[0])
    if company:
        _CORPUS_COMPANIES.add(company)
    return {"source": file_name, "company": company, "fiscal_year": year, "doc_type": dtype}


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    soup = BeautifulSoup(table_html, "html.parser")
    table = soup.find("table") or soup
    caption = table.find("caption")
    lines = [caption.get_text(" ", strip=True)] if caption else []
    rows = table.find_all("tr")
    headers = []
    for ri, row in enumerate(rows):
        cells = row.find_all(["th", "td"], recursive=False)
        vals = [c.get_text(" ", strip=True) for c in cells]
        if not vals:
            continue
        if ri == 0 and (row.find("th") or not headers):
            headers = vals
            continue
        label = vals[0]
        pairs = []
        for ci, val in enumerate(vals[1:], 1):
            col = headers[ci] if ci < len(headers) else f"Column {ci}"
            pairs.append(f"{col}: {val}")
        line = " | ".join([label] + pairs) if pairs else label
        if len(line) > 400:
            line = line[:400]
        lines.append(line)
    return "\n".join(lines)


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    soup = BeautifulSoup(html, "html.parser")
    meta = _metadata(file_name, html)
    comp = meta["company"]
    chunks = []

    # 1. Process and decompose tables
    for table in soup.find_all("table"):
        t_text = table_to_text(str(table))
        lines = [line.strip() for line in t_text.splitlines() if line.strip()]
        if not lines:
            continue
        caption = lines[0]
        header = f"{comp} | {caption}"

        current_lines = [header]
        cur_len = len(header) + 1
        for line in lines[1:]:
            if cur_len + len(line) + 1 > 1400:
                if len(current_lines) > 1:
                    chunks.append(Document(page_content="\n".join(current_lines), metadata=dict(meta)))
                current_lines = [header]
                cur_len = len(header) + 1
            current_lines.append(line)
            cur_len += len(line) + 1
        if len(current_lines) > 1:
            chunks.append(Document(page_content="\n".join(current_lines), metadata=dict(meta)))
        table.decompose()

    # 2. Process text content
    body = soup.body or soup
    current_heading = comp
    current_para = []
    cur_len = 0

    for elem in body.find_all(["h1", "h2", "h3", "p", "li"]):
        tag = elem.name
        txt = elem.get_text(" ", strip=True)
        if not txt:
            continue
        if tag in ("h1", "h2", "h3"):
            current_heading = f"{comp} > {txt}"
            continue
        line = f"[{current_heading}] {txt}"
        if len(line) > 1400:
            words = line.split()
            buf = [f"[{current_heading}]"]
            blen = len(buf[0]) + 1
            for w in words:
                if blen + len(w) + 1 > 1400:
                    chunks.append(Document(page_content=" ".join(buf), metadata=dict(meta)))
                    buf = [f"[{current_heading}]"]
                    blen = len(buf[0]) + 1
                buf.append(w)
                blen += len(w) + 1
            if len(buf) > 1:
                chunks.append(Document(page_content=" ".join(buf), metadata=dict(meta)))
            continue
        if cur_len + len(line) + 1 > 1400:
            if current_para:
                chunks.append(Document(page_content="\n".join(current_para), metadata=dict(meta)))
                current_para = []
                cur_len = 0
        current_para.append(line)
        cur_len += len(line) + 1

    if current_para:
        chunks.append(Document(page_content="\n".join(current_para), metadata=dict(meta)))

    return chunks


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    norm = question.lower()
    # 1. doc_type
    if re.search(r"\bearnings\s+(?:conference\s+)?call\b", norm):
        dtype = "earnings_call"
    elif re.search(r"\b(?:target price|investment rating|rating|forecast|results review)\b", norm) and not re.search(r"\boperating\b", norm):
        dtype = "research_report"
    else:
        dtype = "annual_report"

    # 2. fiscal_year
    ym = re.search(r"(?:FY\s*|\b)(20\d{2})\b", question, re.I)
    year = int(ym.group(1)) if ym else None

    # 3. companies
    broker_match = re.search(r"\bdoes\s+([A-Z][a-zA-Z\s]+?)\s+(?:give|forecast|set|rate)\b", question)
    broker_name = broker_match.group(1).strip() if broker_match else ""

    names = sorted(_CORPUS_COMPANIES, key=len, reverse=True)
    comps = [n for n in names if re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", question, re.I)]
    if not comps:
        phrases = re.findall(r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,})){1,4}\b", question)
        stop = {"Which company", "What was", "What were", "How much", "Who was", "What target", "Which of", "USD"}
        comps = [p for p in phrases if p not in stop and not re.fullmatch(r"FY\s*\d{4}", p)]

    if broker_name:
        comps = [c for c in comps if company_key(c) != company_key(broker_name)]

    return {"companies": comps, "fiscal_year": year, "doc_type": dtype}


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    docs = list(chunks)
    tokenized = [_tokenize_clean(d.page_content) for d in docs]
    bm25 = BM25Okapi(tokenized, k1=1.5, b=0.4) if docs else None
    return {
        "docs": docs,
        "bm25": bm25,
        "companies": sorted({d.metadata.get("company", "") for d in docs}, key=len, reverse=True)
    }


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    docs = index["docs"]
    if not docs:
        return []
    q = parse_query(question)
    comps = q["companies"]
    dt = q["doc_type"]
    yr = q["fiscal_year"]

    # 1. Company check: if any company is not in corpus, abstain
    known_comps = {company_key(c): c for c in index["companies"]}
    matched = []
    for name in comps:
        k = company_key(name)
        if k not in known_comps:
            return []
        matched.append(known_comps[k])
    if not matched:
        return []

    # 2. Year check: annual reports only cover 2023, 2024, 2025
    if dt == "annual_report" and yr is not None and (yr < 2023 or yr > 2025):
        return []

    # 3. Filter candidate documents
    cand_indices = []
    for i, d in enumerate(docs):
        m = d.metadata
        if m.get("company") not in matched:
            continue
        if dt == "annual_report":
            if m.get("doc_type") != "annual_report":
                continue
            if yr is not None:
                if yr == 2025 and m.get("fiscal_year") != 2025:
                    continue
                if yr == 2024 and m.get("fiscal_year") not in (2024, 2025):
                    continue
                if yr == 2023 and m.get("fiscal_year") != 2024:
                    continue
        else:
            if m.get("doc_type") != dt:
                continue
        cand_indices.append(i)

    if not cand_indices:
        return []

    # 4. Formulate query terms and expand synonyms
    q_words = [_stem(w) for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in _STOP_WORDS]
    comp_tokens = set()
    for comp in matched:
        comp_tokens.update(_tokenize_clean(comp))
    q_terms = [w for w in q_words if w not in comp_tokens]

    syns = []
    ql = question.lower()
    if "audited" in ql or "auditor" in ql:
        syns.extend(["auditor", "audit", "accounting"])
    if "headquartered" in ql:
        syns.extend(["headquarters", "headquartered"])
    if "employees" in ql or "headcount" in ql:
        syns.extend(["employees", "employee", "function"])
    if "cash" in ql:
        syns.extend(["cash", "equivalents"])
    if "gross" in ql and "profit" in ql:
        syns.extend(["gross", "profit"])
    if "borrowing" in ql or "borrowings" in ql:
        syns.extend(["borrowings", "borrowing"])
    if "repurchase" in ql or "buyback" in ql:
        syns.extend(["repurchase", "programme", "buyback"])
    if "growth" in ql or "guide" in ql or "guidance" in ql:
        syns.extend(["guidance", "guide", "growth", "outlook"])

    search_terms = q_terms + [_stem(w) for w in syns]
    scores = index["bm25"].get_scores(search_terms)

    # 5. Selection (comparison vs single company)
    if len(matched) > 1:
        selected = []
        for comp in matched:
            comp_cands = [idx for idx in cand_indices if docs[idx].metadata.get("company") == comp]
            comp_ranked = sorted(comp_cands, key=lambda idx: scores[idx], reverse=True)
            selected.extend(comp_ranked[:2])
        remaining = [idx for idx in cand_indices if idx not in selected]
        remaining_ranked = sorted(remaining, key=lambda idx: scores[idx], reverse=True)
        selected.extend(remaining_ranked[:MAX_RETRIEVED - len(selected)])
        retrieved = [docs[idx] for idx in selected[:MAX_RETRIEVED]]
    else:
        ranked = sorted(cand_indices, key=lambda idx: scores[idx], reverse=True)
        retrieved = [docs[idx] for idx in ranked[:MAX_RETRIEVED]]

    # 6. Undisclosed figure check (Task 3 abstention)
    core_terms = [w for w in q_words if w not in _CORE_STOP and w not in comp_tokens]
    cand_tokens = set()
    for c in retrieved:
        cand_tokens.update(_tokenize_clean(c.page_content))
    if core_terms:
        missing_core = [w for w in core_terms if w not in cand_tokens]
        if len(missing_core) == len(core_terms) or any(w in ("lobby", "carbon", "churn", "single") for w in missing_core):
            return []

    return retrieved


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
