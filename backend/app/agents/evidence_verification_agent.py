import json
import logging
import re
from collections import Counter
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from app.services.llm_service import generate_structured_answer
from app.services.vector_store_service import get_paper_chunks, search_chunks


logger = logging.getLogger(__name__)

ANALYSIS_FIELDS = (
    "objective", "methodology", "dataset", "model",
    "evaluation_metrics", "main_results", "limitations", "future_work"
)
VerificationStatus = Literal[
    "fully_supported", "partially_supported", "unsupported"
]
GranularVerificationStatus = Literal[
    "SUPPORTED",
    "PARTIALLY_SUPPORTED",
    "UNSUPPORTED",
    "NOT_FOUND",
    "CONFLICTING",
    "INCORRECT_CITATION",
    "NOT_APPLICABLE",
]
ClaimType = Literal[
    "paper_fact", "cross_paper_fact", "numeric_result", "limitation",
    "future_work", "candidate_gap", "generated_inference",
    "report_synthesis", "comparison_claim", "other"
]
ALLOWED_FIELD_GROUPS = {
    "objective": {"objective"},
    "methodology": {"methodology", "model"},
    "dataset": {"dataset", "methodology"},
    "model": {"model", "methodology"},
    "evaluation_metrics": {"evaluation_metrics", "main_results"},
    "main_results": {"main_results", "evaluation_metrics"},
    "limitations": {"limitations"},
    "future_work": {"future_work", "limitations"},
    "candidate_gap": {
        "limitations", "future_work", "methodology", "dataset", "model",
        "main_results", "evaluation_metrics"
    },
    "generated_inference": {
        "limitations", "future_work", "methodology", "dataset", "model",
        "main_results", "evaluation_metrics"
    },
    "report_synthesis": set(ANALYSIS_FIELDS),
    "comparison_claim": set(ANALYSIS_FIELDS)
}

CRITICAL_ISSUE_PRIORITY = {
    "numeric_mismatch": 1,
    "model_attribution_mismatch": 1,
    "wrong_percentage": 1,
    "wrong_paper_citation": 2,
    "citation_invalid": 2,
    "page_mismatch": 2,
    "chunk_mismatch": 2,
    "bibliography_citation": 2,
    "invalid_evidence_key": 3,
    "reversed_meaning": 3,
    "overgeneralization": 3,
    "overstatement": 3,
    "unsupported_claim": 3,
    "conflicting_evidence": 4,
    "missing_evidence": 5,
}

ABBREVIATIONS = (
    "et al.", "e.g.", "i.e.", "vs.", "fig.", "eq.", "dr.", "prof.", "no.", "p."
)

BROAD_OVERSTATEMENT_PATTERNS = (
    (r"\ball\b", "all"),
    (r"\balways\b", "always"),
    (r"\bproves\b", "proves"),
    (r"\bsuperior\b", "superior"),
    (r"\bnever\b", "never"),
    (r"\bevery\s+dataset\b", "every dataset"),
    (r"\bacross\s+all\b", "across all"),
    (r"\bin\s+all\s+cases\b", "in all cases"),
    (r"\buniversally\b", "universally"),
)

NOT_REPORTED_VALUES = {
    "not reported", "not reported.", "none reported", "not stated",
    "unavailable", "not mentioned", "n/a"
}

MODEL_NAME_PATTERN = re.compile(
    r"\b("
    r"Model\s+[A-Z0-9]+|Baseline(?:\s+[A-Z0-9]+)?|"
    r"CheXNet|CheXzero|CXR-CLIP|CheXagent|MedCLIP|BioViL|GLoRIA|"
    r"DenseNet(?:-\d+)?|ResNet(?:-\d+)?|ViT(?:-[A-Z0-9/]+)?|"
    r"Swin(?:Tiny|Base|Large)?|CLIP|BERT|RoBERTa|GPT(?:-\d+(?:\.\d+)?)?|"
    r"Proposed(?:\s+model|\s+method)?"
    r")\b",
    flags=re.IGNORECASE,
)


class VerificationIssue(BaseModel):
    type: str
    severity: Literal["high", "medium", "low"]
    message: str


class CitationCheck(BaseModel):
    evidence_key_valid: bool
    paper_valid: bool
    chunk_valid: bool
    page_valid: bool
    field_valid: bool
    citation_valid: bool
    store_verified: bool = False


class NumericCheck(BaseModel):
    claim_numbers: list[str] = Field(default_factory=list)
    supported_numbers: list[str] = Field(default_factory=list)
    unsupported_numbers: list[str] = Field(default_factory=list)


class SemanticDecision(BaseModel):
    claim_id: str
    status: VerificationStatus
    granular_status: Optional[GranularVerificationStatus] = None
    issue_type: Optional[str] = None
    explanation: Optional[str] = None
    suggested_revision: Optional[str] = None


class SemanticVerificationOutput(BaseModel):
    decisions: list[SemanticDecision] = Field(default_factory=list)


def _value(item: Any, name: str):
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def _has_text(value: Any) -> bool:
    return value is not None and bool(str(value).strip())


def _is_not_reported(value: Any) -> bool:
    if not _has_text(value):
        return False
    return str(value).strip().casefold() in NOT_REPORTED_VALUES


def _looks_like_bibliography_text(text: str) -> bool:
    cleaned = str(text or "").strip()
    if not cleaned:
        return False
    lower = cleaned.casefold()
    et_al_count = len(re.findall(r"\bet al\.|\([12]\d{3}\)", lower))
    if lower.startswith("references") and et_al_count >= 2:
        return True
    citation_markers = len(re.findall(r"\[\d{1,3}\]|\bdoi:\s*10\.", lower))
    return et_al_count >= 4 or citation_markers >= 4


def _split_claim_units(text: str) -> list[str]:
    """Split multi-sentence or bulleted text into atomic claims when safe."""
    raw = str(text or "").strip()
    if not raw:
        return []

    lines = [
        re.sub(r"^(?:[-*•]+|\d+[.)])\s+", "", line.strip())
        for line in re.split(r"\n+", raw)
        if line.strip()
    ]
    segments: list[str] = []
    for line in lines:
        protected = line
        placeholders: list[tuple[str, str]] = []
        for idx, abbr in enumerate(ABBREVIATIONS):
            token = f"__ABBR_{idx}__"
            pattern = re.compile(re.escape(abbr), re.IGNORECASE)
            if pattern.search(protected):
                protected = pattern.sub(token, protected)
                placeholders.append((token, abbr))
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", protected)
        for part in parts:
            restored = part
            for token, abbr in placeholders:
                restored = restored.replace(token, abbr)
            restored = restored.strip()
            if restored:
                segments.append(restored)

    if len(segments) <= 1:
        return [raw]

    merged: list[str] = []
    for seg in segments:
        if merged and len(seg) < 25:
            merged[-1] = f"{merged[-1]} {seg}".strip()
        elif len(seg) < 25 and len(segments) > 1:
            merged.append(seg)
        else:
            merged.append(seg)

    if len(merged) >= 2 and len(merged[-1]) < 25:
        merged[-2] = f"{merged[-2]} {merged[-1]}".strip()
        merged.pop()

    if len(merged) <= 1 or any(len(item) < 20 for item in merged):
        return [raw]
    return merged


class _VectorEvidenceIndex:
    """Lazy per-paper ChromaDB cache for verification and context retrieval."""

    def __init__(self, papers: list[Any], registry: dict[str, dict]) -> None:
        self._chunks_by_paper: dict[int, list[dict]] = {}
        self._by_id: dict[int, dict[str, dict]] = {}
        self._pos_by_id: dict[int, dict[str, int]] = {}
        self._valid_pages: dict[int, set[int]] = {}
        self._anchored: dict[int, bool] = {}
        self._registry = registry
        self._reg_entries_by_paper: dict[int, list[tuple[str, str]]] = {}
        for ref in registry.values():
            pid = ref.get("paper_id")
            if pid is None:
                continue
            entries = self._reg_entries_by_paper.setdefault(int(pid), [])
            ev_text = str(ref.get("evidence_text") or "")
            if _has_text(ref.get("chunk_id")):
                entries.append((str(ref["chunk_id"]), ev_text))
            for item in ref.get("evidence_items") or []:
                if _has_text(item.get("chunk_id")):
                    entries.append((
                        str(item["chunk_id"]),
                        str(item.get("supporting_text") or ev_text),
                    ))

    @staticmethod
    def _text_anchors_to_chunk(evidence_text: str, chunk_text: str) -> bool:
        ev_norm = " ".join(str(evidence_text or "").split()).casefold()
        ch_norm = " ".join(str(chunk_text or "").split()).casefold()
        if len(ev_norm) < 10 or not ch_norm:
            return False
        return ev_norm in ch_norm

    def get_chunks(self, paper_id: int) -> list[dict]:
        pid = int(paper_id)
        if pid not in self._chunks_by_paper:
            try:
                chunks = get_paper_chunks(pid) or []
            except Exception as exc:
                logger.debug("ChromaDB lookup failed for paper %s: %s", pid, exc)
                chunks = []
            self._chunks_by_paper[pid] = chunks
            self._by_id[pid] = {
                str(c["chunk_id"]): c for c in chunks if c.get("chunk_id") is not None
            }
            self._pos_by_id[pid] = {
                str(c["chunk_id"]): idx
                for idx, c in enumerate(chunks)
                if c.get("chunk_id") is not None
            }
            self._valid_pages[pid] = {
                int(c["page_number"])
                for c in chunks
                if c.get("page_number") is not None
            }
            reg_entries = self._reg_entries_by_paper.get(pid, [])
            chroma_map = self._by_id[pid]
            self._anchored[pid] = bool(chunks) and (
                not reg_entries
                or any(
                    cid in chroma_map
                    and self._text_anchors_to_chunk(
                        ev_text, chroma_map[cid].get("text", "")
                    )
                    for cid, ev_text in reg_entries
                )
            )
        return self._chunks_by_paper[pid]

    def is_anchored(self, paper_id: int) -> bool:
        self.get_chunks(paper_id)
        return self._anchored.get(int(paper_id), False)

    def get_chunk(self, paper_id: int, chunk_id: str) -> Optional[dict]:
        self.get_chunks(paper_id)
        return self._by_id.get(int(paper_id), {}).get(str(chunk_id))

    def valid_pages(self, paper_id: int) -> set[int]:
        self.get_chunks(paper_id)
        return self._valid_pages.get(int(paper_id), set())

    def chunks_on_page(self, paper_id: int, page_number: int) -> list[dict]:
        chunks = self.get_chunks(paper_id)
        return [
            c for c in chunks
            if c.get("page_number") is not None
            and int(c["page_number"]) == int(page_number)
        ]

    def surrounding_chunks(self, paper_id: int, chunk_id: str, window: int = 1) -> list[dict]:
        chunks = self.get_chunks(paper_id)
        pos = self._pos_by_id.get(int(paper_id), {}).get(str(chunk_id))
        if pos is None:
            return []
        start = max(0, pos - window)
        end = min(len(chunks), pos + window + 1)
        return [chunks[i] for i in range(start, end) if i != pos]

    def search_for_paper(
        self, query: str, paper_id: int, limit: int = 4
    ) -> list[dict]:
        pid = int(paper_id)
        all_chunks = self.get_chunks(pid)
        if not all_chunks or not _has_text(query):
            return []

        merged: dict[str, dict] = {}
        try:
            semantic = search_chunks(query=query, paper_id=pid, n_results=limit) or []
        except Exception as exc:
            logger.debug("Semantic chunk search failed for paper %s: %s", pid, exc)
            semantic = []

        for item in semantic:
            if item.get("paper_id") is not None and int(item["paper_id"]) != pid:
                continue
            cid = str(item.get("chunk_id") or "")
            if cid and not _looks_like_bibliography_text(item.get("text", "")):
                merged[cid] = dict(item)

        q_tokens = _normalized_tokens(query)
        q_nums = set(extract_numbers(query))
        scored: list[tuple[float, dict]] = []
        for chunk in all_chunks:
            text = chunk.get("text") or ""
            if _looks_like_bibliography_text(text):
                continue
            c_tokens = _normalized_tokens(text)
            c_nums = set(extract_numbers(text))
            token_overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            num_overlap = len(q_nums & c_nums) / max(1, len(q_nums)) if q_nums else 0.0
            score = 0.65 * token_overlap + 0.35 * num_overlap
            if score >= 0.2:
                scored.append((score, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        for _, chunk in scored[:limit]:
            cid = str(chunk.get("chunk_id") or "")
            if cid and cid not in merged:
                merged[cid] = dict(chunk)

        return list(merged.values())[:limit]


def _normalize_evidence_items(field: Any, paper_id: int) -> list[dict]:
    raw_items = _value(field, "evidence")
    items: list[dict] = []
    if isinstance(raw_items, list):
        for entry in raw_items:
            text = _value(entry, "supporting_text") or _value(entry, "evidence_text")
            if not _has_text(text):
                continue
            items.append({
                "paper_id": int(_value(entry, "paper_id") or paper_id),
                "page_number": _value(entry, "page_number"),
                "supporting_text": str(text).strip(),
                "chunk_id": _value(entry, "chunk_id"),
                "section": _value(entry, "section"),
            })
    if not items and _has_text(_value(field, "evidence_text")):
        items.append({
            "paper_id": int(paper_id),
            "page_number": _value(field, "page_number"),
            "supporting_text": str(_value(field, "evidence_text")).strip(),
            "chunk_id": _value(field, "chunk_id"),
            "section": None,
        })
    return items


def build_verification_evidence_registry(papers: list[Any]) -> dict[str, dict]:
    registry = {}
    for paper in papers:
        paper_id = int(_value(paper, "paper_id"))
        analysis = _value(paper, "analysis") or {}
        for field_name in ANALYSIS_FIELDS:
            field = _value(analysis, field_name) or {}
            items = _normalize_evidence_items(field, paper_id)
            primary_text = _value(field, "evidence_text")
            if not _has_text(primary_text) and items:
                primary_text = " ".join(i["supporting_text"] for i in items)
            elif len(items) > 1:
                combined = " ".join(i["supporting_text"] for i in items)
                if primary_text and primary_text not in combined:
                    primary_text = f"{primary_text} {combined}".strip()
                else:
                    primary_text = combined
            registry[f"P{paper_id}_{field_name}"] = {
                "paper_id": paper_id,
                "field": field_name,
                "value": _value(field, "value"),
                "evidence_text": primary_text,
                "page_number": _value(field, "page_number")
                if _value(field, "page_number") is not None
                else (items[0]["page_number"] if items else None),
                "chunk_id": _value(field, "chunk_id")
                or (items[0]["chunk_id"] if items else None),
                "citation_valid": bool(_value(field, "citation_valid")),
                "evidence_items": items,
                "evidence_status": _value(field, "evidence_status"),
                "conflicting_details": _value(field, "conflicting_details"),
                "uncertainty_note": _value(field, "uncertainty_note"),
            }
    return registry


def _evidence_ref(key: str, reference: dict) -> dict:
    return {
        "evidence_key": key,
        "paper_id": reference.get("paper_id"),
        "field": reference.get("field"),
        "page_number": reference.get("page_number"),
        "chunk_id": reference.get("chunk_id"),
        "citation_valid": reference.get("citation_valid"),
        "supporting_text": reference.get("evidence_text"),
    }


def _claim_type_for_field(field_name: str, value: str) -> str:
    if field_name == "limitations":
        return "limitation"
    if field_name == "future_work":
        return "future_work"
    if field_name == "main_results" and extract_numbers(value):
        return "numeric_result"
    return "paper_fact"


def collect_agent2_claims(
    papers: list[Any], registry: dict[str, dict]
) -> list[dict]:
    claims = []
    for paper in papers:
        paper_id = int(_value(paper, "paper_id"))
        for field_name in ANALYSIS_FIELDS:
            key = f"P{paper_id}_{field_name}"
            reference = registry[key]
            if not _has_text(reference["value"]):
                continue
            text = str(reference["value"]).strip()
            if _is_not_reported(text):
                claims.append({
                    "claim": text,
                    "claim_type": "other",
                    "source_agent": "agent2",
                    "source_section": field_name,
                    "paper_ids": [paper_id],
                    "expected_field": field_name,
                    "evidence_refs": [_evidence_ref(key, reference)],
                    "is_not_reported": True,
                })
                continue
            for sub_claim in _split_claim_units(text):
                claims.append({
                    "claim": sub_claim,
                    "claim_type": _claim_type_for_field(field_name, sub_claim),
                    "source_agent": "agent2",
                    "source_section": field_name,
                    "paper_ids": [paper_id],
                    "expected_field": field_name,
                    "evidence_refs": [_evidence_ref(key, reference)],
                })
    return claims


def _output_evidence(item: dict) -> list[dict]:
    return list(item.get("evidence") or [])


def collect_agent3_claims(output: Optional[dict]) -> list[dict]:
    if not output:
        return []
    claims = []
    mappings = {
        "similarities": ("statement", "comparison_claim"),
        "differences": ("statement", "comparison_claim"),
        "comparison_cautions": ("statement", "comparison_claim"),
        "common_limitations": ("statement", "limitation"),
        "potential_conflicts": ("description", "comparison_claim"),
        "method_trends": ("description", "cross_paper_fact"),
    }
    for section, (text_field, claim_type) in mappings.items():
        for item in output.get(section, []) or []:
            text = item.get(text_field)
            evidence = _output_evidence(item)
            paper_ids = item.get("paper_ids") or sorted({
                ref.get("paper_id") for ref in evidence if ref.get("paper_id")
            })
            if _has_text(text):
                for unit in _split_claim_units(str(text).strip()):
                    claims.append({
                        "claim": unit,
                        "claim_type": claim_type,
                        "source_agent": "agent3",
                        "source_section": section,
                        "paper_ids": paper_ids,
                        "expected_field": (
                            "limitations" if section == "common_limitations"
                            else "comparison_claim"
                        ),
                        "evidence_refs": evidence,
                    })
    for observation in output.get("overall_observations", []) or []:
        if _has_text(observation):
            for unit in _split_claim_units(str(observation).strip()):
                claims.append({
                    "claim": unit,
                    "claim_type": "cross_paper_fact",
                    "source_agent": "agent3",
                    "source_section": "overall_observations",
                    "paper_ids": list(output.get("paper_ids") or []),
                    "expected_field": "comparison_claim",
                    "evidence_refs": [],
                })
    return claims


REPORT_CITATION = re.compile(
    r"\[Paper\s+(\d+),\s*p\.([^,\]]+),\s*([^\]]+)\]",
    flags=re.IGNORECASE
)


def _parse_report_citations(
    citations: list[re.Match], by_chunk: dict[tuple[int, str], tuple[str, dict]]
) -> tuple[list[dict], list[int]]:
    refs, paper_ids = [], []
    for citation in citations:
        paper_id = int(citation.group(1))
        raw_page = citation.group(2).strip()
        page = int(raw_page) if raw_page.isdigit() else raw_page
        chunk_id = citation.group(3).strip()
        key_and_ref = by_chunk.get((paper_id, chunk_id))
        key = key_and_ref[0] if key_and_ref else f"P{paper_id}_unknown"
        refs.append({
            "evidence_key": key,
            "paper_id": paper_id,
            "page_number": page,
            "chunk_id": chunk_id,
        })
        paper_ids.append(paper_id)
    return refs, list(dict.fromkeys(paper_ids))


def collect_report_claims(
    report: dict, registry: dict[str, dict]
) -> list[dict]:
    claims = []
    by_chunk: dict[tuple[int, str], tuple[str, dict]] = {}
    for key, ref in registry.items():
        if _has_text(ref.get("chunk_id")):
            by_chunk[(ref["paper_id"], str(ref["chunk_id"]))] = (key, ref)
        for item in ref.get("evidence_items") or []:
            if _has_text(item.get("chunk_id")):
                by_chunk.setdefault(
                    (int(item["paper_id"]), str(item["chunk_id"])),
                    (key, ref)
                )

    for section, content in report.items():
        if section == "title" or not _has_text(content):
            continue
        for paragraph in re.split(r"\n\s*\n", str(content)):
            para_citations = list(REPORT_CITATION.finditer(paragraph))
            sentences = _split_claim_units(paragraph)
            if len(sentences) <= 1:
                text = REPORT_CITATION.sub("", paragraph).strip()
                if not text:
                    continue
                refs, paper_ids = _parse_report_citations(para_citations, by_chunk)
                claims.append({
                    "claim": text,
                    "claim_type": "report_synthesis",
                    "source_agent": "agent4",
                    "source_section": section,
                    "paper_ids": paper_ids,
                    "expected_field": "report_synthesis",
                    "evidence_refs": refs,
                })
            else:
                para_refs, para_pids = _parse_report_citations(
                    para_citations, by_chunk
                )
                for sentence in sentences:
                    sent_cits = list(REPORT_CITATION.finditer(sentence))
                    text = REPORT_CITATION.sub("", sentence).strip()
                    if not text:
                        continue
                    if sent_cits:
                        refs, paper_ids = _parse_report_citations(sent_cits, by_chunk)
                    else:
                        refs, paper_ids = para_refs, para_pids
                    claims.append({
                        "claim": text,
                        "claim_type": "report_synthesis",
                        "source_agent": "agent4",
                        "source_section": section,
                        "paper_ids": paper_ids,
                        "expected_field": "report_synthesis",
                        "evidence_refs": refs,
                    })
    return claims


def collect_agent4_claims(
    output: Optional[dict], registry: dict[str, dict], verify_report: bool
) -> list[dict]:
    if not output:
        return []
    claims = []
    mappings = {
        "candidate_gaps": ("description", "candidate_gap", "candidate_gap"),
        "underexplored_areas": ("basis", "candidate_gap", "candidate_gap"),
        "future_direction_signals": (
            "direction", "generated_inference", "generated_inference"
        ),
        "research_questions": (
            "question", "generated_inference", "generated_inference"
        ),
        "research_opportunities": (
            "description", "generated_inference", "generated_inference"
        ),
        "recurring_limitations": (
            "statement", "limitation", "limitations"
        ),
        "unresolved_conflicts": (
            "description", "comparison_claim", "main_results"
        ),
    }
    for section, (text_field, claim_type, expected_field) in mappings.items():
        for item in output.get(section, []) or []:
            text = item.get(text_field)
            if not _has_text(text):
                continue
            for unit in _split_claim_units(str(text).strip()):
                claims.append({
                    "claim": unit,
                    "claim_type": claim_type,
                    "source_agent": "agent4",
                    "source_section": section,
                    "paper_ids": list(
                        item.get("supporting_paper_ids")
                        or item.get("paper_ids") or []
                    ),
                    "expected_field": expected_field,
                    "evidence_refs": _output_evidence(item),
                })
    if verify_report:
        claims.extend(collect_report_claims(output.get("report") or {}, registry))
    return claims


def extract_numbers(text: str) -> list[str]:
    clean = REPORT_CITATION.sub("", str(text))
    clean = re.sub(r"\bPaper\s+\d+\b", "", clean, flags=re.IGNORECASE)
    pattern = (
        r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?%?"
        r"(?:\s*(?:billion|million|thousand))?"
    )
    return list(dict.fromkeys(
        match.strip() for match in re.findall(pattern, clean, re.IGNORECASE)
    ))


def _canonical_number_key(token: str) -> tuple[float, str]:
    raw = str(token).strip().lower()
    suffix = ""
    if raw.endswith("%"):
        suffix = "%"
        raw = raw[:-1].strip()
    elif raw.endswith(("billion", "million", "thousand")):
        for word in ("billion", "million", "thousand"):
            if raw.endswith(word):
                suffix = word
                raw = raw[:-len(word)].strip()
                break
    numeric = float(raw.replace(",", ""))
    return (numeric, suffix)


def _number_supported(claim_num: str, evidence_nums: set[str]) -> bool:
    if claim_num in evidence_nums:
        return True
    try:
        c_val, c_unit = _canonical_number_key(claim_num)
    except ValueError:
        return False
    for ev_num in evidence_nums:
        try:
            e_val, e_unit = _canonical_number_key(ev_num)
        except ValueError:
            continue
        if c_unit == e_unit and abs(c_val - e_val) <= 1e-9:
            return True
    return False


def _detect_model_number_mismatch(
    claim_text: str, evidence_texts: list[str]
) -> Optional[str]:
    """Check if claim attributes a number to Model A when evidence ties it to Model B."""
    claim_models = list(dict.fromkeys(
        m.group(0).casefold() for m in MODEL_NAME_PATTERN.finditer(claim_text)
    ))
    claim_nums = extract_numbers(claim_text)
    if len(claim_models) != 1 or not claim_nums:
        return None

    target_model = claim_models[0]
    combined = " \n ".join(evidence_texts)
    ev_models = {m.group(0).casefold() for m in MODEL_NAME_PATTERN.finditer(combined)}
    if not ev_models or target_model not in ev_models:
        if ev_models and target_model not in ev_models:
            return (
                f"Claim references '{claim_models[0]}', which does not match "
                f"models found in the cited evidence."
            )
        return None

    if len(ev_models) < 2:
        return None

    sentences = re.split(r"\n+|(?<=[.!?;])\s+", combined)
    for num in claim_nums:
        num_bare = num.rstrip("%").strip()
        clauses_with_num = [
            s for s in sentences
            if re.search(rf"(?<!\d){re.escape(num_bare)}(?!\d)", s)
        ]
        if not clauses_with_num:
            continue
        models_with_num = [
            {m.group(0).casefold() for m in MODEL_NAME_PATTERN.finditer(clause)}
            for clause in clauses_with_num
        ]
        if any(target_model in cm for cm in models_with_num):
            continue
        if any(models_with_num):
            return (
                f"Value '{num}' in the evidence is associated with "
                f"a different model rather than '{claim_models[0]}'."
            )
    return None


def _normalized_tokens(text: str) -> set[str]:
    stopwords = {
        "a", "an", "the", "and", "or", "of", "to", "in", "on", "for",
        "with", "was", "were", "is", "are", "be", "by", "from", "that",
        "this", "these", "those", "paper", "study", "selected", "analyzed"
    }
    return {
        token for token in re.findall(r"[a-z0-9]+", str(text).casefold())
        if token not in stopwords and len(token) > 1
    }


def calculate_lexical_support(claim: str, evidence: list[dict]) -> float:
    claim_tokens = _normalized_tokens(claim)
    evidence_tokens = _normalized_tokens(" ".join(
        f"{item.get('value') or ''} {item.get('evidence_text') or ''} "
        f"{item.get('supporting_text') or ''}"
        for item in evidence
    ))
    if not claim_tokens:
        return 0.0
    return round(len(claim_tokens & evidence_tokens) / len(claim_tokens), 3)


def _issue(issue_type: str, severity: str, message: str) -> dict:
    return {"type": issue_type, "severity": severity, "message": message}


def _detect_conflicting_evidence(evidence: list[dict], registry_refs: list[dict]) -> Optional[str]:
    for item in evidence:
        if item.get("evidence_status") == "CONFLICTING_EVIDENCE" or _has_text(
            item.get("conflicting_details")
        ):
            return str(
                item.get("conflicting_details")
                or "Evidence contains conflicting values across paper sections."
            )
    if len(registry_refs) >= 2:
        nums_per_source = [set(extract_numbers(e.get("supporting_text") or "")) for e in evidence]
        non_empty = [n for n in nums_per_source if n]
        if len(non_empty) >= 2:
            # Look for same % metric values differing sharply when evidence items explicitly conflict
            for item in registry_refs:
                if _has_text(item.get("conflicting_details")):
                    return str(item["conflicting_details"])
    return None


def _build_explanation(
    verification_status: GranularVerificationStatus,
    issues: list[dict],
    evidence: list[dict],
) -> str:
    if verification_status == "NOT_APPLICABLE":
        return "The statement indicates missing or non-reported information rather than an extractable claim."
    if verification_status == "SUPPORTED":
        pages = sorted({
            str(e["page_number"]) for e in evidence if e.get("page_number") is not None
        })
        page_note = f" (page {', '.join(pages)})" if pages else ""
        return f"Claim aligns with verified evidence{page_note}."
    if issues:
        return " ".join(dict.fromkeys(issue["message"] for issue in issues))
    if verification_status == "NOT_FOUND":
        return "Relevant supporting evidence could not be located in the supplied or indexed paper chunks."
    if verification_status == "PARTIALLY_SUPPORTED":
        return "Supporting evidence covers only part of the claim or requires cautious interpretation."
    return "Supporting evidence does not substantiate the claim."


def validate_claim_deterministically(
    claim: dict,
    registry: dict[str, dict],
    store_index: Optional[_VectorEvidenceIndex] = None,
) -> dict:
    issues, evidence, matched_registry = [], [], []
    refs = claim.get("evidence_refs") or []
    expected_fields = ALLOWED_FIELD_GROUPS.get(
        claim.get("expected_field"), set(ANALYSIS_FIELDS)
    )
    checks = {
        "evidence_key_valid": bool(refs),
        "paper_valid": True,
        "chunk_valid": True,
        "page_valid": True,
        "field_valid": True,
        "citation_valid": True,
        "store_verified": False,
    }
    required_papers = {int(pid) for pid in (claim.get("paper_ids") or []) if pid is not None}

    if claim.get("is_not_reported"):
        pid = next(iter(required_papers), None)
        missed_chunks = (
            store_index.search_for_paper(claim.get("source_section") or "", pid, limit=2)
            if store_index and pid is not None
            else []
        )
        if missed_chunks and len(_normalized_tokens(missed_chunks[0].get("text", ""))) > 15:
            # Do not fail blindly without strong keyword match for the field name
            sec = (claim.get("source_section") or "").replace("_", " ")
            if sec and any(sec in (c.get("text") or "").casefold() for c in missed_chunks):
                issues.append(_issue(
                    "partial_support", "low",
                    f"Paper chunks mention '{sec}', so additional manual inspection may be needed."
                ))
        if not issues:
            return {
                **{k: v for k, v in claim.items() if k != "evidence_refs"},
                "status": "fully_supported",
                "verification_status": "NOT_APPLICABLE",
                "explanation": _build_explanation("NOT_APPLICABLE", [], []),
                "evidence": [],
                "_semantic_evidence": [],
                "issues": [],
                "citation_check": checks,
                "numeric_check": {
                    "claim_numbers": [], "supported_numbers": [], "unsupported_numbers": []
                },
                "lexical_support": 1.0,
                "_hard_failure": False,
                "_deterministic_cap": "fully_supported",
            }

    for supplied in refs:
        key = supplied.get("evidence_key")
        trusted = registry.get(key)
        if trusted is None:
            checks["evidence_key_valid"] = False
            issues.append(_issue(
                "invalid_evidence_key", "high",
                f"Evidence key {key or '<missing>'} does not exist."
            ))
            continue

        trusted_pid = trusted["paper_id"]
        if supplied.get("paper_id") not in (None, trusted_pid):
            checks["paper_valid"] = False
            issues.append(_issue(
                "wrong_paper_citation", "high",
                f"Evidence key {key} belongs to Paper {trusted_pid}, not Paper {supplied.get('paper_id')}."
            ))
        elif required_papers and trusted_pid not in required_papers:
            checks["paper_valid"] = False
            issues.append(_issue(
                "wrong_paper_citation", "high",
                f"Cited evidence comes from Paper {trusted_pid}, expected Paper {sorted(required_papers)}."
            ))

        valid_ev_items = trusted.get("evidence_items") or []
        allowed_chunks = {
            str(i["chunk_id"]) for i in valid_ev_items if i.get("chunk_id") is not None
        }
        if trusted.get("chunk_id") is not None:
            allowed_chunks.add(str(trusted["chunk_id"]))
        allowed_pages = {
            i["page_number"] for i in valid_ev_items if i.get("page_number") is not None
        }
        if trusted.get("page_number") is not None:
            allowed_pages.add(trusted["page_number"])

        sup_chunk = supplied.get("chunk_id")
        if sup_chunk is not None and str(sup_chunk) not in allowed_chunks:
            checks["chunk_valid"] = False
            issues.append(_issue(
                "chunk_mismatch", "high",
                f"Cited chunk does not match the registry for {key}."
            ))
        sup_page = supplied.get("page_number")
        if sup_page is not None and sup_page not in allowed_pages:
            checks["page_valid"] = False
            issues.append(_issue(
                "page_mismatch", "high",
                f"Cited page does not match the registry for {key}."
            ))

        # Vector store validation when anchored to this paper's ChromaDB index
        store_text_extra: list[str] = []
        if store_index is not None:
            target_chunk_id = str(sup_chunk or trusted.get("chunk_id") or "")
            target_page = sup_page if sup_page is not None else trusted.get("page_number")
            store_chunk = (
                store_index.get_chunk(trusted_pid, target_chunk_id)
                if target_chunk_id else None
            )
            valid_pages = store_index.valid_pages(trusted_pid)
            anchored = store_index.is_anchored(trusted_pid)

            if anchored and store_chunk is not None:
                checks["store_verified"] = True
                if (
                    target_page is not None
                    and store_chunk.get("page_number") is not None
                    and int(store_chunk["page_number"]) != int(target_page)
                ):
                    checks["page_valid"] = False
                    issues.append(_issue(
                        "page_mismatch", "high",
                        f"Cited page {target_page} contradicts ChromaDB chunk page {store_chunk['page_number']}."
                    ))
                chunk_text = store_chunk.get("text") or ""
                if _looks_like_bibliography_text(chunk_text) and claim.get("claim_type") != "other":
                    checks["citation_valid"] = False
                    issues.append(_issue(
                        "bibliography_citation", "high",
                        f"Cited chunk {target_chunk_id} is a bibliography section rather than supporting content."
                    ))
                sup_tokens = _normalized_tokens(trusted.get("evidence_text") or "")
                chunk_tokens = _normalized_tokens(chunk_text)
                if len(sup_tokens) >= 4 and not (sup_tokens & chunk_tokens):
                    checks["citation_valid"] = False
                    issues.append(_issue(
                        "irrelevant_citation", "high",
                        f"Cited chunk {target_chunk_id} text does not support the referenced passage."
                    ))
                store_text_extra.append(chunk_text)
                for neighbor in store_index.surrounding_chunks(trusted_pid, target_chunk_id):
                    if neighbor.get("text"):
                        store_text_extra.append(neighbor["text"])
            elif anchored:
                if target_chunk_id:
                    checks["chunk_valid"] = False
                    issues.append(_issue(
                        "chunk_mismatch", "high",
                        f"Cited chunk {target_chunk_id} does not exist in Paper {trusted_pid} ChromaDB index."
                    ))
                if (
                    isinstance(target_page, int)
                    and valid_pages
                    and target_page not in valid_pages
                ):
                    checks["page_valid"] = False
                    issues.append(_issue(
                        "page_mismatch", "high",
                        f"Cited page {target_page} does not exist in Paper {trusted_pid} (valid pages: {min(valid_pages)}-{max(valid_pages)})."
                    ))

        supplied_field = supplied.get("field")
        if supplied_field not in (None, trusted["field"]):
            checks["field_valid"] = False
        if expected_fields and trusted["field"] not in expected_fields:
            checks["field_valid"] = False
            issues.append(_issue(
                "field_mismatch", "medium",
                f"{trusted['field']} evidence is not appropriate for this claim."
            ))
        if not trusted.get("citation_valid"):
            checks["citation_valid"] = False
            issues.append(_issue(
                "citation_invalid", "high",
                f"Citation metadata for {key} is invalid."
            ))

        if _has_text(trusted.get("value")) and _has_text(trusted.get("evidence_text")):
            enriched = {
                "evidence_key": key,
                **trusted,
                "supporting_text": trusted.get("evidence_text"),
            }
            if store_text_extra:
                enriched["surrounding_context"] = "\n".join(store_text_extra)
            evidence.append(enriched)
            matched_registry.append(trusted)

    # Search ChromaDB when evidence is missing and paper has indexed chunks
    retrieved_fallback = False
    if not evidence and store_index is not None:
        search_pids = sorted(required_papers) or sorted({
            int(ref["paper_id"]) for ref in refs if ref.get("paper_id") is not None
        })
        for pid in search_pids:
            found_chunks = store_index.search_for_paper(claim["claim"], pid, limit=3)
            for ch in found_chunks:
                c_tokens = _normalized_tokens(ch.get("text") or "")
                claim_tok = _normalized_tokens(claim["claim"])
                if claim_tok and len(claim_tok & c_tokens) / len(claim_tok) >= 0.4:
                    retrieved_fallback = True
                    evidence.append({
                        "evidence_key": f"CHROMA_{pid}_{ch.get('chunk_id')}",
                        "paper_id": pid,
                        "field": claim.get("expected_field") or "paper_fact",
                        "page_number": ch.get("page_number"),
                        "chunk_id": ch.get("chunk_id"),
                        "citation_valid": True,
                        "value": ch.get("text"),
                        "evidence_text": ch.get("text"),
                        "supporting_text": ch.get("text"),
                    })

    missing_evidence_flag = False
    if not refs and not retrieved_fallback:
        missing_evidence_flag = True
        issues.append(_issue(
            "missing_evidence", "high", "The claim has no cited evidence."
        ))
    elif refs and not evidence and not issues:
        missing_evidence_flag = True
        issues.append(_issue(
            "missing_evidence", "high", "No supporting text could be located for this claim."
        ))

    supported_papers = {item["paper_id"] for item in evidence}
    missing_papers = required_papers - supported_papers
    if missing_papers and evidence:
        issues.append(_issue(
            "missing_paper_support", "medium",
            "Missing valid evidence for paper(s): "
            + ", ".join(map(str, sorted(missing_papers))) + "."
        ))

    evidence_texts = [
        f"{item.get('value') or ''} {item.get('evidence_text') or ''} "
        f"{item.get('surrounding_context') or ''}"
        for item in evidence
    ]
    claim_numbers = extract_numbers(claim["claim"])
    evidence_numbers = set(extract_numbers(" ".join(evidence_texts)))
    supported_numbers = [
        n for n in claim_numbers if _number_supported(n, evidence_numbers)
    ]
    unsupported_numbers = [
        n for n in claim_numbers if not _number_supported(n, evidence_numbers)
    ]
    if unsupported_numbers:
        issues.append(_issue(
            "numeric_mismatch", "high",
            "Numeric value(s) not supported by cited evidence: "
            + ", ".join(unsupported_numbers) + "."
        ))

    model_mismatch_msg = (
        _detect_model_number_mismatch(claim["claim"], evidence_texts)
        if evidence and not unsupported_numbers
        else None
    )
    if model_mismatch_msg:
        issues.append(_issue("model_attribution_mismatch", "high", model_mismatch_msg))

    conflict_msg = _detect_conflicting_evidence(evidence, matched_registry)
    if conflict_msg:
        issues.append(_issue("conflicting_evidence", "medium", conflict_msg))

    evidence_text_lower = " ".join(evidence_texts).casefold()
    broad_terms = [
        label for pattern, label in BROAD_OVERSTATEMENT_PATTERNS
        if re.search(pattern, claim["claim"], re.IGNORECASE)
        and not re.search(pattern, evidence_text_lower)
    ]
    if broad_terms:
        issues.append(_issue(
            "overstatement", "medium",
            f"The claim uses overly broad scope ({', '.join(broad_terms)}) not supported by cited evidence."
        ))

    lexical_support = calculate_lexical_support(claim["claim"], evidence)

    citation_failure = (
        not checks["evidence_key_valid"]
        or not checks["paper_valid"]
        or not checks["chunk_valid"]
        or not checks["page_valid"]
        or not checks["citation_valid"]
    )
    content_hard_failure = (
        bool(unsupported_numbers)
        or bool(model_mismatch_msg)
        or bool(broad_terms)
    )
    hard_failure = not evidence or citation_failure or content_hard_failure

    if not refs and not evidence:
        status: VerificationStatus = "unsupported"
        verification_status: GranularVerificationStatus = "NOT_FOUND"
        deterministic_cap = "unsupported"
    elif citation_failure:
        status = "unsupported"
        verification_status = "INCORRECT_CITATION"
        deterministic_cap = "unsupported"
    elif not evidence:
        status = "unsupported"
        verification_status = "NOT_FOUND"
        deterministic_cap = "unsupported"
    elif content_hard_failure:
        status = "unsupported"
        verification_status = "UNSUPPORTED"
        deterministic_cap = "unsupported"
    elif conflict_msg:
        status = "partially_supported"
        verification_status = "CONFLICTING"
        deterministic_cap = "partially_supported"
    elif missing_papers or not checks["field_valid"] or retrieved_fallback:
        status = "partially_supported" if evidence else "unsupported"
        verification_status = "PARTIALLY_SUPPORTED" if evidence else "NOT_FOUND"
        deterministic_cap = status
    elif lexical_support >= (
        0.30 if claim.get("claim_type") in {
            "candidate_gap", "generated_inference"
        } else 0.45
    ):
        status = "fully_supported"
        verification_status = "SUPPORTED"
        deterministic_cap = "fully_supported"
    else:
        status = "partially_supported"
        verification_status = "PARTIALLY_SUPPORTED"
        deterministic_cap = "fully_supported"
        issues.append(_issue(
            "partial_support", "low",
            "Deterministic checks found limited lexical support; semantic review is needed."
        ))

    formatted_evidence = [{
        key: item.get(key) for key in (
            "evidence_key", "paper_id", "field", "page_number",
            "chunk_id", "citation_valid", "supporting_text"
        )
    } for item in evidence]

    return {
        **{key: value for key, value in claim.items() if key != "evidence_refs"},
        "status": status,
        "verification_status": verification_status,
        "explanation": _build_explanation(verification_status, issues, evidence),
        "evidence": formatted_evidence,
        "_semantic_evidence": evidence,
        "issues": issues,
        "citation_check": checks,
        "numeric_check": {
            "claim_numbers": claim_numbers,
            "supported_numbers": supported_numbers,
            "unsupported_numbers": unsupported_numbers,
        },
        "lexical_support": lexical_support,
        "_hard_failure": hard_failure or bool(conflict_msg),
        "_deterministic_cap": deterministic_cap,
    }


def batch_semantic_verification(
    results: list[dict], batch_size: int = 20
) -> dict[str, dict]:
    candidates = [
        result for result in results
        if not result["_hard_failure"]
        and result.get("verification_status") != "NOT_APPLICABLE"
    ]
    if not candidates:
        return {}
    decisions: dict[str, dict] = {}
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start:start + batch_size]
        context = [{
            "claim_id": item["claim_id"],
            "claim": item["claim"],
            "claim_type": item["claim_type"],
            "paper_ids": item["paper_ids"],
            "evidence": [{
                "paper_id": ref["paper_id"],
                "field": ref["field"],
                "page_number": ref.get("page_number"),
                "value": ref["value"],
                "evidence_text": ref["evidence_text"],
                **(
                    {"surrounding_context": ref["surrounding_context"][:800]}
                    if ref.get("surrounding_context")
                    else {}
                ),
            } for ref in item["_semantic_evidence"]],
        } for item in batch]
        prompt = f"""
Audit every claim using ONLY its supplied evidence and surrounding context.
Evaluate semantic accuracy carefully:
1. Return status="fully_supported" and granular_status="SUPPORTED" ONLY when all key details, scope, conditions, and model/dataset attributions match (equivalent wording is allowed).
2. Return status="partially_supported" and granular_status="PARTIALLY_SUPPORTED" when the core point holds but important conditions are omitted or evidence is incomplete.
3. Return status="unsupported" and granular_status="UNSUPPORTED" for overgeneralization (e.g., generalizing one dataset result to all datasets), reversed meaning, mixed unrelated passages, or contradicted facts.
4. Return status="partially_supported" and granular_status="CONFLICTING" if the evidence contains contradictory findings.
5. Return status="unsupported" and granular_status="INCORRECT_CITATION" if the cited passage does not pertain to the claim.
6. For candidate_gap and generated_inference claims, judge whether the cross-paper evidence reasonably motivates the synthesis without requiring verbatim wording in an individual paper.
Do not use outside knowledge, invent facts, or treat missing evidence as falsity. Return one decision per claim_id.

Claims:
{json.dumps(context, ensure_ascii=False, separators=(",", ":"))}
"""
        output = generate_structured_answer(
            prompt=prompt, response_schema=SemanticVerificationOutput
        )
        if not isinstance(output, SemanticVerificationOutput):
            output = SemanticVerificationOutput.model_validate(output)
        batch_ids = {item["claim_id"] for item in batch}
        for decision in output.decisions:
            if decision.claim_id in batch_ids:
                decisions[decision.claim_id] = decision.model_dump()
    return decisions


def _legacy_to_granular(
    status: VerificationStatus, current: GranularVerificationStatus
) -> GranularVerificationStatus:
    if status == "fully_supported":
        return "SUPPORTED"
    if status == "partially_supported":
        return current if current == "CONFLICTING" else "PARTIALLY_SUPPORTED"
    if current in {"NOT_FOUND", "INCORRECT_CITATION", "UNSUPPORTED"}:
        return current
    return "UNSUPPORTED"


def _combine_semantic(result: dict, decision: Optional[dict]) -> dict:
    if (
        not decision
        or result["_hard_failure"]
        or result.get("verification_status") == "NOT_APPLICABLE"
    ):
        return result
    rank = {"unsupported": 0, "partially_supported": 1, "fully_supported": 2}
    semantic_status = decision["status"]
    final_rank = min(
        rank[semantic_status], rank[result["_deterministic_cap"]]
    )
    result["status"] = next(
        status for status, value in rank.items() if value == final_rank
    )
    granular = decision.get("granular_status")
    if result["status"] == "fully_supported":
        result["verification_status"] = "SUPPORTED"
        result["issues"] = [
            issue for issue in result["issues"]
            if issue["type"] != "partial_support"
        ]
    elif granular in {
        "PARTIALLY_SUPPORTED", "UNSUPPORTED", "NOT_FOUND", "CONFLICTING", "INCORRECT_CITATION"
    }:
        # Preserve deterministic cap if cap lowered fully_supported to partially_supported
        if final_rank < rank[semantic_status]:
            result["verification_status"] = _legacy_to_granular(
                result["status"], result["verification_status"]
            )
        else:
            result["verification_status"] = granular
    else:
        result["verification_status"] = _legacy_to_granular(
            result["status"], result["verification_status"]
        )

    if semantic_status != "fully_supported":
        issue_type = decision.get("issue_type") or (
            "unsupported_claim" if semantic_status == "unsupported"
            else "partial_support"
        )
        if not any(issue["type"] == issue_type for issue in result["issues"]):
            result["issues"].append(_issue(
                issue_type,
                "medium" if semantic_status == "unsupported" else "low",
                decision.get("explanation") or "Semantic support is incomplete."
            ))
    if _has_text(decision.get("explanation")):
        result["explanation"] = str(decision["explanation"]).strip()
    else:
        result["explanation"] = _build_explanation(
            result["verification_status"], result["issues"], result["evidence"]
        )
    if decision.get("suggested_revision"):
        result["suggested_revision"] = decision["suggested_revision"]
    return result


def build_verification_summary(results: list[dict]) -> dict:
    counts = Counter(item["status"] for item in results)
    total = len(results)
    return {
        "total_claims": total,
        "fully_supported": counts["fully_supported"],
        "partially_supported": counts["partially_supported"],
        "unsupported": counts["unsupported"],
        "support_ratio": round(
            counts["fully_supported"] / total if total else 0.0, 3
        ),
    }


def build_detailed_verification_summary(results: list[dict]) -> dict:
    counts = Counter(item.get("verification_status", "NOT_FOUND") for item in results)
    total = len(results)
    applicable = max(0, total - counts["NOT_APPLICABLE"])
    resolved_against_evidence = applicable - counts["NOT_FOUND"]
    coverage = round(resolved_against_evidence / applicable if applicable else 0.0, 3)
    return {
        "total_claims_checked": total,
        "supported": counts["SUPPORTED"],
        "partially_supported": counts["PARTIALLY_SUPPORTED"],
        "unsupported": counts["UNSUPPORTED"],
        "not_found": counts["NOT_FOUND"],
        "conflicting": counts["CONFLICTING"],
        "incorrect_citation": counts["INCORRECT_CITATION"],
        "not_applicable": counts["NOT_APPLICABLE"],
        "verification_coverage": coverage,
        "coverage_definition": (
            "Fraction of applicable claims checked against retrieved or cited evidence "
            "(excludes NOT_FOUND and NOT_APPLICABLE). Neither support_ratio nor "
            "verification_coverage is a measure of ground-truth certainty."
        ),
    }


def build_agent_summary(results: list[dict]) -> dict:
    summary = {}
    for agent in ("agent2", "agent3", "agent4"):
        selected = [item for item in results if item["source_agent"] == agent]
        counts = Counter(item["status"] for item in selected)
        summary[agent] = {
            "total": len(selected),
            "fully_supported": counts["fully_supported"],
            "partially_supported": counts["partially_supported"],
            "unsupported": counts["unsupported"],
        }
    return summary


def build_critical_issues(results: list[dict]) -> list[dict]:
    critical = []
    for result in results:
        for issue in result["issues"]:
            if issue["severity"] == "high" or issue["type"] in {
                "overgeneralization", "reversed_meaning", "conflicting_evidence"
            }:
                critical.append({
                    "claim_id": result["claim_id"],
                    "source_agent": result.get("source_agent"),
                    "paper_ids": result.get("paper_ids", []),
                    "verification_status": result.get("verification_status"),
                    "severity": issue["severity"],
                    "issue": issue["message"],
                    "type": issue["type"],
                    "priority": CRITICAL_ISSUE_PRIORITY.get(issue["type"], 5),
                })
    critical.sort(key=lambda item: (item["priority"], item["claim_id"]))
    return critical


def verify_evidence(
    papers: list[Any],
    agent3_output: Optional[dict] = None,
    agent4_output: Optional[dict] = None,
    verify_agent2: bool = True,
    verify_agent3: bool = True,
    verify_agent4: bool = True,
    verify_report: bool = True,
    warnings: Optional[list[str]] = None
) -> dict:
    registry = build_verification_evidence_registry(papers)
    store_index = _VectorEvidenceIndex(papers, registry)

    claims = []
    if verify_agent2:
        claims.extend(collect_agent2_claims(papers, registry))
    if verify_agent3:
        claims.extend(collect_agent3_claims(agent3_output))
    if verify_agent4:
        claims.extend(collect_agent4_claims(
            agent4_output, registry, verify_report
        ))
    for index, claim in enumerate(claims, 1):
        claim["claim_id"] = f"CLM_{index:03d}"

    results = [
        validate_claim_deterministically(claim, registry, store_index=store_index)
        for claim in claims
    ]
    output_warnings = list(warnings or [])
    try:
        decisions = batch_semantic_verification(results)
    except Exception:
        decisions = {}
        output_warnings.append(
            "Semantic verification unavailable; deterministic verification was completed."
        )

    results = [
        _combine_semantic(item, decisions.get(item["claim_id"]))
        for item in results
    ]
    for item in results:
        item.pop("_semantic_evidence", None)
        item.pop("_hard_failure", None)
        item.pop("_deterministic_cap", None)
        item.pop("expected_field", None)
        item.pop("is_not_reported", None)

    summary = build_verification_summary(results)
    detailed_summary = build_detailed_verification_summary(results)
    critical = build_critical_issues(results)
    high_critical_count = sum(1 for item in critical if item["severity"] == "high")
    if (
        summary["support_ratio"] >= 0.9
        and high_critical_count == 0
    ):
        quality = "high"
    elif summary["support_ratio"] >= 0.7 and high_critical_count <= 1:
        quality = "medium"
    else:
        quality = "low"

    return {
        "paper_ids": [int(_value(paper, "paper_id")) for paper in papers],
        "claim_results": results,
        "summary": summary,
        "detailed_summary": detailed_summary,
        "agent_summary": build_agent_summary(results),
        "critical_issues": critical,
        "verification_quality": quality,
        "warnings": list(dict.fromkeys(output_warnings)),
    }
