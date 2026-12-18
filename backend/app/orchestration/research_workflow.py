from __future__ import annotations

import logging
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import httpx
from sqlalchemy.orm import Session

from app.agents.cross_paper_agent import compare_papers
from app.agents.evidence_verification_agent import verify_evidence
from app.agents.literature_search_agent import (
    LiteratureSearchError,
    search_literature,
)
from app.agents.paper_analysis_agent import analyze_paper
from app.agents.research_gap_report_agent import analyze_research_gaps
from app.database.database import SessionLocal
from app.database.models import (
    Paper,
    PaperAnalysis,
    ResearchWorkflow,
    WorkflowPaper,
    WorkflowStage,
)
from app.database.schemas import LiteratureImportItem, LiteratureImportRequest
from app.routes.literature import import_papers
from app.services.chunking_service import create_chunks
from app.services.llm_providers.base_provider import sanitize_error_message
from app.services.pdf_service import extract_text_from_pdf, save_extracted_text
from app.services.vector_store_service import (
    get_paper_vector_count,
    store_chunks,
)


logger = logging.getLogger(__name__)

ANALYSIS_FIELDS = (
    "objective",
    "methodology",
    "dataset",
    "model",
    "evaluation_metrics",
    "main_results",
    "limitations",
    "future_work",
)

WORKFLOW_STAGE_ORDER = (
    "literature_search",
    "paper_selection_import",
    "pdf_indexing",
    "paper_analysis",
    "cross_paper_analysis",
    "research_gap_identification",
    "report_generation",
    "evidence_verification",
)

ACTIVE_RUNNING_STATES = {
    "SEARCHING",
    "IMPORTING",
    "INDEXING",
    "ANALYZING",
    "COMPARING",
    "IDENTIFYING_GAPS",
    "GENERATING_REPORT",
    "VERIFYING",
}

PDF_DIRECTORY = Path("data/papers")
TEXT_DIRECTORY = Path("data/extracted_text")


def _known_secrets() -> list[str]:
    return [
        val
        for key in (
            "GEMINI_API_KEY",
            "OPENROUTER_API_KEY",
            "HF_TOKEN",
            "XAI_API_KEY",
        )
        if (val := os.getenv(key))
    ]


def _safe_error(exc: Exception | str) -> str:
    return sanitize_error_message(str(exc), _known_secrets())


def _append_warning(workflow: ResearchWorkflow, warning: str) -> None:
    current = list(workflow.warnings or [])
    if warning not in current:
        current.append(warning)
        workflow.warnings = current


def _get_or_create_stage(
    db: Session,
    workflow_id: str,
    stage_name: str,
) -> WorkflowStage:
    stage = (
        db.query(WorkflowStage)
        .filter(
            WorkflowStage.workflow_id == workflow_id,
            WorkflowStage.stage_name == stage_name,
        )
        .first()
    )
    if stage is None:
        stage = WorkflowStage(
            workflow_id=workflow_id,
            stage_name=stage_name,
            stage_status="PENDING",
        )
        db.add(stage)
        db.flush()
    return stage


def _ensure_all_stages(db: Session, workflow_id: str) -> dict[str, WorkflowStage]:
    return {
        name: _get_or_create_stage(db, workflow_id, name)
        for name in WORKFLOW_STAGE_ORDER
    }


def _mark_stage(
    stage: WorkflowStage,
    status: str,
    *,
    error_message: Optional[str] = None,
    output_reference: Optional[dict[str, Any]] = None,
    set_started: bool = False,
    set_completed: bool = False,
) -> None:
    now = datetime.utcnow()
    stage.stage_status = status
    if set_started and stage.started_at is None:
        stage.started_at = now
    if set_completed:
        stage.completed_at = now
    if error_message is not None:
        stage.error_message = error_message
    elif status in ("COMPLETED", "RUNNING"):
        stage.error_message = None
    if output_reference is not None:
        stage.output_reference = output_reference


def get_workflow_or_none(
    db: Session,
    workflow_id: str,
) -> Optional[ResearchWorkflow]:
    return (
        db.query(ResearchWorkflow)
        .filter(ResearchWorkflow.workflow_id == workflow_id)
        .first()
    )


def create_workflow_record(
    db: Session,
    *,
    research_topic: str,
    search_limit: int = 10,
    from_year: Optional[int] = None,
    to_year: Optional[int] = None,
) -> ResearchWorkflow:
    workflow_id = str(uuid.uuid4())
    workflow = ResearchWorkflow(
        workflow_id=workflow_id,
        research_topic=research_topic.strip(),
        search_limit=search_limit,
        from_year=from_year,
        to_year=to_year,
        status="CREATED",
        current_stage=None,
        warnings=[],
    )
    db.add(workflow)
    db.flush()
    _ensure_all_stages(db, workflow_id)
    db.commit()
    db.refresh(workflow)
    return workflow


def run_literature_search_stage(
    db: Session,
    workflow: ResearchWorkflow,
    *,
    retry_delay: float = 0.25,
) -> list[dict]:
    stages = _ensure_all_stages(db, workflow.workflow_id)
    stage = stages["literature_search"]
    if stage.stage_status == "COMPLETED" and workflow.search_results is not None:
        return list(workflow.search_results)

    workflow.status = "SEARCHING"
    workflow.current_stage = "literature_search"
    _mark_stage(stage, "RUNNING", set_started=True)
    db.commit()

    last_error: Optional[Exception] = None
    results: Optional[list[dict]] = None
    for attempt in range(2):
        try:
            results = search_literature(
                query=workflow.research_topic,
                limit=workflow.search_limit,
                from_year=workflow.from_year,
                to_year=workflow.to_year,
            )
            break
        except (httpx.TimeoutException, httpx.HTTPError) as exc:
            last_error = exc
            if attempt == 0 and retry_delay > 0:
                time.sleep(retry_delay)
                continue
        except LiteratureSearchError as exc:
            last_error = exc
            break
        except Exception as exc:
            last_error = exc
            break

    if results is None:
        safe_msg = _safe_error(last_error or "Literature search failed.")
        _mark_stage(
            stage,
            "FAILED",
            error_message=safe_msg,
            set_completed=True,
        )
        workflow.status = "FAILED"
        workflow.error_summary = f"Literature search failed: {safe_msg}"
        workflow.completed_at = datetime.utcnow()
        db.commit()
        db.refresh(workflow)
        return []

    workflow.search_results = results
    _mark_stage(
        stage,
        "COMPLETED",
        output_reference={"result_count": len(results)},
        set_completed=True,
    )
    workflow.status = "AWAITING_PAPER_SELECTION"
    workflow.current_stage = "paper_selection_import"
    if not results:
        _append_warning(
            workflow,
            "Literature search returned 0 results for this query/filter.",
        )
    db.commit()
    db.refresh(workflow)
    return results


def select_and_import_papers_stage(
    db: Session,
    workflow: ResearchWorkflow,
    *,
    selected_result_ids: Optional[list[str]] = None,
    existing_paper_ids: Optional[list[int]] = None,
    explicit_papers: Optional[list[LiteratureImportItem]] = None,
) -> dict[str, Any]:
    stages = _ensure_all_stages(db, workflow.workflow_id)
    stage = stages["paper_selection_import"]

    workflow.status = "IMPORTING"
    workflow.current_stage = "paper_selection_import"
    _mark_stage(stage, "RUNNING", set_started=True)
    db.commit()

    selected_result_ids = list(dict.fromkeys(selected_result_ids or []))
    existing_paper_ids = list(dict.fromkeys(existing_paper_ids or []))
    explicit_papers = list(explicit_papers or [])

    search_by_id = {
        item.get("result_id"): item
        for item in (workflow.search_results or [])
        if isinstance(item, dict) and item.get("result_id")
    }

    import_items: list[LiteratureImportItem] = list(explicit_papers)
    failures: list[dict[str, Any]] = []

    for result_id in selected_result_ids:
        matched = search_by_id.get(result_id)
        if not matched:
            failures.append({
                "identifier": result_id,
                "reason": "Search result ID not found in this workflow.",
            })
            continue
        import_items.append(LiteratureImportItem.model_validate(matched))

    imported_summary: list[dict[str, Any]] = []
    skipped_duplicates: list[dict[str, Any]] = []
    linked_paper_ids: list[int] = []
    result_id_by_paper_id: dict[int, str] = {}

    if import_items:
        try:
            import_resp = import_papers(
                LiteratureImportRequest(papers=import_items),
                db=db,
            )
            for item in import_resp.get("imported", []):
                pid = int(item["paper_id"])
                linked_paper_ids.append(pid)
                result_id_by_paper_id[pid] = item.get("result_id")
                imported_summary.append(item)
            for item in import_resp.get("skipped", []):
                pid = int(item["paper_id"])
                linked_paper_ids.append(pid)
                result_id_by_paper_id[pid] = item.get("result_id")
                skipped_duplicates.append(item)
        except Exception as exc:
            safe_msg = _safe_error(exc)
            failures.append({
                "identifier": "import_batch",
                "reason": safe_msg,
            })

    if existing_paper_ids:
        found_papers = {
            p.id: p
            for p in db.query(Paper)
            .filter(Paper.id.in_(existing_paper_ids))
            .all()
        }
        for pid in existing_paper_ids:
            if pid not in found_papers:
                failures.append({
                    "identifier": pid,
                    "reason": f"Paper ID {pid} not found in database.",
                })
            else:
                linked_paper_ids.append(pid)

    linked_paper_ids = list(dict.fromkeys(linked_paper_ids))
    newly_added_ids: list[int] = []
    for pid in linked_paper_ids:
        wp = (
            db.query(WorkflowPaper)
            .filter(
                WorkflowPaper.workflow_id == workflow.workflow_id,
                WorkflowPaper.paper_id == pid,
            )
            .first()
        )
        if wp is None:
            wp = WorkflowPaper(
                workflow_id=workflow.workflow_id,
                paper_id=pid,
                source_result_id=result_id_by_paper_id.get(pid),
                selection_status="SELECTED",
            )
            db.add(wp)
            newly_added_ids.append(pid)
        else:
            wp.selection_status = "SELECTED"
            if not wp.source_result_id and pid in result_id_by_paper_id:
                wp.source_result_id = result_id_by_paper_id[pid]

    if newly_added_ids:
        # Reset downstream stages only when new papers are added so
        # repeated identical calls never re-run completed stages.
        for stage_name in (
            "pdf_indexing",
            "paper_analysis",
            "cross_paper_analysis",
            "research_gap_identification",
            "report_generation",
            "evidence_verification",
        ):
            downstream = stages[stage_name]
            if downstream.stage_status != "PENDING":
                downstream.stage_status = "PENDING"
                downstream.started_at = None
                downstream.completed_at = None
                downstream.error_message = None
                downstream.output_reference = None
        workflow.comparison_output = None
        workflow.gap_report_output = None
        workflow.verification_output = None
        workflow.completed_at = None

    for failure in failures:
        _append_warning(
            workflow,
            f"Selection/import issue ({failure['identifier']}): {failure['reason']}",
        )

    db.flush()
    total_selected = (
        db.query(WorkflowPaper)
        .filter(
            WorkflowPaper.workflow_id == workflow.workflow_id,
            WorkflowPaper.selection_status == "SELECTED",
        )
        .count()
    )

    if total_selected == 0:
        msg = (
            failures[0]["reason"]
            if failures
            else "No valid papers were selected or imported."
        )
        _mark_stage(
            stage,
            "FAILED",
            error_message=msg,
            output_reference={
                "imported": imported_summary,
                "existing_or_duplicate": skipped_duplicates,
                "failures": failures,
            },
            set_completed=True,
        )
        workflow.status = "FAILED"
        workflow.error_summary = msg
        workflow.completed_at = datetime.utcnow()
    else:
        stage_status = "PARTIALLY_COMPLETED" if failures else "COMPLETED"
        _mark_stage(
            stage,
            stage_status,
            output_reference={
                "selected_paper_ids": linked_paper_ids,
                "imported": imported_summary,
                "existing_or_duplicate": skipped_duplicates,
                "failures": failures,
            },
            set_completed=True,
        )

    db.commit()
    db.refresh(workflow)
    return {
        "selected_paper_ids": linked_paper_ids,
        "imported": imported_summary,
        "skipped_duplicates": skipped_duplicates,
        "failures": failures,
    }


def _run_pdf_and_indexing_stage(
    db: Session,
    workflow: ResearchWorkflow,
    *,
    pause_on_missing_pdf: bool = True,
    skip_missing_pdfs: bool = False,
) -> bool:
    stages = _ensure_all_stages(db, workflow.workflow_id)
    stage = stages["pdf_indexing"]
    workflow_papers = (
        db.query(WorkflowPaper)
        .filter(
            WorkflowPaper.workflow_id == workflow.workflow_id,
            WorkflowPaper.selection_status == "SELECTED",
        )
        .order_by(WorkflowPaper.id)
        .all()
    )
    if not workflow_papers:
        _mark_stage(
            stage,
            "FAILED",
            error_message="No selected papers to process.",
            set_completed=True,
        )
        workflow.status = "FAILED"
        workflow.error_summary = "No selected papers to process."
        workflow.completed_at = datetime.utcnow()
        db.commit()
        return False

    workflow.status = "INDEXING"
    workflow.current_stage = "pdf_indexing"
    _mark_stage(stage, "RUNNING", set_started=True)
    db.commit()

    missing_pdf_ids: list[int] = []
    failed_ids: list[int] = []
    indexed_ids: list[int] = []

    for wp in workflow_papers:
        paper = db.query(Paper).filter(Paper.id == wp.paper_id).first()
        if not paper:
            wp.pdf_status = "MISSING"
            wp.indexing_status = "FAILED"
            wp.error_message = f"Paper {wp.paper_id} not found."
            failed_ids.append(wp.paper_id)
            continue

        pdf_exists = bool(paper.pdf_path and Path(paper.pdf_path).is_file())
        text_exists = bool(paper.text_path and Path(paper.text_path).is_file())
        existing_vectors = 0
        try:
            existing_vectors = get_paper_vector_count(paper.id)
        except Exception as exc:
            wp.indexing_status = "FAILED"
            wp.error_message = _safe_error(exc)
            failed_ids.append(paper.id)
            continue

        if existing_vectors > 0 and (pdf_exists or text_exists):
            wp.pdf_status = "EXTRACTED" if text_exists else "AVAILABLE"
            wp.indexing_status = "INDEXED"
            wp.chunk_count = existing_vectors
            wp.error_message = None
            indexed_ids.append(paper.id)
            continue

        if not text_exists:
            if not pdf_exists:
                wp.pdf_status = "MISSING"
                wp.indexing_status = "PENDING"
                wp.error_message = (
                    f"PDF not uploaded for paper {paper.id}. "
                    f"Upload via POST /papers/{paper.id}/upload."
                )
                missing_pdf_ids.append(paper.id)
                continue

            try:
                extracted_text = extract_text_from_pdf(str(paper.pdf_path))
                TEXT_DIRECTORY.mkdir(parents=True, exist_ok=True)
                target_text_path = (
                    Path(paper.text_path)
                    if paper.text_path
                    else TEXT_DIRECTORY / f"paper_{paper.id}.txt"
                )
                save_extracted_text(extracted_text, str(target_text_path))
                paper.text_path = str(target_text_path)
                wp.pdf_status = "EXTRACTED"
                text_exists = True
            except Exception as exc:
                safe_msg = _safe_error(exc)
                wp.pdf_status = "FAILED"
                wp.indexing_status = "FAILED"
                wp.error_message = f"PDF extraction failed: {safe_msg}"
                _append_warning(
                    workflow,
                    f"Paper {paper.id} PDF extraction failed: {safe_msg}",
                )
                failed_ids.append(paper.id)
                continue
        else:
            wp.pdf_status = "EXTRACTED"

        try:
            with open(paper.text_path, "r", encoding="utf-8") as handle:
                text_content = handle.read()
            chunks = create_chunks(text_content, paper.id)
            if not chunks:
                raise ValueError(
                    f"No text chunks generated from extracted text for paper {paper.id}."
                )
            stored = store_chunks(chunks)
            wp.indexing_status = "INDEXED"
            wp.chunk_count = int(stored)
            wp.error_message = None
            indexed_ids.append(paper.id)
        except Exception as exc:
            safe_msg = _safe_error(exc)
            wp.indexing_status = "FAILED"
            wp.error_message = f"Indexing failed: {safe_msg}"
            _append_warning(
                workflow,
                f"Paper {paper.id} indexing failed: {safe_msg}",
            )
            failed_ids.append(paper.id)

    db.commit()

    if missing_pdf_ids and pause_on_missing_pdf and not skip_missing_pdfs:
        msg = (
            "Awaiting PDF upload for paper ID(s): "
            + ", ".join(map(str, missing_pdf_ids))
        )
        _mark_stage(
            stage,
            "AWAITING_INPUT",
            error_message=msg,
            output_reference={
                "indexed_paper_ids": indexed_ids,
                "missing_pdf_paper_ids": missing_pdf_ids,
                "failed_paper_ids": failed_ids,
            },
        )
        workflow.status = "AWAITING_PDF_UPLOAD"
        _append_warning(workflow, msg)
        db.commit()
        return False

    if not indexed_ids:
        if missing_pdf_ids:
            msg = (
                "No indexed papers available; awaiting PDF upload for paper ID(s): "
                + ", ".join(map(str, missing_pdf_ids))
            )
            _mark_stage(
                stage,
                "AWAITING_INPUT",
                error_message=msg,
                output_reference={
                    "indexed_paper_ids": [],
                    "missing_pdf_paper_ids": missing_pdf_ids,
                    "failed_paper_ids": failed_ids,
                },
            )
            workflow.status = "AWAITING_PDF_UPLOAD"
            _append_warning(workflow, msg)
        else:
            msg = "All selected papers failed PDF processing or indexing."
            _mark_stage(
                stage,
                "FAILED",
                error_message=msg,
                output_reference={
                    "indexed_paper_ids": [],
                    "missing_pdf_paper_ids": [],
                    "failed_paper_ids": failed_ids,
                },
                set_completed=True,
            )
            workflow.status = "FAILED"
            workflow.error_summary = msg
            workflow.completed_at = datetime.utcnow()
        db.commit()
        return False

    if missing_pdf_ids or failed_ids:
        if missing_pdf_ids:
            _append_warning(
                workflow,
                "Skipped paper ID(s) with missing PDFs: "
                + ", ".join(map(str, missing_pdf_ids)),
            )
        _mark_stage(
            stage,
            "PARTIALLY_COMPLETED",
            output_reference={
                "indexed_paper_ids": indexed_ids,
                "missing_pdf_paper_ids": missing_pdf_ids,
                "failed_paper_ids": failed_ids,
            },
            set_completed=True,
        )
    else:
        _mark_stage(
            stage,
            "COMPLETED",
            output_reference={
                "indexed_paper_ids": indexed_ids,
                "missing_pdf_paper_ids": [],
                "failed_paper_ids": [],
            },
            set_completed=True,
        )

    db.commit()
    return True


def _save_paper_analysis(
    db: Session,
    paper_id: int,
    analysis: dict[str, Any],
) -> PaperAnalysis:
    record = (
        db.query(PaperAnalysis)
        .filter(PaperAnalysis.paper_id == paper_id)
        .first()
    )
    if record is None:
        record = PaperAnalysis(
            paper_id=paper_id,
            **{field: analysis.get(field) for field in ANALYSIS_FIELDS},
        )
        db.add(record)
    else:
        for field in ANALYSIS_FIELDS:
            setattr(record, field, analysis.get(field))
    db.commit()
    db.refresh(record)
    return record


def _run_paper_analysis_stage(
    db: Session,
    workflow: ResearchWorkflow,
) -> bool:
    stages = _ensure_all_stages(db, workflow.workflow_id)
    stage = stages["paper_analysis"]
    workflow_papers = (
        db.query(WorkflowPaper)
        .filter(
            WorkflowPaper.workflow_id == workflow.workflow_id,
            WorkflowPaper.selection_status == "SELECTED",
        )
        .order_by(WorkflowPaper.id)
        .all()
    )

    workflow.status = "ANALYZING"
    workflow.current_stage = "paper_analysis"
    _mark_stage(stage, "RUNNING", set_started=True)
    db.commit()

    analyzed_ids: list[int] = []
    failed_ids: list[int] = []
    skipped_ids: list[int] = []

    for wp in workflow_papers:
        if wp.indexing_status != "INDEXED":
            if wp.analysis_status == "PENDING":
                wp.analysis_status = "SKIPPED"
            skipped_ids.append(wp.paper_id)
            continue

        existing_record = (
            db.query(PaperAnalysis)
            .filter(PaperAnalysis.paper_id == wp.paper_id)
            .first()
        )
        if wp.analysis_status == "ANALYZED" and existing_record is not None:
            analyzed_ids.append(wp.paper_id)
            continue

        try:
            result = analyze_paper(paper_id=wp.paper_id, top_k_per_field=3)
            _save_paper_analysis(db, wp.paper_id, result["analysis"])
            wp.analysis_status = "ANALYZED"
            wp.error_message = None
            analyzed_ids.append(wp.paper_id)
        except Exception as exc:
            db.rollback()
            safe_msg = _safe_error(exc)
            wp = (
                db.query(WorkflowPaper)
                .filter(
                    WorkflowPaper.workflow_id == workflow.workflow_id,
                    WorkflowPaper.paper_id == wp.paper_id,
                )
                .first()
            )
            if wp is not None:
                wp.analysis_status = "FAILED"
                wp.error_message = f"Paper analysis failed: {safe_msg}"
            _append_warning(
                workflow,
                f"Agent 2 analysis failed for paper {wp.paper_id}: {safe_msg}",
            )
            failed_ids.append(wp.paper_id)
        db.commit()

    if not analyzed_ids:
        msg = "Paper analysis failed for all indexed papers."
        _mark_stage(
            stage,
            "FAILED",
            error_message=msg,
            output_reference={
                "analyzed_paper_ids": [],
                "failed_paper_ids": failed_ids,
                "skipped_paper_ids": skipped_ids,
            },
            set_completed=True,
        )
        workflow.status = "FAILED"
        workflow.error_summary = msg
        workflow.completed_at = datetime.utcnow()
        db.commit()
        return False

    stage_status = (
        "PARTIALLY_COMPLETED" if (failed_ids or skipped_ids) else "COMPLETED"
    )
    _mark_stage(
        stage,
        stage_status,
        output_reference={
            "analyzed_paper_ids": analyzed_ids,
            "failed_paper_ids": failed_ids,
            "skipped_paper_ids": skipped_ids,
        },
        set_completed=True,
    )
    db.commit()
    return True


def _build_agent_input_and_exclusions(
    db: Session,
    workflow: ResearchWorkflow,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    workflow_papers = (
        db.query(WorkflowPaper)
        .filter(
            WorkflowPaper.workflow_id == workflow.workflow_id,
            WorkflowPaper.selection_status == "SELECTED",
        )
        .order_by(WorkflowPaper.id)
        .all()
    )
    agent_input: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for wp in workflow_papers:
        paper = db.query(Paper).filter(Paper.id == wp.paper_id).first()
        analysis = (
            db.query(PaperAnalysis)
            .filter(PaperAnalysis.paper_id == wp.paper_id)
            .first()
        )
        if wp.analysis_status == "ANALYZED" and paper and analysis:
            agent_input.append({
                "paper_id": paper.id,
                "title": paper.title,
                "year": paper.year,
                "analysis": {
                    field: getattr(analysis, field) for field in ANALYSIS_FIELDS
                },
            })
        else:
            reason = (
                wp.error_message
                or f"pdf={wp.pdf_status}, indexing={wp.indexing_status}, analysis={wp.analysis_status}"
            )
            excluded.append({
                "paper_id": wp.paper_id,
                "title": paper.title if paper else None,
                "pdf_status": wp.pdf_status,
                "indexing_status": wp.indexing_status,
                "analysis_status": wp.analysis_status,
                "reason": reason,
            })
    return agent_input, excluded


def _run_downstream_agents(
    db: Session,
    workflow: ResearchWorkflow,
) -> None:
    stages = _ensure_all_stages(db, workflow.workflow_id)
    agent_input, excluded = _build_agent_input_and_exclusions(db, workflow)

    # Stage 5: Cross-Paper Analysis (Agent 3)
    comp_stage = stages["cross_paper_analysis"]
    gap_stage = stages["research_gap_identification"]
    report_stage = stages["report_generation"]
    ver_stage = stages["evidence_verification"]

    if len(agent_input) < 2:
        skip_reason = (
            "At least two analyzed papers are required for cross-paper "
            f"comparison and research gap synthesis; {len(agent_input)} available."
        )
        if comp_stage.stage_status != "COMPLETED":
            _mark_stage(
                comp_stage,
                "SKIPPED",
                error_message=skip_reason,
                output_reference={
                    "included_paper_ids": [p["paper_id"] for p in agent_input],
                    "excluded_papers": excluded,
                },
                set_started=True,
                set_completed=True,
            )
        if gap_stage.stage_status != "COMPLETED":
            _mark_stage(
                gap_stage,
                "SKIPPED",
                error_message=skip_reason,
                set_started=True,
                set_completed=True,
            )
        if report_stage.stage_status != "COMPLETED":
            _mark_stage(
                report_stage,
                "SKIPPED",
                error_message=skip_reason,
                set_started=True,
                set_completed=True,
            )
        _append_warning(workflow, skip_reason)
        db.commit()
    else:
        if (
            comp_stage.stage_status != "COMPLETED"
            or workflow.comparison_output is None
        ):
            workflow.status = "COMPARING"
            workflow.current_stage = "cross_paper_analysis"
            _mark_stage(comp_stage, "RUNNING", set_started=True)
            db.commit()
            try:
                comparison_result = compare_papers(agent_input)
                workflow.comparison_output = {
                    **comparison_result,
                    "included_paper_count": len(agent_input),
                    "excluded_papers": excluded,
                }
                _mark_stage(
                    comp_stage,
                    "COMPLETED",
                    output_reference={
                        "included_paper_ids": comparison_result.get(
                            "paper_ids", []
                        ),
                        "excluded_count": len(excluded),
                    },
                    set_completed=True,
                )
            except Exception as exc:
                safe_msg = _safe_error(exc)
                _mark_stage(
                    comp_stage,
                    "FAILED",
                    error_message=safe_msg,
                    output_reference={
                        "included_paper_ids": [
                            p["paper_id"] for p in agent_input
                        ],
                        "excluded_papers": excluded,
                    },
                    set_completed=True,
                )
                _append_warning(
                    workflow, f"Cross-paper analysis failed: {safe_msg}"
                )
            db.commit()

        # Stage 6: Research Gap Identification & Report Generation (Agent 4)
        if workflow.comparison_output is None:
            skip_msg = (
                "Skipped because cross-paper comparison did not complete."
            )
            if gap_stage.stage_status != "COMPLETED":
                _mark_stage(
                    gap_stage,
                    "SKIPPED",
                    error_message=skip_msg,
                    set_started=True,
                    set_completed=True,
                )
            if report_stage.stage_status != "COMPLETED":
                _mark_stage(
                    report_stage,
                    "SKIPPED",
                    error_message=skip_msg,
                    set_started=True,
                    set_completed=True,
                )
            db.commit()
        elif (
            gap_stage.stage_status != "COMPLETED"
            or report_stage.stage_status != "COMPLETED"
            or workflow.gap_report_output is None
        ):
            workflow.status = "IDENTIFYING_GAPS"
            workflow.current_stage = "research_gap_identification"
            _mark_stage(gap_stage, "RUNNING", set_started=True)
            _mark_stage(report_stage, "RUNNING", set_started=True)
            db.commit()

            try:
                gap_result = analyze_research_gaps(
                    agent_input, workflow.comparison_output
                )
                workflow.status = "GENERATING_REPORT"
                workflow.current_stage = "report_generation"
                workflow.gap_report_output = gap_result
                _mark_stage(
                    gap_stage,
                    "COMPLETED",
                    output_reference={
                        "total_candidate_gaps": len(
                            gap_result.get("candidate_gaps", [])
                        )
                    },
                    set_completed=True,
                )
                has_report = bool(gap_result.get("report"))
                _mark_stage(
                    report_stage,
                    "COMPLETED" if has_report else "FAILED",
                    error_message=None
                    if has_report
                    else "Report generation returned empty report.",
                    output_reference={
                        "report_title": (gap_result.get("report") or {}).get(
                            "title"
                        )
                    },
                    set_completed=True,
                )
            except Exception as exc:
                safe_msg = _safe_error(exc)
                _mark_stage(
                    gap_stage,
                    "FAILED",
                    error_message=safe_msg,
                    set_completed=True,
                )
                _mark_stage(
                    report_stage,
                    "FAILED",
                    error_message=safe_msg,
                    set_completed=True,
                )
                _append_warning(
                    workflow,
                    f"Research gap & report generation failed: {safe_msg}",
                )
            db.commit()

    # Stage 7: Evidence Verification (Agent 5)
    if (
        ver_stage.stage_status != "COMPLETED"
        or workflow.verification_output is None
    ):
        workflow.status = "VERIFYING"
        workflow.current_stage = "evidence_verification"
        _mark_stage(ver_stage, "RUNNING", set_started=True)
        db.commit()

        try:
            ver_warnings = list(workflow.warnings or [])
            verification_result = verify_evidence(
                papers=agent_input,
                agent3_output=workflow.comparison_output,
                agent4_output=workflow.gap_report_output,
                verify_agent2=True,
                verify_agent3=workflow.comparison_output is not None,
                verify_agent4=workflow.gap_report_output is not None,
                verify_report=bool(
                    workflow.gap_report_output
                    and workflow.gap_report_output.get("report")
                ),
                warnings=ver_warnings,
            )
            workflow.verification_output = verification_result
            for warning in verification_result.get("warnings", []):
                _append_warning(workflow, warning)
            _mark_stage(
                ver_stage,
                "COMPLETED",
                output_reference={
                    "verification_quality": verification_result.get(
                        "verification_quality"
                    ),
                    "total_claims": (
                        verification_result.get("summary") or {}
                    ).get("total_claims", 0),
                },
                set_completed=True,
            )
        except Exception as exc:
            safe_msg = _safe_error(exc)
            _mark_stage(
                ver_stage,
                "FAILED",
                error_message=safe_msg,
                set_completed=True,
            )
            _append_warning(
                workflow, f"Evidence verification failed: {safe_msg}"
            )
        db.commit()


def _finalize_workflow_status(
    db: Session,
    workflow: ResearchWorkflow,
) -> None:
    stages = _ensure_all_stages(db, workflow.workflow_id)
    agent_input, excluded = _build_agent_input_and_exclusions(db, workflow)

    relevant_stage_names = [
        name
        for name in WORKFLOW_STAGE_ORDER
        if not (
            name == "literature_search"
            and stages[name].stage_status == "PENDING"
        )
    ]
    statuses = [stages[name].stage_status for name in relevant_stage_names]

    has_any_usable_output = bool(
        agent_input
        or workflow.comparison_output
        or workflow.gap_report_output
        or workflow.verification_output
    )

    if not has_any_usable_output or all(
        s in ("FAILED", "SKIPPED") for s in statuses[2:]
    ):
        workflow.status = "FAILED"
        if not workflow.error_summary:
            failed_msgs = [
                f"{stages[name].stage_name}: {stages[name].error_message}"
                for name in relevant_stage_names
                if stages[name].stage_status == "FAILED"
                and stages[name].error_message
            ]
            workflow.error_summary = (
                "; ".join(failed_msgs)
                or "Workflow failed before producing usable research results."
            )
    elif (
        not excluded
        and all(status == "COMPLETED" for status in statuses)
    ):
        workflow.status = "COMPLETED"
        workflow.error_summary = None
    else:
        workflow.status = "PARTIALLY_COMPLETED"
        failed_msgs = [
            f"{stages[name].stage_name}: {stages[name].error_message}"
            for name in relevant_stage_names
            if stages[name].stage_status == "FAILED"
            and stages[name].error_message
        ]
        if failed_msgs and not workflow.error_summary:
            workflow.error_summary = "; ".join(failed_msgs)

    workflow.current_stage = None
    workflow.completed_at = datetime.utcnow()
    db.commit()
    db.refresh(workflow)


def execute_workflow_pipeline(
    db: Session,
    workflow: ResearchWorkflow,
    *,
    pause_on_missing_pdf: bool = True,
    skip_missing_pdfs: bool = False,
) -> ResearchWorkflow:
    """Execute or resume stages 3..7 of an existing workflow."""
    stages = _ensure_all_stages(db, workflow.workflow_id)

    pdf_stage = stages["pdf_indexing"]
    if pdf_stage.stage_status != "COMPLETED":
        # If previously PARTIALLY_COMPLETED and no longer skipping missing PDFs,
        # re-check only if a missing PDF might have been uploaded.
        can_proceed = _run_pdf_and_indexing_stage(
            db,
            workflow,
            pause_on_missing_pdf=pause_on_missing_pdf,
            skip_missing_pdfs=skip_missing_pdfs,
        )
        if not can_proceed:
            db.refresh(workflow)
            return workflow

    analysis_stage = stages["paper_analysis"]
    if analysis_stage.stage_status != "COMPLETED":
        ok = _run_paper_analysis_stage(db, workflow)
        if not ok:
            # Mark downstream stages skipped cleanly when zero analyses succeeded
            for name in (
                "cross_paper_analysis",
                "research_gap_identification",
                "report_generation",
                "evidence_verification",
            ):
                if stages[name].stage_status == "PENDING":
                    _mark_stage(
                        stages[name],
                        "SKIPPED",
                        error_message="Skipped because no papers were analyzed.",
                        set_completed=True,
                    )
            db.commit()
            db.refresh(workflow)
            return workflow

    _run_downstream_agents(db, workflow)
    _finalize_workflow_status(db, workflow)
    return workflow


def execute_workflow_in_background(
    workflow_id: str,
    *,
    pause_on_missing_pdf: bool = True,
    skip_missing_pdfs: bool = False,
) -> None:
    """Run workflow execution in a fresh DB session for BackgroundTasks."""
    db = SessionLocal()
    try:
        workflow = get_workflow_or_none(db, workflow_id)
        if workflow is None:
            return
        execute_workflow_pipeline(
            db,
            workflow,
            pause_on_missing_pdf=pause_on_missing_pdf,
            skip_missing_pdfs=skip_missing_pdfs,
        )
    except Exception as exc:
        logger.exception("Background workflow %s failed", workflow_id)
        workflow = get_workflow_or_none(db, workflow_id)
        if workflow is not None:
            workflow.status = "FAILED"
            workflow.error_summary = _safe_error(exc)
            workflow.completed_at = datetime.utcnow()
            db.commit()
    finally:
        db.close()


def serialize_workflow_details(
    db: Session,
    workflow: ResearchWorkflow,
) -> dict[str, Any]:
    stages = _ensure_all_stages(db, workflow.workflow_id)
    workflow_papers = (
        db.query(WorkflowPaper)
        .filter(WorkflowPaper.workflow_id == workflow.workflow_id)
        .order_by(WorkflowPaper.id)
        .all()
    )

    selected_papers_data: list[dict[str, Any]] = []
    pdf_indexing_status: list[dict[str, Any]] = []
    paper_analyses: list[dict[str, Any]] = []
    excluded_papers: list[dict[str, Any]] = []

    for wp in workflow_papers:
        paper = db.query(Paper).filter(Paper.id == wp.paper_id).first()
        analysis = (
            db.query(PaperAnalysis)
            .filter(PaperAnalysis.paper_id == wp.paper_id)
            .first()
        )
        selected_papers_data.append({
            "paper_id": wp.paper_id,
            "source_result_id": wp.source_result_id,
            "title": paper.title if paper else None,
            "year": paper.year if paper else None,
            "doi": paper.doi if paper else None,
            "selection_status": wp.selection_status,
        })
        pdf_indexing_status.append({
            "paper_id": wp.paper_id,
            "title": paper.title if paper else None,
            "pdf_status": wp.pdf_status,
            "indexing_status": wp.indexing_status,
            "analysis_status": wp.analysis_status,
            "chunk_count": wp.chunk_count,
            "pdf_uploaded": bool(paper and paper.pdf_path),
            "error_message": wp.error_message,
        })
        if wp.analysis_status == "ANALYZED" and analysis is not None:
            paper_analyses.append({
                "paper_id": wp.paper_id,
                "title": paper.title if paper else None,
                "analysis_id": analysis.id,
                "analysis": {
                    field: getattr(analysis, field) for field in ANALYSIS_FIELDS
                },
            })
        elif wp.analysis_status in ("FAILED", "SKIPPED") or wp.pdf_status == "MISSING":
            excluded_papers.append({
                "paper_id": wp.paper_id,
                "title": paper.title if paper else None,
                "pdf_status": wp.pdf_status,
                "indexing_status": wp.indexing_status,
                "analysis_status": wp.analysis_status,
                "reason": wp.error_message
                or f"pdf={wp.pdf_status}, indexing={wp.indexing_status}, analysis={wp.analysis_status}",
            })

    stage_list = [
        {
            "stage_name": stages[name].stage_name,
            "stage_status": stages[name].stage_status,
            "started_at": stages[name].started_at,
            "completed_at": stages[name].completed_at,
            "error_message": stages[name].error_message,
            "output_reference": stages[name].output_reference,
        }
        for name in WORKFLOW_STAGE_ORDER
    ]
    incomplete_stages = [
        item["stage_name"]
        for item in stage_list
        if item["stage_status"] not in ("COMPLETED",)
    ]

    gap_output = workflow.gap_report_output or {}
    research_gaps_payload = (
        {
            k: v
            for k, v in gap_output.items()
            if k != "report"
        }
        if gap_output
        else None
    )
    literature_report = gap_output.get("report") if gap_output else None

    import_stage_ref = stages["paper_selection_import"].output_reference or {}
    imported_papers = import_stage_ref.get("imported", [])

    return {
        "workflow_id": workflow.workflow_id,
        "research_topic": workflow.research_topic,
        "status": workflow.status,
        "current_stage": workflow.current_stage,
        "created_at": workflow.created_at,
        "updated_at": workflow.updated_at,
        "completed_at": workflow.completed_at,
        "literature_search_results": workflow.search_results or [],
        "selected_papers": selected_papers_data,
        "imported_papers": imported_papers,
        "pdf_and_indexing_status": pdf_indexing_status,
        "paper_analyses": paper_analyses,
        "excluded_papers": excluded_papers,
        "cross_paper_comparison": workflow.comparison_output,
        "research_gaps": research_gaps_payload,
        "literature_report": literature_report,
        "evidence_verification": workflow.verification_output,
        "stages": stage_list,
        "incomplete_stages": incomplete_stages,
        "warnings": list(workflow.warnings or []),
        "error_summary": workflow.error_summary,
    }


def serialize_workflow_status(
    db: Session,
    workflow: ResearchWorkflow,
) -> dict[str, Any]:
    stages = _ensure_all_stages(db, workflow.workflow_id)
    workflow_papers = (
        db.query(WorkflowPaper)
        .filter(WorkflowPaper.workflow_id == workflow.workflow_id)
        .all()
    )
    completed_count = sum(
        1
        for name in WORKFLOW_STAGE_ORDER
        if stages[name].stage_status == "COMPLETED"
    )
    progress = round((completed_count / len(WORKFLOW_STAGE_ORDER)) * 100, 1)
    return {
        "workflow_id": workflow.workflow_id,
        "research_topic": workflow.research_topic,
        "status": workflow.status,
        "current_stage": workflow.current_stage,
        "progress_percentage": progress,
        "created_at": workflow.created_at,
        "updated_at": workflow.updated_at,
        "completed_at": workflow.completed_at,
        "paper_counts": {
            "selected": len(workflow_papers),
            "indexed": sum(
                wp.indexing_status == "INDEXED" for wp in workflow_papers
            ),
            "missing_pdf": sum(
                wp.pdf_status == "MISSING" for wp in workflow_papers
            ),
            "analyzed": sum(
                wp.analysis_status == "ANALYZED" for wp in workflow_papers
            ),
            "failed": sum(
                wp.analysis_status == "FAILED" or wp.indexing_status == "FAILED"
                for wp in workflow_papers
            ),
        },
        "stages": [
            {
                "stage_name": stages[name].stage_name,
                "stage_status": stages[name].stage_status,
                "error_message": stages[name].error_message,
            }
            for name in WORKFLOW_STAGE_ORDER
        ],
        "warnings": list(workflow.warnings or []),
        "error_summary": workflow.error_summary,
    }
