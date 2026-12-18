from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.database import get_db
from app.database.models import ResearchWorkflow
from app.database.schemas import (
    ResearchWorkflowCreateRequest,
    WorkflowPaperSelectionRequest,
    WorkflowResumeRequest,
)
from app.orchestration.research_workflow import (
    ACTIVE_RUNNING_STATES,
    create_workflow_record,
    execute_workflow_in_background,
    execute_workflow_pipeline,
    get_workflow_or_none,
    run_literature_search_stage,
    select_and_import_papers_stage,
    serialize_workflow_details,
    serialize_workflow_status,
)


router = APIRouter(
    prefix="/research",
    tags=["Research Workflow"],
)


def _require_workflow(db: Session, workflow_id: str) -> ResearchWorkflow:
    workflow = get_workflow_or_none(db, workflow_id)
    if workflow is None:
        raise HTTPException(
            status_code=404,
            detail=f"Research workflow '{workflow_id}' not found.",
        )
    return workflow


@router.post("/workflows")
def create_research_workflow(
    request: ResearchWorkflowCreateRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """
    Create a unified research workflow.

    Runs Stage 1 (Literature Search) when `run_search=True`, and optionally
    selects papers and executes or queues Stages 3-7 when `auto_run=True`.
    """
    workflow = create_workflow_record(
        db,
        research_topic=request.research_topic,
        search_limit=request.limit,
        from_year=request.from_year,
        to_year=request.to_year,
    )

    if request.run_search:
        run_literature_search_stage(db, workflow)
        if workflow.status == "FAILED":
            return serialize_workflow_details(db, workflow)

    selected_result_ids: list[str] = []
    if request.auto_select_top_n and workflow.search_results:
        selected_result_ids = [
            item["result_id"]
            for item in workflow.search_results[: request.auto_select_top_n]
            if item.get("result_id")
        ]

    if selected_result_ids or request.selected_paper_ids:
        select_and_import_papers_stage(
            db,
            workflow,
            selected_result_ids=selected_result_ids,
            existing_paper_ids=request.selected_paper_ids,
        )
        if workflow.status != "FAILED" and request.auto_run:
            if request.execute_async:
                workflow.status = "INDEXING"
                workflow.current_stage = "pdf_indexing"
                db.commit()
                background_tasks.add_task(
                    execute_workflow_in_background,
                    workflow.workflow_id,
                    pause_on_missing_pdf=request.pause_on_missing_pdf,
                    skip_missing_pdfs=not request.pause_on_missing_pdf,
                )
            else:
                execute_workflow_pipeline(
                    db,
                    workflow,
                    pause_on_missing_pdf=request.pause_on_missing_pdf,
                    skip_missing_pdfs=not request.pause_on_missing_pdf,
                )

    return serialize_workflow_details(db, workflow)


@router.get("/workflows")
def list_research_workflows(
    limit: int = 20,
    db: Session = Depends(get_db),
):
    """List persisted research workflows ordered by most recent first."""
    safe_limit = max(1, min(limit, 100))
    workflows = (
        db.query(ResearchWorkflow)
        .order_by(ResearchWorkflow.created_at.desc(), ResearchWorkflow.id.desc())
        .limit(safe_limit)
        .all()
    )
    return {
        "count": len(workflows),
        "workflows": [
            serialize_workflow_status(db, wf) for wf in workflows
        ],
    }


@router.get("/workflows/{workflow_id}")
def get_research_workflow(
    workflow_id: str,
    db: Session = Depends(get_db),
):
    """Return full workflow details, stages, selected papers, and outputs."""
    workflow = _require_workflow(db, workflow_id)
    return serialize_workflow_details(db, workflow)


@router.post("/workflows/{workflow_id}/papers")
def select_workflow_papers(
    workflow_id: str,
    request: WorkflowPaperSelectionRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """
    Select and import papers for a workflow, then optionally run Stages 3-7.
    """
    workflow = _require_workflow(db, workflow_id)
    if workflow.status in ACTIVE_RUNNING_STATES:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Workflow '{workflow_id}' is currently running stage "
                f"'{workflow.current_stage}'."
            ),
        )

    selection_summary = select_and_import_papers_stage(
        db,
        workflow,
        selected_result_ids=request.selected_result_ids,
        existing_paper_ids=request.existing_paper_ids,
        explicit_papers=request.papers,
    )

    if workflow.status != "FAILED" and request.auto_run:
        if request.execute_async:
            workflow.status = "INDEXING"
            workflow.current_stage = "pdf_indexing"
            db.commit()
            background_tasks.add_task(
                execute_workflow_in_background,
                workflow.workflow_id,
                pause_on_missing_pdf=request.pause_on_missing_pdf,
                skip_missing_pdfs=not request.pause_on_missing_pdf,
            )
        else:
            execute_workflow_pipeline(
                db,
                workflow,
                pause_on_missing_pdf=request.pause_on_missing_pdf,
                skip_missing_pdfs=not request.pause_on_missing_pdf,
            )

    details = serialize_workflow_details(db, workflow)
    details["selection_summary"] = selection_summary
    return details


@router.post("/workflows/{workflow_id}/resume")
def resume_research_workflow(
    workflow_id: str,
    background_tasks: BackgroundTasks,
    request: WorkflowResumeRequest = WorkflowResumeRequest(),
    db: Session = Depends(get_db),
):
    """
    Resume a workflow from its last incomplete stage without re-running
    already completed stages.
    """
    workflow = _require_workflow(db, workflow_id)
    if workflow.status in ACTIVE_RUNNING_STATES:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Workflow '{workflow_id}' is currently running stage "
                f"'{workflow.current_stage}'."
            ),
        )

    if workflow.status == "AWAITING_PAPER_SELECTION":
        raise HTTPException(
            status_code=400,
            detail=(
                "Workflow is awaiting paper selection. "
                f"Call POST /research/workflows/{workflow_id}/papers first."
            ),
        )

    if request.execute_async and workflow.status != "COMPLETED":
        workflow.status = "INDEXING"
        workflow.current_stage = "pdf_indexing"
        db.commit()
        background_tasks.add_task(
            execute_workflow_in_background,
            workflow.workflow_id,
            pause_on_missing_pdf=not request.skip_missing_pdfs,
            skip_missing_pdfs=request.skip_missing_pdfs,
        )
        return serialize_workflow_details(db, workflow)

    execute_workflow_pipeline(
        db,
        workflow,
        pause_on_missing_pdf=not request.skip_missing_pdfs,
        skip_missing_pdfs=request.skip_missing_pdfs,
    )
    return serialize_workflow_details(db, workflow)


@router.get("/workflows/{workflow_id}/status")
def get_research_workflow_status(
    workflow_id: str,
    db: Session = Depends(get_db),
):
    """Return current workflow stage, paper counts, and progress percentage."""
    workflow = _require_workflow(db, workflow_id)
    return serialize_workflow_status(db, workflow)


@router.get("/workflows/{workflow_id}/result")
def get_research_workflow_result(
    workflow_id: str,
    db: Session = Depends(get_db),
):
    """Return the structured research output accumulated by the workflow."""
    workflow = _require_workflow(db, workflow_id)
    return serialize_workflow_details(db, workflow)
