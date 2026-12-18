from sqlalchemy import Column, Integer, String, Text, DateTime
from datetime import datetime

from app.database.database import Base
from sqlalchemy import (
    Column,
    Integer,
    String,
    Text,
    DateTime,
    ForeignKey,
    JSON,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from datetime import datetime

class Paper(Base):
    __tablename__ = "papers"

    id = Column(Integer, primary_key=True, index=True)

    title = Column(String, nullable=False)

    authors = Column(Text, nullable=True)

    year = Column(Integer, nullable=True)

    abstract = Column(Text, nullable=True)

    doi = Column(String, nullable=True)

    url = Column(String, nullable=True)

    source = Column(String, nullable=True)

    pdf_path = Column(String, nullable=True)

    text_path = Column(String, nullable=True)

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )
class PaperAnalysis(Base):
    __tablename__ = "paper_analysis"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    paper_id = Column(
        Integer,
        ForeignKey("papers.id"),
        unique=True,
        nullable=False,
        index=True
    )

    objective = Column(
        JSON,
        nullable=True
    )

    methodology = Column(
        JSON,
        nullable=True
    )

    dataset = Column(
        JSON,
        nullable=True
    )

    model = Column(
        JSON,
        nullable=True
    )

    evaluation_metrics = Column(
        JSON,
        nullable=True
    )

    main_results = Column(
        JSON,
        nullable=True
    )

    limitations = Column(
        JSON,
        nullable=True
    )

    future_work = Column(
        JSON,
        nullable=True
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )

    updated_at = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow
    )


class ResearchWorkflow(Base):
    __tablename__ = "research_workflows"

    id = Column(Integer, primary_key=True, index=True)
    workflow_id = Column(String(36), unique=True, nullable=False, index=True)
    research_topic = Column(String, nullable=False)
    search_limit = Column(Integer, nullable=False, default=10)
    from_year = Column(Integer, nullable=True)
    to_year = Column(Integer, nullable=True)
    status = Column(String(40), nullable=False, default="CREATED", index=True)
    current_stage = Column(String(64), nullable=True)
    error_summary = Column(Text, nullable=True)
    warnings = Column(JSON, nullable=False, default=list)
    search_results = Column(JSON, nullable=True)
    comparison_output = Column(JSON, nullable=True)
    gap_report_output = Column(JSON, nullable=True)
    verification_output = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )
    completed_at = Column(DateTime, nullable=True)

    stages = relationship(
        "WorkflowStage",
        back_populates="workflow",
        cascade="all, delete-orphan",
        order_by="WorkflowStage.id",
    )
    workflow_papers = relationship(
        "WorkflowPaper",
        back_populates="workflow",
        cascade="all, delete-orphan",
        order_by="WorkflowPaper.id",
    )


class WorkflowStage(Base):
    __tablename__ = "workflow_stages"
    __table_args__ = (
        UniqueConstraint(
            "workflow_id",
            "stage_name",
            name="uq_workflow_stage_name",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    workflow_id = Column(
        String(36),
        ForeignKey("research_workflows.workflow_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    stage_name = Column(String(64), nullable=False)
    stage_status = Column(String(40), nullable=False, default="PENDING")
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    error_message = Column(Text, nullable=True)
    output_reference = Column(JSON, nullable=True)

    workflow = relationship("ResearchWorkflow", back_populates="stages")


class WorkflowPaper(Base):
    __tablename__ = "workflow_papers"
    __table_args__ = (
        UniqueConstraint(
            "workflow_id",
            "paper_id",
            name="uq_workflow_paper_id",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    workflow_id = Column(
        String(36),
        ForeignKey("research_workflows.workflow_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    paper_id = Column(
        Integer,
        ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    source_result_id = Column(String(120), nullable=True)
    selection_status = Column(String(32), nullable=False, default="SELECTED")
    pdf_status = Column(String(32), nullable=False, default="PENDING")
    indexing_status = Column(String(32), nullable=False, default="PENDING")
    analysis_status = Column(String(32), nullable=False, default="PENDING")
    chunk_count = Column(Integer, nullable=True)
    error_message = Column(Text, nullable=True)
    updated_at = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    workflow = relationship(
        "ResearchWorkflow", back_populates="workflow_papers"
    )
    paper = relationship("Paper")