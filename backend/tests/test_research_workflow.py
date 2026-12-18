import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.database import Base, get_db
from app.database.models import (
    Paper,
    PaperAnalysis,
    ResearchWorkflow,
    WorkflowPaper,
    WorkflowStage,
)
from app.main import app as main_app
from app.orchestration import research_workflow as wf_module
from app.routes.research import router as research_router


FIELDS = (
    "objective",
    "methodology",
    "dataset",
    "model",
    "evaluation_metrics",
    "main_results",
    "limitations",
    "future_work",
)


def _sample_search_results():
    return [
        {
            "result_id": "CR_111",
            "title": "Deep Learning for Chest X-Ray Screening",
            "authors": ["Alice Smith", "Bob Jones"],
            "year": 2024,
            "abstract": "Evaluates DenseNet on ChestX-ray14.",
            "doi": "10.1000/cxr-1",
            "url": "https://doi.org/10.1000/cxr-1",
            "source": "Crossref",
            "venue": "Medical AI",
            "publication_type": "journal-article",
        },
        {
            "result_id": "CR_222",
            "title": "Transformer Models for Pneumonia Diagnosis",
            "authors": ["Carol Lee"],
            "year": 2025,
            "abstract": "Evaluates Vision Transformer with AUROC 0.91.",
            "doi": "10.1000/cxr-2",
            "url": "https://doi.org/10.1000/cxr-2",
            "source": "Crossref",
            "venue": "Radiology AI",
            "publication_type": "journal-article",
        },
    ]


def _sample_agent2_result(paper_id: int):
    return {
        "paper_id": paper_id,
        "retrieved_chunks": 6,
        "analysis": {
            field: {
                "value": f"Paper {paper_id} {field} value",
                "evidence_text": f"Paper {paper_id} {field} supporting quote.",
                "page_number": 1,
                "chunk_id": f"P{paper_id}_C1",
                "citation_valid": True,
            }
            for field in FIELDS
        },
    }


def _sample_agent3_result(paper_ids: list[int]):
    return {
        "paper_ids": paper_ids,
        "comparison_table": [
            {"paper_id": pid, "title": f"Paper {pid}"} for pid in paper_ids
        ],
        "similarities": [
            {
                "statement": "Both studies evaluate chest radiographs.",
                "paper_ids": paper_ids,
                "evidence_status": "fully_supported",
                "evidence": [
                    {
                        "paper_id": pid,
                        "field": "dataset",
                        "page_number": 1,
                        "chunk_id": f"P{pid}_C1",
                    }
                    for pid in paper_ids
                ],
            }
        ],
        "differences": [],
        "comparison_cautions": [],
        "comparability_assessment": [],
        "dataset_analysis": {},
        "metric_analysis": {},
        "method_trends": {},
        "common_limitations": [],
        "potential_conflicts": [],
        "missing_information": {},
        "evidence_coverage": {
            "total_findings": 1,
            "fully_supported": 1,
            "partially_supported": 0,
            "unsupported": 0,
            "coverage_ratio": 1.0,
        },
        "overall_observations": "Comparable chest radiograph studies.",
    }


def _sample_agent4_result(paper_ids: list[int]):
    return {
        "paper_ids": paper_ids,
        "candidate_gaps": [
            {
                "gap_id": "GAP_001",
                "title": "External multi-center validation gap",
                "description": "Evaluated on single-center cohorts within the analyzed papers.",
                "gap_type": "clinical_validation_gap",
                "supporting_paper_ids": paper_ids,
                "confidence": "medium",
                "evidence_status": "fully_supported",
                "evidence": [
                    {
                        "paper_id": pid,
                        "field": "limitations",
                        "page_number": 1,
                        "chunk_id": f"P{pid}_C1",
                    }
                    for pid in paper_ids
                ],
            }
        ],
        "research_questions": [
            {
                "question_id": "RQ_001",
                "question": "How do models generalize across multi-center cohorts?",
                "gap_id": "GAP_001",
            }
        ],
        "research_opportunities": [],
        "gap_evidence_matrix": [],
        "recurring_limitations": [],
        "underexplored_areas": [],
        "unresolved_conflicts": [],
        "future_direction_signals": [],
        "gap_evidence_summary": {"total_candidate_gaps": 1},
        "report": {
            "title": "Evidence-Grounded Chest X-Ray Literature Synthesis",
            "executive_summary": f"Within the analyzed papers [Paper {paper_ids[0]}, p.1, P{paper_ids[0]}_C1].",
        },
        "evidence_coverage": {
            "total_gaps": 1,
            "fully_supported": 1,
            "partially_supported": 0,
            "unsupported": 0,
            "coverage_ratio": 1.0,
        },
    }


def _sample_agent5_result(paper_ids: list[int]):
    return {
        "paper_ids": paper_ids,
        "claim_results": [
            {
                "claim_id": "CLM_001",
                "claim": "Sample supported claim.",
                "status": "fully_supported",
                "source_agent": "agent2",
                "issues": [],
            },
            {
                "claim_id": "CLM_002",
                "claim": "Sample unverified claim preserved in output.",
                "status": "unsupported",
                "source_agent": "agent4",
                "issues": [
                    {
                        "type": "missing_support",
                        "severity": "high",
                        "message": "Lacks direct citation.",
                    }
                ],
            },
        ],
        "summary": {
            "total_claims": 2,
            "fully_supported": 1,
            "partially_supported": 0,
            "unsupported": 1,
            "support_ratio": 0.5,
        },
        "agent_summary": {},
        "critical_issues": [
            {
                "claim_id": "CLM_002",
                "severity": "high",
                "issue": "Lacks direct citation.",
                "type": "missing_support",
            }
        ],
        "verification_quality": "low",
        "warnings": [],
    }


class ResearchWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        cls.Session = sessionmaker(
            autocommit=False, autoflush=False, bind=cls.engine
        )
        Base.metadata.create_all(bind=cls.engine)

        test_app = FastAPI()
        test_app.include_router(research_router)

        def override_db():
            with cls.Session() as db:
                yield db

        test_app.dependency_overrides[get_db] = override_db
        cls.client = TestClient(test_app)
        cls.sample_pdf = (
            Path(__file__).resolve().parent.parent
            / "data"
            / "papers"
            / "paper_1.pdf"
        )

    def setUp(self):
        with self.Session() as db:
            db.query(WorkflowPaper).delete()
            db.query(WorkflowStage).delete()
            db.query(ResearchWorkflow).delete()
            db.query(PaperAnalysis).delete()
            db.query(Paper).delete()
            db.commit()

    def _create_ready_paper(self, title: str, tmpdir: str, with_pdf: bool = True) -> int:
        with self.Session() as db:
            paper = Paper(title=title, year=2024, source="Manual")
            db.add(paper)
            db.flush()
            if with_pdf:
                if self.sample_pdf.exists():
                    paper.pdf_path = str(self.sample_pdf)
                else:
                    txt_path = Path(tmpdir) / f"paper_{paper.id}.txt"
                    txt_path.write_text(
                        "--- Page 1 ---\nSample research paper text for testing.",
                        encoding="utf-8",
                    )
                    paper.text_path = str(txt_path)
            db.commit()
            db.refresh(paper)
            return paper.id

    @patch("app.orchestration.research_workflow.search_literature")
    def test_1_2_workflow_creation_and_literature_search(self, mock_search):
        mock_search.return_value = _sample_search_results()
        response = self.client.post(
            "/research/workflows",
            json={
                "research_topic": "Chest X-ray pneumonia detection",
                "limit": 5,
                "from_year": 2020,
                "to_year": 2025,
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["workflow_id"])
        self.assertEqual(data["status"], "AWAITING_PAPER_SELECTION")
        self.assertEqual(len(data["literature_search_results"]), 2)
        self.assertEqual(
            data["literature_search_results"][0]["doi"], "10.1000/cxr-1"
        )
        mock_search.assert_called_once_with(
            query="Chest X-ray pneumonia detection",
            limit=5,
            from_year=2020,
            to_year=2025,
        )

    @patch("app.orchestration.research_workflow.search_literature")
    def test_3_4_paper_selection_import_and_deduplication(self, mock_search):
        mock_search.return_value = _sample_search_results()
        create_resp = self.client.post(
            "/research/workflows",
            json={"research_topic": "Chest X-ray"},
        )
        wf_id = create_resp.json()["workflow_id"]

        # Select & import without auto_run so we verify Stage 2 independently
        select_resp = self.client.post(
            f"/research/workflows/{wf_id}/papers",
            json={
                "selected_result_ids": ["CR_111", "CR_222"],
                "auto_run": False,
            },
        )
        self.assertEqual(select_resp.status_code, 200)
        payload = select_resp.json()
        self.assertEqual(len(payload["imported_papers"]), 2)
        self.assertEqual(len(payload["selected_papers"]), 2)

        # Re-selecting same results should deduplicate in SQLite
        wf2_resp = self.client.post(
            "/research/workflows",
            json={"research_topic": "Chest X-ray 2"},
        )
        wf2_id = wf2_resp.json()["workflow_id"]
        select2_resp = self.client.post(
            f"/research/workflows/{wf2_id}/papers",
            json={
                "selected_result_ids": ["CR_111", "CR_222"],
                "auto_run": False,
            },
        )
        self.assertEqual(select2_resp.status_code, 200)
        self.assertEqual(len(select2_resp.json()["imported_papers"]), 0)
        self.assertEqual(
            len(select2_resp.json()["selection_summary"]["skipped_duplicates"]),
            2,
        )

    def test_5_18_missing_pdf_pauses_and_resumes_after_upload(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = self._create_ready_paper("Ready Paper", tmpdir, with_pdf=True)
            p2 = self._create_ready_paper("Missing PDF Paper", tmpdir, with_pdf=False)

            create_resp = self.client.post(
                "/research/workflows",
                json={
                    "research_topic": "Pneumonia screening",
                    "run_search": False,
                    "selected_paper_ids": [p1, p2],
                    "auto_run": True,
                    "pause_on_missing_pdf": True,
                },
            )
            self.assertEqual(create_resp.status_code, 200)
            paused = create_resp.json()
            wf_id = paused["workflow_id"]
            self.assertEqual(paused["status"], "AWAITING_PDF_UPLOAD")

            # Now attach PDF/text for paper 2 and resume
            txt2 = Path(tmpdir) / f"paper_{p2}.txt"
            txt2.write_text(
                "--- Page 1 ---\nVision Transformer achieved AUROC 0.91 on pneumonia.",
                encoding="utf-8",
            )
            with self.Session() as db:
                paper2 = db.query(Paper).filter(Paper.id == p2).first()
                paper2.text_path = str(txt2)
                db.commit()

            with (
                patch.object(wf_module, "TEXT_DIRECTORY", Path(tmpdir)),
                patch(
                    "app.orchestration.research_workflow.get_paper_vector_count",
                    side_effect=[5, 0, 4],
                ),
                patch(
                    "app.orchestration.research_workflow.store_chunks",
                    return_value=4,
                ),
                patch(
                    "app.orchestration.research_workflow.analyze_paper",
                    side_effect=[
                        _sample_agent2_result(p1),
                        _sample_agent2_result(p2),
                    ],
                ),
                patch(
                    "app.orchestration.research_workflow.compare_papers",
                    return_value=_sample_agent3_result([p1, p2]),
                ),
                patch(
                    "app.orchestration.research_workflow.analyze_research_gaps",
                    return_value=_sample_agent4_result([p1, p2]),
                ),
                patch(
                    "app.orchestration.research_workflow.verify_evidence",
                    return_value=_sample_agent5_result([p1, p2]),
                ),
            ):
                resume_resp = self.client.post(
                    f"/research/workflows/{wf_id}/resume",
                    json={},
                )

            self.assertEqual(resume_resp.status_code, 200)
            completed = resume_resp.json()
            self.assertEqual(completed["status"], "COMPLETED")
            self.assertEqual(len(completed["paper_analyses"]), 2)
            self.assertIsNotNone(completed["cross_paper_comparison"])
            self.assertIsNotNone(completed["research_gaps"])
            self.assertIsNotNone(completed["literature_report"])
            self.assertIsNotNone(completed["evidence_verification"])

    def test_6_7_8_10_11_12_13_14_full_successful_workflow_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = self._create_ready_paper("Paper One", tmpdir, with_pdf=True)
            p2 = self._create_ready_paper("Paper Two", tmpdir, with_pdf=True)

            vector_counts = {p1: 0, p2: 0}

            def fake_vector_count(pid):
                return vector_counts[pid]

            def fake_store_chunks(chunks):
                pid = chunks[0]["paper_id"]
                vector_counts[pid] = len(chunks)
                return len(chunks)

            with (
                patch.object(wf_module, "TEXT_DIRECTORY", Path(tmpdir)),
                patch(
                    "app.orchestration.research_workflow.search_literature",
                    return_value=_sample_search_results(),
                ),
                patch(
                    "app.orchestration.research_workflow.get_paper_vector_count",
                    side_effect=fake_vector_count,
                ),
                patch(
                    "app.orchestration.research_workflow.store_chunks",
                    side_effect=fake_store_chunks,
                ),
                patch(
                    "app.orchestration.research_workflow.analyze_paper",
                    side_effect=lambda paper_id, top_k_per_field=3: _sample_agent2_result(
                        paper_id
                    ),
                ),
                patch(
                    "app.orchestration.research_workflow.compare_papers",
                    side_effect=lambda papers: _sample_agent3_result(
                        [p["paper_id"] for p in papers]
                    ),
                ),
                patch(
                    "app.orchestration.research_workflow.analyze_research_gaps",
                    side_effect=lambda papers, comp: _sample_agent4_result(
                        [p["paper_id"] for p in papers]
                    ),
                ),
                patch(
                    "app.orchestration.research_workflow.verify_evidence",
                    side_effect=lambda **kwargs: _sample_agent5_result(
                        [p["paper_id"] for p in kwargs["papers"]]
                    ),
                ),
            ):
                create_resp = self.client.post(
                    "/research/workflows",
                    json={
                        "research_topic": "Chest X-ray deep learning",
                        "selected_paper_ids": [p1, p2],
                        "auto_run": True,
                    },
                )

            self.assertEqual(create_resp.status_code, 200)
            result = create_resp.json()
            wf_id = result["workflow_id"]
            self.assertEqual(result["status"], "COMPLETED")
            self.assertIsNotNone(result["completed_at"])
            self.assertEqual(result["incomplete_stages"], [])
            self.assertEqual(len(result["paper_analyses"]), 2)
            self.assertEqual(
                result["cross_paper_comparison"]["included_paper_count"], 2
            )
            self.assertEqual(
                result["research_gaps"]["candidate_gaps"][0]["gap_id"], "GAP_001"
            )
            self.assertEqual(
                result["literature_report"]["title"],
                "Evidence-Grounded Chest X-Ray Literature Synthesis",
            )
            # Failed/unsupported claim from Agent 5 is preserved, not silently removed
            self.assertEqual(
                result["evidence_verification"]["summary"]["unsupported"], 1
            )

            # Verify persistence via fresh GET endpoints
            get_resp = self.client.get(f"/research/workflows/{wf_id}")
            self.assertEqual(get_resp.status_code, 200)
            self.assertEqual(get_resp.json()["status"], "COMPLETED")

            res_resp = self.client.get(f"/research/workflows/{wf_id}/result")
            self.assertEqual(res_resp.status_code, 200)
            self.assertEqual(
                res_resp.json()["literature_report"]["title"],
                "Evidence-Grounded Chest X-Ray Literature Synthesis",
            )

            status_resp = self.client.get(f"/research/workflows/{wf_id}/status")
            self.assertEqual(status_resp.status_code, 200)
            self.assertEqual(status_resp.json()["progress_percentage"], 100.0)
            self.assertEqual(status_resp.json()["paper_counts"]["analyzed"], 2)

    def test_9_15_one_paper_analysis_failure_yields_partial_completion(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = self._create_ready_paper("Good Paper 1", tmpdir, with_pdf=True)
            p2 = self._create_ready_paper("Good Paper 2", tmpdir, with_pdf=True)
            p3 = self._create_ready_paper("Failing Paper 3", tmpdir, with_pdf=True)

            def analyze_side_effect(paper_id, top_k_per_field=3):
                if paper_id == p3:
                    raise RuntimeError("Provider timeout sk-secret-should-redact")
                return _sample_agent2_result(paper_id)

            with (
                patch.object(wf_module, "TEXT_DIRECTORY", Path(tmpdir)),
                patch(
                    "app.orchestration.research_workflow.get_paper_vector_count",
                    return_value=5,
                ),
                patch(
                    "app.orchestration.research_workflow.analyze_paper",
                    side_effect=analyze_side_effect,
                ),
                patch(
                    "app.orchestration.research_workflow.compare_papers",
                    side_effect=lambda papers: _sample_agent3_result(
                        [p["paper_id"] for p in papers]
                    ),
                ),
                patch(
                    "app.orchestration.research_workflow.analyze_research_gaps",
                    side_effect=lambda papers, comp: _sample_agent4_result(
                        [p["paper_id"] for p in papers]
                    ),
                ),
                patch(
                    "app.orchestration.research_workflow.verify_evidence",
                    side_effect=lambda **kwargs: _sample_agent5_result(
                        [p["paper_id"] for p in kwargs["papers"]]
                    ),
                ),
            ):
                resp = self.client.post(
                    "/research/workflows",
                    json={
                        "research_topic": "Partial workflow",
                        "run_search": False,
                        "selected_paper_ids": [p1, p2, p3],
                        "auto_run": True,
                    },
                )

            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["status"], "PARTIALLY_COMPLETED")
            self.assertEqual(len(data["paper_analyses"]), 2)
            self.assertEqual(len(data["excluded_papers"]), 1)
            self.assertEqual(data["excluded_papers"][0]["paper_id"], p3)
            self.assertEqual(
                data["cross_paper_comparison"]["included_paper_count"], 2
            )

    def test_15_missing_pdf_with_skip_missing_pdfs_yields_partial(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = self._create_ready_paper("Ready 1", tmpdir, with_pdf=True)
            p2 = self._create_ready_paper("Ready 2", tmpdir, with_pdf=True)
            p3 = self._create_ready_paper("No PDF 3", tmpdir, with_pdf=False)

            with (
                patch.object(wf_module, "TEXT_DIRECTORY", Path(tmpdir)),
                patch(
                    "app.orchestration.research_workflow.get_paper_vector_count",
                    side_effect=lambda pid: 5 if pid in (p1, p2) else 0,
                ),
                patch(
                    "app.orchestration.research_workflow.analyze_paper",
                    side_effect=lambda paper_id, top_k_per_field=3: _sample_agent2_result(
                        paper_id
                    ),
                ),
                patch(
                    "app.orchestration.research_workflow.compare_papers",
                    side_effect=lambda papers: _sample_agent3_result(
                        [p["paper_id"] for p in papers]
                    ),
                ),
                patch(
                    "app.orchestration.research_workflow.analyze_research_gaps",
                    side_effect=lambda papers, comp: _sample_agent4_result(
                        [p["paper_id"] for p in papers]
                    ),
                ),
                patch(
                    "app.orchestration.research_workflow.verify_evidence",
                    side_effect=lambda **kwargs: _sample_agent5_result(
                        [p["paper_id"] for p in kwargs["papers"]]
                    ),
                ),
            ):
                resp = self.client.post(
                    "/research/workflows",
                    json={
                        "research_topic": "Skip missing PDFs",
                        "run_search": False,
                        "selected_paper_ids": [p1, p2, p3],
                        "auto_run": True,
                        "pause_on_missing_pdf": False,
                    },
                )

            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["status"], "PARTIALLY_COMPLETED")
            self.assertEqual(len(data["paper_analyses"]), 2)
            self.assertEqual(data["excluded_papers"][0]["paper_id"], p3)
            self.assertEqual(data["excluded_papers"][0]["pdf_status"], "MISSING")

    def test_16_workflow_failure_handling_search_and_all_analysis_fail(self):
        with patch(
            "app.orchestration.research_workflow.search_literature",
            side_effect=httpx.ConnectError("Crossref unreachable"),
        ):
            resp = self.client.post(
                "/research/workflows",
                json={"research_topic": "Failed search"},
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "FAILED")
        self.assertIn("Literature search failed", resp.json()["error_summary"])

        # All papers fail Agent 2 -> workflow FAILED, downstream SKIPPED
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = self._create_ready_paper("Fail 1", tmpdir, with_pdf=True)
            with (
                patch(
                    "app.orchestration.research_workflow.get_paper_vector_count",
                    return_value=5,
                ),
                patch(
                    "app.orchestration.research_workflow.analyze_paper",
                    side_effect=RuntimeError("LLM auth failed"),
                ),
            ):
                resp2 = self.client.post(
                    "/research/workflows",
                    json={
                        "research_topic": "All fail",
                        "run_search": False,
                        "selected_paper_ids": [p1],
                        "auto_run": True,
                    },
                )
            self.assertEqual(resp2.status_code, 200)
            d2 = resp2.json()
            self.assertEqual(d2["status"], "FAILED")
            stage_map = {s["stage_name"]: s["stage_status"] for s in d2["stages"]}
            self.assertEqual(stage_map["paper_analysis"], "FAILED")
            self.assertEqual(stage_map["cross_paper_analysis"], "SKIPPED")

    def test_19_duplicate_stage_execution_prevention_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = self._create_ready_paper("P1", tmpdir, with_pdf=True)
            p2 = self._create_ready_paper("P2", tmpdir, with_pdf=True)

            with (
                patch(
                    "app.orchestration.research_workflow.get_paper_vector_count",
                    return_value=5,
                ),
                patch(
                    "app.orchestration.research_workflow.analyze_paper",
                    side_effect=lambda paper_id, top_k_per_field=3: _sample_agent2_result(
                        paper_id
                    ),
                ) as mock_analyze,
                patch(
                    "app.orchestration.research_workflow.compare_papers",
                    side_effect=lambda papers: _sample_agent3_result(
                        [p["paper_id"] for p in papers]
                    ),
                ) as mock_compare,
                patch(
                    "app.orchestration.research_workflow.analyze_research_gaps",
                    side_effect=lambda papers, comp: _sample_agent4_result(
                        [p["paper_id"] for p in papers]
                    ),
                ) as mock_gaps,
                patch(
                    "app.orchestration.research_workflow.verify_evidence",
                    side_effect=lambda **kwargs: _sample_agent5_result(
                        [p["paper_id"] for p in kwargs["papers"]]
                    ),
                ) as mock_verify,
            ):
                create_resp = self.client.post(
                    "/research/workflows",
                    json={
                        "research_topic": "Idempotency",
                        "run_search": False,
                        "selected_paper_ids": [p1, p2],
                        "auto_run": True,
                    },
                )
                wf_id = create_resp.json()["workflow_id"]
                self.assertEqual(create_resp.json()["status"], "COMPLETED")

                # Repeated resume should NOT call any agent again
                resume_resp = self.client.post(
                    f"/research/workflows/{wf_id}/resume",
                    json={},
                )
                self.assertEqual(resume_resp.status_code, 200)
                self.assertEqual(mock_analyze.call_count, 2)
                self.assertEqual(mock_compare.call_count, 1)
                self.assertEqual(mock_gaps.call_count, 1)
                self.assertEqual(mock_verify.call_count, 1)

            # Active running state prevents duplicate concurrent execution (409)
            with self.Session() as db:
                wf = (
                    db.query(ResearchWorkflow)
                    .filter(ResearchWorkflow.workflow_id == wf_id)
                    .first()
                )
                wf.status = "ANALYZING"
                wf.current_stage = "paper_analysis"
                db.commit()

            conflict_resp = self.client.post(
                f"/research/workflows/{wf_id}/resume",
                json={},
            )
            self.assertEqual(conflict_resp.status_code, 409)

    def test_20_invalid_workflow_id_returns_404(self):
        missing_id = "00000000-0000-0000-0000-000000000000"
        self.assertEqual(
            self.client.get(f"/research/workflows/{missing_id}").status_code,
            404,
        )
        self.assertEqual(
            self.client.get(
                f"/research/workflows/{missing_id}/status"
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.get(
                f"/research/workflows/{missing_id}/result"
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.post(
                f"/research/workflows/{missing_id}/papers",
                json={"existing_paper_ids": [1]},
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.post(
                f"/research/workflows/{missing_id}/resume", json={}
            ).status_code,
            404,
        )

    def test_research_routes_and_existing_routes_registered_in_main_openapi(self):
        paths = main_app.openapi()["paths"]
        for expected in (
            "/research/workflows",
            "/research/workflows/{workflow_id}",
            "/research/workflows/{workflow_id}/papers",
            "/research/workflows/{workflow_id}/resume",
            "/research/workflows/{workflow_id}/status",
            "/research/workflows/{workflow_id}/result",
            "/literature/search",
            "/literature/import",
            "/papers/",
            "/comparison/",
            "/gaps/analyze",
            "/verification/check",
        ):
            self.assertIn(expected, paths)

    def test_single_analyzed_paper_skips_agent3_4_and_runs_agent5(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = self._create_ready_paper("Single Paper", tmpdir, with_pdf=True)
            with (
                patch(
                    "app.orchestration.research_workflow.get_paper_vector_count",
                    return_value=5,
                ),
                patch(
                    "app.orchestration.research_workflow.analyze_paper",
                    return_value=_sample_agent2_result(p1),
                ),
                patch(
                    "app.orchestration.research_workflow.verify_evidence",
                    return_value=_sample_agent5_result([p1]),
                ) as mock_verify,
            ):
                resp = self.client.post(
                    "/research/workflows",
                    json={
                        "research_topic": "Single paper workflow",
                        "run_search": False,
                        "selected_paper_ids": [p1],
                        "auto_run": True,
                    },
                )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["status"], "PARTIALLY_COMPLETED")
            stage_map = {s["stage_name"]: s["stage_status"] for s in data["stages"]}
            self.assertEqual(stage_map["paper_analysis"], "COMPLETED")
            self.assertEqual(stage_map["cross_paper_analysis"], "SKIPPED")
            self.assertEqual(stage_map["research_gap_identification"], "SKIPPED")
            self.assertEqual(stage_map["report_generation"], "SKIPPED")
            self.assertEqual(stage_map["evidence_verification"], "COMPLETED")
            mock_verify.assert_called_once()
            self.assertFalse(mock_verify.call_args.kwargs["verify_agent3"])
            self.assertFalse(mock_verify.call_args.kwargs["verify_agent4"])

    def test_downstream_llm_failure_preserves_agent2_and_runs_agent5(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = self._create_ready_paper("Paper A", tmpdir, with_pdf=True)
            p2 = self._create_ready_paper("Paper B", tmpdir, with_pdf=True)
            with (
                patch.dict("os.environ", {"OPENROUTER_API_KEY": "sk-or-secret-xyz"}),
                patch(
                    "app.orchestration.research_workflow.get_paper_vector_count",
                    return_value=5,
                ),
                patch(
                    "app.orchestration.research_workflow.analyze_paper",
                    side_effect=lambda paper_id, top_k_per_field=3: _sample_agent2_result(
                        paper_id
                    ),
                ),
                patch(
                    "app.orchestration.research_workflow.compare_papers",
                    side_effect=RuntimeError("OpenRouter failed with sk-or-secret-xyz"),
                ),
                patch(
                    "app.orchestration.research_workflow.verify_evidence",
                    return_value=_sample_agent5_result([p1, p2]),
                ),
            ):
                resp = self.client.post(
                    "/research/workflows",
                    json={
                        "research_topic": "LLM failure handling",
                        "run_search": False,
                        "selected_paper_ids": [p1, p2],
                        "auto_run": True,
                    },
                )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["status"], "PARTIALLY_COMPLETED")
            self.assertEqual(len(data["paper_analyses"]), 2)
            self.assertIsNotNone(data["evidence_verification"])
            self.assertNotIn("sk-or-secret-xyz", data["error_summary"] or "")
            for warning in data["warnings"]:
                self.assertNotIn("sk-or-secret-xyz", warning)

    def test_sqlite_persistence_survives_backend_restart(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "restart_test.db"
            engine1 = create_engine(
                f"sqlite:///{db_path}",
                connect_args={"check_same_thread": False},
            )
            Base.metadata.create_all(bind=engine1)
            Session1 = sessionmaker(autocommit=False, autoflush=False, bind=engine1)

            app1 = FastAPI()
            app1.include_router(research_router)

            def override1():
                with Session1() as db:
                    yield db

            app1.dependency_overrides[get_db] = override1
            client1 = TestClient(app1)

            with patch(
                "app.orchestration.research_workflow.search_literature",
                return_value=_sample_search_results(),
            ):
                created = client1.post(
                    "/research/workflows",
                    json={"research_topic": "Restart persistence test"},
                ).json()
            wf_id = created["workflow_id"]
            engine1.dispose()

            # Simulate restart with brand-new engine, sessionmaker, and FastAPI app
            engine2 = create_engine(
                f"sqlite:///{db_path}",
                connect_args={"check_same_thread": False},
            )
            Base.metadata.create_all(bind=engine2)
            Session2 = sessionmaker(autocommit=False, autoflush=False, bind=engine2)
            app2 = FastAPI()
            app2.include_router(research_router)

            def override2():
                with Session2() as db:
                    yield db

            app2.dependency_overrides[get_db] = override2
            client2 = TestClient(app2)

            persisted = client2.get(f"/research/workflows/{wf_id}")
            self.assertEqual(persisted.status_code, 200)
            self.assertEqual(
                persisted.json()["research_topic"], "Restart persistence test"
            )
            self.assertEqual(
                persisted.json()["status"], "AWAITING_PAPER_SELECTION"
            )
            self.assertEqual(
                len(persisted.json()["literature_search_results"]), 2
            )
            engine2.dispose()

    def test_async_background_execution_triggers_pipeline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = self._create_ready_paper("Async Paper 1", tmpdir, with_pdf=True)
            with patch(
                "app.routes.research.execute_workflow_in_background"
            ) as mock_bg:
                resp = self.client.post(
                    "/research/workflows",
                    json={
                        "research_topic": "Async test",
                        "run_search": False,
                        "selected_paper_ids": [p1],
                        "auto_run": True,
                        "execute_async": True,
                    },
                )
            self.assertEqual(resp.status_code, 200)
            wf_id = resp.json()["workflow_id"]
            mock_bg.assert_called_once_with(
                wf_id,
                pause_on_missing_pdf=True,
                skip_missing_pdfs=False,
            )


if __name__ == "__main__":
    unittest.main()
