import unittest
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agents.cross_paper_agent import compare_papers
from app.agents.evidence_verification_agent import verify_evidence
from app.agents.paper_analysis_agent import (
    EvidenceField,
    EvidenceItem,
    PaperAnalysisOutput,
    analyze_paper,
    rank_field_candidates,
    retrieve_analysis_evidence,
    validate_analysis_citations,
)
from app.agents.research_gap_report_agent import analyze_research_gaps
from app.database.database import Base
from app.database.models import Paper, PaperAnalysis
from app.routes.papers import analyze_research_paper


def chunk(
    chunk_id,
    text,
    distance=0.2,
    page=1,
    paper_id=1,
    section=None,
    has_table=False,
):
    return {
        "chunk_id": chunk_id,
        "paper_id": paper_id,
        "page_number": page,
        "section": section,
        "has_table": has_table,
        "text": text,
        "distance": distance,
    }


def empty_output(**updates):
    values = {
        field: EvidenceField()
        for field in (
            "objective",
            "methodology",
            "dataset",
            "model",
            "evaluation_metrics",
            "main_results",
            "limitations",
            "future_work",
        )
    }
    values.update(updates)
    return PaperAnalysisOutput(**values)


class PaperAnalysisRetrievalTests(unittest.TestCase):
    def test_paper_level_objective_is_preferred(self):
        candidates = [
            chunk(
                "P1_C2",
                "A reader study compares resident editing times.",
                0.10,
                8,
            ),
            chunk(
                "P1_C1",
                "Abstract: This paper proposes a vision-language model "
                "for multiple interpretation tasks.",
                0.16,
                1,
                section="abstract",
            ),
        ]
        ranked = rank_field_candidates("objective", candidates)
        self.assertEqual(ranked[0]["chunk_id"], "P1_C1")

    def test_core_methodology_is_preferred(self):
        candidates = [
            chunk("P1_C2", "Images were resized to 224x224.", 0.10, 4),
            chunk(
                "P1_C1",
                "Methods: Our framework uses image-text data and "
                "multi-task training.",
                0.17,
                2,
                section="methodology",
            ),
        ]
        ranked = rank_field_candidates("methodology", candidates)
        self.assertEqual(ranked[0]["chunk_id"], "P1_C1")

    def test_model_architecture_evidence_is_preferred(self):
        candidates = [
            chunk("P1_C2", "The system drafts reports.", 0.10, 7),
            chunk(
                "P1_C1",
                "Model architecture: a vision-language model combines "
                "an image encoder with a text language component.",
                0.17,
                3,
                section="model",
            ),
        ]
        ranked = rank_field_candidates("model", candidates)
        self.assertEqual(ranked[0]["chunk_id"], "P1_C1")

    def test_explicit_limitation_is_preferred_to_failure_example(self):
        candidates = [
            chunk("P1_C2", "One failure case missed an opacity.", 0.10, 9),
            chunk(
                "P1_C1",
                "Discussion and limitations: external validation and "
                "generalizability remain limited.",
                0.18,
                10,
                section="limitations",
            ),
        ]
        ranked = rank_field_candidates("limitations", candidates)
        self.assertEqual(ranked[0]["chunk_id"], "P1_C1")

    def test_bibliography_chunks_are_suppressed_and_tables_boosted(self):
        candidates = [
            chunk(
                "P1_C99",
                "References\n[1] Smith et al. (2020) arXiv preprint pp. 1-10. "
                "[2] Lee et al. (2021) In Proceedings pp. 20-30. "
                "[3] Doe et al. (2022) arXiv preprint pp. 40-50. "
                "[4] Kim et al. (2023) In Proceedings pp. 60-70.",
                0.05,
                7,
                section="references",
            ),
            chunk(
                "P1_C10",
                "[Table - Page 3]\n| Model | Accuracy | F1 |\n"
                "| --- | --- | --- |\n| Model B | 95.1% | 0.94 |",
                0.22,
                3,
                section="tables",
                has_table=True,
            ),
        ]
        ranked = rank_field_candidates("main_results", candidates)
        self.assertEqual(ranked[0]["chunk_id"], "P1_C10")

    def test_duplicate_or_near_duplicate_chunks_are_filtered(self):
        text_a = (
            "Experiments evaluate DenseNet121 on ChestX-ray14 across 14 pathologies "
            "achieving mean AUROC 0.841 and pneumonia F1 score 0.435 on 420 test images."
        )
        text_a_near_dup = (
            "Experiments evaluate DenseNet121 on ChestX-ray14 across 14 pathologies "
            "achieving mean AUROC 0.841 and pneumonia F1 score 0.435 on 420 test images extra."
        )
        text_b = (
            "Limitations: only frontal radiographs were used without lateral views "
            "and clinical patient history was withheld from both radiologists and models."
        )
        candidates = [
            chunk("P1_C1", text_a, 0.10, 3),
            chunk("P1_C2", text_a_near_dup, 0.11, 3),
            chunk("P1_C3", text_b, 0.25, 4),
        ]
        ranked = rank_field_candidates("main_results", candidates, limit=2)
        self.assertEqual([c["chunk_id"] for c in ranked], ["P1_C1", "P1_C3"])

    @patch("app.agents.paper_analysis_agent.get_paper_chunks")
    @patch("app.agents.paper_analysis_agent.search_chunks")
    def test_hybrid_retrieval_merges_keyword_and_semantic_without_mixing_papers(
        self, search, get_all
    ):
        search.return_value = [
            chunk("P1_C1", "Abstract: This paper proposes a framework.", paper_id=1),
            chunk("P1_C2", "Additional evidence.", 0.3, 2, paper_id=1),
        ]
        get_all.return_value = [
            chunk(
                "P1_C8",
                "[Table - Page 4]\n| Model | Accuracy |\n| --- | --- |\n| Ours | 95.1% |",
                0.5,
                4,
                paper_id=1,
                section="tables",
                has_table=True,
            ),
            # Foreign paper chunk should be ignored defensively
            chunk("P2_C1", "Foreign paper result 99.9%.", 0.01, 1, paper_id=2),
        ]
        results = retrieve_analysis_evidence(1, top_k_per_field=3)
        ids = [item["chunk_id"] for item in results]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertIn("P1_C8", ids)
        self.assertNotIn("P2_C1", ids)
        self.assertTrue(all(item["paper_id"] == 1 for item in results))

    def test_citation_must_match_field_retrieval_pool(self):
        analysis = empty_output(
            objective=EvidenceField(
                value="Objective",
                evidence_text="Result-only evidence",
                page_number=4,
                chunk_id="P1_C4",
            ),
            main_results=EvidenceField(
                value="Result",
                evidence_text="Result-only evidence",
                page_number=4,
                chunk_id="P1_C4",
            ),
        )
        retrieved = [{
            **chunk("P1_C4", "Main result", page=4),
            "retrieved_for": ["main_results"],
        }]
        validated = validate_analysis_citations(analysis, retrieved)
        self.assertFalse(validated["objective"]["citation_valid"])
        self.assertEqual(validated["objective"]["evidence_status"], "NOT_VERIFIED")
        self.assertTrue(validated["main_results"]["citation_valid"])
        self.assertEqual(validated["main_results"]["evidence_status"], "SUPPORTED")

    def test_incorrect_page_number_and_unaligned_quote_are_rejected(self):
        long_chunk_text = (
            "We trained a 121-layer DenseNet on 112,120 frontal-view chest X-ray "
            "images from ChestX-ray14 and evaluated F1 score on 420 test scans."
        )
        analysis = empty_output(
            dataset=EvidenceField(
                value="ChestX-ray14 with 112,120 images",
                evidence_text="112,120 frontal-view chest X-ray images from ChestX-ray14",
                page_number=99,  # Wrong page
                chunk_id="P1_C7",
            ),
            model=EvidenceField(
                value="GPT-5 multimodal decoder",
                evidence_text="Completely fabricated quote not in the paper at all",
                page_number=2,
                chunk_id="P1_C7",
            ),
        )
        retrieved = [{
            **chunk("P1_C7", long_chunk_text, page=2, section="dataset"),
            "retrieved_for": ["dataset", "model"],
        }]
        validated = validate_analysis_citations(analysis, retrieved)
        self.assertFalse(validated["dataset"]["citation_valid"])
        self.assertEqual(validated["dataset"]["evidence_status"], "NOT_VERIFIED")
        self.assertFalse(validated["model"]["citation_valid"])
        self.assertEqual(validated["model"]["evidence_status"], "NOT_VERIFIED")

    def test_numerical_grounding_and_multi_evidence_support(self):
        table_text = (
            "[Table - Page 3]\n| Model | Accuracy | Precision | Recall |\n"
            "| --- | --- | --- | --- |\n"
            "| Model A | 92.5% | 91.2% | 90.8% |\n"
            "| Model B | 95.1% | 94.3% | 93.7% |"
        )
        split_text = (
            "The ChestX-ray14 dataset contains 112,120 images split into "
            "98,637 training, 6,351 validation, and 420 test images."
        )
        analysis = empty_output(
            dataset=EvidenceField(
                value="ChestX-ray14 (112,120 images; train 98,637, val 6,351, test 420; public).",
                evidence_text="ChestX-ray14 dataset contains 112,120 images split into 98,637 training",
                page_number=2,
                chunk_id="P1_C5",
                evidence=[
                    EvidenceItem(
                        paper_id=1,
                        page_number=2,
                        supporting_text="ChestX-ray14 dataset contains 112,120 images split into 98,637 training, 6,351 validation, and 420 test images.",
                        chunk_id="P1_C5",
                    )
                ],
            ),
            main_results=EvidenceField(
                value="Model B achieved 95.1% accuracy, 94.3% precision, and 93.7% recall vs Model A 92.5%.",
                evidence_text="Model B | 95.1% | 94.3% | 93.7%",
                page_number=3,
                chunk_id="P1_C11",
            ),
            evaluation_metrics=EvidenceField(
                value="Accuracy (95.1%) and invented hallucinated score 88.8%.",
                evidence_text="Model B | 95.1% | 94.3% | 93.7%",
                page_number=3,
                chunk_id="P1_C11",
            ),
        )
        retrieved = [
            {
                **chunk("P1_C5", split_text, page=2, section="dataset"),
                "retrieved_for": ["dataset"],
            },
            {
                **chunk("P1_C11", table_text, page=3, section="tables", has_table=True),
                "retrieved_for": ["main_results", "evaluation_metrics"],
            },
        ]
        validated = validate_analysis_citations(analysis, retrieved)
        self.assertEqual(validated["dataset"]["evidence_status"], "SUPPORTED")
        self.assertEqual(validated["dataset"]["evidence"][0]["paper_id"], 1)
        self.assertEqual(validated["main_results"]["evidence_status"], "SUPPORTED")
        self.assertEqual(
            validated["evaluation_metrics"]["evidence_status"],
            "PARTIALLY_SUPPORTED",
        )
        self.assertIn("88.8%", validated["evaluation_metrics"]["uncertainty_note"])

    def test_conflicting_evidence_status_is_preserved(self):
        c_text = "Section 4 reports F1 = 0.435 while Abstract reports 0.440."
        analysis = empty_output(
            main_results=EvidenceField(
                value="F1 score reported as 0.435 in Section 4 vs 0.440 in Abstract.",
                evidence_text="Section 4 reports F1 = 0.435 while Abstract reports 0.440.",
                page_number=3,
                chunk_id="P1_C12",
                conflicting_details="Abstract reports 0.440 whereas Section 4 reports 0.435.",
            )
        )
        retrieved = [{
            **chunk("P1_C12", c_text, page=3, section="results"),
            "retrieved_for": ["main_results"],
        }]
        validated = validate_analysis_citations(analysis, retrieved)
        self.assertEqual(
            validated["main_results"]["evidence_status"],
            "CONFLICTING_EVIDENCE",
        )
        self.assertTrue(validated["main_results"]["citation_valid"])

    @patch("app.agents.paper_analysis_agent.generate_structured_answer")
    @patch("app.agents.paper_analysis_agent.retrieve_analysis_evidence")
    def test_no_invented_future_work(self, retrieve, generate):
        retrieve.return_value = [{
            **chunk("P1_C1", "No explicit future direction.", page=1),
            "retrieved_for": ["objective"],
        }]
        generate.return_value = empty_output(
            objective=EvidenceField(
                value="Supported objective",
                evidence_text="No explicit future direction.",
                page_number=1,
                chunk_id="P1_C1",
            )
        )
        result = analyze_paper(1)
        self.assertIsNone(result["analysis"]["future_work"]["value"])
        self.assertFalse(result["analysis"]["future_work"]["citation_valid"])
        self.assertEqual(
            result["analysis"]["future_work"]["evidence_status"],
            "NOT_FOUND",
        )
        prompt = generate.call_args.kwargs["prompt"]
        self.assertIn("Otherwise return null", prompt)

    @patch("app.routes.papers.get_paper_vector_count", return_value=6)
    @patch("app.agents.paper_analysis_agent.generate_structured_answer")
    @patch("app.agents.paper_analysis_agent.retrieve_analysis_evidence")
    def test_sqlite_persistence_and_downstream_agent_compatibility(
        self, retrieve, generate, _vec_count
    ):
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=engine)
        Session = sessionmaker(bind=engine)

        c1 = chunk(
            "P1_C1",
            "Abstract: Problem of pneumonia diagnosis; we propose CheXNet 121-layer DenseNet.",
            page=1,
            paper_id=1,
            section="abstract",
        )
        c2 = chunk(
            "P1_C2",
            "Dataset: ChestX-ray14 (112,120 images, public) with 98,637 train, 6,351 val, 420 test. "
            "Methodology: weighted binary cross-entropy with Adam.",
            page=2,
            paper_id=1,
            section="dataset",
        )
        c3 = chunk(
            "P1_C3",
            "[Table - Page 3]\n| Model | Accuracy | F1 |\n| --- | --- | --- |\n"
            "| Baseline | 90.0% | 0.387 |\n| CheXNet | 95.1% | 0.435 |",
            page=3,
            paper_id=1,
            section="tables",
            has_table=True,
        )
        c4 = chunk(
            "P1_C4",
            "Limitations: only frontal views used. Future work: validate on lateral views.",
            page=4,
            paper_id=1,
            section="limitations",
        )
        retrieve.return_value = [
            {**c1, "retrieved_for": ["objective", "model"]},
            {**c2, "retrieved_for": ["dataset", "methodology"]},
            {**c3, "retrieved_for": ["evaluation_metrics", "main_results"]},
            {**c4, "retrieved_for": ["limitations", "future_work"]},
        ]

        generate.return_value = PaperAnalysisOutput(
            objective=EvidenceField(
                value="Problem: pneumonia diagnosis variability; Objective: develop CheXNet.",
                evidence_text="we propose CheXNet 121-layer DenseNet.",
                page_number=1,
                chunk_id="P1_C1",
            ),
            methodology=EvidenceField(
                value="Weighted binary cross-entropy optimization with Adam.",
                evidence_text="weighted binary cross-entropy with Adam.",
                page_number=2,
                chunk_id="P1_C2",
            ),
            dataset=EvidenceField(
                value="ChestX-ray14 (112,120 images; train 98,637, val 6,351, test 420; public).",
                evidence_text="ChestX-ray14 (112,120 images, public) with 98,637 train, 6,351 val, 420 test.",
                page_number=2,
                chunk_id="P1_C2",
            ),
            model=EvidenceField(
                value="Proposed: CheXNet 121-layer DenseNet; Baseline: standard CNN.",
                evidence_text="we propose CheXNet 121-layer DenseNet.",
                page_number=1,
                chunk_id="P1_C1",
            ),
            evaluation_metrics=EvidenceField(
                value="Accuracy and F1 score.",
                evidence_text="| Model | Accuracy | F1 |",
                page_number=3,
                chunk_id="P1_C3",
            ),
            main_results=EvidenceField(
                value="CheXNet achieved 95.1% accuracy and F1 0.435 vs Baseline 90.0% and 0.387.",
                evidence_text="| CheXNet | 95.1% | 0.435 |",
                page_number=3,
                chunk_id="P1_C3",
            ),
            limitations=EvidenceField(
                value="Author-reported: only frontal views used.",
                evidence_text="only frontal views used.",
                page_number=4,
                chunk_id="P1_C4",
            ),
            future_work=EvidenceField(
                value="Validate on lateral views.",
                evidence_text="validate on lateral views.",
                page_number=4,
                chunk_id="P1_C4",
            ),
        )

        with Session() as db:
            db.add(Paper(id=1, title="CheXNet Paper", year=2017))
            db.add(Paper(id=2, title="CheXzero Paper", year=2022))
            db.commit()

            saved_resp = analyze_research_paper(1, db)
            self.assertEqual(
                saved_resp["analysis"]["main_results"]["evidence_status"],
                "SUPPORTED",
            )
            record = db.query(PaperAnalysis).filter(PaperAnalysis.paper_id == 1).first()
            self.assertIsNotNone(record)
            self.assertEqual(
                record.main_results["evidence"][0]["chunk_id"], "P1_C3"
            )

            # Verify Agent 5 consumes persisted PaperAnalysis without issues
            paper_payload = [{
                "paper_id": 1,
                "title": "CheXNet Paper",
                "year": 2017,
                "analysis": {
                    field: getattr(record, field)
                    for field in (
                        "objective", "methodology", "dataset", "model",
                        "evaluation_metrics", "main_results", "limitations",
                        "future_work",
                    )
                },
            }]

        with patch(
            "app.agents.evidence_verification_agent.batch_semantic_verification",
            return_value={},
        ):
            ver = verify_evidence(
                papers=paper_payload,
                verify_agent2=True,
                verify_agent3=False,
                verify_agent4=False,
                verify_report=False,
            )
        self.assertEqual(ver["summary"]["total_claims"], 8)
        self.assertEqual(ver["summary"]["fully_supported"], 8)

        # Verify Agent 3 & Agent 4 function references remain intact
        self.assertTrue(callable(compare_papers))
        self.assertTrue(callable(analyze_research_gaps))


if __name__ == "__main__":
    unittest.main()
