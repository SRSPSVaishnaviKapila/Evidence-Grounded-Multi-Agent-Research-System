import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agents.evidence_verification_agent import (
    SemanticDecision,
    SemanticVerificationOutput,
    build_verification_summary,
    collect_report_claims,
    extract_numbers,
    validate_claim_deterministically,
    verify_evidence
)
from app.database.database import Base, get_db
from app.database.models import Paper, PaperAnalysis
from app.main import app as main_app
from app.routes.verification import router


def reference(paper_id, field, value, page=2, chunk=None, valid=True):
    return {
        "paper_id": paper_id, "field": field, "value": value,
        "evidence_text": value, "page_number": page,
        "chunk_id": chunk or f"P{paper_id}_C4", "citation_valid": valid
    }


def claim(text, paper_ids, refs, expected="main_results", claim_type="paper_fact"):
    return {
        "claim_id": "CLM_001", "claim": text, "claim_type": claim_type,
        "source_agent": "agent4", "source_section": "major_findings",
        "paper_ids": paper_ids, "expected_field": expected,
        "evidence_refs": refs
    }


class EvidenceVerificationAgentTests(unittest.TestCase):
    def setUp(self):
        self.registry = {
            "P1_main_results": reference(
                1, "main_results", "The model achieved F1 score 0.435."
            ),
            "P1_dataset": reference(
                1, "dataset", "A dataset of radiographs was used.", chunk="P1_C7"
            ),
            "P1_limitations": reference(
                1, "limitations", "No patient history was included.",
                chunk="P1_C8"
            ),
            "P2_methodology": reference(
                2, "methodology", "Contrastive learning was used.",
                chunk="P2_C4"
            ),
            "P3_methodology": reference(
                3, "methodology", "Contrastive learning was used.",
                chunk="P3_C4"
            )
        }

    def ref(self, key, **overrides):
        result = {"evidence_key": key, **self.registry[key]}
        result.update(overrides)
        return result

    def test_valid_numeric_claim_is_fully_supported(self):
        result = validate_claim_deterministically(claim(
            "The model achieved F1 score 0.435.", [1],
            [self.ref("P1_main_results")]
        ), self.registry)
        self.assertEqual(result["status"], "fully_supported")
        self.assertEqual(result["numeric_check"]["supported_numbers"], ["0.435"])

    def test_wrong_number_is_unsupported(self):
        result = validate_claim_deterministically(claim(
            "The model achieved F1 score 0.95.", [1],
            [self.ref("P1_main_results")]
        ), self.registry)
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("numeric_mismatch", [i["type"] for i in result["issues"]])

    def test_wrong_chunk_is_detected(self):
        result = validate_claim_deterministically(claim(
            "The model achieved F1 score 0.435.", [1],
            [self.ref("P1_main_results", chunk_id="P1_C7")]
        ), self.registry)
        self.assertFalse(result["citation_check"]["chunk_valid"])
        self.assertIn("chunk_mismatch", [i["type"] for i in result["issues"]])

    def test_wrong_page_is_detected(self):
        result = validate_claim_deterministically(claim(
            "The model achieved F1 score 0.435.", [1],
            [self.ref("P1_main_results", page_number=4)]
        ), self.registry)
        self.assertFalse(result["citation_check"]["page_valid"])
        self.assertIn("page_mismatch", [i["type"] for i in result["issues"]])

    def test_wrong_field_is_partial(self):
        result = validate_claim_deterministically(claim(
            "The model uses a transformer.", [1],
            [self.ref("P1_dataset")], expected="model"
        ), self.registry)
        self.assertEqual(result["status"], "partially_supported")
        self.assertIn("field_mismatch", [i["type"] for i in result["issues"]])

    def test_multi_paper_claim_requires_every_paper(self):
        full = validate_claim_deterministically(claim(
            "Contrastive learning", [2, 3],
            [self.ref("P2_methodology"), self.ref("P3_methodology")],
            expected="methodology", claim_type="cross_paper_fact"
        ), self.registry)
        partial = validate_claim_deterministically(claim(
            "Contrastive learning", [2, 3],
            [self.ref("P2_methodology")], expected="methodology",
            claim_type="cross_paper_fact"
        ), self.registry)
        self.assertEqual(full["status"], "fully_supported")
        self.assertEqual(partial["status"], "partially_supported")
        self.assertIn(
            "missing_paper_support", [i["type"] for i in partial["issues"]]
        )

    def test_invalid_evidence_key_is_unsupported(self):
        result = validate_claim_deterministically(claim(
            "Unsupported claim", [99],
            [{"evidence_key": "P99_fake", "paper_id": 99}]
        ), self.registry)
        self.assertEqual(result["status"], "unsupported")
        self.assertIn(
            "invalid_evidence_key", [i["type"] for i in result["issues"]]
        )

    def test_overstatement_is_unsupported(self):
        result = validate_claim_deterministically(claim(
            "The model is superior in all clinical settings.", [1],
            [self.ref("P1_main_results")]
        ), self.registry)
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("overstatement", [i["type"] for i in result["issues"]])

    def test_candidate_gap_can_be_supported_as_inference(self):
        result = validate_claim_deterministically(claim(
            "Patient history integration warrants further investigation.", [1],
            [self.ref("P1_limitations")], expected="candidate_gap",
            claim_type="candidate_gap"
        ), self.registry)
        self.assertEqual(result["status"], "fully_supported")

    def test_generated_question_is_a_generated_inference(self):
        result = validate_claim_deterministically(claim(
            "How should patient history integration be investigated?", [1],
            [self.ref("P1_limitations")], expected="generated_inference",
            claim_type="generated_inference"
        ), self.registry)
        self.assertEqual(result["claim_type"], "generated_inference")
        self.assertNotEqual(result["status"], "unsupported")

    def test_report_wrong_citation_number_is_unsupported(self):
        report_claims = collect_report_claims({
            "major_findings": "Workflow improved by 81.2%. [Paper 1, p.2, P1_C4]"
        }, self.registry)
        report_claims[0]["claim_id"] = "CLM_001"
        result = validate_claim_deterministically(report_claims[0], self.registry)
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("81.2%", result["numeric_check"]["unsupported_numbers"])

    def test_extract_numbers_preserves_units(self):
        self.assertEqual(
            extract_numbers("0.435, 81.2%, 377,110 and 2.7 billion"),
            ["0.435", "81.2%", "377,110", "2.7 billion"]
        )

    def test_summary_is_deterministic(self):
        results = (
            [{"status": "fully_supported"}] * 8
            + [{"status": "partially_supported"}]
            + [{"status": "unsupported"}]
        )
        self.assertEqual(build_verification_summary(results), {
            "total_claims": 10, "fully_supported": 8,
            "partially_supported": 1, "unsupported": 1,
            "support_ratio": 0.8
        })

    @patch(
        "app.agents.evidence_verification_agent.generate_structured_answer"
    )
    def test_semantic_verification_is_batched(self, generate):
        papers = [
            {"paper_id": 1, "analysis": {
                "objective": reference(1, "objective", "First objective."),
            }},
            {"paper_id": 2, "analysis": {
                "objective": reference(2, "objective", "Second objective."),
            }}
        ]
        generate.return_value = SemanticVerificationOutput(decisions=[
            SemanticDecision(claim_id="CLM_001", status="fully_supported"),
            SemanticDecision(claim_id="CLM_002", status="fully_supported")
        ])
        result = verify_evidence(
            papers, verify_agent3=False, verify_agent4=False
        )
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(result["summary"]["total_claims"], 2)

    @patch(
        "app.agents.evidence_verification_agent.generate_structured_answer"
    )
    def test_semantic_result_cannot_override_missing_paper_support(self, generate):
        papers = [{
            "paper_id": paper_id,
            "analysis": {
                "methodology": reference(
                    paper_id, "methodology", "Contrastive learning was used.",
                    chunk=f"P{paper_id}_C4"
                )
            }
        } for paper_id in (2, 3)]
        p2 = reference(
            2, "methodology", "Contrastive learning was used.",
            chunk="P2_C4"
        )
        agent3 = {
            "similarities": [{
                "statement": "Contrastive learning", "paper_ids": [2, 3],
                "evidence": [{"evidence_key": "P2_methodology", **p2}]
            }]
        }
        generate.return_value = SemanticVerificationOutput(decisions=[
            SemanticDecision(claim_id="CLM_001", status="fully_supported")
        ])
        result = verify_evidence(
            papers, agent3_output=agent3, verify_agent2=False,
            verify_agent3=True, verify_agent4=False
        )
        self.assertEqual(
            result["claim_results"][0]["status"], "partially_supported"
        )


class EvidenceVerificationRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False},
            poolclass=StaticPool
        )
        cls.Session = sessionmaker(bind=engine)
        Base.metadata.create_all(bind=engine)
        test_app = FastAPI()
        test_app.include_router(router)

        def override_db():
            with cls.Session() as db:
                yield db

        test_app.dependency_overrides[get_db] = override_db
        cls.client = TestClient(test_app)

    def setUp(self):
        with self.Session() as db:
            db.query(PaperAnalysis).delete()
            db.query(Paper).delete()
            db.add(Paper(id=1, title="One"))
            db.add(PaperAnalysis(
                paper_id=1,
                main_results=reference(
                    1, "main_results", "The model achieved F1 score 0.435."
                )
            ))
            db.commit()

    @patch(
        "app.agents.evidence_verification_agent.generate_structured_answer",
        side_effect=RuntimeError("quota exceeded")
    )
    def test_gemini_failure_returns_deterministic_http_200(self, generate):
        response = self.client.post("/verification/check", json={
            "paper_ids": [1], "verify_agent2": True,
            "verify_agent3": False, "verify_agent4": False,
            "verify_report": False
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["summary"]["total_claims"], 1)
        self.assertIn(
            "Semantic verification unavailable",
            response.json()["warnings"][0]
        )

    def test_duplicate_paper_ids_are_rejected(self):
        response = self.client.post("/verification/check", json={
            "paper_ids": [1, 1]
        })
        self.assertEqual(response.status_code, 422)

    def test_verification_route_is_registered_in_openapi(self):
        path = main_app.openapi()["paths"]["/verification/check"]
        self.assertIn("post", path)
        self.assertEqual(path["post"]["tags"], ["Evidence Verification"])


class Agent5ComprehensiveVerificationTests(unittest.TestCase):
    def _paper_payload(self, paper_id=101, **field_overrides):
        analysis = {
            "objective": {
                "paper_id": paper_id,
                "field": "objective",
                "value": "Detect thoracic diseases accurately from chest radiographs.",
                "evidence_text": "detect thoracic diseases accurately from chest radiographs.",
                "page_number": 1,
                "chunk_id": f"{paper_id}_0",
                "citation_valid": True,
                "evidence": [{
                    "paper_id": paper_id,
                    "page_number": 1,
                    "supporting_text": "detect thoracic diseases accurately from chest radiographs.",
                    "chunk_id": f"{paper_id}_0",
                    "section": "abstract",
                }],
                "evidence_status": "SUPPORTED",
            },
            "main_results": {
                "paper_id": paper_id,
                "field": "main_results",
                "value": (
                    "Model A achieved 92.5% accuracy and F1 0.88 on Dataset X. "
                    "Model B achieved 95.1% accuracy on Dataset X."
                ),
                "evidence_text": (
                    "| Model | Accuracy | F1 |\n"
                    "| Model A | 92.5% | 0.88 |\n"
                    "| Model B | 95.1% | 0.91 |"
                ),
                "page_number": 5,
                "chunk_id": f"{paper_id}_5",
                "citation_valid": True,
                "evidence": [
                    {
                        "paper_id": paper_id,
                        "page_number": 5,
                        "supporting_text": "| Model | Accuracy | F1 |\n| Model A | 92.5% | 0.88 |",
                        "chunk_id": f"{paper_id}_5",
                        "section": "results",
                    },
                    {
                        "paper_id": paper_id,
                        "page_number": 6,
                        "supporting_text": "| Model B | 95.1% | 0.91 |",
                        "chunk_id": f"{paper_id}_6",
                        "section": "results",
                    },
                ],
                "evidence_status": "SUPPORTED",
            },
            "limitations": {
                "paper_id": paper_id,
                "field": "limitations",
                "value": "Limited dataset diversity across external hospitals.",
                "evidence_text": "limited dataset diversity across external hospitals.",
                "page_number": 8,
                "chunk_id": f"{paper_id}_8",
                "citation_valid": True,
                "evidence_status": "SUPPORTED",
            },
            "future_work": {
                "paper_id": paper_id,
                "field": "future_work",
                "value": "Evaluate generalization on multi-center cohorts.",
                "evidence_text": "evaluate generalization on multi-center cohorts.",
                "page_number": 8,
                "chunk_id": f"{paper_id}_8",
                "citation_valid": True,
                "evidence_status": "SUPPORTED",
            },
        }
        analysis.update(field_overrides)
        return {"paper_id": paper_id, "title": f"Paper {paper_id}", "analysis": analysis}

    @patch("app.agents.evidence_verification_agent.search_chunks", return_value=[])
    @patch("app.agents.evidence_verification_agent.get_paper_chunks", return_value=[])
    @patch("app.agents.evidence_verification_agent.generate_structured_answer")
    def test_1_2_3_4_supported_partial_unsupported_and_not_found(
        self, generate, _chunks, _search
    ):
        paper = self._paper_payload(101)
        paper["analysis"]["dataset"] = {
            "paper_id": 101,
            "field": "dataset",
            "value": "Used 5000 training images.",
            "evidence_text": None,
            "page_number": None,
            "chunk_id": None,
            "citation_valid": True,
            "evidence_status": "NOT_FOUND",
        }
        generate.return_value = SemanticVerificationOutput(decisions=[
            SemanticDecision(
                claim_id="CLM_001", status="fully_supported", granular_status="SUPPORTED",
                explanation="Matches abstract objective."
            ),
            SemanticDecision(
                claim_id="CLM_003", status="partially_supported",
                granular_status="PARTIALLY_SUPPORTED",
                explanation="Only partial result metrics checked."
            ),
            SemanticDecision(
                claim_id="CLM_004", status="unsupported", granular_status="UNSUPPORTED",
                issue_type="reversed_meaning",
                explanation="Meaning contradicts the cited table."
            ),
            SemanticDecision(
                claim_id="CLM_005", status="fully_supported", granular_status="SUPPORTED"
            ),
            SemanticDecision(
                claim_id="CLM_006", status="fully_supported", granular_status="SUPPORTED"
            ),
        ])
        res = verify_evidence([paper], verify_agent3=False, verify_agent4=False)
        by_sec = [c for c in res["claim_results"] if c["source_section"] == "dataset"]
        self.assertEqual(len(by_sec), 1)
        self.assertEqual(by_sec[0]["verification_status"], "NOT_FOUND")
        self.assertIn("SUPPORTED", [c["verification_status"] for c in res["claim_results"]])
        self.assertIn("PARTIALLY_SUPPORTED", [c["verification_status"] for c in res["claim_results"]])
        self.assertIn("UNSUPPORTED", [c["verification_status"] for c in res["claim_results"]])

    @patch("app.agents.evidence_verification_agent.get_paper_chunks")
    def test_5_6_wrong_paper_citation_and_wrong_page_against_chromadb(self, mock_chunks):
        mock_chunks.side_effect = lambda pid: (
            [
                {
                    "chunk_id": "101_0",
                    "paper_id": 101,
                    "page_number": 1,
                    "text": "detect thoracic diseases accurately from chest radiographs.",
                },
                {
                    "chunk_id": "101_5",
                    "paper_id": 101,
                    "page_number": 2,
                    "text": "| Model | Accuracy | F1 |\n| Model A | 92.5% | 0.88 |",
                },
            ]
            if pid == 101
            else []
        )
        p101 = self._paper_payload(101)
        # Registry claims page 5, but anchored ChromaDB chunk 101_5 is on page 2
        res_page = verify_evidence(
            [p101], verify_agent3=False, verify_agent4=False
        )
        main_claims = [
            c for c in res_page["claim_results"] if c["source_section"] == "main_results"
        ]
        self.assertTrue(all(
            c["verification_status"] == "INCORRECT_CITATION" for c in main_claims
        ))

        # Wrong paper attribution: claim is for Paper 102, cites Paper 101 evidence
        registry = {
            "P101_objective": reference(101, "objective", "Radiograph objective.", page=1, chunk="101_0")
        }
        wrong_paper_claim = claim(
            "Paper 102 targets radiograph classification.", [102],
            [{"evidence_key": "P101_objective", "paper_id": 101, "page_number": 1, "chunk_id": "101_0"}],
            expected="objective", claim_type="paper_fact"
        )
        det = validate_claim_deterministically(wrong_paper_claim, registry)
        self.assertEqual(det["verification_status"], "INCORRECT_CITATION")
        self.assertFalse(det["citation_check"]["paper_valid"])

    def test_7_8_9_numeric_percentage_and_wrong_model_attribution(self):
        registry = {
            "P101_main_results": {
                "paper_id": 101,
                "field": "main_results",
                "value": "Model A achieved 92.5% accuracy; Model B achieved 95.1% accuracy.",
                "evidence_text": (
                    "| Model | Accuracy |\n| Model A | 92.5% |\n| Model B | 95.1% |"
                ),
                "page_number": 5,
                "chunk_id": "101_5",
                "citation_valid": True,
                "evidence_items": [],
            },
            "P101_auroc": {
                "paper_id": 101,
                "field": "evaluation_metrics",
                "value": "AUROC score 0.951 on test set.",
                "evidence_text": "AUROC score 0.951 on test set.",
                "page_number": 5,
                "chunk_id": "101_6",
                "citation_valid": True,
                "evidence_items": [],
            },
        }
        # 7. Numerical mismatch (95.2% vs 92.5%/95.1%)
        bad_num = validate_claim_deterministically(claim(
            "Model A achieved 95.2% accuracy.", [101],
            [{"evidence_key": "P101_main_results", "paper_id": 101, "page_number": 5, "chunk_id": "101_5"}],
        ), registry)
        self.assertEqual(bad_num["verification_status"], "UNSUPPORTED")
        self.assertIn("numeric_mismatch", [i["type"] for i in bad_num["issues"]])

        # 8. Incorrect percentage sign (95.1% vs raw 0.951 AUROC)
        bad_pct = validate_claim_deterministically(claim(
            "The model achieved 95.1% accuracy.", [101],
            [{"evidence_key": "P101_auroc", "paper_id": 101, "page_number": 5, "chunk_id": "101_6"}],
            expected="evaluation_metrics"
        ), registry)
        self.assertEqual(bad_pct["verification_status"], "UNSUPPORTED")

        # 9. Wrong model attributed to metric (Model A given Model B's 95.1%)
        wrong_model = validate_claim_deterministically(claim(
            "Model A achieved 95.1% accuracy.", [101],
            [{"evidence_key": "P101_main_results", "paper_id": 101, "page_number": 5, "chunk_id": "101_5"}],
        ), registry)
        self.assertEqual(wrong_model["verification_status"], "UNSUPPORTED")
        self.assertIn(
            "model_attribution_mismatch", [i["type"] for i in wrong_model["issues"]]
        )

    @patch("app.agents.evidence_verification_agent.get_paper_chunks", return_value=[])
    @patch("app.agents.evidence_verification_agent.generate_structured_answer")
    def test_10_conflicting_evidence_status(self, generate, _chunks):
        paper = self._paper_payload(101)
        paper["analysis"]["main_results"] = {
            "paper_id": 101,
            "field": "main_results",
            "value": "Accuracy was 92.5% in test split.",
            "evidence_text": "Accuracy was 92.5% in test split.",
            "page_number": 5,
            "chunk_id": "101_5",
            "citation_valid": True,
            "evidence_status": "CONFLICTING_EVIDENCE",
            "conflicting_details": "Abstract reports 95.0% while Table 2 reports 92.5%.",
        }
        generate.return_value = SemanticVerificationOutput(decisions=[
            SemanticDecision(claim_id=f"CLM_00{i}", status="fully_supported")
            for i in (1, 3, 4)
        ])
        res = verify_evidence([paper], verify_agent3=False, verify_agent4=False)
        main_res = [c for c in res["claim_results"] if c["source_section"] == "main_results"]
        self.assertEqual(main_res[0]["verification_status"], "CONFLICTING")
        self.assertEqual(res["detailed_summary"]["conflicting"], 1)

    @patch("app.agents.evidence_verification_agent.get_paper_chunks", return_value=[])
    @patch("app.agents.evidence_verification_agent.generate_structured_answer")
    def test_11_12_overgeneralization_and_equivalent_wording(self, generate, _chunks):
        p1 = {
            "paper_id": 101,
            "analysis": {
                "main_results": {
                    "paper_id": 101,
                    "field": "main_results",
                    "value": "Proposed method performed better on Dataset A.",
                    "evidence_text": "Proposed model outperformed baseline on Dataset A.",
                    "page_number": 4,
                    "chunk_id": "101_4",
                    "citation_valid": True,
                },
                "objective": {
                    "paper_id": 101,
                    "field": "objective",
                    "value": "Automate radiographic triage in clinical workflows.",
                    "evidence_text": "automatic chest x-ray prioritization for radiologists.",
                    "page_number": 1,
                    "chunk_id": "101_0",
                    "citation_valid": True,
                },
            },
        }
        # Test deterministic overgeneralization ("all datasets")
        registry = {
            "P101_main_results": reference(
                101, "main_results", "The proposed model performed better on Dataset A.", page=4, chunk="101_4"
            )
        }
        overgen = validate_claim_deterministically(claim(
            "The proposed model performs better across all datasets.", [101],
            [{"evidence_key": "P101_main_results", "paper_id": 101, "page_number": 4, "chunk_id": "101_4"}],
        ), registry)
        self.assertEqual(overgen["verification_status"], "UNSUPPORTED")

        # Test semantic equivalent wording ("Automate radiographic triage" == "automatic chest x-ray prioritization")
        # and semantic overgeneralization on Dataset A claim
        generate.return_value = SemanticVerificationOutput(decisions=[
            SemanticDecision(
                claim_id="CLM_001", status="fully_supported", granular_status="SUPPORTED",
                explanation="Equivalent wording matches clinical prioritization objective."
            ),
            SemanticDecision(
                claim_id="CLM_002", status="fully_supported", granular_status="SUPPORTED",
                explanation="Scoped to Dataset A as stated."
            ),
        ])
        res = verify_evidence([p1], verify_agent3=False, verify_agent4=False)
        self.assertEqual(res["detailed_summary"]["supported"], 2)

    @patch("app.agents.evidence_verification_agent.get_paper_chunks")
    @patch("app.agents.evidence_verification_agent.generate_structured_answer")
    def test_13_18_19_multi_passage_dedup_and_wrong_paper_isolation(
        self, generate, mock_chunks
    ):
        mock_chunks.side_effect = lambda pid: (
            [
                {
                    "chunk_id": "101_0",
                    "paper_id": 101,
                    "page_number": 1,
                    "text": "detect thoracic diseases accurately from chest radiographs.",
                },
                {
                    "chunk_id": "101_5",
                    "paper_id": 101,
                    "page_number": 5,
                    "text": "| Model | Accuracy | F1 |\n| Model A | 92.5% | 0.88 |",
                },
                {
                    "chunk_id": "101_6",
                    "paper_id": 101,
                    "page_number": 6,
                    "text": "| Model B | 95.1% | 0.91 |",
                },
            ]
            if pid == 101
            else [
                {
                    "chunk_id": "102_1",
                    "paper_id": 102,
                    "page_number": 1,
                    "text": "Paper 102 unrelated oncology text with 99.9% accuracy.",
                }
            ]
        )
        p101 = self._paper_payload(101)
        generate.return_value = SemanticVerificationOutput(decisions=[
            SemanticDecision(claim_id=f"CLM_{i:03d}", status="fully_supported")
            for i in range(1, 6)
        ])
        res = verify_evidence([p101], verify_agent3=False, verify_agent4=False)
        # Ensure multi-passage main_results claim passes cleanly using page 5 + page 6
        main_claims = [c for c in res["claim_results"] if c["source_section"] == "main_results"]
        self.assertEqual(len(main_claims), 2)
        self.assertTrue(all(c["verification_status"] == "SUPPORTED" for c in main_claims))

        # Test _VectorEvidenceIndex deduplication & wrong-paper filtering
        from app.agents.evidence_verification_agent import (
            _VectorEvidenceIndex,
            build_verification_evidence_registry,
        )
        with patch(
            "app.agents.evidence_verification_agent.search_chunks",
            return_value=[
                {"chunk_id": "102_1", "paper_id": 102, "page_number": 1, "text": "99.9% accuracy."},
                {"chunk_id": "101_5", "paper_id": 101, "page_number": 5, "text": "| Model A | 92.5% | 0.88 |"},
                {"chunk_id": "101_5", "paper_id": 101, "page_number": 5, "text": "| Model A | 92.5% | 0.88 |"},
            ],
        ):
            idx = _VectorEvidenceIndex([p101], build_verification_evidence_registry([p101]))
            found = idx.search_for_paper("Model A accuracy 92.5%", paper_id=101, limit=5)
            found_pids = {c["paper_id"] for c in found}
            found_cids = [c["chunk_id"] for c in found]
            self.assertNotIn(102, found_pids)
            self.assertEqual(len(found_cids), len(set(found_cids)))

    @patch("app.agents.evidence_verification_agent.get_paper_chunks", return_value=[])
    @patch("app.agents.evidence_verification_agent.generate_structured_answer")
    def test_14_15_16_17_20_21_22_23_24_full_multi_agent_and_edge_cases(
        self, generate, _chunks
    ):
        p101 = self._paper_payload(101)
        p102 = self._paper_payload(102)
        # Missing page metadata & Not reported future_work on Paper 102
        p102["analysis"]["future_work"] = {
            "paper_id": 102,
            "field": "future_work",
            "value": "Not reported",
            "evidence_text": None,
            "page_number": None,
            "chunk_id": None,
            "citation_valid": False,
            "evidence_status": "NOT_FOUND",
        }
        p102["analysis"]["limitations"] = {
            "paper_id": 102,
            "field": "limitations",
            "value": "Single-hospital retrospective evaluation.",
            "evidence_text": "single-hospital retrospective evaluation.",
            "page_number": None,
            "chunk_id": "102_8",
            "citation_valid": True,
        }
        agent3 = {
            "paper_ids": [101, 102],
            "similarities": [{
                "statement": "Both studies focus on chest radiograph diagnosis.",
                "paper_ids": [101, 102],
                "evidence": [
                    {"evidence_key": "P101_objective", "paper_id": 101, "page_number": 1, "chunk_id": "101_0"},
                    {"evidence_key": "P102_objective", "paper_id": 102, "page_number": 1, "chunk_id": "102_0"},
                ],
            }],
        }
        agent4 = {
            "candidate_gaps": [{
                "description": "External multi-center generalization remains limited across both studies.",
                "supporting_paper_ids": [101, 102],
                "evidence": [
                    {"evidence_key": "P101_limitations", "paper_id": 101, "page_number": 8, "chunk_id": "101_8"},
                    {"evidence_key": "P102_limitations", "paper_id": 102, "page_number": None, "chunk_id": "102_8"},
                ],
            }],
            "future_direction_signals": [{
                "direction": "Validate models on prospective multi-center cohorts.",
                "supporting_paper_ids": [101],
                "evidence": [
                    {"evidence_key": "P101_future_work", "paper_id": 101, "page_number": 8, "chunk_id": "101_8"},
                ],
            }],
            "report": {
                "title": "Synthesis",
                "major_findings": (
                    "Model A achieved 92.5% accuracy in Paper 101. [Paper 101, p.5, 101_5] "
                    "Paper 101 also reported 99.9% accuracy without source support. [Paper 101, p.5, 101_5]"
                ),
            },
        }
        generate.return_value = SemanticVerificationOutput(decisions=[
            SemanticDecision(claim_id=f"CLM_{i:03d}", status="fully_supported")
            for i in range(1, 20)
        ])
        res = verify_evidence(
            [p101, p102], agent3_output=agent3, agent4_output=agent4,
            verify_agent2=True, verify_agent3=True, verify_agent4=True, verify_report=True
        )
        statuses = Counter_map = {}
        for item in res["claim_results"]:
            statuses[item["verification_status"]] = statuses.get(item["verification_status"], 0) + 1
        # Not reported -> NOT_APPLICABLE
        self.assertGreaterEqual(statuses.get("NOT_APPLICABLE", 0), 1)
        # Sentence-split report caught fabricated 99.9% while passing 92.5%
        report_claims = [c for c in res["claim_results"] if c["source_section"] == "major_findings"]
        self.assertEqual(len(report_claims), 2)
        self.assertEqual(report_claims[0]["verification_status"], "SUPPORTED")
        self.assertEqual(report_claims[1]["verification_status"], "UNSUPPORTED")
        # Summary & detailed_summary consistency
        ds = res["detailed_summary"]
        self.assertEqual(ds["total_claims_checked"], len(res["claim_results"]))
        self.assertEqual(
            ds["supported"] + ds["partially_supported"] + ds["unsupported"]
            + ds["not_found"] + ds["conflicting"] + ds["incorrect_citation"]
            + ds["not_applicable"],
            ds["total_claims_checked"],
        )
        # Empty Agent 3 & Agent 4 outputs safely produce 0 downstream claims
        empty_res = verify_evidence([p101], agent3_output={}, agent4_output={})
        self.assertEqual(empty_res["agent_summary"]["agent3"]["total"], 0)
        self.assertEqual(empty_res["agent_summary"]["agent4"]["total"], 0)

    def test_25_unified_workflow_orchestrator_integration_with_real_agent5(self):
        from app.database.models import (
            Paper as DBPaper,
            PaperAnalysis as DBPaperAnalysis,
            WorkflowPaper as DBWorkflowPaper,
        )
        from app.orchestration.research_workflow import (
            _run_downstream_agents,
            create_workflow_record,
        )

        engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
        )
        Base.metadata.create_all(bind=engine)
        Session = sessionmaker(bind=engine)

        with Session() as db:
            p1 = DBPaper(id=201, title="Study 201", year=2023)
            p2 = DBPaper(id=202, title="Study 202", year=2024)
            db.add_all([p1, p2])
            for pid in (201, 202):
                db.add(DBPaperAnalysis(
                    paper_id=pid,
                    objective=reference(pid, "objective", "Diagnose pneumonia accurately.", page=1),
                    methodology=reference(pid, "methodology", "Contrastive learning was used.", page=2),
                    dataset=reference(pid, "dataset", "ChestX-ray14 dataset used.", page=3),
                    model=reference(pid, "model", "DenseNet-121 backbone.", page=3),
                    evaluation_metrics=reference(pid, "evaluation_metrics", "AUROC metric evaluated.", page=4),
                    main_results=reference(pid, "main_results", "Achieved 0.89 AUROC on test set.", page=5),
                    limitations=reference(pid, "limitations", "Single center study limitation.", page=6),
                    future_work=reference(pid, "future_work", "Validate externally.", page=6),
                ))
            wf = create_workflow_record(db, research_topic="Chest X-ray AI")
            for pid in (201, 202):
                db.add(DBWorkflowPaper(
                    workflow_id=wf.workflow_id,
                    paper_id=pid,
                    selection_status="SELECTED",
                    pdf_status="EXTRACTED",
                    indexing_status="INDEXED",
                    analysis_status="ANALYZED",
                ))
            db.commit()

            with (
                patch("app.orchestration.research_workflow.compare_papers", return_value={
                    "paper_ids": [201, 202],
                    "similarities": [{
                        "statement": "Contrastive learning was used.",
                        "paper_ids": [201, 202],
                        "evidence": [
                            {"evidence_key": "P201_methodology", **reference(201, "methodology", "Contrastive learning was used.", page=2)},
                            {"evidence_key": "P202_methodology", **reference(202, "methodology", "Contrastive learning was used.", page=2)},
                        ],
                    }],
                }),
                patch("app.orchestration.research_workflow.analyze_research_gaps", return_value={
                    "paper_ids": [201, 202],
                    "candidate_gaps": [],
                    "report": {},
                }),
                patch("app.agents.evidence_verification_agent.get_paper_chunks", return_value=[]),
                patch("app.agents.evidence_verification_agent.generate_structured_answer", return_value=SemanticVerificationOutput(
                    decisions=[SemanticDecision(claim_id=f"CLM_{i:03d}", status="fully_supported") for i in range(1, 20)]
                )),
            ):
                _run_downstream_agents(db, wf)
                db.refresh(wf)
                self.assertIsNotNone(wf.verification_output)
                self.assertIn("detailed_summary", wf.verification_output)
                self.assertEqual(wf.verification_output["summary"]["unsupported"], 0)


if __name__ == "__main__":
    unittest.main()
