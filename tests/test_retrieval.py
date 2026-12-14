import unittest
import subprocess
import sys

from rag.retrieval import Hit, Retriever, is_single_typo
from scripts.evaluate import bootstrap, evaluate, evaluate_out_of_scope, load_data, mean, score_query


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.documents = [
            {"id": "secrets", "text": "Store application credentials in the approved secret manager."},
            {"id": "incident", "text": "Report a security incident to the response team."},
            {"id": "auth", "text": "Use multifactor authentication for administrators."},
        ]

    def test_baseline_requires_matching_terms(self):
        retriever = Retriever(self.documents)
        self.assertEqual([], retriever.search("unmatched"))
        self.assertEqual("secrets", retriever.search("credentials")[0].document_id)

    def test_enhanced_maps_domain_terminology(self):
        retriever = Retriever(self.documents, "enhanced")
        self.assertEqual("auth", retriever.search("2FA")[0].document_id)
        self.assertEqual("incident", retriever.search("breach")[0].document_id)

    def test_enhanced_corrects_unambiguous_typo_then_expands(self):
        retriever = Retriever(self.documents, "enhanced")
        self.assertEqual("secrets", retriever.search("passwrods")[0].document_id)

    def test_typo_correction_allows_one_edit_or_transposition(self):
        for word, candidate in (("invioce", "invoice"), ("invoce", "invoice"),
                                ("invoicex", "invoice"), ("invoise", "invoice")):
            self.assertTrue(is_single_typo(word, candidate))
        for word, candidate in (("invoice", "invoice"), ("planet", "plan"),
                                ("mount", "month"), ("closest", "close")):
            self.assertFalse(is_single_typo(word, candidate))

    def test_no_match_does_not_invent_results(self):
        for mode in ("baseline", "enhanced"):
            retriever = Retriever(self.documents, mode)
            self.assertEqual([], retriever.search(""))
            self.assertEqual([], retriever.search("xyzzy"))

    def test_common_words_do_not_produce_matches(self):
        documents, _ = load_data()
        for mode in ("baseline", "enhanced"):
            retriever = Retriever(documents, mode)
            self.assertEqual([], retriever.search("what is the capital of France?"))
            self.assertEqual([], retriever.search("what is the"))

    def test_cli_reports_no_match(self):
        result = subprocess.run(
            [sys.executable, "-m", "rag", "what is the capital of France?"],
            check=True, text=True, capture_output=True,
        )
        self.assertEqual("No matching passages found in the knowledge base.\n", result.stdout)

    def test_results_are_bounded_and_ties_are_stable(self):
        retriever = Retriever([
            {"id": "b", "text": "shared"},
            {"id": "a", "text": "shared"},
        ])
        self.assertEqual(["a"], [hit.document_id for hit in retriever.search("shared", 1)])
        self.assertEqual(["a", "b"], [hit.document_id for hit in retriever.search("shared", 5)])

    def test_rejects_bad_configuration(self):
        with self.assertRaises(ValueError):
            Retriever([], "baseline")
        with self.assertRaises(ValueError):
            Retriever(self.documents, "unknown")
        with self.assertRaises(ValueError):
            Retriever([self.documents[0], self.documents[0]])
        with self.assertRaises(ValueError):
            Retriever(self.documents).search("credentials", 0)


class EvaluationTests(unittest.TestCase):
    def test_metrics_use_all_relevant_documents_and_do_not_pad(self):
        hits = [Hit("a", 1, ""), Hit("x", 0.5, "")]
        self.assertEqual({"hit@1": 1.0, "recall@3": 0.5}, score_query(["a", "b"], hits))
        self.assertEqual({"hit@1": 0.0, "recall@3": 0.0}, score_query(["a"], []))

    def test_paired_bootstrap_is_reproducible(self):
        rows = [
            {"relevant": ["a"], "baseline": {"hit@1": 0}, "enhanced": {"hit@1": 1}},
            {"relevant": ["a"], "baseline": {"hit@1": 1}, "enhanced": {"hit@1": 1}},
            {"relevant": ["b"], "baseline": {"hit@1": 0}, "enhanced": {"hit@1": 1}},
        ]
        first = bootstrap(rows, "hit@1", samples=100, seed=2)
        self.assertEqual(first, bootstrap(rows, "hit@1", samples=100, seed=2))
        self.assertEqual(2, first["clusters"])
        self.assertIsNone(first["relative"])

    def test_labeled_benchmark_is_reproducible(self):
        documents, queries = load_data()
        self.assertEqual(36, len(queries))
        first = evaluate(documents, queries)
        second = evaluate(documents, queries)
        for mode in ("baseline", "enhanced"):
            for metric in ("hit@1", "recall@3"):
                self.assertEqual(mean(first, mode, metric), mean(second, mode, metric))
        self.assertEqual("authentication", first[0]["enhanced"]["retrieved"][0])

    def test_out_of_scope_evaluation_counts_matches(self):
        documents = [{"id": "invoice", "text": "Invoice history and tax details."}]
        rows = evaluate_out_of_scope(documents, [
            {"id": "none", "query": "What is the capital of France?"},
            {"id": "overlap", "query": "invoice"},
        ])
        for mode in ("baseline", "enhanced"):
            self.assertEqual([], rows[0][mode])
            self.assertEqual(["invoice"], rows[1][mode])


if __name__ == "__main__":
    unittest.main()
