import os
import unittest

from fact_check import _evidence_blob, _normalize_verdict, _parse_claims, _require_api_key, read_key


class FactCheckHelpersTest(unittest.TestCase):
    def test_normalize_verdict(self):
        self.assertEqual(_normalize_verdict("verified"), "Verified")
        self.assertEqual(_normalize_verdict("SUPPORTED"), "Verified")
        self.assertEqual(_normalize_verdict("false"), "False")
        self.assertEqual(_normalize_verdict("incorrect"), "False")
        self.assertEqual(_normalize_verdict("debunked"), "False")
        self.assertEqual(_normalize_verdict("not-a-verdict"), "Inaccurate")
        self.assertEqual(_normalize_verdict(""), "Inaccurate")
        self.assertEqual(_normalize_verdict(None), "Inaccurate")

    def test_parse_claims_json(self):
        raw = '["A", "B"]'
        self.assertEqual(_parse_claims(raw), ["A", "B"])

    def test_parse_claims_fallback_lines(self):
        raw = "1. Earth orbits the Sun\n- Water boils at 100C"
        self.assertEqual(_parse_claims(raw), ["Earth orbits the Sun", "Water boils at 100C"])

    def test_parse_claims_fallback_with_bullets_and_empty_lines(self):
        raw = "\n• The moon affects tides\n\n  -  Humans breathe oxygen  \n   \n"
        self.assertEqual(_parse_claims(raw), ["The moon affects tides", "Humans breathe oxygen"])

    def test_evidence_blob(self):
        blob = _evidence_blob(
            [{"title": "NASA", "snippet": "Earth orbits Sun", "url": "https://nasa.gov"}]
        )
        self.assertIn("NASA", blob)
        self.assertIn("Earth orbits Sun", blob)
        self.assertIn("https://nasa.gov", blob)

    def test_read_key(self):
        os.environ["TEST_KEY"] = "abc123"
        try:
            self.assertEqual(read_key("", "TEST_KEY"), "abc123")
            self.assertEqual(read_key("explicit", "TEST_KEY"), "explicit")
        finally:
            os.environ.pop("TEST_KEY", None)

    def test_require_api_key(self):
        self.assertEqual(_require_api_key("provided", "LLM"), "provided")
        with self.assertRaises(ValueError):
            _require_api_key("", "LLM")


if __name__ == "__main__":
    unittest.main()
