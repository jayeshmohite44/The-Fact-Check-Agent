import unittest

from fact_check import _evidence_blob, _normalize_verdict, _parse_claims


class FactCheckHelpersTest(unittest.TestCase):
    def test_normalize_verdict(self):
        self.assertEqual(_normalize_verdict("verified"), "Verified")
        self.assertEqual(_normalize_verdict("false"), "False")
        self.assertEqual(_normalize_verdict("unknown"), "Inaccurate")

    def test_parse_claims_json(self):
        raw = '["A", "B"]'
        self.assertEqual(_parse_claims(raw), ["A", "B"])

    def test_parse_claims_fallback_lines(self):
        raw = "1. Earth orbits the Sun\n- Water boils at 100C"
        self.assertEqual(_parse_claims(raw), ["Earth orbits the Sun", "Water boils at 100C"])

    def test_evidence_blob(self):
        blob = _evidence_blob(
            [{"title": "NASA", "snippet": "Earth orbits Sun", "url": "https://nasa.gov"}]
        )
        self.assertIn("NASA", blob)
        self.assertIn("https://nasa.gov", blob)


if __name__ == "__main__":
    unittest.main()
