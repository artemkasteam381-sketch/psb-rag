"""Количество проверок согласуется с конкретным кандидатом D."""

import unittest
from test_verification import Stub, fixture, positive_review, verify
from semantic import REVIEW_SCHEMA


class ReviewerSchemaTests(unittest.TestCase):
    def test_schema_changes_per_draft_and_general_review_is_still_required(self):
        for case in ("insufficient", "rent", "partial", "ambiguous"):
            d = fixture(case)
            count = len(d["draft"]["claims"])
            client = Stub(positive_review(d["draft"]))
            res = verify(d, judge=client)
            self.assertEqual(res["state"], "passed")
            schema = client.calls[0][1]
            rows = schema["properties"]["claim_checks"]
            self.assertEqual((rows["minItems"], rows["maxItems"]), (count, count))
            self.assertEqual(set(schema["required"]), {"coverage", "status", "claim_checks"})
            if not count:
                self.assertEqual(rows["const"], [])
            else:
                self.assertEqual(rows["items"]["properties"]["index"]["maximum"], count)
                self.assertNotIn("const", rows)
        self.assertEqual(REVIEW_SCHEMA["properties"]["claim_checks"]["maxItems"], 12)

    def test_no_silent_trimming_of_bad_review(self):
        d=fixture("insufficient")
        review=positive_review(d["draft"])
        review["claim_checks"]=[dict(index=1,reason="Лишняя запись",verdict="unsupported",evidence=[])]
        result=verify(d,judge=Stub(review))
        self.assertEqual(result["state"], "checker_error")
        self.assertIn("Ожидалось 0, получено 1",result["issues"][0])

    def test_false_refusal_still_blocked(self):
        d=fixture("false-refusal")
        review=positive_review(d["draft"])
        review["status"]["verdict"]="fail"
        result=verify(d,judge=Stub(review))
        self.assertEqual(result["state"], "validation_failed")
