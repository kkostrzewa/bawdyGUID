import unittest

import bawdyGUID


class GuidTests(unittest.TestCase):
    def test_guidify_accepts_only_hex_words(self):
        self.assertIn("face", bawdyGUID.guidify("face"))

    def test_format_candidate_requires_guid_length(self):
        words = [
            {"word": "bad", "gword": "baba", "word_bad": True},
            {"word": "face", "gword": "face", "word_bad": False},
        ]
        candidate = bawdyGUID.format_candidate(words)
        self.assertIsNotNone(candidate)
        self.assertEqual(2, candidate["wordCount"])

    def test_format_candidate_rejects_overlong_guid(self):
        words = [{"word": "face", "gword": "f" * 33, "word_bad": False}]
        self.assertIsNone(bawdyGUID.format_candidate(words))


if __name__ == "__main__":
    unittest.main()
