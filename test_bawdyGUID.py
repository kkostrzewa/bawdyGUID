from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.error import URLError

import bawdyGUID


class StubScorer:
    def score_sentences(self, sentences, progress=None):
        return [1.0] * len(sentences)


def make_entry(word, guid_word, bad, roles):
    return {
        "word": word,
        "guid_words": (guid_word,),
        "bad": bad,
        "roles": set(roles),
    }


class GuidTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.english_parser = bawdyGUID.load_english_parser()

    def test_guidify_accepts_only_hex_words(self):
        self.assertIn("face", bawdyGUID.guidify("face"))

    def test_guidify_applies_word_substitutions_only_to_exact_words(self):
        self.assertIn("4", bawdyGUID.guidify("for"))
        self.assertIn("4", bawdyGUID.guidify("four"))
        self.assertIn("2", bawdyGUID.guidify("to"))
        self.assertIn("8", bawdyGUID.guidify("ate"))
        self.assertNotIn("be4e", bawdyGUID.guidify("before"))
        self.assertNotIn("fa2", bawdyGUID.guidify("fato"))
        self.assertNotIn("f8", bawdyGUID.guidify("fate"))
        self.assertNotIn("10", bawdyGUID.guidify("ten"))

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

    @patch("bawdyGUID.urlopen")
    def test_grammar_check_normalizes_sentence_and_only_rejects_grammar(
        self, urlopen
    ):
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = (
            b'{"matches":[{"rule":{"issueType":"misspelling"}}]}'
        )
        urlopen.return_value = response

        sentence = bawdyGUID.sentence_for_check("i enjoy cats")
        self.assertFalse(bawdyGUID.has_grammar_errors(sentence))

        request = urlopen.call_args.args[0]
        self.assertIn(b"text=I+enjoy+cats.", request.data)

    def test_complete_clause_requires_subject_and_finite_verb(self):
        class StubParser:
            def __call__(self, sentence):
                if sentence == "A complete sentence.":
                    root = SimpleNamespace(
                        dep_="ROOT",
                        pos_="VERB",
                        morph={"VerbForm": ["Fin"]},
                    )
                    root.head = root
                    return [
                        SimpleNamespace(
                            dep_="nsubj",
                            pos_="NOUN",
                            morph={},
                            head=root,
                        ),
                        root,
                    ]
                root = SimpleNamespace(
                    dep_="ROOT", pos_="ADJ", morph={}, head=None
                )
                root.head = root
                return [
                    root,
                    SimpleNamespace(
                        dep_="amod",
                        pos_="VERB",
                        morph={"VerbForm": ["Part"]},
                        head=root,
                    ),
                ]

        parser = StubParser()
        self.assertTrue(
            bawdyGUID.has_complete_clause("A complete sentence.", parser)
        )
        self.assertFalse(
            bawdyGUID.has_complete_clause("A fragment.", parser)
        )

    def test_parser_rejects_reported_word_fragment(self):
        sentence = bawdyGUID.sentence_for_check(
            "fore afoot lacteal dogged caliological"
        )
        self.assertFalse(
            bawdyGUID.has_complete_clause(sentence, self.english_parser)
        )

    def test_build_guidified_words_filters_rare_words_and_classifies_roles(
        self
    ):
        frequencies = {
            "ass": 4.0,
            "dead": 4.0,
            "eat": 4.0,
            "i": 4.0,
            "it": 4.0,
            "flagellatae": 1.0,
            "sebic": 1.0,
        }
        with patch(
            "bawdyGUID.zipf_frequency",
            side_effect=lambda word, _language: frequencies[word],
        ):
            entries = bawdyGUID.build_guidified_words(
                set(frequencies), {"ass"}, self.english_parser
            )

        entries_by_word = {entry["word"]: entry for entry in entries}
        self.assertNotIn("flagellatae", entries_by_word)
        self.assertNotIn("sebic", entries_by_word)
        self.assertTrue(entries_by_word["ass"]["bad"])
        self.assertIn("subject_pronoun", entries_by_word["i"]["roles"])
        self.assertIn("verb", entries_by_word["eat"]["roles"])

    @patch("bawdyGUID.urlopen", side_effect=URLError("connection refused"))
    def test_missing_local_server_has_actionable_error(self, _urlopen):
        with self.assertRaisesRegex(RuntimeError, "HTTPServer --port 8081"):
            bawdyGUID.has_grammar_errors(
                bawdyGUID.sentence_for_check("i enjoy cats")
            )

    @patch(
        "bawdyGUID.has_grammar_errors",
        side_effect=RuntimeError("LanguageTool unavailable"),
    )
    def test_server_preflight_exits_with_actionable_error(self, _checker):
        with self.assertRaisesRegex(
            SystemExit, "LanguageTool unavailable"
        ):
            bawdyGUID.check_language_tool_server()

    @patch("bawdyGUID.check_language_tool_server")
    @patch(
        "bawdyGUID.parse_args",
        return_value=SimpleNamespace(
            outfile=Path("results.txt"),
            seen_file=None,
            limit=1,
            beam_width=1,
            max_language_model_loss=float("nan"),
        ),
    )
    def test_main_rejects_non_finite_language_model_loss(
        self, _parse_args, check_language_tool_server
    ):
        with self.assertRaisesRegex(
            SystemExit, "positive finite number"
        ):
            bawdyGUID.main()
        check_language_tool_server.assert_not_called()

    @patch("bawdyGUID.has_complete_clause", return_value=True)
    @patch("bawdyGUID.has_grammar_errors")
    def test_generator_skips_grammatically_incorrect_candidates(
        self, has_grammar_errors, _has_complete_clause
    ):
        has_grammar_errors.side_effect = lambda sentence: sentence.startswith(
            "Shit alpha"
        )
        entries = [
            make_entry("shit", "b" * 12, True, {"subject_pronoun"}),
            make_entry("alpha", "a" * 10, False, {"verb"}),
            make_entry("beta", "c" * 10, False, {"verb"}),
            make_entry("gamma", "d" * 10, False, {"object_noun"}),
        ]
        progress_updates = []

        candidates = bawdyGUID.generate_candidates(
            entries,
            limit=1,
            beam_width=16,
            seed=1,
            english_parser=object(),
            language_model_scorer=StubScorer(),
            max_language_model_loss=6.5,
            progress=lambda: progress_updates.append(None),
        )

        self.assertEqual(1, len(candidates))
        self.assertTrue(candidates[0]["words"].startswith("shit beta"))
        self.assertGreater(len(progress_updates), 0)

    def test_generator_skips_seen_guids(self):
        entries = [
            make_entry("shit", "b" * 12, True, {"subject_pronoun"}),
            make_entry("alpha", "a" * 10, False, {"verb"}),
            make_entry("beta", "c" * 10, False, {"verb"}),
            make_entry("gamma", "d" * 10, False, {"object_noun"}),
        ]
        seen_candidate = bawdyGUID.format_candidate([
            {"word": "shit", "gword": "b" * 12, "word_bad": True},
            {"word": "beta", "gword": "c" * 10, "word_bad": False},
            {"word": "gamma", "gword": "d" * 10, "word_bad": False},
        ])

        with (
            patch("bawdyGUID.has_complete_clause", return_value=True),
            patch("bawdyGUID.has_grammar_errors", return_value=False),
        ):
            candidates = bawdyGUID.generate_candidates(
                entries,
                limit=1,
                beam_width=16,
                seed=1,
                english_parser=object(),
                language_model_scorer=StubScorer(),
                max_language_model_loss=6.5,
                seen_guids={seen_candidate["GUID"]},
            )

        self.assertNotIn(
            seen_candidate["GUID"],
            {candidate["GUID"] for candidate in candidates},
        )
        self.assertEqual(1, len(candidates))

    def test_read_seen_guids_normalizes_and_ignores_blank_lines(self):
        guid = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        candidate = {"GUID": guid, "words": "an example sentence"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "seen.txt"
            path.write_text(
                f"\n{guid.upper()}\n{candidate!r}\n\n", encoding="utf-8"
            )

            self.assertEqual({guid}, bawdyGUID.read_seen_guids(path))

    def test_read_seen_guids_rejects_malformed_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "seen.txt"
            path.write_text("not-a-guid\n", encoding="utf-8")

            with self.assertRaisesRegex(SystemExit, "Invalid GUID"):
                bawdyGUID.read_seen_guids(path)

    def test_write_seen_guids_preserves_existing_entries(self):
        existing_guid = "11111111-1111-1111-1111-111111111111"
        new_guid = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        new_candidate = {
            "GUID": new_guid,
            "words": "an example sentence",
            "wordCount": 3,
            "zfill": False,
            "dashAligned": False,
            "hasBadWords": True,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "seen.txt"
            path.write_text(existing_guid, encoding="utf-8")

            seen_guids = bawdyGUID.read_seen_guids(path)
            bawdyGUID.write_seen_guids(
                path,
                seen_guids,
                [{"GUID": existing_guid}, new_candidate],
            )

            self.assertEqual(
                [existing_guid, str(new_candidate)],
                path.read_text(encoding="utf-8").splitlines(),
            )

    @patch("bawdyGUID.has_complete_clause", return_value=True)
    @patch("bawdyGUID.has_grammar_errors", return_value=False)
    def test_generator_ranks_candidates_by_language_model_score(
        self, _has_grammar_errors, _has_complete_clause
    ):
        class StubScorer:
            def score_sentences(self, sentences, _progress=None):
                return [
                    6.4 if sentence.startswith("Shit alpha") else 6.1
                    for sentence in sentences
                ]

        entries = [
            make_entry("shit", "b" * 12, True, {"subject_pronoun"}),
            make_entry("alpha", "a" * 10, False, {"verb"}),
            make_entry("beta", "c" * 10, False, {"verb"}),
            make_entry("gamma", "d" * 10, False, {"object_noun"}),
        ]
        candidates = bawdyGUID.generate_candidates(
            entries,
            limit=1,
            beam_width=16,
            seed=1,
            english_parser=object(),
            language_model_scorer=StubScorer(),
            max_language_model_loss=6.5,
        )

        self.assertEqual(1, len(candidates))
        self.assertTrue(candidates[0]["words"].startswith("shit beta"))

    @patch("bawdyGUID.has_complete_clause", return_value=True)
    @patch("bawdyGUID.has_grammar_errors", return_value=False)
    def test_generator_discards_candidates_above_language_model_loss(
        self, _has_grammar_errors, _has_complete_clause
    ):
        class StubScorer:
            def score_sentences(self, sentences, _progress=None):
                return [
                    7.0 if sentence.startswith("Shit alpha") else 6.1
                    for sentence in sentences
                ]

        entries = [
            make_entry("shit", "b" * 12, True, {"subject_pronoun"}),
            make_entry("alpha", "a" * 10, False, {"verb"}),
            make_entry("beta", "c" * 10, False, {"verb"}),
            make_entry("gamma", "d" * 10, False, {"object_noun"}),
        ]
        candidates = bawdyGUID.generate_candidates(
            entries,
            limit=10,
            beam_width=16,
            seed=1,
            english_parser=object(),
            language_model_scorer=StubScorer(),
            max_language_model_loss=6.5,
        )

        self.assertEqual(1, len(candidates))
        self.assertTrue(candidates[0]["words"].startswith("shit beta"))


if __name__ == "__main__":
    unittest.main()
