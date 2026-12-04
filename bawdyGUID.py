#!/usr/bin/env python3

import argparse
import ast
import json
import math
from functools import lru_cache
from pathlib import Path
import random
import re
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from alive_progress import alive_bar
import spacy
import torch
import torch.nn.functional as functional
from transformers import AutoModelForCausalLM, AutoTokenizer
from wordfreq import zipf_frequency

try:
    from english_words import english_words_lower_alpha_set
except ImportError:
    from english_words import get_english_words_set
    english_words_lower_alpha_set = get_english_words_set(
        ("gcide", "web2"), alpha=True, lower=True
    )


GUID_LENGTH = 32
BAD_WORDS_URL = "https://www.cs.cmu.edu/~biglou/resources/bad-words.txt"
LANGUAGE_TOOL_URL = "http://localhost:8081/v2/check"
LANGUAGE_MODEL_ID = "distilgpt2"
LANGUAGE_MODEL_BATCH_SIZE = 16
DEFAULT_MAX_LANGUAGE_MODEL_LOSS = 6.5
MIN_COMMON_WORD_ZIPF = 3.5
SUBJECT_DEPENDENCIES = {"nsubj", "nsubjpass", "csubj", "csubjpass"}
SUBJECT_PRONOUNS = {"he", "i", "it", "she", "they", "we", "you"}
OBJECT_PRONOUNS = {"her", "him", "it", "me", "them", "us", "you"}
SENTENCE_TEMPLATES = (
    ("subject_pronoun", "verb", "object_pronoun"),
    ("subject_pronoun", "verb", "object_noun"),
    ("subject_noun", "verb", "object_noun"),
    ("subject_pronoun", "verb", "object_pronoun", "adverb"),
    ("subject_pronoun", "verb", "object_noun", "adverb"),
    ("subject_noun", "verb", "object_noun", "adverb"),
    ("subject_pronoun", "verb", "determiner", "object_noun"),
    ("subject_pronoun", "verb", "determiner", "adjective", "object_noun"),
    ("subject_noun", "verb", "determiner", "object_noun"),
    (
        "determiner", "adjective", "subject_noun", "verb",
        "determiner", "object_noun",
    ),
    ("subject_pronoun", "linking_verb", "adjective"),
    ("subject_pronoun", "linking_verb", "adjective", "adverb"),
)

# 1337 subs, from https://nedbatchelder.com/text/hexwords.html
WORD_SUBSTITUTIONS = [
    ("for", "4"),
    ("four", "4"),
    ("to", "2"),
    ("ate", "8"),
]
LETTER_SUBSTITUTIONS = [
    ("g", "6"),
    ("l", "1"),
    ("i", "1"),
    ("o", "0"),
    ("s", "5"),
    ("t", "7"),
]

HEX_CHARS_RE = re.compile(r"^[0-9a-f]+$")
GUID_RE = re.compile(
    r"^([0-9a-f]{0,8})([0-9a-f]{0,4})([0-9a-f]{0,4})"
    r"([0-9a-f]{0,4})([0-9a-f]{0,12})$"
)
CANONICAL_GUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
    r"[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)


# return a set of all GUID compliant ([0-9a-f]) 1337 words for argument *word*
@lru_cache(maxsize=None)
def guidify(word):
    guid_words = set()
    applicable_substitutions = [
        (source, replacement, True)
        for source, replacement in WORD_SUBSTITUTIONS
        if source == word
    ]
    applicable_substitutions.extend(
        (source, replacement, False)
        for source, replacement in LETTER_SUBSTITUTIONS
        if source in word
    )

    for substitution_mask in range(2 ** len(applicable_substitutions)):
        substituted_word = word

        for index, (source, replacement, whole_word) in enumerate(
            applicable_substitutions
        ):
            if (2**index) & substitution_mask:
                if whole_word:
                    substituted_word = replacement
                else:
                    substituted_word = substituted_word.replace(
                        source, replacement
                    )

        # if we are 0-9a-f, then accept
        if HEX_CHARS_RE.match(substituted_word):
            guid_words.add(substituted_word)
    return guid_words


def read_bad_words():
    with urlopen(BAD_WORDS_URL, timeout=15) as response:
        return {
            line.decode("utf-8").strip().lower()
            for line in response
            if line.strip()
        }


def sentence_for_check(words):
    return f"{words[0].upper()}{words[1:]}."


def read_seen_guids(path):
    if path is None:
        return set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return set()
    except OSError as error:
        raise SystemExit(
            f"Could not read seen GUID file '{path}': {error}"
        ) from error

    seen_guids = set()
    for line_number, line in enumerate(lines, start=1):
        entry = line.strip()
        if not entry:
            continue
        if CANONICAL_GUID_RE.fullmatch(entry):
            seen_guids.add(entry.lower())
            continue
        try:
            candidate = ast.literal_eval(entry)
        except (SyntaxError, ValueError):
            candidate = None
        guid = (
            candidate.get("GUID")
            if isinstance(candidate, dict)
            else None
        )
        if not isinstance(guid, str):
            raise SystemExit(
                f"Invalid GUID in seen file '{path}' on line {line_number}: "
                f"{entry!r}"
            )
        if not CANONICAL_GUID_RE.fullmatch(guid):
            raise SystemExit(
                f"Invalid GUID in seen file '{path}' on line {line_number}: "
                f"{entry!r}"
            )
        seen_guids.add(guid.lower())
    return seen_guids


def write_seen_guids(path, seen_guids, candidates):
    if path is None:
        return
    new_candidates = []
    written_guids = set(seen_guids)
    for candidate in candidates:
        guid = candidate["GUID"].lower()
        if guid not in written_guids:
            new_candidates.append(candidate)
            written_guids.add(guid)
    try:
        existing_text = (
            path.read_text(encoding="utf-8") if path.exists() else ""
        )
        with path.open("a", encoding="utf-8") as outfile:
            if existing_text and not existing_text.endswith("\n"):
                outfile.write("\n")
            for candidate in new_candidates:
                outfile.write(str(candidate) + "\n")
    except OSError as error:
        raise SystemExit(
            f"Could not update seen GUID file '{path}': {error}"
        ) from error


def has_grammar_errors(sentence):
    request_data = urlencode({
        "language": "en-US",
        "text": sentence,
    }).encode("utf-8")
    request = Request(
        LANGUAGE_TOOL_URL,
        data=request_data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )

    try:
        with urlopen(request, timeout=15) as response:
            matches = json.load(response)["matches"]
    except (URLError, TimeoutError) as error:
        raise RuntimeError(
            "Could not reach the local LanguageTool server at "
            f"{LANGUAGE_TOOL_URL}. Start the server with "
            "`java -cp languagetool-server.jar "
            "org.languagetool.server.HTTPServer --port 8081`."
        ) from error

    return any(
        match["rule"]["issueType"] == "grammar"
        for match in matches
    )


def has_complete_clause(sentence, english_parser):
    parsed_sentence = english_parser(sentence)
    root = next(
        (token for token in parsed_sentence if token.dep_ == "ROOT"), None
    )
    if (
        root is None
        or root.pos_ not in {"VERB", "AUX"}
        or "Fin" not in root.morph.get("VerbForm")
    ):
        return False
    return any(
        token.dep_ in SUBJECT_DEPENDENCIES and token.head == root
        for token in parsed_sentence
    )


def load_english_parser():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        raise SystemExit(
            "The spaCy English model is missing. Install it with "
            "`python3 -m spacy download en_core_web_sm`."
        ) from None


class LanguageModelScorer:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(LANGUAGE_MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(LANGUAGE_MODEL_ID)
        self.model.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

    def score_sentences(self, sentences, progress=None):
        scores = []
        for start in range(0, len(sentences), LANGUAGE_MODEL_BATCH_SIZE):
            batch = sentences[start:start + LANGUAGE_MODEL_BATCH_SIZE]
            inputs = self.tokenizer(
                batch, return_tensors="pt", padding=True
            )
            labels = inputs["input_ids"][:, 1:].clone()
            label_mask = inputs["attention_mask"][:, 1:]
            labels[label_mask == 0] = -100

            with torch.inference_mode():
                logits = self.model(**inputs).logits[:, :-1, :].contiguous()
                token_losses = functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).reshape(labels.shape)
                token_counts = (labels != -100).sum(dim=1)
                batch_scores = token_losses.sum(dim=1) / token_counts

            scores.extend(batch_scores.tolist())
            if progress is not None:
                progress()
        return scores


def check_language_tool_server():
    try:
        has_grammar_errors("LanguageTool is ready.")
    except RuntimeError as error:
        raise SystemExit(str(error)) from None


def is_common_guid_word(word):
    return (
        word.isalpha()
        and zipf_frequency(word, "en") >= MIN_COMMON_WORD_ZIPF
        and bool(guidify(word))
    )


def classify_word_roles(entries, english_parser):
    tasks = []
    for entry in entries:
        word = entry["word"]
        roles = set()
        if word in SUBJECT_PRONOUNS:
            roles.add("subject_pronoun")
        if word in OBJECT_PRONOUNS:
            roles.add("object_pronoun")
        entry["roles"] = roles
        tasks.extend([
            (entry, "subject_noun", f"The {word} exists.", 1),
            (entry, "object_noun", f"I see {word}.", 2),
            (entry, "verb", f"I {word} it.", 1),
            (entry, "adjective", f"It is {word}.", 2),
            (entry, "adverb", f"I do it {word}.", 3),
            (entry, "determiner", f"I see {word} dog.", 2),
            (entry, "linking_verb", f"It {word} bad.", 1),
        ])

    documents = english_parser.pipe(
        (sentence for _, _, sentence, _ in tasks), batch_size=1024
    )
    for (entry, role, _, token_index), document in zip(tasks, documents):
        token = document[token_index]
        if role == "subject_noun":
            is_role = token.dep_ == "nsubj" and token.pos_ == "NOUN"
        elif role == "object_noun":
            is_role = (
                token.dep_ in {"dobj", "obj"} and token.pos_ == "NOUN"
            )
        elif role == "verb":
            is_role = (
                token.dep_ == "ROOT"
                and token.pos_ == "VERB"
                and "Fin" in token.morph.get("VerbForm")
            )
        elif role == "adjective":
            is_role = token.dep_ == "acomp" and token.pos_ == "ADJ"
        elif role == "adverb":
            is_role = token.dep_ == "advmod" and token.pos_ == "ADV"
        elif role == "determiner":
            is_role = token.dep_ == "det" and token.pos_ == "DET"
        else:
            is_role = (
                token.dep_ == "ROOT"
                and token.pos_ == "AUX"
                and "Fin" in token.morph.get("VerbForm")
            )
        if is_role:
            entry["roles"].add(role)

    return [entry for entry in entries if entry["roles"]]


def build_guidified_words(words, bad_words, english_parser):
    entries = []
    eligible_words = sorted(
        word for word in words
        if len(word) <= GUID_LENGTH and is_common_guid_word(word)
    )
    with alive_bar(
        len(eligible_words), title="Finding common GUID words"
    ) as progress:
        for word in eligible_words:
            progress()
            guid_words = guidify(word)
            if guid_words:
                entries.append({
                    "word": word,
                    "guid_words": tuple(sorted(guid_words)),
                    "bad": word in bad_words,
                })
    return classify_word_roles(entries, english_parser)


def dash_alignment(word_entries):
    position = 0
    remaining_dash_positions = [8, 12, 16, 20]
    for entry in word_entries:
        position += len(entry["gword"])
        if position > remaining_dash_positions[0]:
            return False
        if position == remaining_dash_positions[0]:
            remaining_dash_positions.pop(0)
            if not remaining_dash_positions:
                return True
    return False


def format_candidate(word_entries):
    guid = "".join(entry["gword"] for entry in word_entries)
    match = GUID_RE.fullmatch(guid)
    if not match:
        return None
    return {
        "GUID": (
            f"{match[1]:0<8}-{match[2]:0<4}-{match[3]:0<4}-"
            f"{match[4]:0<4}-{match[5]:0<12}"
        ),
        "words": " ".join(entry["word"] for entry in word_entries),
        "wordCount": len(word_entries),
        "zfill": len(match[0]) != GUID_LENGTH,
        "dashAligned": dash_alignment(word_entries),
        "hasBadWords": any(entry["word_bad"] for entry in word_entries),
    }


def generate_candidates(
    entries,
    limit,
    beam_width,
    seed,
    english_parser,
    language_model_scorer,
    max_language_model_loss,
    progress=None,
    seen_guids=None,
):
    random_generator = random.Random(seed)
    if seen_guids is None:
        seen_guids = set()
    candidates = {}
    role_entries = {
        role: [entry for entry in entries if role in entry["roles"]]
        for template in SENTENCE_TEMPLATES
        for role in template
    }

    for template in SENTENCE_TEMPLATES:
        slot_entries = [role_entries[role] for role in template]
        if any(not choices for choices in slot_entries):
            continue
        suffix_lengths = [set() for _ in range(len(template) + 1)]
        suffix_lengths[-1].add(0)
        for index in range(len(template) - 1, -1, -1):
            slot_lengths = {
                len(guid_word)
                for entry in slot_entries[index]
                for guid_word in entry["guid_words"]
            }
            suffix_lengths[index] = {
                length + suffix_length
                for length in slot_lengths
                for suffix_length in suffix_lengths[index + 1]
                if length + suffix_length <= GUID_LENGTH
            }
        if GUID_LENGTH not in suffix_lengths[0]:
            continue

        viable_choices = []
        for index in range(len(slot_entries)):
            by_used_length = {}
            for used_length in range(GUID_LENGTH + 1):
                by_used_length[used_length] = []
                for entry in slot_entries[index]:
                    guid_words = tuple(
                        guid_word
                        for guid_word in entry["guid_words"]
                        if (
                            GUID_LENGTH - used_length - len(guid_word)
                            in suffix_lengths[index + 1]
                        )
                    )
                    if guid_words:
                        by_used_length[used_length].append(
                            (entry, guid_words)
                        )
            viable_choices.append(by_used_length)

        beam = [((), 0, False)]
        for index, choices in enumerate(slot_entries):
            next_states = {}
            for used_entries, used_length, has_bad_word in beam:
                if progress is not None:
                    progress()
                previous_word = (
                    used_entries[-1]["word"] if used_entries else None
                )
                available = [
                    (entry, guid_words)
                    for entry, guid_words
                    in viable_choices[index][used_length]
                    if entry["word"] != previous_word
                ]
                if not has_bad_word:
                    bad_choices = [
                        choice for choice in available if choice[0]["bad"]
                    ]
                    normal_choices = [
                        choice for choice in available if not choice[0]["bad"]
                    ]
                    bad_budget = min(
                        len(bad_choices), max(1, beam_width // 8)
                    )
                    selected = random_generator.sample(
                        normal_choices,
                        min(
                            max(beam_width - bad_budget, 0),
                            len(normal_choices),
                        ),
                    )
                    if bad_choices:
                        selected.extend(
                            random_generator.sample(bad_choices, bad_budget)
                        )
                else:
                    selected = random_generator.sample(
                        available, min(beam_width, len(available))
                    )

                for entry, guid_words in selected:
                    for guid_word in guid_words:
                        next_length = used_length + len(guid_word)
                        word_entry = {
                            "word": entry["word"],
                            "gword": guid_word,
                            "word_bad": entry["bad"],
                        }
                        next_entries = used_entries + (word_entry,)
                        state_key = tuple(
                            (item["word"], item["gword"])
                            for item in next_entries
                        )
                        next_states[state_key] = (
                            next_entries,
                            next_length,
                            has_bad_word or entry["bad"],
                        )
            if len(next_states) <= beam_width:
                beam = list(next_states.values())
            else:
                grouped_states = {}
                for state in next_states.values():
                    grouped_states.setdefault(
                        (state[1], state[2]), []
                    ).append(state)
                group_keys = random_generator.sample(
                    list(grouped_states),
                    min(beam_width, len(grouped_states)),
                )
                quota = max(1, beam_width // len(group_keys))
                beam = []
                remaining_states = []
                for key in group_keys:
                    grouped = grouped_states[key]
                    if len(grouped) <= quota:
                        beam.extend(grouped)
                    else:
                        selected_indices = set(
                            random_generator.sample(
                                range(len(grouped)), quota
                            )
                        )
                        beam.extend(
                            state for index, state in enumerate(grouped)
                            if index in selected_indices
                        )
                        remaining_states.extend(
                            state for index, state in enumerate(grouped)
                            if index not in selected_indices
                        )
                if len(beam) < beam_width and remaining_states:
                    beam.extend(
                        random_generator.sample(
                            remaining_states,
                            min(
                                beam_width - len(beam),
                                len(remaining_states),
                            ),
                        )
                    )
            if not beam:
                break

        for word_entries, used_length, has_bad_word in beam:
            if used_length != GUID_LENGTH or not has_bad_word:
                continue
            candidate = format_candidate(word_entries)
            if candidate and candidate["GUID"].lower() not in seen_guids:
                candidates.setdefault(candidate["GUID"], candidate)

    candidate_list = []
    for candidate in candidates.values():
        sentence = sentence_for_check(candidate["words"])
        if has_complete_clause(sentence, english_parser):
            candidate_list.append(candidate)

    sentences = [
        sentence_for_check(candidate["words"])
        for candidate in candidate_list
    ]
    scores = language_model_scorer.score_sentences(sentences, progress)
    ranked_candidates = sorted(
        zip(scores, candidate_list), key=lambda scored: scored[0]
    )
    accepted_candidates = []
    for score, candidate in ranked_candidates:
        if score > max_language_model_loss:
            break
        if progress is not None:
            progress()
        sentence = sentence_for_check(candidate["words"])
        if has_grammar_errors(sentence):
            continue
        accepted_candidates.append(candidate)
        if len(accepted_candidates) == limit:
            break
    return accepted_candidates


def parse_args():
    parser = argparse.ArgumentParser(description="Generate bawdy GUIDs.")
    parser.add_argument("outfile", type=Path)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--beam-width", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--seen-file",
        type=Path,
        help="Skip GUIDs listed in this file and record new accepted GUIDs",
    )
    parser.add_argument(
        "--max-language-model-loss",
        type=float,
        default=DEFAULT_MAX_LANGUAGE_MODEL_LOSS,
        help=(
            "Reject candidates with a higher average token loss "
            f"(default: {DEFAULT_MAX_LANGUAGE_MODEL_LOSS})"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.limit < 1 or args.beam_width < 1:
        raise SystemExit("--limit and --beam-width must be positive")
    if (
        args.seen_file is not None
        and args.outfile.resolve() == args.seen_file.resolve()
    ):
        raise SystemExit("--seen-file must be different from OUTFILE")
    if (
        not math.isfinite(args.max_language_model_loss)
        or args.max_language_model_loss <= 0
    ):
        raise SystemExit(
            "--max-language-model-loss must be a positive finite number"
        )
    seen_guids = read_seen_guids(args.seen_file)

    check_language_tool_server()
    english_parser = load_english_parser()
    language_model_scorer = LanguageModelScorer()
    bad_words = read_bad_words()
    entries = build_guidified_words(
        bad_words | english_words_lower_alpha_set, bad_words, english_parser
    )
    with alive_bar(title="Searching GUID candidates") as progress:
        candidates = generate_candidates(
            entries,
            args.limit,
            args.beam_width,
            args.seed,
            english_parser,
            language_model_scorer,
            args.max_language_model_loss,
            progress,
            seen_guids=seen_guids,
        )

    with args.outfile.open("w", encoding="utf-8") as outfile:
        for candidate in candidates:
            outfile.write(str(candidate) + "\n")
    write_seen_guids(args.seen_file, seen_guids, candidates)
    print(f"found {len(candidates)} GUID candidates")


if __name__ == "__main__":
    main()
