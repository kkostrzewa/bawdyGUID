#!/usr/bin/env python3

import argparse
import ast
from collections import Counter
import json
import math
from functools import lru_cache
import heapq
from itertools import product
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
DEFAULT_MAX_LANGUAGE_MODEL_LOSS = 10.0
MIN_COMMON_WORD_ZIPF = 3.5
# Frequency lists rank fragments such as "fa" and "ee" as common words.
SHORT_WORDS = {
    "a", "ad", "am", "an", "as", "at", "be", "bi", "do", "go", "he", "hi",
    "i", "if", "is", "it", "me", "no", "of", "oh", "on", "or", "ox", "so",
    "to", "up", "us", "we",
}
SUBJECT_DEPENDENCIES = {"nsubj", "nsubjpass", "csubj", "csubjpass"}
CONTENT_PARTS_OF_SPEECH = {"ADJ", "ADV", "NOUN", "PROPN", "VERB"}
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
    ("subject_noun", "verb", "adjective", "object_noun"),
    ("adjective", "subject_noun", "verb", "object_noun"),
    ("adjective", "subject_noun", "verb", "adjective", "object_noun"),
    (
        "adjective", "subject_noun", "verb",
        "adjective", "adjective", "object_noun",
    ),
    ("subject_pronoun", "linking_verb", "adjective"),
    ("subject_pronoun", "linking_verb", "adjective", "adverb"),
)

# 1337 subs, from https://nedbatchelder.com/text/hexwords.html
# and https://www.omnicalculator.com/what-letters-look-like-numbers
# Each letter maps to the digits that may stand in for it.
HEX_LETTERS = "abcdef"
COMMON_LETTER_SUBSTITUTIONS = {
    "g": "6",
    "i": "1",
    "l": "1",
    "o": "0",
    "s": "5",
    "t": "7",
}
ALL_LETTER_SUBSTITUTIONS = {
    **COMMON_LETTER_SUBSTITUTIONS,
    "a": "4",
    "b": "8",
    "e": "3",
    "g": "69",
    "h": "4",
    "z": "2",
}
# These replace a complete word, never part of one.
WORD_SUBSTITUTIONS = {
    "for": "4",
    "four": "4",
    "to": "2",
    "ate": "8",
}
# level: (letter substitutions, whole-word substitutions)
LEET_LEVELS = {
    "none": ({}, {}),
    "common": (COMMON_LETTER_SUBSTITUTIONS, {}),
    "all": (ALL_LETTER_SUBSTITUTIONS, WORD_SUBSTITUTIONS),
}
DEFAULT_LEET_LEVEL = "common"
# Too few words are spelled a-f to fill a GUID, so allow trailing zeros there.
MAX_ZERO_PADDING = {"none": 16, "common": 0, "all": 0}
DEFAULT_REPEAT_PENALTY = 1.0
DEFAULT_SPLIT_PENALTY = 1.0
SPLIT_SAMPLING_ODDS = 3
DASH_POSITIONS = (8, 12, 16, 20)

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
# every occurrence of a letter is written the same way within a word
@lru_cache(maxsize=None)
def guidify(word, leet_level=DEFAULT_LEET_LEVEL):
    letter_substitutions, word_substitutions = LEET_LEVELS[leet_level]
    letters = sorted(set(word))
    spellings = [
        (letter if letter in HEX_LETTERS else "")
        + letter_substitutions.get(letter, "")
        for letter in letters
    ]
    guid_words = {
        word.translate(str.maketrans(dict(zip(letters, choice))))
        for choice in product(*spellings)
    }
    if word in word_substitutions:
        guid_words.add(word_substitutions[word])
    return guid_words


# return the most readable level that can spell *word* as *guid_word*
def spelling_level(word, guid_word):
    for level in LEET_LEVELS:
        if guid_word in guidify(word, level):
            return level
    return None


def candidate_level(word_entries):
    used_levels = {
        spelling_level(entry["word"], entry["gword"])
        for entry in word_entries
    }
    if None in used_levels:
        return None
    return max(used_levels, key=list(LEET_LEVELS).index)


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


def is_common_guid_word(word, leet_level):
    return (
        word.isalpha()
        and (len(word) > 2 or word in SHORT_WORDS)
        and zipf_frequency(word, "en") >= MIN_COMMON_WORD_ZIPF
        and bool(guidify(word, leet_level))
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


def build_guidified_words(
    words, bad_words, english_parser, leet_level=DEFAULT_LEET_LEVEL
):
    entries = []
    eligible_words = sorted(
        word for word in words
        if len(word) <= GUID_LENGTH and is_common_guid_word(word, leet_level)
    )
    with alive_bar(
        len(eligible_words), title="Finding common GUID words"
    ) as progress:
        for word in eligible_words:
            progress()
            guid_words = guidify(word, leet_level)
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


# count the GUID dashes strictly inside the span from *start* to *end*
def split_dashes(start, end):
    return sum(start < dash < end for dash in DASH_POSITIONS)


# count the GUID dashes that land inside a word instead of between words
def count_split_dashes(word_entries):
    splits = 0
    start = 0
    for entry in word_entries:
        end = start + len(entry["gword"])
        splits += split_dashes(start, end)
        start = end
    return splits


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
        "splitDashes": count_split_dashes(word_entries),
        "hasBadWords": any(entry["word_bad"] for entry in word_entries),
        "leetLevel": candidate_level(word_entries),
    }


# A random sample of partial sentences, favoring those with fewer split dashes.
# States are grouped by length and whether they are bawdy yet, and each group
# keeps at most *size* of them, so memory does not grow with the vocabulary.
class StatePool:
    def __init__(self, size, random_generator):
        self.size = size
        self.random = random_generator
        self.groups = {}
        self.offered = 0

    def offer(self, used_entries, entry, guid_word, length, bad, splits):
        # weighted reservoir sampling: the highest keys are the sample
        key = self.random.random() ** (SPLIT_SAMPLING_ODDS ** splits)
        group = self.groups.setdefault((length, bad), [])
        if len(group) >= self.size and key <= group[0][0]:
            return
        self.offered += 1  # breaks ties, so states are never compared
        word_entry = {
            "word": entry["word"],
            "gword": guid_word,
            "word_bad": entry["bad"],
        }
        state = (used_entries + (word_entry,), length, bad, splits)
        item = (key, self.offered, state)
        if len(group) < self.size:
            heapq.heappush(group, item)
        else:
            heapq.heapreplace(group, item)

    def take(self):
        if not self.groups:
            return []
        group_keys = self.random.sample(
            list(self.groups), min(self.size, len(self.groups))
        )
        quota = max(1, self.size // len(group_keys))
        chosen = []
        leftover = []
        for group_key in group_keys:
            group = sorted(self.groups[group_key], reverse=True)
            chosen.extend(group[:quota])
            leftover.extend(group[quota:])
        leftover.sort(reverse=True)
        chosen.extend(leftover[:self.size - len(chosen)])
        return [state for _, _, state in chosen]


# Best score first, after adding *split_penalty* for each dash inside a word
# and *repeat_penalty* for each earlier use of a word or a variant of it.
def select_candidates(
    scored_candidates,
    limit,
    repeat_penalty,
    split_penalty,
    english_parser,
    progress=None,
):
    remaining = []
    for score, candidate in scored_candidates:
        sentence = sentence_for_check(candidate["words"])
        lemmas = {
            token.lemma_.lower() for token in english_parser(sentence)
            if token.pos_ in CONTENT_PARTS_OF_SPEECH
        }
        score += split_penalty * candidate["splitDashes"]
        remaining.append((score, candidate, sentence, lemmas))

    uses = Counter()
    accepted = []
    while remaining and len(accepted) < limit:
        best = min(
            remaining,
            key=lambda item: (
                item[0] + repeat_penalty * sum(uses[x] for x in item[3])
            ),
        )
        remaining.remove(best)
        if progress is not None:
            progress()
        _, candidate, sentence, lemmas = best
        if has_grammar_errors(sentence):
            continue
        accepted.append(candidate)
        uses.update(lemmas)
    return accepted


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
    leet_level=None,
    repeat_penalty=0,
    split_penalty=0,
):
    random_generator = random.Random(seed)
    if seen_guids is None:
        seen_guids = set()
    max_padding = MAX_ZERO_PADDING.get(leet_level, 0)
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
        suffix_lengths[-1].update(range(max_padding + 1))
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

        beam = [((), 0, False, 0)]
        for index, choices in enumerate(slot_entries):
            pool = StatePool(beam_width, random_generator)
            is_last_slot = index == len(slot_entries) - 1
            for used_entries, used_length, has_bad_word, splits in beam:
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
                    next_bad = has_bad_word or entry["bad"]
                    if is_last_slot and not next_bad:
                        continue
                    for guid_word in guid_words:
                        next_length = used_length + len(guid_word)
                        pool.offer(
                            used_entries,
                            entry,
                            guid_word,
                            next_length,
                            next_bad,
                            splits + split_dashes(used_length, next_length),
                        )
            beam = pool.take()
            if not beam:
                break

        for word_entries, used_length, has_bad_word, _ in beam:
            if used_length < GUID_LENGTH - max_padding or not has_bad_word:
                continue
            candidate = format_candidate(word_entries)
            if leet_level and candidate["leetLevel"] != leet_level:
                continue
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
    return select_candidates(
        [
            (score, candidate)
            for score, candidate in zip(scores, candidate_list)
            if score <= max_language_model_loss
        ],
        limit,
        repeat_penalty,
        split_penalty,
        english_parser,
        progress,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Generate bawdy GUIDs.")
    parser.add_argument("outfile", type=Path)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--beam-width", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--leet",
        choices=tuple(LEET_LEVELS),
        default=DEFAULT_LEET_LEVEL,
        help=(
            "1337 category to generate: none (a-f only, zero-padded), "
            "common (lookalike digits for letters outside a-f), or all "
            "(needs at least one less readable substitution) "
            f"(default: {DEFAULT_LEET_LEVEL})"
        ),
    )
    parser.add_argument(
        "--repeat-penalty",
        type=float,
        default=DEFAULT_REPEAT_PENALTY,
        help=(
            "Loss added each time a candidate reuses a word, or a variant "
            "of it, from one already picked; 0 ranks by loss alone "
            f"(default: {DEFAULT_REPEAT_PENALTY})"
        ),
    )
    parser.add_argument(
        "--split-penalty",
        type=float,
        default=DEFAULT_SPLIT_PENALTY,
        help=(
            "Loss added for each GUID dash that falls inside a word "
            f"(default: {DEFAULT_SPLIT_PENALTY})"
        ),
    )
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
    for name in ("repeat_penalty", "split_penalty"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            option = name.replace("_", "-")
            raise SystemExit(f"--{option} must be zero or more")
    seen_guids = read_seen_guids(args.seen_file)

    check_language_tool_server()
    english_parser = load_english_parser()
    language_model_scorer = LanguageModelScorer()
    bad_words = read_bad_words()
    entries = build_guidified_words(
        bad_words | english_words_lower_alpha_set,
        bad_words,
        english_parser,
        args.leet,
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
            leet_level=args.leet,
            repeat_penalty=args.repeat_penalty,
            split_penalty=args.split_penalty,
        )

    with args.outfile.open("w", encoding="utf-8") as outfile:
        for candidate in candidates:
            outfile.write(str(candidate) + "\n")
    write_seen_guids(args.seen_file, seen_guids, candidates)
    print(f"found {len(candidates)} GUID candidates")


if __name__ == "__main__":
    main()
