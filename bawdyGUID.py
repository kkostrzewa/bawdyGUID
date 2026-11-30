#!/usr/bin/env python3

import argparse
from functools import lru_cache
from pathlib import Path
import random
import re
from urllib.request import urlopen

from alive_progress import alive_bar

try:
    from english_words import english_words_lower_alpha_set
except ImportError:
    from english_words import get_english_words_set
    english_words_lower_alpha_set = get_english_words_set(
        ("gcide", "web2"), alpha=True, lower=True
    )


GUID_LENGTH = 32
BAD_WORDS_URL = "https://www.cs.cmu.edu/~biglou/resources/bad-words.txt"

# 1337 subs, from https://nedbatchelder.com/text/hexwords.html
SUBSTITUTIONS = [
    ("for", "4"),
    ("four", "4"),
    ("to", "2"),
    ("ate", "8"),
    ("ten", "10"),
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


# return a set of all GUID compliant ([0-9a-f]) 1337 words for argument *word*
@lru_cache(maxsize=None)
def guidify(word):
    guid_words = set()
    applicable_substitutions = [
        replacement for replacement in SUBSTITUTIONS
        if replacement[0] in word
    ]

    for substitution_mask in range(2 ** len(applicable_substitutions)):
        substituted_word = word

        for index, (source, replacement) in enumerate(
            applicable_substitutions
        ):
            if (2**index) & substitution_mask:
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


def build_guidified_words(words, bad_words):
    entries = []
    eligible_words = sorted(word for word in words if len(word) <= GUID_LENGTH)
    with alive_bar(
        len(eligible_words), title="Cultivating impropriety"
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
    return entries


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


def generate_candidates(entries, limit, beam_width, seed):
    random_generator = random.Random(seed)
    bad_entries = [entry for entry in entries if entry["bad"]]
    normal_entries = [entry for entry in entries if not entry["bad"]]
    if not bad_entries:
        return []

    beams = {0: [([], False)]}
    candidates = {}
    for length in range(GUID_LENGTH + 1):
        states = beams.pop(length, [])
        if not states:
            continue

        if length == GUID_LENGTH:
            for word_entries, has_bad_word in states:
                if has_bad_word:
                    candidate = format_candidate(word_entries)
                    if candidate:
                        candidates[candidate["GUID"]] = candidate
                        if len(candidates) >= limit:
                            return list(candidates.values())
            continue

        remaining = GUID_LENGTH - length
        next_states = []
        for word_entries, has_bad_word in states:
            last_word = word_entries[-1]["word"] if word_entries else None
            choices = normal_entries
            if not has_bad_word:
                choices = bad_entries

            random_generator.shuffle(choices)
            for entry in choices[:beam_width]:
                for guid_word in entry["guid_words"]:
                    if (
                        len(guid_word) > remaining
                        or entry["word"] == last_word
                    ):
                        continue
                    used = word_entries + [{
                        "word": entry["word"],
                        "gword": guid_word,
                        "word_bad": entry["bad"],
                    }]
                    next_states.append(
                        (used, has_bad_word or entry["bad"])
                    )

        random_generator.shuffle(next_states)
        next_states = next_states[:beam_width]
        grouped = {}
        for word_entries, has_bad_word in next_states:
            used = sum(len(entry["gword"]) for entry in word_entries)
            grouped.setdefault(used, []).append(
                (word_entries, has_bad_word)
            )
        for used, grouped_states in grouped.items():
            if used <= GUID_LENGTH:
                beams.setdefault(used, []).extend(grouped_states[:beam_width])

    return list(candidates.values())


def parse_args():
    parser = argparse.ArgumentParser(description="Generate bawdy GUIDs.")
    parser.add_argument("outfile", type=Path)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--beam-width", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.limit < 1 or args.beam_width < 1:
        raise SystemExit("--limit and --beam-width must be positive")

    bad_words = read_bad_words()
    entries = build_guidified_words(
        bad_words | english_words_lower_alpha_set, bad_words
    )
    candidates = generate_candidates(
        entries, args.limit, args.beam_width, args.seed
    )

    with args.outfile.open("w", encoding="utf-8") as outfile:
        for candidate in candidates:
            outfile.write(str(candidate) + "\n")
    print(f"found {len(candidates)} GUID candidates")


if __name__ == "__main__":
    main()
