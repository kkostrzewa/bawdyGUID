# bawdyGUID
Python script to generate GUIDs with words, looking for bawdy text. 

**My motiviation was to algorithmically find the perfect GUID (or GUIDs), akin to the perfect 32 bit hex value, `0xdeadbeef`.**

You may pick winners on this [Google Form](https://docs.google.com/forms/d/e/1FAIpQLSemNVUFTLjZZWJkU1bql1-LoElf-cIfOUUSHho_noF0-GQeEA/viewform)

Originally an excuse to kick the tires on python, it became an execuse for agentic development.

For the [hand written python](https://github.com/kkostrzewa/bawdyGUID/releases/tag/pre-agentic), an uninterrupted run is **s** to the **l** to the **o** to the **w**. Like, heat death of the universe slow. I did get a few bawdy GUIDs though.

The agentic python took a different approach, and can generate many GUIDs that will cause you to clutch your pearls.

## installing
- python 3
- Java and a local [LanguageTool server](https://dev.languagetool.org/http-server)
- CPU-only PyTorch: `python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu`
- `pip install -r requirements.txt`

## running
- `python3 bawdyGUID.py OUTFILE [--limit COUNT] [--beam-width WIDTH] [--seed SEED] [--leet {none,common,all}] [--split-penalty LOSS] [--repeat-penalty LOSS] [--max-language-model-loss SCORE] [--seen-file PATH]`

Start LanguageTool locally on port 8081 before running the generator. From the
extracted LanguageTool directory:

```sh
java -cp languagetool-server.jar org.languagetool.server.HTTPServer --port 8081
```

The generator keeps common words, classifies them into sentence roles, and
searches grammatical sentence patterns with a bounded beam:

```sh
python3 bawdyGUID.py results.txt --limit 10 --beam-width 256 --seed 1
```

Pass `--seen-file seen-guids.txt` to skip GUIDs from earlier runs and append
newly accepted candidates to that file. Entries use the same format as
`results.txt`, including the sentence text. Legacy files containing one
canonical GUID per line are also accepted. Existing entries are retained, and
`--limit` counts only newly accepted GUIDs.

## guts
Searches use words with a minimum Zipf frequency of 3.5, excluding rare
dictionary entries that confused the parser. spaCy classifies the remaining
GUID-encodable words by sentence role, then the search combines them only in
simple subject/verb/object and related sentence patterns. A spaCy parse must
also find a finite root verb with its subject. A candidate must use at least
one cursed word, total 32 hexadecimal characters, and not repeat a
word consecutively. Two-letter words must be on a short list, because frequency
data treats fragments such as "fa" as words.

Completed candidates are checked by the local LanguageTool server and kept
only when it reports no grammar errors. Spelling and style matches are ignored.
DistilGPT2 ranks the remaining candidates by language-model score; it is a
plausibility heuristic, not semantic validation. The default maximum average
token loss is 10; lower values are stricter, while higher values admit less
plausible results. The output may contain fewer than `--limit` candidates, or
none. DistilGPT2 downloads on first run (about 350 MB); scoring runs locally.
Candidate text is sent only to the local LanguageTool server and parser.
A second, indeterminate progress bar tracks search states and candidate checks;
its count is activity, not a percentage of total work.

### 1337 levels
`--leet` picks one of three separate categories. A GUID belongs to the most
readable level that can spell it, so the categories never overlap.

| level | spelling |
| --- | --- |
| `none` | a-f only, `deadbeef` style |
| `common` (default) | adds g=6, i=1, l=1, o=0, s=5, t=7 |
| `all` | adds a=4, b=8, e=3, g=9, h=4, z=2, and the whole words for/four=4, to=2, ate=8 |

Too few words are spelled a-f to fill 32 characters, so `none` pads the end
with up to 16 zeros. Whole-word replacements never apply inside a longer word.

### picking winners
Candidates are ranked by language-model loss plus two penalties:
`--split-penalty` for each GUID dash that lands inside a word, and
`--repeat-penalty` each time a word, or a variant such as die/dies, was already
used by a better candidate. `splitDashes` in the output counts the split words.

The generator peaked at about 2 GB in runs up to `--beam-width 4096`, plus about
1 GB for LanguageTool. A wider beam takes longer but has more to choose from.

## AI assistance
AI tools may be used to assist with development. Changes are reviewed by the
maintainers.

```mermaid
flowchart TD
    Start --> guidify
    guidify --> commonWords
    commonWords --> sentenceRoles
    sentenceRoles --> sentenceTemplates
    sentenceTemplates --> boundedBeam
    boundedBeam --> formatCandidate
    formatCandidate --> selectCandidates
```

## references
- Uses code from https://nedbatchelder.com/text/hexwords.html. Inspired by that project too.
- Uses [cursed words](https://southparkstudios.mtvnimages.com/images/south_park/episode_thumbnails/s05e02_720.jpg?width=285) from https://www.cs.cmu.edu/~biglou/resources/bad-words.txt

## notes
- guid word sounds like squidward. that's a feature.
- it's pronounced [gwid, not goo-id](https://docs.google.com/forms/d/1YV-fP7hhEUssx-u9o1hlI9o7Lljy5dRkf7hvEyO2t0Y). fight me. 
