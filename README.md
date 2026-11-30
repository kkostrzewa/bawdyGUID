# bawdyGUID
Python script to generate GUIDs with words, looking for bawdy text. Also an excuse to kick the tires on python. An uninterrupted run is **s** to the **l** to the **o** to the **w**.

My motiviation was to algorithmically find the perfect GUID (or GUIDs), akin to the perfect 32 bit hex value, **0xdeadbeef**.

## installing
- python 3
- `pip install -r requirements.txt`

## running
- `python3 bawdyGUID.py [OUTFILE] [--limit COUNT] [--beam-width WIDTH] [--seed SEED]`

The generator uses a bounded beam search instead of recursively exploring every
word combination. This makes it practical to run for large dictionaries:

```sh
python3 bawdyGUID.py results.txt --limit 1000 --beam-width 256 --seed 1
```

## guts
Search an english dictionary and its 1337 substitutions using a bounded beam.
The search requires at least one cursed word and avoids repeating the previous
word. Generated candidates include their GUID, words, and attributes such as
dash alignment.

## AI assistance
AI tools may be used to assist with development. Changes are reviewed by the
maintainers.

```mermaid
flowchart TD
    Start --> guidify
    guidify --> lcGuidifiedWords
    lcGuidifiedWords --> boundedBeam
    boundedBeam --> formatCandidate
```

## references
- Uses code from https://nedbatchelder.com/text/hexwords.html. Inspired by that project too.
- Uses [cursed words](https://southparkstudios.mtvnimages.com/images/south_park/episode_thumbnails/s05e02_720.jpg?width=285) from https://www.cs.cmu.edu/~biglou/resources/bad-words.txt

## notes
- guid word sounds like squidward. that's a feature.
- it's pronounced [gwid, not goo-id](https://docs.google.com/forms/d/1YV-fP7hhEUssx-u9o1hlI9o7Lljy5dRkf7hvEyO2t0Y). fight me. 
