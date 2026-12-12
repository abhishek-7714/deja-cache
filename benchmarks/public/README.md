# Public-dataset benchmark (QQP and PAWS)

The main benchmark (`../README.md`) uses private data. This one uses two public paraphrase
datasets, so anyone can rebuild it and check the numbers.

| Dataset | What it tests | Source |
|---|---|---|
| **QQP** (Quora Question Pairs) | Real questions people asked twice in other words, and real look-alike questions that are not the same | GLUE `QQP-clean.zip` (`dev.tsv` sampled; `train.tsv` + `dev.tsv` labels used for grouping) |
| **PAWS** (labeled_final, test) | Sentences with nearly the same words but a different meaning ("flights from A to B" vs "B to A") | `google-research-datasets/paws` on Hugging Face |

## How a test set is built (`prepare.py`)

- QQP: 1,000 duplicate and 1,000 non-duplicate pairs. PAWS: 700 and 700 (one pair per family,
  see below). Seed 7. Every text is used once, and no two sampled texts are equal after deja's
  normalisation (Unicode form, case, spaces, trailing `?!.`), so an exact-match lookup can never
  cheat.
- The first text of each pair is stored; the second is the later lookup.
- **Answers are groups, not pairs.** Popular questions recur across many pairs, so every
  duplicate label in the label files joins its two texts into one group, also through chains
  (a = b, b = c). A reuse is right when the stored question and the new one are in the same
  group. Non-duplicate pairs whose texts end up in one group anyway (contradicting labels) are
  skipped. Without this step, about two thirds of the "wrong" reuses at a strict cutoff were
  correct reuses of the same question from another pair.
- **PAWS: one pair per family.** PAWS makes up to 12 pairs from one source sentence and labels
  only within a row, so two cousins from different rows have no known relation. Every row links
  its two texts into a family (either label); at most one pair per family is sampled
  (`--one-per-family`; 1,616 families in the test split). Without it, about 155 "same meaning"
  lookups per run were graded wrong for matching an unlabelled cousin.
- Vectors: `BAAI/bge-small-en-v1.5` (384 numbers) via fastembed, local and free.

What is left of the noise: two texts that mean the same but were never labelled together count
as wrong. QQP's labels also have known mistakes ("best time to start preparations for CAT" vs
"best time to start CAT preparation" is labelled *not* a duplicate). Both affect every tool alike.

## Run it

```bash
# 1. data (outside this repo)
curl -LO https://dl.fbaipublicfiles.com/glue/data/QQP-clean.zip && unzip QQP-clean.zip
curl -L -o paws-test.parquet https://huggingface.co/datasets/google-research-datasets/paws/resolve/main/labeled_final/test-00000-of-00001.parquet
# convert the parquet to TSV (id, sentence1, sentence2, label), e.g. with pyarrow

# 2. test sets (needs: pip install fastembed)
python benchmarks/public/prepare.py --dataset qqp --pairs QQP/dev.tsv \
    --labels QQP/train.tsv QQP/dev.tsv --out data/qqp
python benchmarks/public/prepare.py --dataset paws --pairs paws-test.tsv --out data/paws \
    --one-per-family --per-label 700

# 3. each tool in its own environment (see ../requirements-<tool>.txt), then the report
python benchmarks/run.py --tool deja --variants data/qqp/variants.jsonl \
    --results data/qqp/results.jsonl --out out/qqp
python benchmarks/report.py --runs out/qqp --meta meta.json --out results/qqp
```

Tools: `deja`, `gptcache`, `semanticcache`, `sulci`, `llm_semantic_cache`, `redisvl` (needs Redis
Stack on localhost: `docker run -d -p 127.0.0.1:6399:6379 redis/redis-stack-server`) and
`vcache` (clone `vcache-project/vCache`, see `../requirements-vcache.txt`).

## Notes on fairness

- **Same vectors, same order, no network** for every tool (loopback only, for Redis).
- **Built-in cross-check:** tools without guards (GPTCache, semanticcache without its guard,
  llm-semantic-cache, sulci, RedisVL, deja with guards off) are all "nearest stored question above
  the cutoff", so they should reuse the same questions. A tool that differs points at a setup
  problem. That is how GPTCache's 1,000-entry default limit was found.
- **vCache** has no cutoff: it learns one per stored question from a target error rate (delta),
  so its sweep is over delta. It learns by sometimes paying for a fresh answer to compare
  (explore); those lookups count as misses. Its learning runs synchronously here, its best case.
- **Matched-error comparison:** tools are compared by how many rewordings they reuse while
  wrong reuses stay at or below 2% and 5%, whatever their own knob is.
