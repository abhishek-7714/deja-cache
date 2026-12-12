"""Turn a public paraphrase-pair dataset (QQP or PAWS) into the two files ``run.py`` reads.

    python benchmarks/public/prepare.py --dataset qqp --pairs QQP/dev.tsv --out data/qqp/
    python benchmarks/public/prepare.py --dataset paws --pairs paws-test.tsv --out data/paws/

Each labelled pair (a, b, is_duplicate) becomes one stored question ``a`` (a "base") and one
later lookup ``b`` (a variant). Popular questions recur across many pairs (QQP has dozens of
"New Year resolution 2017" questions), so answers are not per pair: every duplicate label in the
``--labels`` files (default: the ``--pairs`` file) joins its two texts into one group, also
through chains (a = b, b = c), and a text's value is its group's id. Under ``run.py``'s grading a
reuse is right exactly when the stored question and the new one are in the same group. Sampled
non-duplicate pairs whose two texts still end up in one group (contradicting labels) are skipped.
Remaining noise: two questions that mean the same but were never labelled together count as
wrong; that affects every tool alike.
PAWS builds many pairs from one source sentence (several swaps, some keeping the meaning), and
labels only within a row, so two cousins from different rows have no known relation. Use
``--one-per-family`` there: every row links its two texts into a family (either label), and at
most one pair per family is sampled, so any match across pairs is between unrelated sentences.

Sampling is seeded and keeps every text unique (no two sampled texts are equal after deja's own
normalisation: Unicode form, case, spaces, trailing ``?!.``), so exact-match lookups cannot cheat.
Vectors come from a local open model (default BAAI/bge-small-en-v1.5 via fastembed), so anyone
can rebuild the same files without an API key. Needs: ``pip install fastembed``.

Input formats (tab-separated, header row):
    qqp:  id  qid1  qid2  question1  question2  is_duplicate   (GLUE QQP-clean, dev.tsv)
    paws: id  sentence1  sentence2  label                       (PAWS labeled_final, test split)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

COLUMNS = {"qqp": ("question1", "question2", "is_duplicate"),
           "paws": ("sentence1", "sentence2", "label")}


def read_pairs(dataset: str, path: Path) -> list[tuple[str, str, bool]]:
    a_col, b_col, y_col = COLUMNS[dataset]
    csv.field_size_limit(sys.maxsize)
    with path.open(newline="", encoding="utf-8") as f:
        # GLUE's QQP file has bare quotes inside questions; the PAWS TSV is standard CSV quoting.
        quoting = csv.QUOTE_NONE if dataset == "qqp" else csv.QUOTE_MINIMAL
        rows = csv.DictReader(f, delimiter="\t", quoting=quoting)
        out = []
        for r in rows:
            a, b, y = (r.get(a_col) or "").strip(), (r.get(b_col) or "").strip(), r.get(y_col)
            if a and b and y in ("0", "1"):
                out.append((a, b, y == "1"))
    return out


def key(text: str) -> str:
    return " ".join(text.lower().split())


_SPACE = re.compile(r"\s+")
_TRAILING = re.compile(r"[\s?!.]+$")


def exact_form(text: str) -> str:
    """Mirrors ``deja.normalize.normalize`` (copied, since deja may not be installed here): two
    texts with the same exact form are an exact hit for deja, not a meaning match."""
    text = _SPACE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()
    return _TRAILING.sub("", text)


class Groups:
    """Union-find over texts: duplicates (directly or through a chain) share one group."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)


def sample(pairs: list[tuple[str, str, bool]], per_label: int, seed: int, groups: Groups,
           families: Groups | None = None) -> list[tuple[str, str, bool]]:
    """``per_label`` duplicates and ``per_label`` non-duplicates, every text used once.
    With ``families``, at most one pair per family (texts linked by any row, either label)."""
    used: set[str] = set()
    rng = random.Random(seed)
    order = pairs[:]
    rng.shuffle(order)
    seen: set[str] = set()
    seen_exact: set[str] = set()  # deja's exact form of every sampled text
    picked: dict[bool, list] = {True: [], False: []}
    for a, b, dup in order:
        ka, kb = key(a), key(b)
        ea, eb = exact_form(a), exact_form(b)
        if ka == kb or ka in seen or kb in seen or len(picked[dup]) >= per_label:
            continue
        if ea == eb or ea in seen_exact or eb in seen_exact:
            continue  # an exact hit for deja once normalised, not a meaning match
        if not dup and groups.find(ka) == groups.find(kb):
            continue  # labelled different here, but the same through other labels
        if families is not None:
            fam = families.find(ka)
            if fam in used:
                continue  # a cousin of an earlier pair: their relation is unlabelled
            used.add(fam)
        seen.update((ka, kb))
        seen_exact.update((ea, eb))
        picked[dup].append((a, b, dup))
        if all(len(v) >= per_label for v in picked.values()):
            break
    if any(len(v) < per_label for v in picked.values()):
        raise SystemExit(f"not enough unique pairs: {[len(v) for v in picked.values()]}")
    mixed = picked[True] + picked[False]
    rng.shuffle(mixed)  # replay order should not group duplicates together
    return mixed


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", choices=sorted(COLUMNS), required=True)
    p.add_argument("--pairs", type=Path, required=True, help="the dataset's TSV file")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--labels", type=Path, nargs="*", default=None,
                   help="TSVs (same format) whose duplicate labels form the answer groups; "
                        "default: --pairs. For QQP pass train.tsv and dev.tsv.")
    p.add_argument("--one-per-family", action="store_true",
                   help="at most one pair per family of rows sharing a text (use for PAWS, "
                        "which makes many pairs from one source sentence)")
    p.add_argument("--per-label", type=int, default=1000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--model-dir", default=None, help="fastembed cache folder")
    args = p.parse_args(argv)

    groups = Groups()
    labelled = 0
    for f in args.labels or [args.pairs]:
        for a, b, dup in read_pairs(args.dataset, f):
            if dup:
                groups.join(key(a), key(b))
                labelled += 1
    rows = read_pairs(args.dataset, args.pairs)
    families = None
    if args.one_per_family:
        families = Groups()
        for a, b, _dup in rows:
            families.join(key(a), key(b))
    pairs = sample(rows, args.per_label, args.seed, groups, families)
    ds = args.dataset
    names: dict[str, str] = {}

    def group_id(text: str) -> str:
        return names.setdefault(groups.find(key(text)), f"{ds}-g{len(names):05d}")

    variants, texts, ids, values = [], [], [], []
    for n, (a, b, dup) in enumerate(pairs):
        base_id, var_id = f"{ds}-b{n:05d}", f"{ds}-v{n:05d}"
        variants.append({"base_id": base_id, "id": var_id, "query": b,
                         "label": "same" if dup else "near", "trap": None if dup else "different"})
        texts += [a, b]
        ids += [base_id, var_id]
        values += [group_id(a), group_id(b)]
        assert (values[-2] == values[-1]) == dup

    from fastembed import TextEmbedding  # imported late: only this step needs it

    model = TextEmbedding(args.model, cache_dir=args.model_dir)
    vectors = [v.tolist() for v in model.embed(texts, batch_size=128)]

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "variants.jsonl").open("w") as f:
        for v in variants:
            f.write(json.dumps(v) + "\n")
    with (args.out / "results.jsonl").open("w") as f:
        for item_id, text, value, vec in zip(ids, texts, values, vectors, strict=True):
            f.write(json.dumps({"id": item_id, "query": text, "top": [[value, 1.0]],
                                "answered": True, "vector": vec}) + "\n")
    (args.out / "meta.json").write_text(json.dumps({
        "dataset": ds, "source": str(args.pairs.name), "per_label": args.per_label,
        "seed": args.seed, "model": args.model, "dim": len(vectors[0]),
        "label_files": [f.name for f in args.labels or [args.pairs]],
        "one_per_family": args.one_per_family,
        "duplicate_labels_used": labelled, "groups_in_sample": len(names),
        "bases": len(pairs), "duplicates": sum(d for *_, d in pairs)}, indent=1))
    print(f"{ds}: {len(pairs)} pairs ({sum(d for *_, d in pairs)} duplicates), "
          f"{len(vectors)} vectors of {len(vectors[0])} numbers -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
