"""Recreate the interaction–MiniLM null figure outside the analysis notebook."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from adaptation_semantics import (
    MEDIUMS, MODEL_ID, MODEL_REVISION, MIN_WORDS, dialogue_passages,
    encode_profiles, load_encoder,
)
from analyse import read_project
from final_slide import BOOK, FILM, INK, PAPER, SECONDARY, GRID, BASELINE
from figures import SERIF, save, text


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "interaction_language"
OUTPUT_NAME = "10_interaction_similarity_network_null"
N_PERMUTATIONS = 1999
SEED = 2805


def make_pairs(stories, blocks, counts, pair_rows, model_dir=None):
    """Build eligible story-level dyads with MiniLM cosine and turn-switch counts."""
    casts = {
        story["story"]: [name for name in story["characters"] if all(
            name in counts[story["story"], medium]
            and counts[story["story"], medium][name].total() >= MIN_WORDS
            for medium in MEDIUMS
        )]
        for story in stories
    }
    model, tokenizer = load_encoder(model_dir)
    passages = {}
    for story in stories:
        sid = story["story"]
        passages.update(dialogue_passages(blocks, sid, casts[sid], tokenizer))
    profiles = encode_profiles(model, tokenizer, passages)

    pairs_by_story = defaultdict(list)
    for row in pair_rows:
        pairs_by_story[int(row["story"])].append(row)

    result = []
    for story in stories:
        sid = story["story"]
        names = casts[sid]
        vectors = {
            medium: np.stack([profiles[sid, medium, name] for name in names])
            for medium in MEDIUMS
        }
        similarities = {
            medium: np.clip(vectors[medium] @ vectors[medium].T, -1, 1)
            for medium in MEDIUMS
        }
        index = {name: i for i, name in enumerate(names)}
        for row in pairs_by_story[sid]:
            a, b = row["character_a"], row["character_b"]
            if a not in index or b not in index:
                continue
            i, j = index[a], index[b]
            for medium in MEDIUMS:
                result.append({
                    "story_id": sid,
                    "story": story["title"],
                    "medium": medium,
                    "character_a": a,
                    "character_b": b,
                    "exchanges": int(row[f"{medium.lower()}_switches"]),
                    "cosine_similarity": float(similarities[medium][i, j]),
                })
    return result


def story_correlations(pair_table):
    rows = []
    groups = defaultdict(list)
    for row in pair_table:
        groups[row["story_id"], row["story"], row["medium"]].append(row)
    for (sid, story, medium), group in groups.items():
        rho = spearmanr([r["exchanges"] for r in group],
                        [r["cosine_similarity"] for r in group]).statistic
        rows.append({"story_id": sid, "story": story, "medium": medium,
                     "rho": float(rho), "pairs": len(group)})
    return rows


def summarize_correlations(correlations):
    values = {}
    for medium in MEDIUMS:
        group = [r for r in correlations if r["medium"] == medium]
        rho = np.clip(np.array([r["rho"] for r in group]), -.999999, .999999)
        weights = np.maximum(np.array([r["pairs"] for r in group]) - 3, 1)
        values[medium] = float(np.tanh(np.average(np.arctanh(rho), weights=weights)))
    values["Film minus book"] = values["Films"] - values["Books"]
    return values


def permute_profiles(pair_table, rng):
    shuffled = [dict(row) for row in pair_table]
    groups = defaultdict(list)
    for i, row in enumerate(shuffled):
        groups[row["story_id"], row["medium"]].append(i)
    for indices in groups.values():
        group = [shuffled[i] for i in indices]
        names = sorted({r["character_a"] for r in group} | {r["character_b"] for r in group})
        mapping = dict(zip(names, rng.permutation(names)))
        scores = {
            frozenset((row["character_a"], row["character_b"])): row["cosine_similarity"]
            for row in group
        }
        for row_index in indices:
            row = shuffled[row_index]
            shuffled[row_index]["cosine_similarity"] = scores[
                frozenset((mapping[row["character_a"]], mapping[row["character_b"]]))
            ]
    return shuffled


def make_null(pair_table):
    rng = np.random.default_rng(SEED)
    null_rows = {"Books": [], "Films": [], "Film minus book": []}
    for iteration in range(N_PERMUTATIONS):
        shuffled = permute_profiles(pair_table, rng)
        summary = summarize_correlations(story_correlations(shuffled))
        for metric, value in summary.items():
            null_rows[metric].append(value)
    return {metric: np.asarray(values) for metric, values in null_rows.items()}


def randomization_p(null_values, observed):
    null_values = np.asarray(null_values)
    center = null_values.mean()
    return (1 + np.sum(np.abs(null_values - center) >= abs(observed - center))) / (len(null_values) + 1)


def draw_null_panel(ax, draws, observed, title, fill, *, p_value, xlim=None):
    low, high = (float(draws.min()), float(draws.max())) if xlim is None else xlim
    bins = np.linspace(low, high, 35)
    counts, _, bars = ax.hist(draws, bins=bins, density=True, edgecolor=PAPER,
                              linewidth=1.0, zorder=2)
    peak = max(counts) if len(counts) else 1
    for bar, mass in zip(bars, counts):
        bar.set_facecolor(fill)
        bar.set_alpha(.42 + .45 * mass / peak)
    mean = float(np.mean(draws))
    ax.axvline(mean, color=BASELINE, linewidth=1.4, linestyle=(0, (3, 3)), zorder=3)
    observed_inside = low <= observed <= high
    if observed_inside:
        ax.axvline(observed, color=INK, linewidth=2.3, zorder=4)
    ax.set_facecolor(PAPER)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", colors=SECONDARY, labelsize=9, length=0, pad=5)
    ax.grid(axis="y", color=GRID, linewidth=.65, alpha=.8, zorder=0)
    ax.set_xlim(low, high)
    ax.set_yticks([])
    ax.set_title("")
    ax.set_xlabel("Within-story Spearman rho", fontsize=10, color=SECONDARY, labelpad=7)


def render(out, observed, null):
    fig = plt.figure(figsize=(40 / 3, 7.5), facecolor=PAPER)
    text(fig, .048, .935, "Frequent dialogue partners speak more alike", 27, INK,
         fontfamily=SERIF, weight="bold")
    text(fig, .049, .881,
         "Observed pairwise associations against shuffled character-language profiles",
         13, SECONDARY)

    positions = [(.055, BOOK, "Books"), (.372, FILM, "Films"), (.689, "#a99bb6", "Film minus book")]
    for left, fill, metric in positions:
        observed_inside = float(null[metric].min()) <= observed[metric] <= float(null[metric].max())
        status = "" if observed_inside else " · outside null range"
        text(fig, left + .138, .797, metric, 15, INK, ha="center", weight="bold")
        text(fig, left + .138, .750,
             f"Observed {observed[metric]:+.3f}{status}   ·   p = {randomization_p(null[metric], observed[metric]):.4f}",
             9.4, INK, ha="center", weight="bold")
        text(fig, left + .138, .718, f"Null mean {np.mean(null[metric]):+.3f}",
             9.2, SECONDARY, ha="center")
        ax = fig.add_axes([left, .286, .276, .39], facecolor=PAPER)
        draw_null_panel(ax, null[metric], observed[metric], metric, fill,
                        p_value=randomization_p(null[metric], observed[metric]))

    fig.add_artist(plt.Line2D([.048, .952], [.193, .193], transform=fig.transFigure,
                             color=GRID, linewidth=.8))
    text(fig, .049, .151,
         "Each draw shuffles whole language profiles among characters within a story and medium; the observed network stays fixed.",
         10.4, SECONDARY)
    text(fig, .049, .112,
         "Dashed line = null mean; solid line = observed value when within the null range. Values beyond the null range are stated above each panel.",
         10.4, SECONDARY)
    text(fig, .049, .073,
         "Unit: unordered character pair · Interaction: adjacent speaker switches · Similarity: MiniLM cosine · 1,999 permutations",
         10.4, SECONDARY)
    save(fig, out, OUTPUT_NAME)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--model-dir", type=Path,
                        help="Local pinned MiniLM checkpoint directory; useful without network access.")
    args = parser.parse_args()
    stats = json.loads((args.results_dir / "statistics.json").read_text(encoding="utf-8"))
    with (args.results_dir / "matched_pairs.csv").open(encoding="utf-8", newline="") as source:
        pair_rows = list(csv.DictReader(source))
    blocks, counts, _, _ = read_project(ROOT)
    print(f"Encoding {MODEL_ID} at pinned revision {MODEL_REVISION}…", flush=True)
    pairs = make_pairs(stats["stories"], blocks, counts, pair_rows, args.model_dir)
    observed = summarize_correlations(story_correlations(pairs))
    print("Recomputing the notebook's 1,999 network-preserving permutations…", flush=True)
    null = make_null(pairs)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    with (args.results_dir / f"{OUTPUT_NAME}_draws.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["permutation", "Books", "Films", "Film minus book"])
        writer.writerows(zip(range(N_PERMUTATIONS), null["Books"], null["Films"], null["Film minus book"], strict=True))
    with (args.results_dir / f"{OUTPUT_NAME}_summary.json").open("w", encoding="utf-8") as target:
        json.dump({"observed": observed,
                   "null_mean": {m: float(null[m].mean()) for m in observed},
                   "p_values": {m: randomization_p(null[m], observed[m]) for m in observed},
                   "n_permutations": N_PERMUTATIONS, "seed": SEED,
                   "model": MODEL_ID, "model_revision": MODEL_REVISION}, target, indent=2)
    render(args.results_dir, observed, null)
    for metric in observed:
        print(f"{metric}: observed {observed[metric]:+.3f}, null mean {null[metric].mean():+.3f}, "
              f"p={randomization_p(null[metric], observed[metric]):.4f}")
    print(f"Saved {OUTPUT_NAME}.png, .svg, draws.csv, and summary.json to {args.results_dir}")


if __name__ == "__main__":
    main()
