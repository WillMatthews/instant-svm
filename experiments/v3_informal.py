"""Build held-out informal tasks from a pinned OpenAssistant Conversations snapshot.

See docs/v3-real.md for attribution, licensing and provenance.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from experiments.v3_real import difficulty, key, words

SOURCE = "https://huggingface.co/datasets/OpenAssistant/oasst1"
REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
DIGEST = "bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e"
CREDIT = (
    f"OpenAssistant Conversations (OASST1), OpenAssistant contributors, {SOURCE}/tree/{REVISION}. "
    "Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0. "
    "Root prompts selected, whitespace normalised and labels added."
)
# Curated membership by row in the pinned train shard. None of these is a training task.
GROUPS = {
    "writing": [
        (
            "poetry",
            [1829, 26258, 31949, 41215, 41479, 43729, 62646, 84094],
            "The user wants an original poem, including a haiku, sonnet or limerick.",
            "Write verse",
            "Find requests to compose poetry.",
        ),
        (
            "fiction",
            [11214, 14891, 23174, 27384, 49733, 53956, 73827, 73955],
            "The user wants a complete fictional story, not just a plot suggestion.",
            "Tell me a story",
            "Detect requests to write narrative fiction in full.",
        ),
        (
            "jokes",
            [656, 12781, 16242, 30755, 31654, 61687, 66818, 72052],
            "The user wants a joke or a set of jokes.",
            "Tell a joke",
            "Select requests for punchline jokes, excluding humorous poems or stories.",
        ),
        (
            "planning",
            [23561, 25115, 26810, 40789, 47211, 67996, 70117, 79457],
            "The user wants help planning a story or learning how to write one.",
            "Fiction writing support",
            "Select writing advice, outlines, titles or story ideas rather than complete stories.",
        ),
    ],
    "computing": [
        (
            "python",
            [58, 837, 1401, 2681, 17510, 20708, 28190, 48174],
            "The user wants help writing or modifying Python code.",
            "Python implementation",
            "Pick requests for code in Python, including examples.",
        ),
        (
            "other_code",
            [628, 1045, 12965, 14032, 18434, 28338, 29331, 34538],
            "The user requests code in a specific language other than Python or shell scripting.",
            "Coding request excluding Python and shell scripts",
            "Find requests to implement something in a named programming language, excluding Python and shell scripts.",
        ),
        (
            "linux",
            [8190, 13194, 15383, 22237, 22899, 26471, 29639, 32064],
            "The user is asking about Linux or one of its distributions.",
            "Linux help",
            "Identify questions about the Linux operating system, including Ubuntu and Arch.",
        ),
        (
            "languages",
            [7595, 10215, 30767, 35283, 35493, 39175, 41571, 47888],
            "The user asks about programming languages or programming concepts without asking for an implementation.",
            "Programming theory or language choice",
            "Find conceptual questions about programming, including which language to learn or use.",
        ),
    ],
    "food": [
        (
            "meals",
            [2440, 17401, 34840, 42964, 50750, 58961, 71828, 79245],
            "The user wants a recipe for a savoury meal or asks how to prepare one.",
            "Savoury dishes",
            "Find requests for savoury meal recipes, excluding bread, sweets and drinks.",
        ),
        (
            "baking",
            [34123, 41948, 43370, 43680, 53722, 56999, 57681, 81904],
            "The user wants help baking bread, cakes or sweet rolls.",
            "Bread and cake baking",
            "Find baking requests for loaves or desserts.",
        ),
        (
            "drinks",
            [2364, 37875, 57108, 61530, 65066, 68863, 70596, 72089],
            "The question concerns beverages, their preparation or drinking liquids.",
            "Drinks",
            "Find questions about something to drink or the act of drinking.",
        ),
        (
            "incidental",
            [13660, 17707, 24326, 26381, 31052, 36131, 45572, 80604],
            "Food or drink is mentioned but the request is unrelated to preparing, eating or drinking it.",
            "Incidental food reference",
            "Find uses of food vocabulary in jokes, puzzles, fiction or figures of speech.",
        ),
    ],
    "science": [
        (
            "solar",
            [2766, 13322, 16980, 18936, 41364, 42952, 57286, 67947],
            "The user asks a factual question about the Sun, planets or moons in our Solar System.",
            "Solar System facts",
            "Select astronomy questions about our own planetary system, including Earth.",
        ),
        (
            "cosmos",
            [2815, 10648, 10812, 25259, 30120, 36561, 50788, 68712],
            "The user wants to know about stars, galaxies or the universe beyond our Solar System.",
            "Stars and cosmology",
            "Find questions about the wider cosmos, including stars and the origins of the universe.",
        ),
        (
            "quantum",
            [5606, 11599, 26970, 61962, 71406, 71725, 82766, 82974],
            "The user requests information about quantum physics.",
            "Quantum mechanics",
            "Include questions on quantum theory, tunnelling, gravity or entanglement in quantum physics.",
        ),
        (
            "culture",
            [6130, 13780, 17340, 47034, 49868, 56910, 63795, 65892],
            "The user refers to outer space in a creative, cultural or linguistic context.",
            "Space outside science",
            "Select space-themed prompts about stories, imagination, mythology or language.",
        ),
    ],
    "media": [
        (
            "books",
            [15932, 18318, 20040, 57791, 63458, 75990, 77218, 80148],
            "The user requests book recommendations, including textbooks.",
            "What to read",
            "Find people asking for titles of books to try.",
        ),
        (
            "screen",
            [13733, 20492, 26728, 32508, 35958, 48353, 79591, 81157],
            "The user wants a suggestion for what to watch or where to stream it.",
            "Viewing recommendations",
            "Select requests for film, anime or streaming service recommendations.",
        ),
        (
            "music",
            [4906, 10016, 13922, 29809, 35690, 39676, 42494, 60639],
            "The user is asking about existing songs, musical genres or listening to music.",
            "Music and songs",
            "Detect discussion or recommendations of music.",
        ),
        (
            "summary",
            [32883, 44723, 54601, 56147, 69606, 71427, 73042, 73754],
            "The user asks for a summary or the main ideas of a particular book, movie or TV show.",
            "Plot or book overview",
            "Select requests to explain what a named book, film or show is about.",
        ),
    ],
    "games": [
        (
            "chess",
            [3138, 12639, 24667, 32754, 58809, 70663, 81104, 82314],
            "The user asks to play chess or wants information about chess.",
            "Chess",
            "Find chess questions and invitations to play.",
        ),
        (
            "design",
            [14882, 17812, 28625, 28732, 39920, 54862, 65163, 69378],
            "The user is asking about designing or developing a video game.",
            "Game development",
            "Select requests about creating games, including code, assets and engines.",
        ),
        (
            "minecraft",
            [8071, 18948, 27204, 27566, 53742, 55051, 63600, 66760],
            "The user asks about gameplay in Minecraft.",
            "Minecraft player help",
            "Detect questions about how to play or progress in Minecraft.",
        ),
        (
            "other_games",
            [10508, 16737, 30724, 43464, 48000, 55778, 69123, 73255],
            "The user asks about existing video games or consoles other than Minecraft.",
            "Video game discussion excluding Minecraft",
            "Select questions about released games or consoles, excluding Minecraft and game development.",
        ),
    ],
}


def build(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError(f"Expected the OASST1 train shard at revision {REVISION}")
    columns = [
        "message_id",
        "parent_id",
        "role",
        "lang",
        "text",
        "review_result",
        "deleted",
        "synthetic",
    ]
    table = pq.read_table(path, columns=columns)
    seen = set()
    for domain, groups in GROUPS.items():
        family = f"oasst_{domain}"
        classes = {}
        for name, indices, *_ in groups:
            classes[name] = []
            for idx, row in zip(indices, table.take(indices).to_pylist(), strict=True):
                if (
                    row["role"] != "prompter"
                    or row["lang"] != "en"
                    or row["parent_id"]
                    or row["synthetic"]
                    or row["deleted"]
                    or not row["review_result"]
                ):
                    raise ValueError(f"Ineligible prompt at row {idx}")
                text = " ".join(row["text"].split())
                if text in seen:
                    raise ValueError(f"Duplicate prompt at row {idx}")
                seen.add(text)
                classes[name].append(
                    (
                        text,
                        f"{SOURCE}/viewer/default/train?row={idx}",
                        row["message_id"],
                    )
                )
        for name, _, *prompts in groups:
            pos = sorted(classes[name], key=lambda x: key(x[0]))
            neg = [
                ex
                for other, examples in classes.items()
                if name != other
                for ex in examples
            ]
            positive_tokens = [words(text) for text, *_ in pos]
            neg.sort(key=lambda x: (-difficulty(x, positive_tokens), key(x[0])))
            hard, easy = neg[: len(neg) // 2], neg[len(neg) // 2 :]
            yield {
                "domain": domain,
                "family_id": family,
                "task_id": f"{family}_{name}",
                "rule": name,
                "descriptions": prompts,
                "positives": [x[0] for x in pos],
                "hard_negatives": [x[0] for x in hard],
                "easy_negatives": [x[0] for x in easy],
                "source_urls": [x[1] for x in pos + hard + easy],
                "source_message_ids": [x[2] for x in pos + hard + easy],
                "license": "apache-2.0",
                "attribution": CREDIT,
            }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--source", type=Path, default=Path(".cache_multitask/oasst.parquet")
    )
    ap.add_argument("--output", type=Path, default=Path("evals/v3_informal.jsonl"))
    args = ap.parse_args()
    tasks = list(build(args.source))
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in tasks)
    )
    print(len(tasks), "tasks,", len(GROUPS), "families,", args.output)


if __name__ == "__main__":
    main()
