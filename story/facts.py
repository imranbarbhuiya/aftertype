"""Randomized training scenes for associative retrieval."""

from random import Random

import numpy as np

from story import PERIOD, memory
from story.association import COLORS
from story.depth import NAMES

# fmt: off
ANIMALS = ["girl", "boy", "puppy", "dog", "cat", "bear", "fish", "lion", "duck", "mouse", "pig",
    "bird", "frog", "bunny", "kitten", "fox", "turtle", "cow", "rabbit", "horse", "snake",
    "monkey", "elephant"]
ITEMS = ["apple", "bag", "ball", "balloon", "basket", "bell", "bike", "blanket", "boat", "book",
    "bowl", "box", "car", "coat", "cookie", "cup", "doll", "dress", "drum", "flower", "gift",
    "hat", "key", "kite", "map", "picture", "plane", "ring", "robot", "rope", "scarf", "shell",
    "shirt", "spoon", "stick", "stone", "teddy", "toy", "train", "truck", "watch"]
PLACES = ["house", "yard", "bed", "fence", "shop", "rock", "tree", "bench", "hill", "door",
    "park", "road", "lake", "river", "garden", "table", "chair", "farm", "school", "barn",
    "forest", "window"]
CONTAINERS = ["jar", "bottle", "pocket", "cage", "basket", "box", "bag", "closet", "bucket",
    "bowl"]
# fmt: on


def scenes(data, count=49152, seed=7721, *, follow_up=False):
    """Write random facts, an unrelated passage, then ask about one item.

    Choose the subject at random, then shuffle the facts.
    The bridges contain no candidate names or objects. Only the last token
    supplies a label. No evaluation examples or corpus suffixes are read here.
    """
    rng = Random(seed)
    ids = {word: i for i, word in enumerate(data["words"])}
    ids["."] = PERIOD
    bridges = [
        "it was a beautiful day .",
        "a little wind came and went .",
        "they had a good time together .",
        "it was time to go home .",
        "soon they were all happy again .",
        "no one was ready to sleep .",
        "then it began to rain .",
        "after a while the sun came out .",
        "it was very late .",
        "they liked to sing and play together .",
        "all the children went outside .",
        "the sky was bright .",
        "they played for a long time .",
        "then they had some lunch .",
        "everyone was having fun .",
        "it was getting dark .",
    ]
    result = np.zeros((count, memory.HISTORY + 1), dtype=np.int16)
    for row in result:
        n = rng.choice([2, 2, 2, 3])
        names, traits, pets, things, sites = (
            rng.sample(pool, n) for pool in (sorted(NAMES), COLORS, ANIMALS, ITEMS, PLACES)
        )
        key = rng.randrange(n)
        case = rng.randrange(12)
        animal = rng.choice(ANIMALS)
        trait = rng.choice(COLORS)
        if case < 2:
            keys = (
                (pets if rng.random() < 0.7 else things)
                if case == 0
                else [f"{c} {animal}" for c in traits]
            )
            values = names
            fact = rng.choice(
                [
                    "a {} called {}",
                    "the {} was named {}",
                    "a {} named {}",
                    "the {} was called {}",
                    "the {} was {}",
                    "the {} had the name {}",
                    "{1} was the {0}",
                ]
            )
            ask = rng.choice(
                [
                    "the {} was named",
                    "the {} is called",
                    "the name of the {} is",
                    "they called the {}",
                    "the {} was called",
                    "the {} had the name",
                    "she said the name of the {} was",
                    "the {} was",
                    "i know the name of the {} . it is",
                    "she named the {}",
                    "he gave the {} a name . he called it",
                ]
            )
        elif case in (2, 3):
            keys, values = names, things
            adjective = trait + " " if case == 2 else ""
            fact = (
                rng.choice(
                    [
                        "{} had a ",
                        "{} liked the ",
                        "{} took a ",
                        "{} found a ",
                        "{} wanted a ",
                        "{} lost a ",
                    ]
                )
                + adjective
                + "{}"
            )
            ask = (
                rng.choice(
                    [
                        "{} went to find the",
                        "{} wanted the",
                        "{} took the",
                        "{} went back for the",
                        "{} had a",
                        "{} went to get a",
                        "{} looked for the",
                        "{} went home with a",
                        "{} came back to get his",
                        "{} came to get her",
                    ]
                )
                + " "
                + adjective
            ).strip()
        elif case in (6, 7, 8):
            keys, values = names, things
            verb = rng.choice(
                ["got", "found", "lost", "had", "liked", "made", "took", "wanted", "saw"]
            )
            adj = rng.choice(["", "", "toy ", "new ", "little ", trait + " "])
            fact = rng.choice(
                [
                    "{0} " + verb + " a " + adj + "{1}",
                    "{0} " + verb + " the " + adj + "{1}",
                    "{0} " + verb + " a {1} in the house",
                    "a {1} for {0}",
                    "a {1} was for {0}",
                    "mom gave {0} a {1}",
                    "{0} kept a {1}",
                ]
            )
            ask = rng.choice(
                [
                    "the thing {} " + verb + " was the",
                    "i saw what {} " + verb + " . it was a",
                    "{} " + verb + " a " + adj,
                    "we all knew what {} " + verb + " . it was the",
                    "she gave {} the",
                    "they gave {} a",
                    "the gift for {} was the",
                    "it was time for {} to play with the",
                    "{} was looking for his",
                    "{} ran back to get her",
                    "{} took out the",
                    "{} had a gift . it was a",
                    "{} went out and came back with a",
                    "the toy for {} was a",
                    "{} was so happy . she had a",
                    "{} had something . it was a",
                    "they saw the thing that {} " + verb + " . it was a",
                    "{} went home to play with the " + adj,
                    "{} showed them his",
                    "{} wanted to show everyone her",
                    "the " + adj + "thing {} " + verb + " was a",
                ]
            )
        elif case == 9:
            keys, values = rng.choice([things, pets]), traits
            fact = rng.choice(
                [
                    "the {0} was {1}",
                    "the {1} {0}",
                    "they made the {0} {1}",
                    "she had a {1} {0}",
                    "he saw a {1} {0}",
                ]
            )
            ask = rng.choice(
                [
                    "the color of the {} is",
                    "they looked at the {} . it was",
                    "the {} was",
                    "the {} was the color",
                    "she made the {}",
                    "he knew the color of the {} . it was",
                    "she liked the {} . it was",
                ]
            )
        elif case == 10:
            keys, values = rng.choice([things, pets]), sites
            prep = rng.choice(["near", "by", "under", "in", "on"])
            fact = "the {} was " + prep + " the {}"
            ask = rng.choice(
                [
                    "she saw the {} " + prep + " the",
                    "the {} was " + prep + " the",
                    "he found the {} " + prep + " the",
                    "the {} was there . it was " + prep + " the",
                ]
            )
        elif case == 4:
            keys, values = traits, things
            fact = rng.choice(["i saw a {} {}", "they found a {} {}", "there was a {} {}"])
            ask = rng.choice(["she wanted the {}", "he took the {}", "they liked the {}"])
        elif case == 11:
            keys = rng.sample(CONTAINERS, n)
            values = rng.sample(sorted(set(ITEMS).difference(CONTAINERS)), n)
            desc = rng.choice(["", "toy ", trait + " "])
            fact = rng.choice(
                [
                    "the " + desc + "{1} was inside the {0}",
                    "i put a " + desc + "{1} in the {0}",
                    "a " + desc + "{1} was in the {0}",
                ]
            )
            ask = (
                rng.choice(
                    [
                        "inside the {} was a ",
                        "she opened the {} and saw the ",
                        "he found in the {} a ",
                        "in the {} there was a ",
                        "they looked inside the {} . there was a ",
                    ]
                )
                + desc
            )
        else:
            keys, values = sites, things
            prep = rng.choice(["near", "by", "under", "in"])
            desc = rng.choice(["", "toy ", trait + " "])
            fact = "a " + desc + "{1} was " + prep + " the {0}"
            ask = (prep + " the {} was a " + desc).strip()
        parts = [fact.format(k, v) for k, v in zip(keys, values, strict=True)]
        rng.shuffle(parts)
        join = rng.choice([" . ", " . ", " and "])
        opening = (join.join(parts) + " .").split()
        question = ask.format(keys[key]).split()
        gap = []
        length = rng.randint(18, memory.HISTORY - len(opening) - len(question))
        for s in rng.sample(bridges, len(bridges)):
            if len(gap) + len(s.split()) <= length:
                gap.extend(s.split())
        if len(gap) < 17:
            gap = [
                "they",
                "had",
                "a",
                "good",
                "time",
                "together",
                ".",
                "it",
                "was",
                "a",
                "beautiful",
                "day",
                ".",
                "it",
                "was",
                "very",
                "late",
                ".",
            ]
        tokens = opening + gap + question + [values[key]]
        if follow_up:
            # After the answer, avoid pulling another object into the same slot.
            tokens = (tokens + [rng.choice([".", "and", "but", "to"])])[-len(row) :]
        row[-len(tokens) :] = [ids[w] for w in tokens]
    return result
