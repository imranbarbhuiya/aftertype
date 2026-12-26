# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""A second, separately written set of ownership swaps, scored before sampling.

Each story stands alone. Swap only the first two answers, ask about both people,
and check the unchanged recipient when there is a third. Keep these stories out
of training and model selection.
"""

import argparse
from collections import Counter

import numpy as np

import checkpoint
from compare_associations import report, score
from stories import tokenize
from story import UNKNOWN
from story.depth import CONTEXT
from story.memory import HISTORY, MAX_CHARS

STORIES = (
    (
        "Lisa Mia",
        "cup bowl",
        (
            "Lisa made a {0} out of clay. Mia made a {1}. They left their work on the table to dry. "
            "The next morning the clay was hard. The children got some paint and put paper on the floor. "
            "They wanted to make their things look pretty. {who} used blue paint on her"
        ),
    ),
    (
        "Sam Joe",
        "hat scarf",
        (
            "Before the children went out in the snow, Dad gave Sam a warm {0} and Joe a warm {1}. "
            "They made a big snowman with a long nose and two little eyes. Then they ran up a "
            "hill and went down the other side. By the time they got home they were very cold. "
            "{who} took off his wet"
        ),
    ),
    (
        "Lucy Ann Jane",
        "bear bunny duck",
        (
            "Grandma had three soft toys. The {2} was for Jane, the {0} was for Lucy and the {1} "
            "was for Ann. The children hugged Grandma and thanked her. They played together all day. "
            "When the moon came out, Mom told them it was time to go to bed. Each girl took her "
            "new toy with her. {who} went to sleep with her little"
        ),
    ),
    (
        "Tim Max",
        "apple orange",
        (
            "Tim got an {0} for his snack. Max got an {1} for his. They were not hungry, so "
            "they went to the park. First they played on the swings. Then they had a race to see "
            "who could run faster. They sat down under a tall tree to rest and eat. {who} took "
            "a big bite of his"
        ),
    ),
    (
        "Sue Amy",
        "ring coin",
        (
            "In a box under the bed Sue found a {0} and Amy found a {1}. Mom said they could each "
            "keep the shiny thing they had found. She told them how much she loved to play in "
            "that room when she was a little girl. The children listened to her story. Then they "
            "put the box back. {who} still had the shiny"
        ),
    ),
    (
        "Ben Jack Fred",
        "kite balloon plane",
        (
            "At the fair Ben picked a red {0}. Fred picked a red {2}. Jack picked a red {1}. "
            "They went to a field behind the school to play. There was a lot of wind that day. "
            "The leaves went up in the air and the trees made a loud noise. Each boy held on "
            "tight to his toy. The toy {who} picked was a red"
        ),
    ),
    (
        "Mom Dad",
        "soup pizza",
        (
            "Mom wanted {0} for dinner. Dad wanted {1}."
            " A man came to their table with the food they had asked for. He did not know what "
            "to give to each of them. He looked at the two people and asked them to tell him again. "
            "{who} smiled and asked for the"
        ),
    ),
    (
        "Sara Anna",
        "star heart",
        (
            "Sara drew a {0} on a piece of paper and Anna drew a {1} on another. Their teacher "
            "put the two pictures on the wall next to the door. Every time a friend came into "
            "the room they stopped to look. Everyone liked the pictures. The thing {who} drew was a"
        ),
    ),
    (
        "Tom Bob John",
        "frog turtle fish",
        (
            "John had a pet {2}. Tom had a pet {0} and Bob had a pet {1}. The children wanted to "
            "show their animals to the other children at school. Their teacher said the animals "
            "would be scared. She had a better idea. They could take pictures and take the "
            "pictures to school. Each boy showed the teacher a picture of his pet. {who} showed "
            "a picture of a"
        ),
    ),
    (
        "Lily Emma",
        "coat dress",
        (
            "The wind took a {0} from Lily and a {1} from Emma. The children ran after their clothes. "
            "The wind was too fast for them. A kind man saw what happened and stopped to help. "
            "Soon he came back with both things in his hands. He gave {who} back her"
        ),
    ),
    (
        "Sally Luna",
        "bell drum",
        (
            "Sally took a {0} into the room. Luna came in with a {1}. All the other children "
            "sat down on the floor. The teacher told them to close their eyes and listen. The "
            "children took turns making music. Everyone knew the sound of the two things. "
            "The one {who} brought was a"
        ),
    ),
    (
        "Amy Jen Lucy",
        "doll puzzle book",
        (
            "A {0} for Amy, a {1} for Jen and a {2} for Lucy. Dad put each gift in a bag. "
            "He put a name on each one. Then he went to get the children. They came running into "
            "the room and sat next to him. They could not wait to see what was inside. "
            "{who} opened her bag and found a"
        ),
    ),
    (
        "Ben Tim",
        "bottle jar",
        (
            "Ben had some water in a {0}. Tim had some in a {1}. They went for a long walk in "
            "the woods. They followed a little path until they came to a river. A family of "
            "ducks was swimming in the water. The children sat on a rock to watch. It was hot "
            "and they were thirsty. {who} took a drink from his"
        ),
    ),
    (
        "Sara Bella",
        "map letter",
        (
            "The little boy gave a {0} to Sara and a {1} to Bella. He asked them to keep the "
            "paper safe for him. Then he ran home to get his dog. A long time went by. The "
            "children waited by the gate and talked about what they would do that day. The paper "
            "he gave to {who} was a"
        ),
    ),
    (
        "Max Sam Joe",
        "train truck boat",
        (
            "At the party Max won a little {0}. Sam won a little {1}. Joe won a little {2}. "
            "They put their toys away to play a game. First they had to find all the balls "
            "hidden in the yard. Then they had to count them. It was hard work but everyone "
            "had fun. After the game they went to get their toys. {who} had won a little"
        ),
    ),
    (
        "Mia Lily",
        "castle tower",
        (
            "Mia used her blocks to build a {0}. With the other blocks Lily made a {1}. "
            "A baby came into the room. He wanted to play too. He walked over to the children "
            "and started to take the blocks. They gave him some blocks of his own and "
            "helped him make something small. The thing {who} made was a"
        ),
    ),
    (
        "Tom Jerry",
        "lion fox",
        (
            "For the play Tom had a toy {0} and Jerry had a toy {1}. Each boy "
            "made a long tail for his toy. They stood behind the door and waited for the music to start. "
            "All their friends were there to watch. The teacher told them to come out one "
            "at a time. {who} came out first. He held up his toy"
        ),
    ),
    (
        "Anna Sue Emma",
        "flower leaf stick",
        (
            "Anna picked up a {0} in the garden. Emma found a {2} and Sue found a {1}. The "
            "children took their things inside. Mom put some paper on the table and asked them "
            "to draw what they had found. They got their crayons and started to work. "
            "On the paper next to {who} was a picture of a"
        ),
    ),
    (
        "Jack Fred",
        "cow pig",
        (
            "Jack lived on a small farm with his {0}. Fred lived on a big farm with his {1}. "
            "Every morning the two friends met by the fence to talk. One day they heard a "
            "strange noise. It was coming from the barn. The children ran back home "
            "to make sure their animals were safe. {who} went to find his"
        ),
    ),
    (
        "Jane Ann",
        "shell stone",
        (
            "A shiny {0} was all that Jane took home from the beach. Ann took home a shiny {1}. "
            "Many days later they looked at the things they had found in the sand. They "
            "remembered the sun and the little fish in the water. They wished they could "
            "go back to the sea. {who} held her shiny"
        ),
    ),
    (
        "Lucy Lisa Sara",
        "cake cookie pie",
        (
            "Dad made a {1} for Lisa. He made a {2} for Sara and a {0} for Lucy. The kitchen "
            "smelled so good that the children came in to see what he was doing. He asked them "
            "to clean their hands and sit down. He gave each girl her "
            "treat. On the plate he gave {who} was a"
        ),
    ),
    (
        "Tim Ben",
        "net rope",
        (
            "The man gave Tim a {0} to hold. He gave Ben a {1}. The children sat in the boat and "
            "watched the water. They saw something move under the boat. The man told them "
            "to be very quiet. He put his hand out and asked each boy to give back what "
            "he was holding. {who} gave him the"
        ),
    ),
    (
        "Bob Sam",
        "bike car",
        (
            "It was time to go home. Bob went to get his {0} and Sam went to get his {1}. "
            "They had left them outside the store. When the children got to the door it was "
            "wet and cold. They waited inside until the sun came out. Then they went home. "
            "The one {who} had left outside was his"
        ),
    ),
    (
        "Amy Mia Lily",
        "mirror key spoon",
        (
            "In the story Amy had a magic {0}, Mia had a magic {1} and Lily had a magic {2}. "
            "The three friends went into a dark cave. They heard someone crying for help. "
            "It was a little bird with a broken leg. It could not fly home. Each girl "
            "tried to help with the magic thing she had. First they tried the one that "
            "{who} had. It was a magic"
        ),
    ),
)


def benchmark(kind):
    if kind == "experts":
        import expert_stories as model

        options = {}
    elif kind == "objects":
        import object_stories as model

        options = {}
    elif kind == "memory":
        import memory_stories as model

        options = {}
    else:
        import association_stories as model

        options = {"associations": kind == "on"}
    data = model.load()
    params, words = checkpoint.decode(data["weights"]), data["words"]
    total = Counter()
    seen = set()
    for number, (people, answers, story) in enumerate(STORIES, 1):
        names, values = people.split(), answers.split()
        targets = [words.index(word) for word in values]
        swapped = [values[1], values[0], *values[2:]]
        probs = []
        for name in names:
            pair = [story.format(*assignment, who=name) for assignment in (values, swapped)]
            ids = [model_token_ids(text, words) for text in pair]
            left, right = ids
            edits = [i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]
            if (
                any(text in seen or len(text) > MAX_CHARS for text in pair)
                or Counter(left) != Counter(right)
                or len(edits) != 2
                or {left[i] for i in edits} != set(targets[:2])
                or len(left) > HISTORY
                or UNKNOWN in left
                or any(left.count(t) != 1 or t in left[-CONTEXT:] for t in targets)
            ):
                raise ValueError(f"Invalid transfer group {number}")
            seen.update(pair)
            probs.append([model.predict(params, words, s, limit=1, **options)[0][1] for s in pair])
        total.update(score(np.asarray(probs), targets))
    report(kind, total)
    n = total["controls"]
    print(
        f"Unchanged third role: top-1 changed {total['changed']}/{n}, "
        f"both choices correct {total['retained']}/{n}, mean total variation {total['tv'] / n:.4f}."
    )


def model_token_ids(prompt, words):
    # Count before truncation so a too-long test cannot silently pass.
    return tokenize(words, prompt, context=MAX_CHARS, max_chars=MAX_CHARS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("memory", "off", "on", "objects", "experts", "all"),
        default="all",
    )
    args = parser.parse_args()
    for kind in ("memory", "off", "on", "objects", "experts"):
        if args.model in ("all", kind):
            benchmark(kind)
