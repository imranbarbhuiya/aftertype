"""Demonstrate changing a relation while holding the word counts fixed."""

from story import memory_ui

OPENING = (
    "Lily had a blue kite. Mia had a blue ball. They went to the park to play. "
    "It was a sunny day and the birds were singing. They ran and jumped in the grass. "
    "When it was time to go home, Lily went to get her blue"
)


def customize(fields):
    memory_ui.customize(
        fields,
        "</p><p>With Associations on, the model compares up to 12 recent tokens with clues near earlier mentions. "
        "For example, Lily near kite can raise the odds of kite when Lily comes up again. "
        "When a new sentence has one to four words, the query can include the previous sentence. "
        "It looks up to five tokens either side of the latest mention, stopping at periods. "
        "That mention must be 18 to 128 tokens back. An underline shows which mention raised "
        "the top prediction’s score. Similar clues can still confuse it.",
    )
    fields.update(
        TITLE="Associative memory",
        OPENING=OPENING,
        HELP="Change the last Lily to Mia. Watch the first prediction, then turn off Associations.",
        NAME_CONTROL='<label class="reduce"><input id="associations" type="checkbox" checked>Associations</label>'
        + fields["NAME_CONTROL"],
        EXTRA_CONTROLS=fields["EXTRA_CONTROLS"] + " + 2048 * var(--linked,0)",
        TRAINING="The association layer learned from randomized questions and stories. The base model learned from passages",
    )
