"""Turns a Visitor's question into a keyword query for the search index (SQLite FTS5)."""

import re
import unicodedata

NO_WORDS = '""'  # a query that matches nothing; an empty one is an error

# English only, like the embedding model. BM25 favours words that are rare in the Notes, and in a
# small Knowledge base these can be rare too: "about" would then count as much as a product name.
COMMON_WORDS = frozenset(
    """
    a about am an and any are as at be been but by can could d did do does for from had has have
    he her hers him his how i if in into is it its ll m me my of on or our re s she should so some
    t tell than that the their them then there these they this those to ve was we were what when
    where which who whom whose why will with would you your
    """.split()
)


def keyword_query(question: str) -> str:
    """Match any word of the question that is not a common one.

    "v2.1" is searched as the phrase "v2 1" and as its words, so an exact match scores best but
    "Harbour's" still finds Harbour. Only letters, digits and underscores get in, so a Visitor
    cannot write FTS5 syntax.
    """
    text = unicodedata.normalize("NFC", question).lower()  # \w does not match a separate accent
    groups = [re.findall(r"\w+", part) for part in text.split()]
    words = [word for group in groups for word in group if word not in COMMON_WORDS]
    phrases = [" ".join(group) for group in groups if not COMMON_WORDS.issuperset(group)]
    terms = dict.fromkeys([*phrases, *words])  # a single word is in both lists
    return " OR ".join(f'"{term}"' for term in terms) or NO_WORDS
