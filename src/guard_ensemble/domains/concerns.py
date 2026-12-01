"""Group domains that cite the same passage of an entry.

One sentence claimed by several domains is one concern, not several. The
multi-domain escalation rule in `tiers._escalate` counts concerns, not
domains, so that spillover between domains cannot raise an entry on its own.
"""

import re

NGRAM = 4


def normalised_words(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", text.lower()).split())


def word_grams(words: list[str]) -> set[str]:
    if len(words) < NGRAM:
        return {" ".join(words)} if words else set()
    return {
        " ".join(words[start : start + NGRAM])
        for start in range(len(words) - NGRAM + 1)
    }


def quote_grams(quotes: list[str], text: str) -> set[str]:
    """Word n-grams of the quotes that occur in the entry. Without such a
    quote (none, or an invented one: the model sometimes copies the schema's
    example), the whole entry's: the claim can't show a separate concern."""
    entry = normalised_words(text)
    found = [quote for quote in map(normalised_words, quotes) if quote and quote in entry]
    return word_grams((" ".join(found) if found else entry).split())


def group_domains(quotes_by_domain: dict[str, list[str]], text: str) -> list[list[str]]:
    """Group the domains whose quotes share an n-gram. Grouping is transitive:
    if A overlaps B and B overlaps C, all three are one concern."""
    grams = {domain: quote_grams(quotes, text) for domain, quotes in quotes_by_domain.items()}
    groups: list[list[str]] = []
    for domain in quotes_by_domain:
        overlapping = [
            group for group in groups if any(grams[domain] & grams[other] for other in group)
        ]
        merged = [other for group in overlapping for other in group] + [domain]
        groups = [group for group in groups if group not in overlapping] + [merged]
    return groups