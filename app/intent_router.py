"""
Intent router: classifies each incoming query into one of four categories.

Deliberately NOT using an LLM call for this classification -- that would add
another ~minutes-long CPU inference round-trip just to decide where to route
a query, which defeats the purpose of routing in the first place. Instead,
this uses fast, deterministic keyword/pattern matching. Less flexible than an
LLM classifier, but instant and free, and accurate enough for a clear,
well-scoped demo with distinct query types.
"""
import re

INTENT_TOOL = "tool"
INTENT_NASA = "nasa"
INTENT_RAG = "rag"
INTENT_GENERAL = "general"

TOOL_PATTERNS = [
    r"\borbital period\b",
    r"\borbital velocity\b",
    r"\bhow (?:fast|long).*orbit",
    r"\bkepler",
]

NASA_PATTERNS = [
    r"\bastronomy picture of the day\b",
    r"\bapod\b",
    r"\bpicture of the day\b",
    r"\btoday'?s (?:space|astronomy) (?:image|picture|photo)\b",
]


def classify_intent(query):
    """
    Returns one of INTENT_TOOL, INTENT_NASA, INTENT_RAG, INTENT_GENERAL.

    Order matters: check the most specific patterns (tool, NASA) before
    falling back to RAG, and only fall back to general chat if the query
    seems to need no domain knowledge at all (e.g. greetings).
    """
    query_lower = query.lower()

    for pattern in TOOL_PATTERNS:
        if re.search(pattern, query_lower):
            return INTENT_TOOL

    for pattern in NASA_PATTERNS:
        if re.search(pattern, query_lower):
            return INTENT_NASA

    # Only treat as general chat if the whole query is short -- a greeting
    # prefix on a longer real question (e.g. "hello, how does dark matter
    # work?") should still route to RAG, not get swallowed as small talk.
    word_count = len(query_lower.split())
    if word_count <= 4:
        general_chat_patterns = [
            r"^\s*(hi|hello|hey)\b",
            r"^\s*(thanks|thank you|bye|goodbye)\b",
        ]
        for pattern in general_chat_patterns:
            if re.match(pattern, query_lower):
                return INTENT_GENERAL

    return INTENT_RAG
