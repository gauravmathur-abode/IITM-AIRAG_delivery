"""The structured-output contract — one declared schema the model must fill.

Why tool-calling rather than prompt-and-parse
---------------------------------------------
Week 4 walked three approaches. Asking for JSON in the prompt and calling
``json.loads`` works right up until the model wraps its reply in a markdown
fence or a polite preamble, at which point parsing dies at character 0 —
intermittently, so it passes every test and breaks in production. JSON mode
fixes the *parseability* but guarantees nothing about the *fields*.

Tool-calling declares the schema to the provider, which enforces it server-side.
There is no prose to strip and no field to hope for. That is why it is the
default here.

Field rationale
---------------
``content``
    The answer itself.
``confidence``
    The model's own 0–1 estimate. Treat it as a *self-report*, not a calibrated
    probability — useful for ranking and for flagging answers to review, not as
    ground truth about correctness.
``sources``
    Citations. Optional by default (see ``Settings.require_sources``): until the
    retrieval corpus lands in Week 8 there is nothing real to cite, and a model
    told citations are mandatory will invent plausible ones.
``sentiment``
    Constrained by ``enum`` to exactly three values, so downstream code can
    branch on it without normalising free text.
``translation``
    A translation of ``content`` into ``Settings.translation_language``. The
    target language is baked into the field ``description`` because that is the
    text the model actually reads when deciding what to write.
"""
from __future__ import annotations

from typing import Any

#: The three values ``sentiment`` may take. Constrained server-side via ``enum``.
SENTIMENT_VALUES: tuple[str, ...] = ("positive", "neutral", "negative")

#: Function name the model is forced to call. Referenced by the streaming parser
#: and by tests, so it lives here rather than being repeated as a literal.
ANSWER_TOOL_NAME = "answer_question"


def build_answer_tool(translation_language: str, *, require_sources: bool = False) -> dict[str, Any]:
    """Build the answer tool schema for one configuration.

    Built per call rather than declared as a module constant because
    ``translation_language`` is a runtime switch: the Streamlit sidebar can ask
    for French on one request and Hindi on the next, and the model only honours
    the language named in the schema it is shown.

    Parameters
    ----------
    translation_language:
        Target language for the ``translation`` field, e.g. ``"Spanish"``.
    require_sources:
        When True, ``sources`` joins the required list. Off by default.

    Returns
    -------
    dict
        A tool definition ready to pass as ``tools=[...]``.
    """
    required = ["content", "confidence", "sentiment", "translation"]
    if require_sources:
        required.append("sources")

    return {
        "type": "function",
        "function": {
            "name": ANSWER_TOOL_NAME,
            "description": (
                "Return a structured answer: the answer text, your own confidence in it, "
                "its overall sentiment, and a translation of the answer."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The answer to the question, in clear prose.",
                    },
                    "confidence": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": (
                            "Your confidence that this answer is correct and complete, "
                            "from 0.0 (a guess) to 1.0 (certain). Be honest: lower the "
                            "score when the question is ambiguous or outside what you know."
                        ),
                    },
                    "sources": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Sources supporting the answer. Return an empty list if you "
                            "have no specific source — never invent one."
                        ),
                    },
                    "sentiment": {
                        "type": "string",
                        "enum": list(SENTIMENT_VALUES),
                        "description": "Overall sentiment of the answer text.",
                    },
                    "translation": {
                        "type": "string",
                        "description": (
                            f"The `content` field translated into {translation_language}. "
                            f"Translate the meaning, not word by word. If content is already "
                            f"in {translation_language}, return it unchanged."
                        ),
                    },
                },
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def tool_choice_for(name: str = ANSWER_TOOL_NAME) -> dict[str, Any]:
    """Force the model to call ``name`` rather than leaving the choice to it.

    Without this the model may answer in prose and skip the tool entirely,
    which reintroduces exactly the parse-the-text fragility the schema exists
    to eliminate.
    """
    return {"type": "function", "function": {"name": name}}
