"""Hand-built stand-ins for the OpenAI SDK's response objects.

These mimic the *shape* the SDK returns — attribute access, nesting and the
optionality of every field — so the parsing code in
:mod:`src.pipeline.llm_client` is exercised exactly as it would be against the
live API, without a key, a network or a bill.

``SimpleNamespace`` is used rather than ``MagicMock`` deliberately. A MagicMock
answers *every* attribute with another MagicMock, so a test passes even when the
code reads a field that does not exist — which is the one class of bug these
tests exist to catch. A namespace raises ``AttributeError`` like the real object
does, and the code's ``getattr(..., None)`` guards are then genuinely tested.

The chunk sequences in :func:`stream_chunks` reproduce the awkward parts of a
real stream that the demos in ``practice_examples/week04/streaming_demo.py``
document: a first chunk carrying only the role, chunks with an empty ``choices``
list, a finish-reason chunk with no content, and the usage chunk that arrives
last and has no choices at all.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, AsyncIterator


def usage(prompt: int = 20, completion: int = 30, cached: int = 0) -> SimpleNamespace:
    """Build a ``CompletionUsage``-shaped object."""
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
    )


def chat_completion(
    *,
    content: str | None = None,
    tool_arguments: str | None = None,
    finish_reason: str = "stop",
    refusal: str | None = None,
    prompt_tokens: int = 20,
    completion_tokens: int = 30,
) -> SimpleNamespace:
    """Build a non-streaming ``ChatCompletion``-shaped response.

    Pass ``content`` for a plain-text reply or ``tool_arguments`` for a
    structured one. A real response never carries both: when the model calls a
    tool, ``message.content`` is ``None``.
    """
    tool_calls = None
    if tool_arguments is not None:
        tool_calls = [
            SimpleNamespace(
                id="call_abc123",
                type="function",
                function=SimpleNamespace(name="answer_question", arguments=tool_arguments),
            )
        ]
    return SimpleNamespace(
        id="chatcmpl-test123",
        object="chat.completion",
        created=1730000000,
        model="gpt-4o-mini-2024-07-18",
        system_fingerprint="fp_test",
        choices=[
            SimpleNamespace(
                index=0,
                finish_reason=finish_reason,
                message=SimpleNamespace(
                    role="assistant",
                    content=content,
                    tool_calls=tool_calls,
                    refusal=refusal,
                ),
            )
        ],
        usage=usage(prompt_tokens, completion_tokens),
    )


def _chunk(
    *,
    content: str | None = None,
    tool_arguments: str | None = None,
    finish_reason: str | None = None,
    with_usage: bool = False,
    empty_choices: bool = False,
) -> SimpleNamespace:
    """Build one ``ChatCompletionChunk``-shaped object."""
    if empty_choices:
        choices: list[Any] = []
    else:
        tool_calls = None
        if tool_arguments is not None:
            tool_calls = [
                SimpleNamespace(
                    index=0,
                    id=None,
                    type="function",
                    function=SimpleNamespace(name=None, arguments=tool_arguments),
                )
            ]
        choices = [
            SimpleNamespace(
                index=0,
                finish_reason=finish_reason,
                delta=SimpleNamespace(role=None, content=content, tool_calls=tool_calls),
            )
        ]
    return SimpleNamespace(
        id="chatcmpl-teststream",
        object="chat.completion.chunk",
        model="gpt-4o-mini-2024-07-18",
        system_fingerprint="fp_test",
        choices=choices,
        usage=usage() if with_usage else None,
    )


def text_stream(pieces: list[str]) -> list[SimpleNamespace]:
    """A plain-text stream: role chunk, content chunks, finish chunk, usage chunk."""
    chunks = [_chunk(content=None)]  # role-only opener: delta.content is None
    chunks += [_chunk(content=piece) for piece in pieces]
    chunks.append(_chunk(content=None, finish_reason="stop"))
    chunks.append(_chunk(with_usage=True, empty_choices=True))
    return chunks


def tool_stream(argument_pieces: list[str]) -> list[SimpleNamespace]:
    """A structured stream: the tool arguments arrive as JSON fragments.

    Includes an empty-choices chunk mid-stream, which the real API does emit and
    which will crash any consumer that indexes ``chunk.choices[0]`` unguarded.
    """
    chunks = [_chunk(content=None)]
    for index, piece in enumerate(argument_pieces):
        chunks.append(_chunk(tool_arguments=piece))
        if index == 1:
            chunks.append(_chunk(empty_choices=True))
    chunks.append(_chunk(content=None, finish_reason="tool_calls"))
    chunks.append(_chunk(with_usage=True, empty_choices=True))
    return chunks


class FakeAsyncOpenAI:
    """Minimal ``AsyncOpenAI`` stand-in exposing ``chat.completions.create``.

    Parameters
    ----------
    response:
        Returned from a non-streaming call.
    stream_chunks:
        Yielded, in order, from a streaming call.
    error:
        Raised instead of returning, for testing failure handling.

    Records every request in :attr:`calls`, so a test can assert on what was
    actually sent — that ``stream_options`` accompanied ``stream=True``, that the
    tool schema was attached, that ``max_tokens`` was capped.
    """

    def __init__(
        self,
        response: Any = None,
        stream_chunks: list[Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.response = response
        self.stream_chunks = stream_chunks or []
        self.error = error
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        if kwargs.get("stream"):
            return self._aiter(self.stream_chunks)
        return self.response

    @staticmethod
    async def _aiter(chunks: list[Any]) -> AsyncIterator[Any]:
        for chunk in chunks:
            yield chunk
