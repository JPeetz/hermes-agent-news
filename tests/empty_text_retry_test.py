"""Adaptive-thinking responses with zero text blocks are retryable transients.

Why this exists
---------------
2026-12-11: research_analyzer.reduce_rank returned ``output_tokens=4454,
thinking_blocks=1, text_blocks=0`` from GLM-5.3-Flash via OpenRouter. The
adaptive-thinking path had NO empty-text guard (the manual path guards missing
*thinking* blocks, but the adaptive path silently forwarded an empty string),
so ``content=""`` parsed to an empty dict, ``category_summary`` came out empty,
the publish gate fail-closed, and the day's newsletter was skipped.

Locks in:
  1. ``_maybe_raise_empty_text_response`` raises ``EmptyTextResponseError`` for
     a response with output tokens but no text blocks (degenerate completion).
  2. Refusals (``stop_reason == "refusal"``) are excluded -- a deliberate
     decline is not retryable.
  3. ``_transient_retry_reason`` classifies ``EmptyTextResponseError`` as
     retryable, so the transport loop gives the provider another draw.
  4. End to end: a stub ``_create_message`` that returns a thinking-only
     response then a good one is retried by ``_create_message_with_retries``
     and the caller receives the good response.

Stdlib-only unittest (no network, no pipeline):

  python3 -m unittest tests.empty_text_retry_test -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import asyncio  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from agents.llm_client import (  # noqa: E402
    AsyncAnthropicClient,
    EmptyTextResponseError,
    _maybe_raise_empty_text_response,
    _transient_retry_reason,
)


def _response(content_blocks, output_tokens=100, stop_reason="end_turn"):
    return SimpleNamespace(
        content=content_blocks,
        usage=SimpleNamespace(
            input_tokens=50,
            output_tokens=output_tokens,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        ),
        stop_reason=stop_reason,
        model="z-ai/GLM-5.3-Flash",
    )


class EmptyTextDetectionTest(unittest.TestCase):
    def test_thinking_only_raises(self):
        # The exact 2026-12-11 shape: one thinking block, no text, 4,454
        # output tokens.
        resp = _response(
            [SimpleNamespace(type="thinking", thinking="Lots of reasoning")],
            output_tokens=4454,
        )
        with self.assertRaises(EmptyTextResponseError):
            _maybe_raise_empty_text_response(resp, {})

    def test_text_block_does_not_raise(self):
        resp = _response(
            [
                SimpleNamespace(type="thinking", thinking="..."),
                SimpleNamespace(type="text", text='{"top_10": [], "category_summary": "ok"}'),
            ]
        )
        # Must not raise.
        _maybe_raise_empty_text_response(resp, {})

    def test_refusal_is_excluded(self):
        resp = _response([], output_tokens=0, stop_reason="refusal")
        _maybe_raise_empty_text_response(resp, {})

    def test_zero_output_tokens_is_not_degenerate(self):
        # A refusal or empty-usage response must not be forced into a retry.
        resp = _response([], output_tokens=0)
        _maybe_raise_empty_text_response(resp, {})

    def test_retry_reason_classifies_as_transient(self):
        err = EmptyTextResponseError("no text")
        self.assertEqual(_transient_retry_reason(err), "EmptyTextResponseError")


class EndToEndRetryTest(unittest.IsolatedAsyncioTestCase):
    """The transport loop retries a thinking-only response and returns the good one."""

    async def test_retries_after_degenerate_response(self):
        client = AsyncAnthropicClient(
            api_key="test-key",
            base_url="https://example.invalid",
            model="z-ai/GLM-5.3-Flash",
            retry_max_attempts=3,
        )
        client.retry_base_delay = 0.01
        client.retry_max_delay = 0.05
        client.retry_max_elapsed = 2.0
        calls = []

        async def fake_create_message(request_context=None, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                # Degenerate first draw: thinking only, no text.
                return _response(
                    [SimpleNamespace(type="thinking", thinking="...")],
                    output_tokens=200,
                )
            # Good second draw.
            return _response(
                [SimpleNamespace(type="text", text='{"top_10": ["a"], "category_summary": "ok"}')]
            )

        client._create_message = fake_create_message
        response = await client._create_message_with_retries(
            request_context={"caller": "test.reduce_rank"}
        )
        self.assertEqual(len(calls), 2)
        text = "".join(getattr(b, "text", "") for b in response.content)
        self.assertIn("category_summary", text)

    async def test_gives_up_after_budget(self):
        client = AsyncAnthropicClient(
            api_key="test-key",
            base_url="https://example.invalid",
            model="z-ai/GLM-5.3-Flash",
            retry_max_attempts=2,
        )
        client.retry_base_delay = 0.01
        client.retry_max_delay = 0.02
        client.retry_max_elapsed = 2.0

        async def degenerate(request_context=None, **kwargs):
            return _response(
                [SimpleNamespace(type="thinking", thinking="...")],
                output_tokens=200,
            )

        client._create_message = degenerate
        with self.assertRaises(EmptyTextResponseError):
            await client._create_message_with_retries(
                request_context={"caller": "test.reduce_rank"}
            )


if __name__ == "__main__":
    unittest.main()
