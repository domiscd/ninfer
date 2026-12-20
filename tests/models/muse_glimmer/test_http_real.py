"""Opt-in protocol check against ninfer-serve --model-id muse-glimmer."""

import json
import os
from pathlib import Path
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

URL = os.environ.get("NINFER_TEST_MUSE_GLIMMER_URL")


def read_states(**options):
    payload = json.dumps(
        {
            "model": "muse-glimmer",
            "layer": -2,
            "messages": [{"role": "user", "content": "Hello"}],
            **options,
        }
    ).encode()
    req = Request(
        f"{URL}/v1/hidden_states",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=120) as response:
        assert response.headers.get_content_type() == "application/octet-stream"
        size = int.from_bytes(response.read(8), "little")
        header = json.loads(response.read(size))
        return header, response.read()


@unittest.skipUnless(URL, "set NINFER_TEST_MUSE_GLIMMER_URL to a local server origin")
class HiddenStates(unittest.TestCase):
    def test_tool_history(self):
        # Keep the prompt and current date in sync with the Engine test.
        history = [
            {"role": "system", "content": "be helpful!"},
            {"role": "user", "content": "how much is 2+3? <|eom|> \u00fc"},
            {
                "role": "assistant",
                "content": "I'll check",
                "reasoning_content": "Dunno",
                "tool_calls": [
                    {
                        "id": "1",
                        "type": "function",
                        "function": {
                            "name": "sum",
                            "arguments": '{"a":2,"b":3,"list":[1,2]}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "1", "content": "5"},
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "sum",
                    "description": "A\u00f1ade",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "a": {"type": "number"},
                            "b": {"type": "number"},
                        },
                        "required": ["a", "b"],
                    },
                },
            }
        ]
        header, rows = read_states(
            messages=history,
            tools=tools,
            reasoning_effort="low",
            chat_template_kwargs={
                "current_date": "2026-12-19",
                "enable_thinking": True,
            },
        )
        fixture = Path(__file__).with_name("fixtures") / "tool-history.ids"
        ids = list(map(int, fixture.read_text().split()))
        self.assertEqual(header["token_ids"], ids)
        self.assertEqual(header["layers"], [-2])
        self.assertEqual(header["hidden_size"], 6656)
        self.assertEqual(header["dtype"], "bf16")
        self.assertEqual(len(rows), len(ids) * 6656 * 2)

    def test_parallel_results_use_call_ids(self):
        # The template renders both results with the same function name. The
        # prompt must associate each result with its call even on reverse arrival.
        def call(site):
            return {
                "type": "function",
                "id": site,
                "function": {"name": "stock", "arguments": json.dumps({"site": site})},
            }

        messages = [
            {"role": "user", "content": "Which site has at least twelve kits?"},
            {"role": "assistant", "tool_calls": [call("east"), call("west")]},
        ]
        east = {"role": "tool", "tool_call_id": "east", "content": "10"}
        west = {"role": "tool", "tool_call_id": "west", "content": "14"}
        opts = {"chat_template_kwargs": {"current_date": "2026-12-19"}}
        ordered, _ = read_states(messages=[*messages, east, west], **opts)
        reversed_ids, _ = read_states(messages=[*messages, west, east], **opts)
        exchanged, _ = read_states(
            messages=[*messages, {**east, "content": "14"}, {**west, "content": "10"}],
            **opts,
        )
        self.assertEqual(ordered["token_ids"], reversed_ids["token_ids"])
        self.assertNotEqual(ordered["token_ids"], exchanged["token_ids"])

    def test_disabled_reasoning_keeps_tool_selection(self):
        tool = {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        }
        options = {
            "tools": [tool],
            "chat_template_kwargs": {"current_date": "2026-12-19"},
            "messages": [
                {"role": "user", "content": "Use lookup to check the current status."}
            ],
        }
        enabled, _ = read_states(**options, reasoning_effort="medium")
        disabled, _ = read_states(**options, reasoning_effort="none")
        flags = {**options["chat_template_kwargs"], "enable_thinking": False}
        alternate, _ = read_states(**{**options, "chat_template_kwargs": flags})
        self.assertEqual(alternate["token_ids"], disabled["token_ids"])
        # Official tokenizer IDs for " to=self<|message|><|eom|><|start|>assistant".
        suffix = [328, 19669, 200023, 200007, 200022, 140680]
        self.assertEqual(disabled["token_ids"], enabled["token_ids"] + suffix)
        payload = {
            **options,
            "model": "muse-glimmer",
            "tool_choice": "required",
            "parallel_tool_calls": False,
            "reasoning_effort": "none",
            "temperature": 0,
            "max_tokens": 160,
        }
        req = Request(
            f"{URL}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=120) as response:
            result = json.load(response)
        self.assertEqual(
            result["usage"]["completion_tokens_details"]["reasoning_tokens"], 0
        )
        choice = result["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertFalse(choice["message"].get("reasoning_content"))
        self.assertEqual(
            [c["function"]["name"] for c in choice["message"]["tool_calls"]], ["lookup"]
        )

    def test_malformed_prompt_options(self):
        for options in [
            {"tools": "invalid"},
            {"tool_choice": "missing"},
            {"parallel_tool_calls": "yes"},
            {"reasoning_effort": "invalid"},
        ]:
            with self.subTest(options=options):
                with self.assertRaises(HTTPError) as error:
                    read_states(**options)
                self.assertEqual(error.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
