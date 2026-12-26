"""Phase 3: Gemini API Investigator Agent with tool calling.

The agent NEVER receives `isFraud`. It investigates a transaction using:
  1. get_earlier_transactions
  2. get_shap_reasons
  3. search_fraud_rules (Chroma RAG)
and returns a short, structured CaseNote plus real latency and token usage.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.agent_tools import AgentToolContext, strip_labels

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Known public pricing (USD per 1M tokens) used solely to estimate cost
# from actual token counts reported by Gemini API usage_metadata.
# If a model is not listed here, estimated_cost_usd is reported as None
# rather than guessing rates.
MODEL_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
}

SYSTEM_INSTRUCTION = """You are FinGuard AI's fraud investigator agent.
You will receive a single payment transaction's summary and its XGBoost fraud probability
(locked threshold = 0.34, tuned for $200 missed fraud vs. $10 false alarm).
You must NEVER assume you know a true label—you do not have one.

Before deciding, ALWAYS call your tools to gather evidence:
1. Call `get_earlier_transactions` for the transaction's card_proxy and before_dt.
2. Call `get_shap_reasons` for the transaction_id.
3. Call `search_fraud_rules` with a short query describing the key pattern (e.g. velocity, amount spike, borderline score, cold start).

Important honesty rule:
- Whenever a SHAP feature has `is_anonymised: true` (e.g., V*, C*, D*, M*, card*, addr*, id_*),
  explicitly refer to it as anonymised. NEVER invent what it means.

After gathering evidence, return ONLY a valid JSON object matching this exact schema:
{
  "decision": "fraud" | "legitimate",
  "confidence": "high" | "medium" | "low",
  "summary": "2 to 4 concise sentences explaining the decision.",
  "evidence_used": ["short bullet citing tool output or rule_id", ...]
}
"""


class CaseNote(BaseModel):
    decision: Literal["fraud", "legitimate"]
    confidence: Literal["high", "medium", "low"] = "medium"
    summary: str = Field(min_length=5, max_length=1200)
    evidence_used: list[str] = Field(default_factory=list)


def estimate_cost_usd(input_tokens: int, output_tokens: int, model_name: str = DEFAULT_GEMINI_MODEL) -> float | None:
    """Estimate USD cost from real Gemini token counts, or None if pricing isn't configured."""
    rates = MODEL_PRICING_USD_PER_1M.get(model_name)
    if rates is None:
        return None
    cost = (input_tokens / 1_000_000.0) * rates["input"] + (output_tokens / 1_000_000.0) * rates["output"]
    return round(float(cost), 6)


def parse_case_note(raw_text: str) -> CaseNote:
    """Parse JSON case note from Gemini text output (tolerates markdown code fences)."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    data = json.loads(cleaned)
    return CaseNote.model_validate(data)


def _execute_tool(context: AgentToolContext, name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "get_earlier_transactions":
        return context.get_earlier_transactions(
            card_proxy=args["card_proxy"],
            before_dt=float(args["before_dt"]),
            limit=int(args.get("limit", 10)),
        )
    if name == "get_shap_reasons":
        return context.get_shap_reasons(
            transaction_id=int(args["transaction_id"]),
            top_k=int(args.get("top_k", 6)),
        )
    if name == "search_fraud_rules":
        return context.search_fraud_rules(
            query=str(args["query"]),
            top_k=int(args.get("top_k", 3)),
        )
    return {"error": f"Unknown tool: {name}"}


def _build_gemini_tools():
    from google.genai import types

    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="get_earlier_transactions",
                    description="Look up strictly earlier transactions (before_dt) for the same card_proxy. Never returns true labels.",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "card_proxy": types.Schema(type=types.Type.STRING, description="The card1_addr1 proxy string."),
                            "before_dt": types.Schema(type=types.Type.NUMBER, description="Current TransactionDT; only strictly earlier rows are returned."),
                            "limit": types.Schema(type=types.Type.INTEGER, description="Max earlier transactions to return (1-25)."),
                        },
                        required=["card_proxy", "before_dt"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="get_shap_reasons",
                    description="Get the top SHAP feature contributions for a transaction, explicitly flagging anonymised features.",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "transaction_id": types.Schema(type=types.Type.INTEGER, description="TransactionID to explain."),
                            "top_k": types.Schema(type=types.Type.INTEGER, description="Number of top SHAP features to return."),
                        },
                        required=["transaction_id"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="search_fraud_rules",
                    description="Search the fraud investigation rules knowledge base (Chroma RAG) for relevant policy guidance.",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "query": types.Schema(type=types.Type.STRING, description="Short search query describing the transaction risk pattern."),
                            "top_k": types.Schema(type=types.Type.INTEGER, description="Number of rules to retrieve."),
                        },
                        required=["query"],
                    ),
                ),
            ]
        )
    ]


def build_case_prompt(tx_summary: dict[str, Any], threshold: float) -> str:
    """Format a strictly label-free transaction summary prompt."""
    clean = strip_labels(tx_summary)
    return (
        "Investigate this transaction and produce your JSON case note.\n"
        f"Model threshold: {threshold}\n"
        f"Transaction summary (no true label):\n{json.dumps(clean, indent=2)}"
    )


class InvestigatorAgent:
    """Gemini tool-calling investigator with a clean injectable runner for unit tests."""

    def __init__(
        self,
        context: AgentToolContext,
        model_name: str = DEFAULT_GEMINI_MODEL,
        threshold: float = 0.34,
        max_tool_turns: int = 5,
        client: Any | None = None,
    ) -> None:
        self.context = context
        self.model_name = model_name
        self.threshold = float(threshold)
        self.max_tool_turns = int(max_tool_turns)
        self._client = client

    def _get_client(self):
        if self._client is None:
            from google import genai

            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "GEMINI_API_KEY is not set. Set it in your environment before running live Phase 3 investigations."
                )
            self._client = genai.Client(api_key=api_key)
        return self._client

    def _generate_with_retry(self, client: Any, contents: list[Any], config: Any, max_retries: int = 5) -> Any:
        """Retry automatically on HTTP 429 free-tier rate limits."""
        for attempt in range(max_retries):
            try:
                return client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                msg = str(exc)
                is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg
                if not is_rate_limit or attempt == max_retries - 1:
                    raise
                delay_match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
                wait_s = (float(delay_match.group(1)) + 2.0) if delay_match else (20.0 * (attempt + 1))
                print(f"   [rate limit 429] waiting {wait_s:.1f}s before retry ({attempt + 1}/{max_retries - 1})...", flush=True)
                time.sleep(wait_s)

    def investigate(self, tx_summary: dict[str, Any]) -> dict[str, Any]:
        """Run the full tool-calling investigation and return case note + metrics."""
        from google.genai import types

        t0 = time.perf_counter()
        client = self._get_client()
        tools = _build_gemini_tools()
        prompt = build_case_prompt(tx_summary, self.threshold)

        contents: list[Any] = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=tools,
            temperature=0.1,
        )

        tool_calls_log: list[dict[str, Any]] = []
        input_tokens = 0
        output_tokens = 0
        final_text = ""

        for _ in range(self.max_tool_turns):
            response = self._generate_with_retry(client, contents, config)

            usage = getattr(response, "usage_metadata", None)
            if usage is not None:
                input_tokens += int(getattr(usage, "prompt_token_count", 0) or 0)
                output_tokens += int(getattr(usage, "candidates_token_count", 0) or 0)

            function_calls = getattr(response, "function_calls", None) or []
            if not function_calls:
                final_text = response.text or ""
                break

            # Append model turn requesting tool calls
            model_content = response.candidates[0].content
            contents.append(model_content)

            # Execute each tool call and send back function_response parts
            response_parts = []
            for fc in function_calls:
                fc_name = fc.name
                fc_args = dict(fc.args) if fc.args else {}
                tool_result = _execute_tool(self.context, fc_name, fc_args)
                tool_calls_log.append({"tool": fc_name, "args": fc_args})
                response_parts.append(
                    types.Part.from_function_response(name=fc_name, response=tool_result)
                )
            contents.append(types.Content(role="user", parts=response_parts))

        elapsed_s = time.perf_counter() - t0
        case_note = parse_case_note(final_text)
        return {
            "transaction_id": int(tx_summary["transaction_id"]),
            "case_note": case_note.model_dump(),
            "tool_calls": tool_calls_log,
            "elapsed_s": round(elapsed_s, 3),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "estimated_cost_usd": estimate_cost_usd(input_tokens, output_tokens, self.model_name),
        }
