"""Gemini tool-calling agent for automated fleet edge-case mining and curation."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from google import genai
from google.genai import types
from sqlalchemy.orm import Session

from app.config import get_settings
from app.tools import (
    tool_export_dataset,
    tool_mine_edge_cases,
    tool_remove_duplicates,
    tool_search_frames,
)

SYSTEM_INSTRUCTION = """You are an Autonomous Driving Data Curation Agent for the FSD Data Engine.
Your job is to mine rare failure scenarios from ingested fleet camera frames and export clean, deduplicated training datasets.

Available tools:
1. search_frames(query, n, time_of_day): semantic search for a single query.
2. mine_edge_cases(scenarios, n_per_scenario, time_of_day): mine multiple edge-case scenarios at once.
3. remove_duplicates(frame_ids, similarity_threshold): deduplicate candidate frames.
4. export_dataset(name, frame_ids, description, duplicates_removed): save the final versioned dataset.

Rules you MUST follow:
- Always mine/search relevant frames first.
- Always call `remove_duplicates` on the candidate `frame_ids` BEFORE calling `export_dataset`.
- Pass the `kept` list and `removed_count` from `remove_duplicates` into `export_dataset`.
- Give a concise, factual summary of what was mined, how many duplicates were removed, and the exported dataset name.
"""


def _call_with_retry(fn: Callable[[], Any], max_retries: int = 4) -> Any:
    """Execute a Gemini API call with exponential backoff on rate-limit errors."""
    delay = 2.0
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc).lower()
            is_retryable = any(
                k in msg
                for k in ("429", "503", "504", "resource_exhausted", "quota", "rate", "unavailable", "deadline")
            )
            if is_retryable and attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2.0
                continue
            raise


def run_mining_agent(db: Session, task: str) -> Dict[str, Any]:
    """Run the Gemini tool-calling agent on a natural-language curation task."""
    settings = get_settings()
    if not settings.gemini_api_key:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Set it in .env or environment variables."
        )

    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(timeout=25000),
    )

    # Define Python callables bound to the active DB session for Gemini automatic schema generation
    def search_frames(
        query: str, n: int = 10, time_of_day: Optional[str] = None
    ) -> Dict[str, Any]:
        """Search fleet camera frames using natural language and optional time_of_day ('day', 'dusk', 'night')."""
        return tool_search_frames(db=db, query=query, n=n, time_of_day=time_of_day)

    def mine_edge_cases(
        scenarios: List[str],
        n_per_scenario: int = 8,
        time_of_day: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Mine frames across multiple rare driving edge-case scenarios."""
        return tool_mine_edge_cases(
            db=db,
            scenarios=scenarios,
            n_per_scenario=n_per_scenario,
            time_of_day=time_of_day,
        )

    def remove_duplicates(
        frame_ids: List[str], similarity_threshold: float = 0.96
    ) -> Dict[str, Any]:
        """Remove near-duplicate frames from candidate frame_ids before exporting."""
        return tool_remove_duplicates(
            db=db, frame_ids=frame_ids, similarity_threshold=similarity_threshold
        )

    def export_dataset(
        name: str,
        frame_ids: List[str],
        description: str = "",
        duplicates_removed: int = 0,
    ) -> Dict[str, Any]:
        """Export the deduplicated frame_ids as a versioned training dataset."""
        return tool_export_dataset(
            db=db,
            name=name,
            frame_ids=frame_ids,
            description=description,
            duplicates_removed=duplicates_removed,
        )

    tool_registry: Dict[str, Callable[..., Dict[str, Any]]] = {
        "search_frames": search_frames,
        "mine_edge_cases": mine_edge_cases,
        "remove_duplicates": remove_duplicates,
        "export_dataset": export_dataset,
    }

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[search_frames, mine_edge_cases, remove_duplicates, export_dataset],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.2,
    )

    contents: List[Any] = [
        types.Content(role="user", parts=[types.Part.from_text(text=task)])
    ]

    steps: List[Dict[str, Any]] = []
    exported_dataset: Optional[str] = None
    final_summary = ""

    for _turn in range(10):
        response = _call_with_retry(
            lambda: client.models.generate_content(
                model=settings.gemini_model,
                contents=contents,
                config=config,
            )
        )

        candidate = response.candidates[0] if response.candidates else None
        if not candidate or not candidate.content or not candidate.content.parts:
            break

        contents.append(candidate.content)
        function_calls = [
            part.function_call for part in candidate.content.parts if part.function_call
        ]

        if not function_calls:
            final_summary = response.text or "Completed curation task."
            break

        function_response_parts: List[types.Part] = []
        for fc in function_calls:
            fn_name = fc.name
            fn_args = dict(fc.args or {})
            fn = tool_registry.get(fn_name)
            if fn is None:
                result = {"error": f"Unknown tool: {fn_name}"}
            else:
                try:
                    result = fn(**fn_args)
                except Exception as exc:
                    result = {"error": str(exc)}

            if fn_name == "export_dataset" and isinstance(result, dict) and "dataset_name" in result:
                exported_dataset = result["dataset_name"]

            # Build concise step log for the frontend trace
            step_summary = {
                k: v
                for k, v in result.items()
                if k not in {"frames", "per_scenario"}
            }
            steps.append(
                {
                    "tool": fn_name,
                    "args": fn_args,
                    "result": step_summary,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            )

            function_response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response={"result": result},
                )
            )

        contents.append(types.Content(role="user", parts=function_response_parts))

    if not final_summary:
        final_summary = "Agent completed execution."

    return {
        "task": task,
        "summary": final_summary,
        "dataset_name": exported_dataset,
        "steps": steps,
    }
