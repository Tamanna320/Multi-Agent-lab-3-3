"""
Lab 3.3 -- coder_agent.py
=========================
Implement the Coder agent A2A loop.

Do NOT change MAX_ITERATIONS, FILENAME, PROJECT_DIR, _get_client(),
MODEL, or _read_original_code().
"""

import asyncio
import pathlib
import os
from dotenv import load_dotenv
load_dotenv(override=True)

from openai import AsyncOpenAI
from a2a import Broker, Message

MAX_ITERATIONS = 3
FILENAME = "word_counter.py"
PROJECT_DIR = pathlib.Path(__file__).parent / "project_files"

_client: AsyncOpenAI | None = None
MODEL = "openai/gpt-5.4-mini"

_OPENROUTER_BASE = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
_OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            api_key=_OPENROUTER_API_KEY,
            base_url=_OPENROUTER_BASE,
        )
    return _client


def _read_original_code() -> str:
    return (PROJECT_DIR / FILENAME).read_text(encoding="utf-8")


def _strip_code_fences(text: str) -> str:
    """Strip surrounding markdown code fences from LLM output if present."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


# ---------------------------------------------------------------------------
# TODO 1 -- Implement write_file
# ---------------------------------------------------------------------------
def write_file(filename: str, code: str) -> None:
    """Write code to PROJECT_DIR / filename using Path.write_text."""
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    (PROJECT_DIR / filename).write_text(code, encoding="utf-8")


# ---------------------------------------------------------------------------
# TODO 2 -- Implement _generate_initial_code
# ---------------------------------------------------------------------------
async def _generate_initial_code(original_code: str) -> str:
    """Prompt the LLM to fix all bugs. Return corrected code string.
    Use _get_client().chat.completions.create (plain text, not structured).
    """
    prompt = (
        "Fix all bugs in the following Python module so that every function "
        "matches its docstring and examples, handles edge cases cleanly, and "
        "has complete type annotations. Return ONLY valid Python source code "
        "with no markdown code fences or extra commentary.\n\n"
        f"{original_code}"
    )
    response = await _get_client().chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return _strip_code_fences(response.choices[0].message.content or "")


# ---------------------------------------------------------------------------
# TODO 3 -- Implement _apply_fixes
# ---------------------------------------------------------------------------
async def _apply_fixes(code: str, issues: list[dict]) -> str:
    """Prompt the LLM to fix the specific issues. Return updated code string.
    Format issues clearly: "Issue N [severity] location: description"
    """
    formatted_issues = "\n".join(
        f"Issue {idx} [{issue.get('severity', 'Unknown')}] "
        f"{issue.get('location', 'unknown')}: {issue.get('description', '')}"
        for idx, issue in enumerate(issues, start=1)
    )
    prompt = (
        "Update the following Python module to fix all of the QA issues listed "
        "below. Return ONLY the complete updated Python source code with no "
        "markdown code fences or extra commentary.\n\n"
        f"Issues to fix:\n{formatted_issues}\n\n"
        f"Current code:\n{code}"
    )
    response = await _get_client().chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return _strip_code_fences(response.choices[0].message.content or "")


# ---------------------------------------------------------------------------
# TODO 4 -- Implement run_coder_agent
# ---------------------------------------------------------------------------
async def run_coder_agent(broker: Broker, server_script_path: str) -> str:
    """A2A loop: generate/fix -> write -> send review_request -> receive -> repeat.

    Returns the final code string (approved or last attempt).
    """
    code = _read_original_code()
    issues: list[dict] = []

    for iteration in range(MAX_ITERATIONS):
        print(f"[Coder] Iteration {iteration + 1}/{MAX_ITERATIONS}: generating code...")
        if iteration == 0:
            code = await _generate_initial_code(code)
        else:
            code = await _apply_fixes(code, issues)

        write_file(FILENAME, code)

        request = Message(
            sender="coder",
            receiver="qa",
            intent="review_request",
            payload={"filename": FILENAME},
        )
        correlation_id = request.correlation_id
        print(f"[Coder] Sending review_request (correlation_id={correlation_id})")
        await broker.send(request)

        response = await broker.receive("coder")
        while response.correlation_id != correlation_id:
            response = await broker.receive("coder")

        if response.intent == "approved":
            print("[Coder] Code approved by QA!")
            return code

        if response.intent == "fix_instruction":
            issues = response.payload.get("issues", [])
            print(f"[Coder] Received {len(issues)} issue(s) from QA; revising...")

    print(f"[Coder] Reached MAX_ITERATIONS ({MAX_ITERATIONS}); stopping.")
    return code
