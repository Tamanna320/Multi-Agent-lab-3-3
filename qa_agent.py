"""
Lab 3.3 -- qa_agent.py
======================
QA agent carried forward from Lab 3.2 with an A2A wrapper (`run_qa_agent_a2a`)
so it communicates with the Coder agent via the A2A Broker while reading files
through the Lab 3.1 MCP server.
"""

import os
import pathlib
import sys
from typing import Literal

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import AsyncOpenAI
from pydantic import BaseModel, model_validator

from a2a import Broker, Message

load_dotenv(override=True)

_client: AsyncOpenAI | None = None
MODEL = "openai/gpt-5.4-mini"

_OPENROUTER_BASE = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
_OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

LAB31_SERVER = str(pathlib.Path(__file__).parent / "mcp_server.py")


def _get_client() -> AsyncOpenAI:
    """Lazy-initialised client -- avoids import-time errors in tests."""
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            api_key=_OPENROUTER_API_KEY,
            base_url=_OPENROUTER_BASE,
        )
    return _client


class Issue(BaseModel):
    severity: Literal["High", "Medium", "Low"]
    location: str
    description: str


class IssueList(BaseModel):
    issues: list[Issue]
    approved: bool

    @model_validator(mode="after")
    def enforce_approved(self) -> "IssueList":
        if any(issue.severity == "High" for issue in self.issues):
            self.approved = False
        return self


async def _read_file_via_mcp(server_script_path: str, filename: str) -> str:
    """Read a file from the MCP server and return its contents."""
    params = StdioServerParameters(command=sys.executable, args=[server_script_path])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("read_file", {"path": filename})
            return result.content[0].text


REVIEW_PROMPT = """You are a senior Python QA engineer reviewing the following Python source code.
Inspect the implementation carefully against its docstrings, examples, and Python best practices.

Identify EVERY bug, logic error, missing edge case, and style issue:
- Assign severity:
  - "High": logic errors, incorrect output, crashes, or behaviour that violates the docstring/specification.
  - "Medium": unhandled edge cases or wrong ordering/algorithm behaviour.
  - "Low": style issues, missing type annotations, or docstring gaps.
- Specify `location` as the function name and brief spot.
- Write a specific, actionable `description` explaining the problem and how to fix it.
- Set `approved` to `True` ONLY if there are zero "High"-severity issues; otherwise `False`.

Code to review:
```python
{code}
```
"""


async def _review_code(code: str) -> IssueList:
    """Send code to the LLM for structured review and return an IssueList."""
    response = await _get_client().beta.chat.completions.parse(
        model=MODEL,
        messages=[{"role": "user", "content": REVIEW_PROMPT.format(code=code)}],
        response_format=IssueList,
    )
    return response.choices[0].message.parsed


async def run_qa_agent(
    server_script_path: str = LAB31_SERVER,
    filename: str = "word_counter.py",
) -> IssueList:
    """Read file via MCP and review with LLM."""
    code = await _read_file_via_mcp(server_script_path, filename)
    return await _review_code(code)


async def run_qa_agent_a2a(
    broker: Broker,
    server_script_path: str = LAB31_SERVER,
) -> None:
    """A2A QA loop: receive review_request -> MCP read & review -> send response."""
    from coder_agent import MAX_ITERATIONS

    for iteration in range(MAX_ITERATIONS):
        request = await broker.receive("qa")
        if request.intent != "review_request":
            continue

        filename = request.payload.get("filename", "word_counter.py")
        print(
            f"[QA] Reviewing '{filename}' (iteration {iteration + 1}/{MAX_ITERATIONS}, "
            f"correlation_id={request.correlation_id})"
        )
        review = await run_qa_agent(server_script_path, filename)

        if review.approved:
            print("[QA] Approved! Sending 'approved' response.")
            await broker.send(
                Message(
                    sender="qa",
                    receiver="coder",
                    intent="approved",
                    payload={"approved": True},
                    correlation_id=request.correlation_id,
                )
            )
            return

        print(f"[QA] Found {len(review.issues)} issue(s); sending 'fix_instruction'.")
        await broker.send(
            Message(
                sender="qa",
                receiver="coder",
                intent="fix_instruction",
                payload={
                    "issues": [issue.model_dump() for issue in review.issues],
                    "approved": False,
                },
                correlation_id=request.correlation_id,
            )
        )
