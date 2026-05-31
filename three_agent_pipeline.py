"""
Three-Agent Pipeline — Hackathon Demo
======================================
Agents:
  1. Researcher  — gathers facts on a topic
  2. Analyst     — finds patterns, insights, and connections in the research
  3. Reporter    — writes a polished final output

The orchestrator calls them in sequence using tool use.
Claude decides the order and when each agent is "done enough" to move on.

Run:
  export ANTHROPIC_API_KEY=sk-ant-...
  python3 three_agent_pipeline.py "impact of AI on healthcare"
"""

import anthropic
import json
import sys

client = anthropic.Anthropic()
MODEL = "claude-opus-4-7"


# ── The three specialist agents ────────────────────────────────────────────────

def researcher(topic: str) -> str:
    """Agent 1: Gathers raw facts and data points."""
    print("  🔍 Researcher working...")
    resp = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=(
            "You are a research agent. Given a topic, return 5-7 specific, "
            "factual bullet points. Include numbers, dates, or examples where possible. "
            "Be concise — each bullet is one sentence max."
        ),
        messages=[{"role": "user", "content": f"Research: {topic}"}],
    )
    return resp.content[0].text


def analyst(research: str, topic: str) -> str:
    """Agent 2: Finds insights, trends, and connections in the research."""
    print("  🧠 Analyst working...")
    resp = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=(
            "You are an analysis agent. Given research facts, identify: "
            "1) The most surprising or counterintuitive finding, "
            "2) The biggest trend or pattern, "
            "3) One key implication or risk. "
            "Be sharp and specific — no fluff."
        ),
        messages=[{
            "role": "user",
            "content": f"Topic: {topic}\n\nResearch:\n{research}\n\nProvide your analysis."
        }],
    )
    return resp.content[0].text


def reporter(research: str, analysis: str, topic: str) -> str:
    """Agent 3: Synthesizes everything into a polished final report."""
    print("  ✍️  Reporter working...")
    resp = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=(
            "You are a report-writing agent. Write a clear, engaging 3-paragraph report. "
            "Paragraph 1: What's happening (use the research facts). "
            "Paragraph 2: What it means (use the analysis insights). "
            "Paragraph 3: What to watch for next. "
            "Write for a smart non-expert. No bullet points, no headers."
        ),
        messages=[{
            "role": "user",
            "content": (
                f"Topic: {topic}\n\n"
                f"Research:\n{research}\n\n"
                f"Analysis:\n{analysis}\n\n"
                "Write the report."
            ),
        }],
    )
    return resp.content[0].text


# ── Tool definitions the orchestrator can call ─────────────────────────────────

TOOLS = [
    {
        "name": "researcher",
        "description": "Gathers raw facts and data points about a topic. Call this first.",
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string"}
            },
            "required": ["topic"],
        },
    },
    {
        "name": "analyst",
        "description": "Analyzes research to find key insights, trends, and implications. Call this after researcher.",
        "input_schema": {
            "type": "object",
            "properties": {
                "research": {"type": "string", "description": "The raw research facts"},
                "topic": {"type": "string"},
            },
            "required": ["research", "topic"],
        },
    },
    {
        "name": "reporter",
        "description": "Writes a final polished report from research + analysis. Call this last.",
        "input_schema": {
            "type": "object",
            "properties": {
                "research": {"type": "string"},
                "analysis": {"type": "string"},
                "topic": {"type": "string"},
            },
            "required": ["research", "analysis", "topic"],
        },
    },
]


def dispatch(name: str, inputs: dict) -> str:
    if name == "researcher":
        return researcher(inputs["topic"])
    if name == "analyst":
        return analyst(inputs["research"], inputs["topic"])
    if name == "reporter":
        return reporter(inputs["research"], inputs["analysis"], inputs["topic"])
    return f"Unknown tool: {name}"


# ── Orchestrator ───────────────────────────────────────────────────────────────

def run(topic: str) -> str:
    print(f"\n🚀 Topic: {topic}\n")

    messages = [{"role": "user", "content": f"Research and write a report on: {topic}"}]

    step = 0
    while True:
        step += 1
        print(f"[Step {step}] Asking orchestrator what to do next...")

        response = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=(
                "You are an orchestrator managing a 3-agent pipeline. "
                "To answer the user's request you MUST call all three agents in order: "
                "researcher → analyst → reporter. "
                "Pass each agent's output as input to the next. "
                "Return the reporter's final report as your answer."
            ),
            tools=TOOLS,
            messages=messages,
        )

        if response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    result = dispatch(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })

            messages.append({"role": "user", "content": tool_results})

        else:
            # Orchestrator is done
            return next((b.text for b in response.content if b.type == "text"), "")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "impact of AI on healthcare"
    report = run(topic)
    print("\n" + "═" * 60)
    print("📄 FINAL REPORT")
    print("═" * 60)
    print(report)
