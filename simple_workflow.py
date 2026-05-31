"""
Simple Multi-Agent Workflow Tutorial
=====================================
Pattern: Orchestrator delegates to specialist subagents via tool use.

Flow:
  1. Orchestrator receives a topic from the user
  2. It calls the `research_agent` tool to gather facts
  3. It calls the `writer_agent` tool to turn facts into a summary
  4. It returns a final combined answer

Run:
  pip install anthropic
  export ANTHROPIC_API_KEY=your-key
  python simple_workflow.py
"""

import anthropic
import json

client = anthropic.Anthropic()
MODEL = "claude-opus-4-7"


# ── Subagents ──────────────────────────────────────────────────────────────────
# Each subagent is just a function that calls Claude with a focused role.

def research_agent(topic: str) -> str:
    """Specialist: finds key facts about a topic."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system="You are a research specialist. Return 3-5 concise bullet-point facts about the topic. Be factual and brief.",
        messages=[{"role": "user", "content": f"Research: {topic}"}],
    )
    return response.content[0].text


def writer_agent(facts: str, topic: str) -> str:
    """Specialist: turns bullet facts into a short readable summary."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=512,
        system="You are a writer. Turn the provided facts into a clear, engaging 2-3 sentence summary. No bullet points.",
        messages=[{
            "role": "user",
            "content": f"Topic: {topic}\n\nFacts:\n{facts}\n\nWrite a short summary."
        }],
    )
    return response.content[0].text


# ── Tool definitions for the orchestrator ─────────────────────────────────────
# The orchestrator sees these as callable tools — it decides when to use them.

TOOLS = [
    {
        "name": "research_agent",
        "description": "Researches a topic and returns key facts as bullet points.",
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "The topic to research"}
            },
            "required": ["topic"],
        },
    },
    {
        "name": "writer_agent",
        "description": "Writes a short summary from a list of facts about a topic.",
        "input_schema": {
            "type": "object",
            "properties": {
                "facts": {"type": "string", "description": "Bullet-point facts to summarize"},
                "topic": {"type": "string", "description": "The original topic"},
            },
            "required": ["facts", "topic"],
        },
    },
]


# ── Tool dispatcher ────────────────────────────────────────────────────────────

def run_tool(name: str, inputs: dict) -> str:
    if name == "research_agent":
        return research_agent(inputs["topic"])
    if name == "writer_agent":
        return writer_agent(inputs["facts"], inputs["topic"])
    return f"Unknown tool: {name}"


# ── Orchestrator loop ──────────────────────────────────────────────────────────
# The orchestrator runs until Claude stops calling tools (stop_reason == "end_turn").

def orchestrator(user_request: str) -> str:
    print(f"\n📥 User: {user_request}\n")

    messages = [{"role": "user", "content": user_request}]

    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=2048,
            system=(
                "You are an orchestrator. To answer the user's request, "
                "first call research_agent to gather facts, then call writer_agent "
                "to write a summary from those facts. Return the final summary to the user."
            ),
            tools=TOOLS,
            messages=messages,
        )

        # Let Claude's tool calls run
        if response.stop_reason == "tool_use":
            # Append Claude's response (which contains the tool_use blocks)
            messages.append({"role": "assistant", "content": response.content})

            # Execute each tool Claude requested
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"  🔧 Calling tool: {block.name}({json.dumps(block.input, indent=2)})")
                    result = run_tool(block.name, block.input)
                    print(f"  ✅ Result: {result[:80]}...\n")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })

            # Feed results back so Claude can continue
            messages.append({"role": "user", "content": tool_results})

        else:
            # Claude is done — extract the final text answer
            final = next(
                (b.text for b in response.content if b.type == "text"), ""
            )
            return final


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    topic = "the James Webb Space Telescope"
    result = orchestrator(f"Give me a summary about {topic}")
    print("─" * 60)
    print("📝 Final Answer:")
    print(result)
