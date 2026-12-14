
from langgraph.types import Command

from app.agent.graph import graph, create_initial_state


config = {
    "configurable": {
        "thread_id": "human-loop-001"
    },
    "recursion_limit": 15,
}

# Deliberately omit the job title and location.
state = create_initial_state()

print("Starting agent with incomplete requirements...")

result = graph.invoke(state, config=config)

print("\nAgent paused for clarification:")

print(result.get("__interrupt__"))

# Resume with the recruiter's answer.
print("\nResuming agent...")

result = graph.invoke(
    Command(
        resume={
            "role": "Python Developer",
            "location": "Bangalore",
        }
    ),
    config=config,
)

print("\nJobs retrieved:", result.get("total_jobs"))

print("\nMarket report:")
print(result.get("market_analysis"))
