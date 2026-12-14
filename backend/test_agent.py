
from app.agent.graph import graph, create_initial_state


def main():

    print("\nStarting Talent Market Scout Agent...\n")

    state = create_initial_state(
        role="Python Developer",
        location="Bangalore",
        experience="Junior (1–3 years)",
        work_mode="Any",
        employment_type="Full-time",
    )

    config = {
        "configurable": {
            "thread_id": "scout-test-001"
        },
        "recursion_limit": 15,
    }

    result = graph.invoke(
        state,
        config=config,
    )

    print("\n========== AGENT RESULT ==========\n")

    print("Role:", result.get("role"))
    print("Location:", result.get("location"))

    print("Jobs retrieved:", result.get("total_jobs"))

    print("\n========== MARKET ANALYSIS ==========\n")

    print(result.get("market_analysis"))

    print("\n========== WORKFLOW COMPLETE ==========\n")


if __name__ == "__main__":
    main()
