import sys
from src.graph import build_graph

def main():
    topic = " ".join(sys.argv[1:]) or input("Research topic: ")
    app = build_graph()

    print(f"\nResearching: {topic}\n")
    final_state = {}
    # stream() lets us watch each agent finish in real time
    for step in app.stream({"topic": topic}, stream_mode="updates"):
        for node_name, update in step.items():
            print(f"✓ {node_name} finished")
            final_state.update(update)

    with open("final_report.md", "w", encoding="utf-8") as f:
        f.write(final_state["report"])
    print("\nReport saved to final_report.md")

if __name__ == "__main__":
    main()