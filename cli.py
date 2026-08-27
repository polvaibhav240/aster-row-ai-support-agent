import sys
from pathlib import Path

# Ensure UTF-8 output encoding across Windows and Unix terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import AsterRowAgent
from src.llm_client import load_env_file


def main():
    load_env_file()
    print("\n" + "=" * 65)
    print("      ASTER & ROW — AI CUSTOMER SUPPORT AGENT (INTERACTIVE CLI)")
    print("=" * 65)
    print("Type your questions below. Type 'exit', 'quit', or 'q' to end.\n")

    agent = AsterRowAgent()
    session_id = "interactive_cli_session"

    while True:
        try:
            user_input = input("\nCustomer: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                print("\nThank you for chatting with Aster & Row Support. Goodbye!")
                break

            response = agent.handle_message(user_input, session_id=session_id)
            print(f"\nAgent: {response.answer}")
            if response.citations:
                print(f"Citations: {', '.join(response.citations)}")
            if response.handoff_required:
                print("Status: [Human Handoff Recommended]")

        except (KeyboardInterrupt, EOFError):
            print("\n\nSession terminated. Goodbye!")
            break


if __name__ == "__main__":
    main()
