"""
A terminal application to demonstrate the agent.

Run:
    python main.py

Example queries:
    > I absolutely loved this product, it works perfectly!
    > I really didn't like this service, everything broke.
    > When was the student born?
    > What is student major?
"""
import sys

from langchain_core.messages import AIMessage, HumanMessage

from agent import build_agent_executor

BANNER = """
=======================================================================
 Demo: LangChain Agent with two tools
   1) sentiment_analysis  (fine-tuned distilbert / xlm-roberta)
   2) student_qa          (RAG about student profile)

 Commands: 'exit' or 'quit' — to exit, 'clear' — to clear chat history
=======================================================================
"""


def _extract_final_answer(result: dict) -> str:
    """
    Returns the final text that will be displayed to the user.

    If the agent called one or more tools — we take their raw
    output (observation) DIRECTLY, ignoring what LLM could have additionally
    synthesized or paraphrased in the "output" field. This ensures that
    the user sees exactly what the tool returned, without any insertions
    from the agent.

    If no tools were called (for example, a query about the agent's capabilities
    or a rejection due to irrelevance) — there are no tools, so
    we return the usual LLM response from the "output" field.
    """
    intermediate_steps = result.get("intermediate_steps", [])

    if not intermediate_steps:
        return result["output"]

    tool_outputs = [str(observation).strip() for _action, observation in intermediate_steps]

    if len(tool_outputs) == 1:
        return tool_outputs[0]

    return " ".join(tool_outputs)


def main() -> None:
    print(BANNER)

    try:
        agent_executor = build_agent_executor()
    except Exception as exc:
        print(f"\nAgent initialization error: {exc}")
        sys.exit(1)

    chat_history: list = []

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExit.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("\nGoodbye!")
            break
        if user_input.lower() == "clear":
            chat_history = []
            print("\nDialogue history cleared.")
            continue

        try:
            result = agent_executor.invoke(
                {"input": user_input, "chat_history": chat_history}
            )
        except Exception as exc:
            print(f"\nAn error occurred while processing the request: {exc}")
            continue

        answer = _extract_final_answer(result)
        print(f"\nAgent:\n{answer}")

        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=answer))


if __name__ == "__main__":
    main()
