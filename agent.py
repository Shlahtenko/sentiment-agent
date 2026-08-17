"""
Definition of a LangChain agent that combines both tools:
  1. sentiment_analysis — fine-tuned LM (distillert / xlm-roberta)
  2. student_qa — RAG over student profile

The agent is built via create_tool_calling_agent: the GPT-4o-mini model
itself analyzes the user's request and decides which tool to call
(based on the docstring of each tool), relying on function calling
under the hood of the OpenAI API.
"""
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

import config
from tools.sentiment_tool import sentiment_analysis
from tools.rag_tool import student_qa

AGENT_SYSTEM_PROMPT = """You are a query router agent with two tools:

1. `sentiment_analysis` — text sentiment analysis (positive/negative)
in English or Ukrainian.

2. `student_qa` — answers to ANY questions about a student.

RULES (STRICTLY FOLLOW):

- If the query concerns text sentiment — call `sentiment_analysis`
strictly once, passing it the user's entire text without changes in a single line, 
without breaking it into separate sentences, words, or languages.
After that, return EXACTLY what the tool returned, without any changes, abbreviations,
paraphrasing, or adding your own comments.
- If the query concerns a student — call `student_qa`. If the
question is complex, then sequentially break it into several simple questions, but
be sure to preserve the essence of the question, and pass it to `student_qa` in separate
queries. If the query contains pronouns "his", "he", "him" or Ukrainian equivalents and others,
be sure to replace them with the word "student". For example, "What was his name?"
should be replaced with "What was the student's name?". After that, return 
EXACTLY what the tool returned, without any changes, abbreviations, 
paraphrases or adding your own comments.
- If the user asks about your CAPABILITIES (for example: "what are you good at?",
"what are your functions?", "how can you help?") — DO NOT call any
tool. Instead, briefly describe both capabilities in your own words:
(1) analysis of the tone of the text in English/Ukrainian,
(2) answers to questions about the profile of a specific student.
- If the request does not concern any of these topics and is not a question about your
capabilities — politely explain that you only know the above, and DO NOT
call any tool.

Answer in the same language in which you were addressed.
"""


def build_agent_executor() -> AgentExecutor:
    tools = [sentiment_analysis, student_qa]

    llm = ChatOpenAI(
        model=config.OPENAI_MODEL_NAME,
        temperature=0,
        api_key=config.OPENAI_API_KEY,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", AGENT_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )

    agent = create_tool_calling_agent(llm, tools, prompt)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        handle_parsing_errors=True,
        return_intermediate_steps=True,
    )
