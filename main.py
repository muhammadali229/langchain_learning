# ---------------------------------------------------
# IMPORTS
# ---------------------------------------------------
# Load environment variables (like API keys) from a .env file
# Example: TAVILY_API_KEY=your_key, GOOGLE_API_KEY=your_key
from dotenv import load_dotenv
from langchain import hub
from langchain.agents import AgentExecutor
from langchain_openai import ChatOpenAI
from langchain.agents.react.agent import create_react_agent
from langchain_tavily import TavilySearch

from langchain_core.output_parsers.pydantic import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

from prompt import REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS
from schemas import AgentResponse

# Load .env file into environment variables
load_dotenv()

# ---------------------------------------------------
# STEP 1: Define the Tools
# ---------------------------------------------------
# Tools are external "helpers" the agent can use.
# TavilySearch is a web search API tool that can fetch live info from the internet.
tools = [TavilySearch()]

# ---------------------------------------------------
# STEP 2: Define the LLM
# ---------------------------------------------------
# The Large Language Model (LLM) is the brain of the agent.
# We're using gpt-4o-mini from Open AI.
# Temperature=0 means responses are deterministic (same input → same output).
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# ---------------------------------------------------
# STEP 3: Pull the ReAct Prompt
# ---------------------------------------------------
# ReAct stands for "Reason + Act".
# It is a prompting strategy that teaches the LLM to:
#   1. Think out loud (Thought)
#   2. Choose a Tool if needed (Action)
#   3. Get results back (Observation)
#   4. Repeat steps until ready
#   5. Provide the final user-facing answer (Final Answer)
#
# The prompt "hwchase17/react" from LangChain Hub
# contains standardized instructions for this Thought → Action → Observation → Answer loop.
# prompt = hub.pull("hwchase17/react")
output_parser = PydanticOutputParser(pydantic_object=AgentResponse)
react_prompt_with_format_instructions = PromptTemplate(
    template=REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS,
    input_variables=["input", "agent_scratchpad", "tool_names"],
).partial(format_instructions=output_parser.get_format_instructions())
# ---------------------------------------------------
# STEP 4: Create the ReAct Agent
# ---------------------------------------------------
# The ReAct agent wires the LLM, tools, and the ReAct prompt together.
# It enables the LLM to:
# - Decide when to reason internally vs. call a tool
# - Handle multiple cycles of tool use and reasoning
# - Return a clean final answer to the user
agent = create_react_agent(llm, tools, react_prompt_with_format_instructions)

# ---------------------------------------------------
# STEP 5: Create the Executor
# ---------------------------------------------------
# AgentExecutor is the "manager" that runs the full loop.
# It passes the user query into the agent and coordinates:
#   Thought → Action → Observation (repeated)
# until the Final Answer is reached.
# verbose=True lets us see the reasoning trace in the console.
agent_executor = AgentExecutor(
    agent=agent, tools=tools, verbose=True, handle_parsing_errors=True
)
extract_output = RunnableLambda(lambda x: x["output"])
parse_output = RunnableLambda(lambda x: output_parser.parse(x))
chain = agent_executor | extract_output | parse_output
# ---------------------------------------------------
# KEY IDEA (summary of ReAct in plain words)
# ---------------------------------------------------
# LLM = Brain → decides what to do
# Tools = Hands/Eyes → fetch info or perform actions
# ReAct Prompt = Instructions → teaches the LLM how to "think, act, observe"
# AgentExecutor = Manager → ensures the loop runs until the final answer


# ---------------------------------------------------
# STEP 6: Run the Agent
# ---------------------------------------------------
def main():
    # Example query: ask Gemini (via ReAct agent) to search LinkedIn jobs with Tavily.
    # Note: The agent itself decides if it should call TavilySearch or not.
    response = chain.invoke(
        {
            "input": "Search for 3 job postings for an Data Engineer using Google Cloud Platform in New York on LinkedIn and list their details"
        }
    )

    # The response will be a structured dictionary with output text
    print(response)


if __name__ == "__main__":
    main()
