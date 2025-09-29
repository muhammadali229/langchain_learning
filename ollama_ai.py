from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama  # <-- Ollama integration for LangChain


load_dotenv(override=True)

def main():
    info = """
        Elon Reeve Musk (/ˈiːlɒn/ EE-lon; born June 28, 1971) is an international businessman and entrepreneur...
        (same text as before)
    """

    # 1. Define a summary template
    summary_template_input = """
        Given the information {info} about the person, please create:
        1. A short summary
        2. Two interesting facts
    """
    summary_prompt_template = PromptTemplate(
        input_variables=["info"], 
        template=summary_template_input
    )

    # 2. Initialize Gemma 3 (270M) via Ollama
    # Make sure you have `ollama run gemma3:270m` working locally first
    llm = ChatOllama(model="gemma3:270m", temperature=0)

    # 3. Chain prompt + model
    summary_chain = summary_prompt_template | llm

    # 4. Run it
    response = summary_chain.invoke({"info": info})
    print(response.content)


if __name__ == "__main__":
    main()
