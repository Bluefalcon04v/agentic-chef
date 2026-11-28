from dotenv import load_dotenv
from langchain.agents import create_agent
from prompt import SYSTEM_PROMPT, CHEF_PROMPT
from langchain.messages import HumanMessage 
from web_tools import web_search
from image_decoder import choose_image_file, build_image_message
from groq import BadRequestError
import logging 


logging.basicConfig(
    level = logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

load_dotenv()

logging.info("creating our agent....")

agent = create_agent(
    model="gpt-4o-mini",
    tools=[web_search],
    system_prompt=SYSTEM_PROMPT
)

logging.info("choosing out image....")
path = choose_image_file()
message = build_image_message(path, CHEF_PROMPT)

logging.info("invoking our agent....")
try:
    response = agent.invoke({
        "messages":[message]
    })
except BadRequestError as e:
    print("\n--- GROQ ERROR ---")
    print(e)
    print("\n--- ERROR BODY ---")
    print(e.body)
    raise

print(response["messages"][-1].content)