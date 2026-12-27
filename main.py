import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()
llm = ChatGroq(model=os.getenv("MODEL"))
print(llm.invoke("Say hello in one line").content)