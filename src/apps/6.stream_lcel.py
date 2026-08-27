from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

prompt = ChatPromptTemplate.from_template(
    "Dime una frase motivadora para programadores"
)

model = ChatOpenAI(model="gpt-4o-mini", temperature=0.8)

parser = StrOutputParser()

pipeline = prompt | model | parser

print("Streaming de la respuesta: \n")

for chuck in pipeline.stream({}):
    print(chuck, end="", flush=True)

print("\nFin del Streaming")
