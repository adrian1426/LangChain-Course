import sys

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

prompt = ChatPromptTemplate.from_template("Explica en pocas en palabras: {tema}")

model = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)

parser = StrOutputParser()

pipeline = prompt | model | parser

entrada = {"tema": "Qué es el lenguaje de expresiones de Langchain?"}

print("Streaming de la respuesta:\n")

for chunk in pipeline.stream(entrada):
    sys.stdout.write(chunk)
    sys.stdout.flush()

print("\nFin del streaming")
