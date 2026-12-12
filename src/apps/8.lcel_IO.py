from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

prompt = ChatPromptTemplate.from_template("Responde brevemente: {pregunta}")

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

parser = StrOutputParser()

pipeline = prompt | model | parser

entrada = {"pregunta": "¿Cómo funciona una computadora?"}

respuesta = pipeline.invoke(entrada)

print("Pregunta:", entrada["pregunta"])
print("Respuesta:", respuesta)
