from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

prompt = ChatPromptTemplate.from_template("Traduce al inglés: {texto}")

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

parser = StrOutputParser()

pipeline = prompt | model | parser

entradas = [{"texto": "Hola"}, {"texto": "Buenos días"}, {"texto": "¿Cómo estás"}]

respuestas = pipeline.batch(entradas)

for entrada, salida in zip(entradas, respuestas):
    print(f"{entrada['texto']} -> {salida}")
