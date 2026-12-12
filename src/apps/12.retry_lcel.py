import random
import time

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI

load_dotenv()


def riesgo_de_fallo(x):
    print("Ejecutando riesgo_de_fallo con entrada: ", x)
    if random.random() < 0.4:
        raise ValueError("ERROR SIMULADO")
    return x


prompt = ChatPromptTemplate.from_template("Explica brevemente: {tema}")
model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
parser = StrOutputParser()

pipeline = (
    RunnableLambda(riesgo_de_fallo)
    | (lambda x: {"tema": x["tema"]})
    | prompt
    | model
    | parser
)


def run_with_retry(pipeline, entrada, intentos=3, pausa=1):
    ultimo_error = None

    for i in range(intentos):
        try:
            return pipeline.invoke(entrada)
        except Exception as e:
            ultimo_error = e
            print(f"Intento {i + 1} fallido: {e}")
            if i < intentos - 1:
                time.sleep(pausa)
    raise ultimo_error


if __name__ == "__main__":
    entrada = {"tema": "Lenguaje de expresiones de Langchain"}
    print("Ejecutando Pipeline con reintentos...\n")

    respuesta = run_with_retry(pipeline, entrada)
    print("Resultado final: ", respuesta)
