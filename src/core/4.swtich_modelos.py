import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

load_dotenv()


def obtener_modelo():
    modo = os.getenv("MODEL_MODE")

    if modo == "ollama":
        print("Estás usando el modelo local Ollama\n")
        return ChatOllama(model="llama3.1:8b", temperature=0.2)
    else:
        print("Estás usando el modelo de ChatGPT\n")
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.3)


if __name__ == "__main__":
    modelo = obtener_modelo()

    respuesta = modelo.invoke("¿Quién me está respondiendo en este instante")
    print(respuesta.content)
