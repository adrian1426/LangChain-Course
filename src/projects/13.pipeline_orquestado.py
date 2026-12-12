import json
import time

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

load_dotenv(override=True)

openai_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
ollama_model = ChatOllama(model="llama3.1:8b", temperature=0)

parser = JsonOutputParser()

prompt_traduccion = ChatPromptTemplate.from_template(
    "Traduce al inglés este texto: {texto}"
)

prompt_tono = ChatPromptTemplate.from_template(
    "Reescribe este texto en un tono {tono}: {texto}"
)

prompt_validacion = ChatPromptTemplate.from_template(
    """Devuelve un JSON válido con esta estructura:
    {{
        "original": "...",
        "traducción": "...",
        "ajustada": "..."
    }}
    Usa el siguiente texto base:
    original: {original}
    traducción: {traduccion}
    ajustada: {ajustada}"""
)

traductor = prompt_traduccion | openai_model
ajustador = prompt_tono | openai_model
validador = prompt_validacion | openai_model | parser


def retry_fallback(func, entrada, intentos=2, delay=1):
    for i in range(intentos):
        try:
            return func(entrada)
        except Exception as e:
            print(f"Intento {i + 1} fallido: {e}")
            time.sleep(delay)
    print("Fallback -> Modelo Local (Ollama)")
    return (prompt_validacion | ollama_model | parser).invoke(entrada)


def orquestar(input: dict):
    texto = input["texto"]
    traduccion = (traductor | RunnableLambda(lambda x: x.content)).invoke(
        {"texto": texto}
    )

    tono = input.get("tono", "neutral")
    ajustada = (ajustador | RunnableLambda(lambda x: x.content)).invoke(
        {"tono": tono, "texto": traduccion}
    )

    entrada_val = {"original": texto, "traduccion": traduccion, "ajustada": ajustada}
    resultado = retry_fallback(validador.invoke, entrada_val)
    return resultado


pipeline = RunnableLambda(orquestar)

if __name__ == "__main__":
    texto = input("🧠Ingresa un texto en español: ")
    tono = input("🧐¿Tono (formal/informal)?").strip().lower() or "neutral"

    print("🌐Procesando...\n")
    try:
        resultado = pipeline.invoke({"texto": texto, "tono": tono})
        print("✅Resultado final (JSON):")
        print(json.dumps(resultado, indent=2, ensure_ascii=False))
    except Exception as e:
        print(f"Error: {e}")
