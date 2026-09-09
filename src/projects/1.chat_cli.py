import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI


def obtener_modelo():
    load_dotenv(override=True)

    modo = os.getenv("MODEL_MODE").strip().lower()

    if modo == "ollama":
        modelo_local = "llama3.1:8b"
        print(f"🦙Usando modelo local (Ollama: {modelo_local})")
        return ChatOllama(model=modelo_local, temperature=0.4)
    else:
        print("☁️Usando el modelo de OpenAI")
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.4)


prompt = ChatPromptTemplate.from_template(
    """Eres un asistente útil llamado LangBot.
    Responde siempre de manera clara, breve y amable.
    Usuario: {input}
    LangBot:"""
)


def crear_pipeline(modelo):
    parser = StrOutputParser()
    return prompt | modelo | parser


def iniciar_chat():
    print("Chat CLI minimalista - Escribe 'salir' para terminar la ejecución.\n")

    modelo = obtener_modelo()
    pipeline = crear_pipeline(modelo)
    historial = []

    while True:
        user_input = input("🥸Tú: ").strip()

        if user_input.lower() in ["salir", "exit", "quit"]:
            print("👋¡Hasta luego!")
            break

        print("🤖LangBot:", end=" ", flush=True)

        try:
            for chunk in pipeline.stream({"input": user_input}):
                print(chunk, end="", flush=True)
            print("\n")
        except Exception as e:
            print(f"Error al procesar la respuesta : {e}\n")

        historial.append({"user": user_input})


if __name__ == "__main__":
    iniciar_chat()
