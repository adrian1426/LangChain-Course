import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


def connect_to_openai():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("⚠️ No se encontró tu OPENAI_API_KEY en .env")
        print("   Abre .env y pon: OPENAI_API_KEY=qwerty  (o tu clave real)")
        return

    model = ChatOpenAI(
        model="gpt-4o-mini", temperature=0.3, max_completion_tokens=200, top_p=0.9
    )
    res = model.invoke("¿para que me sirve estudiar lang chain?")
    print("✅ Respuesta del modelo:", res.content)


if __name__ == "__main__":
    print("✅ Entorno cargado correctamente")
    connect_to_openai()
