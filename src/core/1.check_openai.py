import os

from dotenv import load_dotenv

# 👉 Import NUEVO
from langchain_openai import ChatOpenAI

load_dotenv()


def test_langchain():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("⚠️ No se encontró tu OPENAI_API_KEY en .env")
        print("   Abre .env y pon: OPENAI_API_KEY=qwerty  (o tu clave real)")
        return

    # Modelo de ejemplo; ajusta al que tengas acceso
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    res = model.invoke("Di exactamente: LangChain OK")
    print("✅ Respuesta del modelo:", res.content)


if __name__ == "__main__":
    print("✅ Entorno cargado correctamente")
    test_langchain()
