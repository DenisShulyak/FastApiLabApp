from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline
import uvicorn

app = FastAPI(
    title="Генератор списка дел на день",
    description="API для генерации структурированного списка дел на продуктивный день с использованием модели ruGPT-3 small.",
    version="1.0.0"
)

# Кэшируем модель для эффективности (аналогично @st.cache_resource в Streamlit)
model = None


def load_model():
    global model
    if model is None:
        try:
            model = pipeline(
                "text-generation",
                model="ai-forever/rugpt3small_based_on_gpt2",
                tokenizer="ai-forever/rugpt3small_based_on_gpt2"
            )
            print("✅ Модель загружена успешно!")
        except Exception as e:
            raise RuntimeError(f"❌ Ошибка загрузки модели: {e}")
    return model


# Инициализируем модель при старте приложения
@app.on_event("startup")
async def startup_event():
    load_model()


# Модель запроса (опционально, если хотим кастомизировать промпт или параметры)
class GenerateRequest(BaseModel):
    max_length: int = 400
    temperature: float = 0.8
    num_return_sequences: int = 1


# Эндпоинт для генерации списка дел
@app.post("/generate", summary="Генерировать список дел", response_description="Сгенерированный текст списка дел")
async def generate_todo_list(request: GenerateRequest):
    try:
        prompt = """Сгенерируй структурированный список обязательных дел на продуктивный день. Включи следующие категории:
1. Утренний ритуал
2. Рабочие задачи
3. Здоровье и спорт
4. Личное развитие
5. Вечерний ритуал
Список должен быть на русском языке и содержать конкретные практические задачи:"""

        result = model(
            prompt,
            max_length=request.max_length,
            num_return_sequences=request.num_return_sequences,
            temperature=request.temperature,
            do_sample=True,
            pad_token_id=50256
        )

        generated_text = result[0]['generated_text']
        if generated_text.startswith(prompt):
            generated_text = generated_text[len(prompt):].strip()

        return {"generated_text": generated_text}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"❌ Ошибка при генерации: {e}")


# Эндпоинт для здоровья приложения
@app.get("/health", summary="Проверить статус API")
async def health_check():
    return {"status": "healthy", "model_loaded": model is not None}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)