import ollama
import requests

def test_connection():
    print("🧪 Тестирование подключения к Ollama...")
    
    try:
        # Тест 1: Проверка HTTP подключения
        print("1. Проверка HTTP...")
        response = requests.get("http://localhost:11434/api/tags", timeout=10)
        print(f"   ✅ HTTP статус: {response.status_code}")
        
        # Тест 2: Проверка списка моделей
        print("2. Проверка списка моделей...")
        models = ollama.list()
        print(f"   ✅ Моделей найдено: {len(models['models'])}")
        for model in models['models']:
            print(f"      - {model['name']}")
        
        # Тест 3: Проверка генерации ответа
        print("3. Тест генерации ответа...")
        response = ollama.chat(
            model='gemma3:latest',
            messages=[{'role': 'user', 'content': 'Привет! Ответь коротко.'}]
        )
        print(f"   ✅ Ответ получен: {response['message']['content'][:50]}...")
        
        print("\n🎉 Все тесты пройдены! Ollama работает корректно.")
        
    except requests.exceptions.ConnectionError as e:
        print(f"❌ Ошибка подключения: {e}")
    except requests.exceptions.Timeout as e:
        print(f"❌ Таймаут подключения: {e}")
    except Exception as e:
        print(f"❌ Неизвестная ошибка: {e}")

if __name__ == "__main__":
    test_connection()