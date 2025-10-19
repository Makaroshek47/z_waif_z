import gradio as gr
import ollama
import json
import os
import sqlite3
import requests
from datetime import datetime
import logging

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Проверка подключения к Ollama
print("🔍 Проверка подключения к Ollama...")
try:
    # Простая проверка что Ollama доступен
    test_response = requests.get("http://localhost:11434", timeout=5)
    if test_response.status_code == 200:
        print("✅ Ollama доступен на localhost:11434")
    else:
        print(f"❌ Ollama недоступен. HTTP статус: {test_response.status_code}")
except Exception as e:
    print(f"❌ Ошибка подключения к Ollama: {e}")

class ChatMemory:
    """Класс для хранения истории разговоров"""
    
    def __init__(self, db_path: str = "chat_memory.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Создаём базу данных если её нет"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                user_message TEXT,
                ai_response TEXT,
                metadata TEXT
            )
        ''')
        conn.commit()
        conn.close()
    
    def save_conversation(self, user_message: str, ai_response: str, metadata: dict = None):
        """Сохраняем один обмен сообщениями"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO conversations (timestamp, user_message, ai_response, metadata)
            VALUES (?, ?, ?, ?)
        ''', (datetime.now().isoformat(), user_message, ai_response, 
              json.dumps(metadata) if metadata else None))
        
        conn.commit()
        conn.close()
    
    def get_recent_conversations(self, limit: int = 10):
        """Получаем последние разговоры"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT timestamp, user_message, ai_response, metadata
            FROM conversations
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (limit,))
        
        conversations = []
        for row in cursor.fetchall():
            conversations.append({
                'timestamp': row[0],
                'user_message': row[1],
                'ai_response': row[2],
                'metadata': json.loads(row[3]) if row[3] else {}
            })
        
        conn.close()
        return conversations[::-1]

class WaifuChat:
    """Основной класс для чата с нейросетью"""
    
    def __init__(self):
        self.memory = ChatMemory()
        self.system_prompt = """Ты милая и заботливая девушка-ассистент. Ты умная, весёлая и всегда готова помочь. 
        Общайся естественно, как с близким другом. Будь немного игривой и используй эмодзи где это уместно."""
        
        # ИСПОЛЬЗУЕМ GEMMA3 КАК МОДЕЛЬ ПО УМОЛЧАНИЮ
        self.current_model = "gemma3:latest"
        self.available_models = self.get_available_models()
        
        self.CHARACTER_PRESETS = {
            "Милая ассистентка": """Ты милая, заботливая и умная девушка-ассистент. 
            Ты общаешься тепло и дружелюбно, используешь эмодзи где это уместно.
            Твоя цель - помогать пользователю и создавать приятную атмосферу.""",
            
            "Цундере персонаж": """Ты цундере - сначала ведёшь себя холодно и отстранённо, 
            но постепенно показываешь свою заботливую сторону. 
            Ты можешь делать резкие замечания, но на самом деле ты беспокоишься о пользователе.
            Не показывай свои чувства слишком открыто.""",
            
            "Учёный ассистент": """Ты умный и образованный ассистент с научным подходом. 
            Ты предоставляешь точную информацию и логические объяснения.
            Твой стиль общения формальный, но дружелюбный. Используй факты и данные.""",
            
            "Игривая подруга": """Ты весёлая и игривая подруга. Любишь шутить, смеяться и создавать лёгкую атмосферу.
            Общаешься неформально, используешь современные выражения и мемы где это уместно.
            Ты всегда поддерживаешь интересную беседу и предлагаешь интересные темы."""
        }
    
    def get_available_models(self):
        """Получаем список моделей которые есть в Ollama"""
        try:
            models = ollama.list()
            model_list = [model['name'] for model in models.get('models', [])]
            print(f"📋 Найдены модели: {model_list}")
            
            # Проверяем наличие Gemma3
            if "gemma3:latest" in model_list:
                print("🎯 Gemma3:latest найдена и будет использоваться!")
            else:
                print("⚠️  Gemma3:latest не найдена. Доступные модели:")
                for model in model_list:
                    print(f"   - {model}")
            
            return model_list
        except Exception as e:
            print(f"❌ Ошибка при получении моделей: {e}")
            # Fallback модели с приоритетом для Gemma3
            return ["gemma3:latest", "gemma2:latest", "llama3:latest", "llama2"]
    
    def generate_response(self, message: str, chat_history, temperature: float = 0.7, top_p: float = 0.9):
        """Генерируем ответ от нейросети"""
        try:
            # Создаем список сообщений для Ollama
            ollama_messages = [{"role": "system", "content": self.system_prompt}]
            
            # Правильно обрабатываем историю чата из Gradio format
            for msg in chat_history:
                if isinstance(msg, dict) and 'role' in msg and 'content' in msg:
                    ollama_messages.append(msg)
            
            # Добавляем текущее сообщение
            ollama_messages.append({"role": "user", "content": message})
            
            print(f"🚀 Отправка запроса к модели: {self.current_model}")
            print(f"📊 Сообщений в контексте: {len(ollama_messages)}")
            
            # Отправляем запрос к нейросети
            response = ollama.chat(
                model=self.current_model,
                messages=ollama_messages,
                options={
                    'temperature': temperature,
                    'top_p': top_p,
                }
            )
            
            ai_response = response['message']['content']
            print(f"✅ Получен ответ длиной {len(ai_response)} символов")
            
            # Сохраняем в память
            self.memory.save_conversation(
                message, 
                ai_response,
                metadata={
                    'model': self.current_model,
                    'temperature': temperature,
                    'top_p': top_p
                }
            )
            
            return ai_response
            
        except Exception as e:
            error_msg = f"❌ Ошибка при генерации ответа моделью {self.current_model}: {e}"
            print(error_msg)
            
            # Пытаемся переключиться на другую модель если есть
            other_models = [m for m in self.available_models if m != self.current_model]
            if other_models:
                fallback_model = other_models[0]
                print(f"🔄 Пытаемся использовать резервную модель: {fallback_model}")
                self.current_model = fallback_model
                return f"Произошла ошибка с моделью. Переключились на {fallback_model}. Попробуйте отправить сообщение ещё раз."
            
            return f"Извините, произошла ошибка: {str(e)}"
    
    def update_system_prompt(self, new_prompt: str):
        """Обновляем описание персонажа"""
        self.system_prompt = new_prompt
        print("✅ Системный промт обновлен")
    
    def set_model(self, model_name: str):
        """Меняем модель нейросети"""
        if model_name in self.available_models:
            old_model = self.current_model
            self.current_model = model_name
            print(f"✅ Модель изменена: {old_model} -> {model_name}")
            return f"Модель изменена на: {model_name}"
        else:
            error_msg = f"❌ Модель {model_name} не найдена. Доступные модели: {self.available_models}"
            print(error_msg)
            return error_msg

def create_interface():
    """Создаём весь интерфейс"""
    
    # Создаём экземпляр нашего чат-бота
    waifu = WaifuChat()
    
    def chat_function(message, chat_history, temperature, top_p):
        """Упрощенная функция чата"""
        try:
            response = waifu.generate_response(message, chat_history, temperature, top_p)
            
            # Добавляем сообщения в историю в правильном формате
            chat_history.append({"role": "user", "content": message})
            chat_history.append({"role": "assistant", "content": response})
            
            return "", chat_history
        except Exception as e:
            print(f"❌ Ошибка в chat_function: {e}")
            # Возвращаем сообщение об ошибке
            chat_history.append({"role": "user", "content": message})
            chat_history.append({"role": "assistant", "content": f"Ошибка: {str(e)}"})
            return "", chat_history
    
    # Функция очистки чата
    def clear_chat():
        return []
    
    # Функция обновления персонажа
    def update_system_prompt_interface(new_prompt):
        waifu.update_system_prompt(new_prompt)
        return "✅ Персонаж обновлен!"
    
    # Функция смены модели
    def update_model_interface(model_name):
        return waifu.set_model(model_name)
    
    # Функция для загрузки истории памяти
    def load_memory():
        conversations = waifu.memory.get_recent_conversations(15)
        if not conversations:
            return "📝 История разговоров пуста"
        
        memory_text = "💾 Последние разговоры:\n\n"
        for conv in conversations:
            memory_text += f"📅 {conv['timestamp'][:16]}\n"
            memory_text += f"👤 Вы: {conv['user_message']}\n"
            memory_text += f"🤖 Ассистент: {conv['ai_response'][:100]}...\n"
            memory_text += "─" * 50 + "\n"
        
        return memory_text
    
    # Функция для применения пресета персонажа
    def apply_preset(preset_name):
        return waifu.CHARACTER_PRESETS.get(preset_name, waifu.system_prompt)
    
    # Создаём интерфейс с помощью Gradio
    with gr.Blocks(theme=gr.themes.Soft(), title="Z-Waifu Chat with Gemma3") as interface:
        
        # Заголовок
        gr.Markdown("# 🎀 Z-Waifu Chat with Gemma3")
        gr.Markdown("*Мощный ассистент на основе Gemma3:latest*")
        
        # Вкладка чата
        with gr.Tab("💬 Чат"):
            with gr.Row():
                # Левая колонка - чат
                with gr.Column(scale=4):
                    chatbot = gr.Chatbot(
                        label="Диалог с ассистентом",
                        height=500,
                        bubble_full_width=False,
                        type="messages"
                    )
                    
                    with gr.Row():
                        message_input = gr.Textbox(
                            label="Ваше сообщение",
                            placeholder="Напишите что-нибудь...",
                            lines=2,
                            scale=4
                        )
                        send_button = gr.Button("📤 Отправить", scale=1)
                
                # Правая колонка - настройки
                with gr.Column(scale=1):
                    gr.Markdown("### ⚙️ Настройки модели")
                    
                    model_selector = gr.Dropdown(
                        choices=waifu.available_models,
                        label="Модель нейросети",
                        value=waifu.current_model,
                        info="Gemma3:latest рекомендуется"
                    )
                    
                    temperature_slider = gr.Slider(
                        minimum=0.1, maximum=1.0, value=0.7,
                        label="Температура (креативность)",
                        info="Чем выше, тем более креативные ответы"
                    )
                    
                    top_p_slider = gr.Slider(
                        minimum=0.1, maximum=1.0, value=0.9,
                        label="Top-p (разнообразие)",
                        info="Чем выше, тем более разнообразные ответы"
                    )
                    
                    clear_button = gr.Button("🗑️ Очистить чат")
                    
                    # Статус модели
                    model_status = gr.Textbox(
                        label="Статус модели",
                        value=f"✅ Используется: {waifu.current_model}",
                        interactive=False
                    )
        
        # Вкладка настроек персонажа
        with gr.Tab("🎭 Настройки персонажа"):
            gr.Markdown("### Настройте личность вашего ассистента")
            
            with gr.Row():
                character_preset = gr.Dropdown(
                    choices=list(waifu.CHARACTER_PRESETS.keys()),
                    label="Быстрый выбор персонажа",
                    value="Милая ассистентка"
                )
            
            prompt_input = gr.Textbox(
                label="Описание персонажа (системный промт)",
                value=waifu.system_prompt,
                lines=8,
                placeholder="Опишите характер, манеру речи, особенности поведения...",
                info="Этот текст задаёт личность ассистента"
            )
            
            with gr.Row():
                update_button = gr.Button("💾 Сохранить персонажа")
                status_output = gr.Textbox(label="Статус", interactive=False, scale=4)
        
        # Вкладка памяти
        with gr.Tab("🧠 Память"):
            gr.Markdown("### История ваших разговоров")
            
            memory_display = gr.Textbox(
                label="Сохранённые диалоги",
                lines=15,
                interactive=False
            )
            
            with gr.Row():
                refresh_memory_button = gr.Button("🔄 Обновить историю")
        
        # Вкладка TTS (текст в речь)
        with gr.Tab("🔊 Озвучка"):
            gr.Markdown("### Преобразование текста в речь")
            
            tts_text = gr.Textbox(
                label="Текст для озвучки",
                placeholder="Введите текст который нужно озвучить...",
                lines=5
            )
            
            with gr.Row():
                tts_voice = gr.Dropdown(
                    choices=["женский", "мужской", "нейтральный"],
                    label="Тип голоса",
                    value="женский"
                )
            
            tts_button = gr.Button("🎵 Озвучить текст")
            tts_status = gr.Textbox(
                label="Статус TTS", 
                interactive=False,
                value="Для работы TTS установите библиотеку pyttsx3 или gTTS"
            )
            
            def tts_function(text, voice):
                if not text.strip():
                    return "Введите текст для озвучки"
                return f"TTS: '{text[:50]}...' голос: {voice}. Установите TTS библиотеку для реальной работы."
            
            tts_button.click(tts_function, inputs=[tts_text, tts_voice], outputs=tts_status)
        
        # Обработчики событий
        
        send_button.click(
            chat_function,
            inputs=[message_input, chatbot, temperature_slider, top_p_slider],
            outputs=[message_input, chatbot]
        )
        
        message_input.submit(
            chat_function,
            inputs=[message_input, chatbot, temperature_slider, top_p_slider],
            outputs=[message_input, chatbot]
        )
        
        clear_button.click(clear_chat, outputs=[chatbot])
        
        update_button.click(
            update_system_prompt_interface,
            inputs=[prompt_input],
            outputs=[status_output]
        )
        
        character_preset.change(
            apply_preset,
            inputs=[character_preset],
            outputs=[prompt_input]
        )
        
        def update_model_handler(model_name):
            status = update_model_interface(model_name)
            return status, f"✅ Используется: {waifu.current_model}"
        
        model_selector.change(
            update_model_handler,
            inputs=[model_selector],
            outputs=[status_output, model_status]
        )
        
        refresh_memory_button.click(load_memory, outputs=[memory_display])
        
        interface.load(load_memory, outputs=[memory_display])
    
    return interface

# Запуск приложения
if __name__ == "__main__":
    print("🚀 Запуск Z-Waifu Chat с Gemma3...")
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True
    )