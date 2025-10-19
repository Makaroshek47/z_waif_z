#!/usr/bin/env python3
"""
Запуск Z-Waifu Chat с проверкой подключения
"""

import sys
import os
import requests
import subprocess
import time

def check_ollama():
    """Проверяем статус Ollama"""
    print("🔍 Проверяем подключение к Ollama...")
    
    try:
        response = requests.get("http://localhost:11434", timeout=5)
        if response.status_code == 200:
            print("✅ Ollama работает!")
            return True
        else:
            print(f"❌ Ollama отвечает с ошибкой: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Не удалось подключиться к Ollama")
        return False
    except Exception as e:
        print(f"❌ Неизвестная ошибка: {e}")
        return False

def start_ollama_if_needed():
    """Запускаем Ollama если он не запущен"""
    if not check_ollama():
        print("🚀 Пытаемся запустить Ollama...")
        try:
            # Запускаем Ollama в фоне
            if os.name == 'nt':  # Windows
                subprocess.Popen(['ollama', 'serve'], 
                               stdout=subprocess.DEVNULL, 
                               stderr=subprocess.DEVNULL)
            else:  # Mac/Linux
                subprocess.Popen(['ollama', 'serve'], 
                               stdout=subprocess.DEVNULL, 
                               stderr=subprocess.DEVNULL,
                               start_new_session=True)
            
            # Ждём запуска
            print("⏳ Ожидаем запуск Ollama...")
            for i in range(10):
                time.sleep(2)
                if check_ollama():
                    print("✅ Ollama успешно запущен!")
                    return True
                print(f"   {i+1}/10...")
            
            print("❌ Не удалось запустить Ollama автоматически")
            return False
        except Exception as e:
            print(f"❌ Ошибка при запуске Ollama: {e}")
            return False
    return True

def check_gemma3():
    """Проверяем наличие Gemma3"""
    print("🔍 Проверяем наличие Gemma3...")
    
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=10)
        if response.status_code == 200:
            data = response.json()
            models = data.get('models', [])
            
            gemma3_exists = any('gemma3' in model['name'].lower() for model in models)
            
            if gemma3_exists:
                print("✅ Gemma3 найдена!")
                return True
            else:
                print("❌ Gemma3 не найдена")
                return False
        else:
            print("❌ Не удалось получить список моделей")
            return False
    except Exception as e:
        print(f"❌ Ошибка при проверке моделей: {e}")
        return False

def install_dependencies():
    """Устанавливаем зависимости"""
    print("📦 Проверяем зависимости...")
    
    try:
        import gradio
        print("✅ Gradio установлен")
    except ImportError:
        print("❌ Gradio не установлен. Устанавливаем...")
        subprocess.run([sys.executable, "-m", "pip", "install", "gradio"])
    
    try:
        import requests
        print("✅ Requests установлен")
    except ImportError:
        print("❌ Requests не установлен. Устанавливаем...")
        subprocess.run([sys.executable, "-m", "pip", "install", "requests"])

def main():
    print("🎀 Z-Waifu Chat - Запуск")
    print("=" * 50)
    
    # Устанавливаем зависимости
    install_dependencies()
    print("-" * 50)
    
    # Проверяем и запускаем Ollama
    if not start_ollama_if_needed():
        print("\n❌ Не удалось подключиться к Ollama")
        print("\n🔧 Решения:")
        print("1. Запустите Ollama вручную: ollama serve")
        print("2. Убедитесь что Ollama установлен: https://ollama.com/download")
        print("3. Проверьте что порт 11434 свободен")
        return
    
    print("-" * 50)
    
    # Проверяем Gemma3
    if not check_gemma3():
        print("⚠️  Gemma3 не найдена, но приложение будет работать")
        print("💡 Для скачивания выполните: ollama pull gemma3:latest")
    
    print("-" * 50)
    print("🚀 Запуск приложения...")
    
    try:
        from app_fixed import create_interface
        
        demo = create_interface()
        print("✅ Приложение запущено!")
        print("🌐 Откройте браузер: http://localhost:7860")
        print("⏹️  Для остановки нажмите Ctrl+C")
        
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            inbrowser=True
        )
    except Exception as e:
        print(f"❌ Ошибка при запуске: {e}")

if __name__ == "__main__":
    main()