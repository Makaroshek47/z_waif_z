#!/usr/bin/env python3
"""
Запуск Z-Waifu Chat с Gemma3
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
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            print("✅ Ollama работает и отвечает!")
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

def check_models():
    """Проверяем установленные модели"""
    print("🔍 Проверяем установленные модели...")
    
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=10)
        if response.status_code == 200:
            data = response.json()
            models = data.get('models', [])
            if models:
                print("✅ Найдены модели:")
                for model in models:
                    print(f"   - {model['name']}")
                
                # ПРОВЕРЯЕМ ЕСТЬ ЛИ GEMMA3
                gemma3_models = [m for m in models if 'gemma3' in m['name'].lower()]
                if gemma3_models:
                    print("🎯 Gemma3 найдена! Будет использоваться по умолчанию.")
                else:
                    print("⚠️  Gemma3 не найдена. Рекомендуем скачать:")
                    print("   Выполните: ollama pull gemma3:latest")
                    print("   Доступные модели будут использованы из списка выше.")
                
                return True
            else:
                print("❌ Модели не найдены. Нужно скачать модель:")
                print("   Выполните: ollama pull gemma3:latest")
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
        import ollama
        print("✅ Ollama Python client установлен")
    except ImportError:
        print("❌ Ollama Python client не установлен. Устанавливаем...")
        subprocess.run([sys.executable, "-m", "pip", "install", "ollama"])
    
    try:
        import sqlite3
        print("✅ SQLite3 доступен")
    except ImportError:
        print("❌ SQLite3 не доступен")

def main():
    print("🎀 Z-Waifu Chat with Gemma3 - Запуск")
    print("=" * 50)
    
    # Устанавливаем зависимости
    install_dependencies()
    print("-" * 50)
    
    # Проверяем подключение к Ollama
    if not check_ollama():
        print("\n❌ Не удалось подключиться к Ollama")
        print("\n🔧 Решения:")
        print("1. Убедитесь что Ollama установлен: https://ollama.com/download")
        print("2. Запустите вручную: ollama serve")
        print("3. Проверьте что порт 11434 свободен")
        return
    
    print("-" * 50)
    
    # Проверяем модели
    check_models()
    
    print("-" * 50)
    
    # Запускаем основное приложение
    print("🚀 Запуск основного приложения...")
    try:
        from app import create_interface
        
        demo = create_interface()
        print("✅ Приложение запущено!")
        print("🌐 Откройте браузер: http://localhost:7860")
        print("🤖 Используемая модель: gemma3:latest")
        print("⏹️  Для остановки нажмите Ctrl+C")
        
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            inbrowser=True
        )
    except Exception as e:
        print(f"❌ Ошибка при запуске: {e}")
        print("\n🔧 Убедитесь что:")
        print("1. Ollama запущен: ollama serve")
        print("2. Модель gemma3:latest установлена: ollama pull gemma3:latest")

if __name__ == "__main__":
    main()