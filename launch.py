"""Первый запуск устанавливает зависимости в отдельное окружение."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser
import venv

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv-demo"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
URL = "http://127.0.0.1:8000"

def ready():
    try:
        with urllib.request.urlopen(URL + "/health", timeout=1) as response:
            data = json.load(response)
        return data.get("model_loaded") is True and data.get("runtime") == "ONNX Runtime"
    except (OSError, ValueError):
        return False

def main():
    os.chdir(ROOT)
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        print("Установите Python 3.10, 3.11 или 3.12 и запустите снова.")
        return 1
    if ready():
        print("Веб-приложение уже работает:", URL)
        webbrowser.open(URL)
        return 0
    requirements = ROOT / "requirements-web.txt"
    fingerprint = hashlib.sha256(requirements.read_bytes()).hexdigest()
    marker = ENV / ".requirements-ready"
    if not PYTHON.exists():
        print("Создаём окружение Python...", flush=True)
        venv.EnvBuilder(with_pip=True).create(ENV)
    if not marker.exists() or marker.read_text() != fingerprint:
        print("Устанавливаем библиотеки. Нужен интернет, первый запуск может занять несколько минут.", flush=True)
        subprocess.run([str(PYTHON), "-m", "pip", "install", "-r", str(requirements)], check=True)
        marker.write_text(fingerprint)
    print("Запускаем веб-приложение...", flush=True)
    process = subprocess.Popen([str(PYTHON), "-u", "web_app.py"], cwd=ROOT)
    try:
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            if process.poll() is not None:
                print("Сервер завершился. Проверьте сообщение выше.")
                return 1
            if ready():
                print("Откройте", URL, "Для остановки нажмите Ctrl+C.")
                webbrowser.open(URL)
                return process.wait()
            time.sleep(0.3)
        print("Сервер не ответил вовремя.")
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, subprocess.CalledProcessError) as error:
        print("Ошибка запуска:", error)
        sys.exit(1)
