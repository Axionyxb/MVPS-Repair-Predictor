"""python run.py — веб-страница, консольные расчёты и четыре графика."""
import argparse
import json
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
import webbrowser
from data import ROOT
from onnx_inference import OnnxPredictor
from web_app import already_running


def wait_ready(port, process=None, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError("Веб-приложение не запустилось. Проверьте сообщения выше.")
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                health = json.load(response)
            if health.get("model_loaded") and health.get("runtime") == "ONNX Runtime":
                return
        except (OSError, URLError, ValueError):
            pass
        time.sleep(0.2)
    raise RuntimeError("Модель веб-приложения недоступна. Проверьте экспорт ONNX и перезапустите приложение.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Общий запуск демонстрации МВПС")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="Не открывать браузер автоматически")
    parser.add_argument("--no-plots", action="store_true", help="Сохранить графики без открытия окон")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Порт должен быть от 1 до 65535")

    # Проверяем готовые артефакты до запуска окон. Обучение и экспорт здесь не выполняются.
    OnnxPredictor()
    server, plots = None, None
    try:
        if already_running(args.port):
            print(f"Используем работающее приложение: http://127.0.0.1:{args.port}", flush=True)
        else:
            server = subprocess.Popen([sys.executable, "-u", str(ROOT / "web_app.py"),
                                       "--port", str(args.port)], cwd=ROOT, start_new_session=True)
        wait_ready(args.port, server)
        if not args.no_browser:
            if not webbrowser.open(f"http://127.0.0.1:{args.port}", new=2):
                print(f"Откройте в браузере: http://127.0.0.1:{args.port}", flush=True)
        command = [sys.executable, "-u", str(ROOT / "app.py")]
        if args.no_plots:
            command.append("--no-show")
        plots = subprocess.Popen(command, cwd=ROOT, start_new_session=True)
        print("\nОбщий запуск: веб-приложение, расчёты и графики. Для остановки нажмите Ctrl+C.", flush=True)
        while True:
            if server is not None and server.poll() is not None:
                raise RuntimeError("Веб-приложение завершило работу.")
            if plots is not None and plots.poll() is not None:
                if plots.returncode != 0:
                    raise RuntimeError("Не удалось показать расчёты и графики. Проверьте сообщения выше.")
                plots = None
                if args.no_plots:
                    print("Расчёты выполнены, графики сохранены в results.", flush=True)
            if server is None and plots is None:
                return
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nДемонстрация остановлена.", flush=True)
    finally:
        # Завершаем только дочерние процессы этого запуска. Чужой/ранее запущенный сервер не трогаем.
        for process in [plots, server]:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Не удалось запустить демонстрацию: {error}", file=sys.stderr)
        sys.exit(1)
