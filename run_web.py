"""Start the web interface:  python run_web.py"""
from web import config
from web.app import create_app

if __name__ == "__main__":
    print(f"\n  Open http://{config.HOST}:{config.PORT} in your browser. Stop with Ctrl+C.\n", flush=True)
    create_app().run(host=config.HOST, port=config.PORT, threaded=True)
