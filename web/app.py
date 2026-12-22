"""The Flask app: the API under /api, and the page that uses it.

    GET /api/experiments                                   all experiments, newest first
    GET /api/experiments/<source>/<name>                   question, answer, plan, essentials
    GET /api/experiments/<source>/<name>/steps/<step>      one step in full
    GET /api/experiments/<source>/<name>/figures/<path>    an image of the experiment

    GET  /api/options                                      choices for a new experiment
    POST /api/experiments                                  {query, model, profile, clarification}: create and start
    POST /api/experiments/mine/<name>/start                continue, after a failure or a stop
    POST /api/experiments/mine/<name>/answer               {step, answer}: answer its question and continue
    POST /api/experiments/mine/<name>/cancel               stop planning or running

The back room:

    GET  /api/prompts                                      every prompt of the system
    POST /api/prompts                                      {key, text}: use it for new experiments
    POST /api/prompts/reset                                {key}: back to the default; key null: all prompts
    GET  /api/trials/<source>/<name>                       an experiment's answer, and those of its trials
    POST /api/trials/<source>/<name>                       {key, text, profile, model}: write one more
    POST /api/trials/<source>/<name>/cancel                stop writing

<source> is "mine" (the user's own) or "runs" (EXPERIMENT_RUNS, the command line).
Errors are returned as {"error": "<message>"}.
"""
from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, request, send_file

from . import config, experiments, processes, prompts, runs, trials, users


def create_app() -> Flask:
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    app.json.sort_keys = False  # keep results in the order the components wrote them
    app.json.ensure_ascii = False
    # Other websites must not be able to reach this server through the user's browser.
    app.config["TRUSTED_HOSTS"] = ["localhost", "127.0.0.1", config.HOST]

    def find(source: str, name: str) -> Path:
        return experiments.find_experiment(users.experiment_sources(users.current_user()), source, name)

    @app.get("/")
    def page():
        return app.send_static_file("index.html")

    @app.get("/api/experiments")
    def list_experiments():
        return jsonify(experiments.list_experiments(users.experiment_sources(users.current_user())))

    @app.get("/api/experiments/<source>/<name>")
    def get_experiment(source: str, name: str):
        return jsonify(experiments.overview(find(source, name)))

    @app.get("/api/experiments/<source>/<name>/steps/<step_id>")
    def get_step(source: str, name: str, step_id: str):
        return jsonify(experiments.step_details(find(source, name), step_id))

    @app.get("/api/experiments/<source>/<name>/figures/<path:relative>")
    def get_figure(source: str, name: str, relative: str):
        return send_file(experiments.figure_file(find(source, name), relative))

    @app.get("/api/options")
    def get_options():
        return jsonify(runs.options())

    def sent() -> dict:
        """The data of a POST. Every POST calls this, even if it needs no data: only requests
        declared as JSON are accepted, and other websites cannot send those here."""
        data = request.get_json()
        return data if isinstance(data, dict) else {}

    @app.post("/api/experiments")
    def create_experiment():
        data = sent()
        root = users.experiments_dir(users.current_user())
        settings = users.settings_dir(users.current_user())
        folder = runs.create(root, settings, data.get("query"), data.get("model"), data.get("profile"),
                             data.get("clarification", config.DEFAULT_CLARIFICATION))
        return jsonify(source="mine", name=folder.name), 201

    @app.post("/api/experiments/mine/<name>/start")
    def start(name: str):
        sent()
        runs.start(find("mine", name))
        return jsonify(ok=True)

    @app.post("/api/experiments/mine/<name>/answer")
    def answer(name: str):
        data = sent()
        runs.answer(find("mine", name), data.get("step"), data.get("answer"))
        return jsonify(ok=True)

    @app.post("/api/experiments/mine/<name>/cancel")
    def cancel(name: str):
        sent()
        processes.stop(find("mine", name))
        return jsonify(ok=True)

    # ---- the back room ----
    def user_settings() -> Path:
        return users.settings_dir(users.current_user())

    def trial_folder(source: str, name: str) -> Path:
        return users.trials_dir(users.current_user()) / source / name

    @app.get("/api/prompts")
    def get_prompts():
        return jsonify(prompts.all_prompts(user_settings()))

    @app.post("/api/prompts")
    def save_prompt():
        data = sent()
        prompts.save(user_settings(), data.get("key"), data.get("text"))
        return get_prompts()

    @app.post("/api/prompts/reset")
    def reset_prompts():
        prompts.reset(user_settings(), sent().get("key"))
        return get_prompts()

    @app.get("/api/trials/<source>/<name>")
    def get_trials(source: str, name: str):
        return jsonify(trials.overview(find(source, name), trial_folder(source, name)))

    @app.post("/api/trials/<source>/<name>")
    def start_trial(source: str, name: str):
        trials.start(find(source, name), trial_folder(source, name), user_settings(), sent())
        return jsonify(ok=True)

    @app.post("/api/trials/<source>/<name>/cancel")
    def cancel_trial(source: str, name: str):
        sent()
        find(source, name)
        processes.stop(trial_folder(source, name))
        return jsonify(ok=True)

    @app.errorhandler(prompts.InvalidPrompt)
    @app.errorhandler(trials.InvalidTrial)
    @app.errorhandler(runs.InvalidRequest)
    def invalid(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(experiments.NotFound)
    def not_found(error):
        return jsonify(error=str(error)), 404

    @app.after_request
    def headers(response):
        # Answers and figures are written by a model: allow nothing but our own files.
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-cache"  # always show the current files
        return response

    return app
