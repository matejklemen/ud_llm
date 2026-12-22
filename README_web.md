# UD grammatical analysis agent - web interface

Ask a linguistic question; the agent plans an experiment on Universal Dependencies
treebanks, runs it, and writes an answer.

## Setup

You need Python 3.10 or newer. In the project folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

To run experiments you also need:
- an API key (`.env` with `OPENAI_API_KEY=...`) and 
- the treebanks in `UD_data/<treebank id>/` (treebank folders downloaded from the Universal Dependencies website). 

Viewing experiments needs neither; for that alone, `pip install flask` is enough.

## The web interface

```bash
python run_web.py
```

Then open <http://127.0.0.1:5000>. If that port is taken (on a Mac, AirPlay uses it), choose another:
`PORT=5050 python run_web.py` (Windows PowerShell: `$env:PORT=5050; python run_web.py`).

For now it shows finished and unfinished experiments, and changes nothing. It lists:

- `EXPERIMENT_RUNS/`: runs made from the command line;
- `users/local/experiments/`: your own experiments (created at the first start).

Each folder directly inside these that contains `user_query.txt` or `experiment_plan.json`
is an experiment. New runs appear when you reload the page.

There is no login, so the server only accepts connections from your own computer.

### Where things are

| File | What it does |
|---|---|
| `run_web.py` | starts the server |
| `web/config.py` | settings: port, folders |
| `web/app.py` | the API (its addresses are listed at the top) |
| `web/experiments.py` | reads the experiment folders |
| `web/users.py` | whose folders are used; the place to add more users later |
| `web/static/` | the page: `app.js` (views), `plan.js` (plan and steps), `values.js` (results), `dom.js` (helpers), `style.css` |
| `web/static/vendor/` | marked, DOMPurify and the Gentium font, included so nothing is loaded from the internet |

There is no build step: edit a file and reload the page. After editing a `.py` file, restart the server.
