// What is shown above the plan while an experiment is planned and run, or after it stopped.

import { api } from "./api.js";
import { h, showMore } from "./dom.js";
import { icon, kind } from "./icons.js";
import { renderCode } from "./values.js";

/** Whether the experiment is changing, so that the page has to be kept up to date. */
export const isActive = (experiment) => ["planning", "running"].includes(experiment.run?.state);

/** The panel for `experiment.run`; `refresh` updates the page after a button was used.
 *  While active, call its `update(experiment)` with the newest state, and `problem(text)`. */
export function runPanel(experiment, refresh) {
  if (experiment.run.state === "waiting") return questionPanel(experiment, refresh);
  return isActive(experiment) ? activePanel(experiment, refresh) : stoppedPanel(experiment, refresh);
}

/** Passing time, e.g. "1 min 20 s", counted from the server's `setSeconds(n)`. */
export function stopwatch(seconds) {
  const element = h("span", { class: "muted" });
  let begin = 0;
  const show = () => {
    const passed = Math.max(0, Math.round((Date.now() - begin) / 1000));
    element.textContent = passed < 60 ? `${passed} s` : `${Math.floor(passed / 60)} min ${passed % 60} s`;
  };
  element.setSeconds = (n) => { begin = Date.now() - n * 1000; show(); };
  element.setSeconds(seconds);
  const clock = setInterval(() => (element.isConnected ? show() : clearInterval(clock)), 1000);
  return element;
}

function activePanel(experiment, refresh) {
  const bar = h("div", { class: "bar-steps", "aria-hidden": "true" });
  const title = h("strong");
  const detail = h("span");
  const time = stopwatch(experiment.run.seconds);
  const problem = h("p", { class: "muted", role: "alert" });
  const cancel = action("Cancel", "secondary", experiment.name, "cancel", refresh, problem);
  const element = h("section", { class: "working" }, bar,
    h("div", { class: "working-row" }, h("div", {}, h("p", { role: "status" }, title), h("p", {}, detail, " ", time)), cancel), problem);

  element.update = ({ run, steps, steps_done: done }) => {
    time.setSeconds(run.seconds);
    const current = steps.findIndex((step) => step.status === "running");
    if (run.state === "planning") {
      title.textContent = "Planning the experiment";
      detail.textContent = "Choosing the steps that will answer your question.";
      bar.replaceChildren(h("span", { class: "current" }));
    } else {
      title.textContent = "Running the experiment";
      detail.textContent = current < 0 ? `${done} of ${steps.length} steps done.` : `Step ${current + 1} of ${steps.length}: ${steps[current].title}.`;
      bar.replaceChildren(...steps.map((step) => h("span", {
        class: `${kind(step.component)} ${{ done: "done", running: "current" }[step.status] ?? ""}`,
      })));
    }
    problem.textContent = "";
  };
  element.problem = (text) => { problem.textContent = text; };
  element.update(experiment);
  return element;
}

/** The agent's question: its suggestions to choose from, and room for another answer. */
function questionPanel({ name, run }, refresh) {
  const problem = h("p", { class: "problem", role: "alert", hidden: "" });
  const own = h("input", { type: "text", maxlength: "2000", placeholder: "Something else", "aria-label": "Your own answer" });
  const ownChoice = h("input", { type: "radio", name: "answer", value: "" });
  own.addEventListener("input", () => { ownChoice.checked = true; });
  ownChoice.addEventListener("change", () => own.focus());
  const send = h("button", { type: "submit", class: "primary" }, "Answer and continue");
  const leave = h("button", { type: "button", class: "secondary" }, "Decide for me");

  const form = h("form", { class: "question" },
    h("p", { class: "question-lead" }, icon("question"), "The agent has a question before it goes on"),
    h("fieldset", {}, h("legend", {}, run.question),
      run.candidates.map((text) => h("label", {}, h("input", { type: "radio", name: "answer", value: text }), h("span", {}, text))),
      h("label", {}, ownChoice, own)),
    h("div", { class: "question-buttons" }, send, leave), problem);

  const submit = async (answer) => {
    send.disabled = leave.disabled = true;
    problem.hidden = true;
    try {
      await api.post(["experiments", "mine", name, "answer"], { step: run.step, answer });
      await refresh();
    } catch (error) {
      problem.textContent = error.message;
      problem.hidden = false;
      send.disabled = leave.disabled = false;
    }
  };
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const chosen = form.querySelector("input[name=answer]:checked");
    submit(chosen ? chosen.value || own.value : own.value);
  });
  leave.addEventListener("click", () => submit(null));
  return h("section", {}, form);
}

function stoppedPanel({ name, run, steps, steps_done: done }, refresh) {
  const log = run.log ? showMore(() => renderCode(run.log), "Show log", "Hide log") : null;
  const problem = h("p", { class: "muted", role: "alert" });
  const failed = run.state === "failed";
  const step = steps.find((s) => s.status === "failed");
  let title, button;
  if (!steps.length) {
    title = failed ? "Planning failed" : "Planning was stopped";
    button = "Try again";
  } else if (failed) {
    title = step ? `The step "${step.title}" failed` : "The experiment failed";
    button = step ? "Try this step again" : "Try again";
  } else {
    title = done ? `The experiment was stopped after ${done} of ${steps.length} steps` : "The plan is ready, but has not been run";
    button = done ? "Continue" : "Run the plan";
  }
  return h("section", {},
    h("div", { class: "notice" }, h("strong", {}, title), run.error ? h("p", { class: "text" }, run.error) : null),
    action(button, "primary", name, "start", refresh, problem), problem, log);
}

/** A button that asks the server for something, then updates the page. */
function action(label, style, name, what, refresh, problem) {
  const button = h("button", { type: "button", class: style }, label);
  button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      await api.post(["experiments", "mine", name, what]);
      await refresh();
    } catch (error) {
      problem.textContent = error.message;
      button.disabled = false;
    }
  });
  return button;
}
