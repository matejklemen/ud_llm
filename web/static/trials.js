// Trying a prompt out in the back room: an experiment's answer is written again with it,
// and two answers are shown side by side. The experiment itself is not changed.

import { api, keepUpToDate } from "./api.js";
import { figureAddress, renderAnswer } from "./answers.js";
import { field, modelMenu, select } from "./ask.js";
import { h, showMore } from "./dom.js";
import { stopwatch } from "./progress.js";
import { renderCode } from "./values.js";

// What was last chosen, kept while the user goes from prompt to prompt.
const last = { experiment: null, model: null, profile: null, left: 0 };

/** `prompt`: the one shown in the editor; `text()`: what is in the editor now. */
export function trialPanel(prompt, models, text) {
  const element = h("section", { class: "trial" }, h("h2", {}, "Try it out"));
  api("experiments").then((all) => build(element, all.filter((e) => e.steps_total && e.steps_done === e.steps_total), prompt, models, text))
    .catch((error) => element.append(h("p", { class: "problem" }, error.message)));
  return element;
}

async function build(element, experiments, prompt, models, text) {
  if (!experiments.length) {
    element.append(h("p", { class: "muted" }, "Finish an experiment first; its answer can then be written again with this prompt."));
    return;
  }
  const { profiles } = await api("options");
  const id = (e) => `${e.source}/${e.name}`;
  if (!experiments.some((e) => id(e) === last.experiment)) last.experiment = id(experiments[0]);
  const experiment = select("trial-experiment", experiments.map((e) => [id(e), e.source === "runs" ? `${e.query} (${e.name})` : e.query]), last.experiment);
  const model = modelMenu("trial-model", models, last.model ?? models[0].name);
  const readers = profiles.filter((p) => p.name !== "auto");
  const profile = prompt.profile ? null : select("trial-profile", readers.map((p) => [p.name, p.label]), last.profile ?? readers[0].name);
  const write = h("button", { type: "button", class: "primary" }, "Write an answer");
  const problem = h("p", { class: "problem", role: "alert", hidden: "" });
  const answers = h("div");
  element.append(
    h("p", { class: "muted" }, "Writes the answer of a finished experiment again with the prompt above, saved or not. The experiment stays as it is."),
    h("div", { class: "choices" }, field("trial-experiment", "Experiment", experiment),
      profile ? field("trial-profile", "Answer for", profile) : null, field("trial-model", "Model", model), write), problem, answers);

  const path = () => ["trials", ...splitId(experiment.value)];
  const say = (message) => { problem.textContent = message; problem.hidden = !message; };
  let right = null; // the number of the answer on the right; null: the newest

  const draw = (state) => {
    write.disabled = state.run?.state === "writing";
    answers.replaceChildren(comparison(state, figureAddress(...splitId(experiment.value)), {
      right, choose: (side, number) => {
        if (side === "left") last.left = number; else right = number;
        draw(state);
      },
      cancel: async () => { await api.post([...path(), "cancel"]); await load(); },
    }));
  };
  const load = async () => {
    const asked = experiment.value;
    const state = { ...await api(...path()), loaded: Date.now() };
    if (asked !== experiment.value) return false; // another experiment was chosen meanwhile
    // While an answer is being written, the ones being read are left alone.
    if (!(shown === asked && state.run?.state === "writing" && answers.querySelector(".working"))) draw(state);
    shown = asked;
    return state.run?.state === "writing";
  };
  let shown = null;
  const watch = (active) => keepUpToDate(element, active, 1200, load, () => element, say);
  const open = async () => {
    say("");
    try { watch(await load()); } catch (error) { say(error.message); }
  };

  experiment.addEventListener("change", () => {
    Object.assign(last, { experiment: experiment.value, left: 0 });
    right = null;
    open();
  });
  model.addEventListener("change", () => { last.model = model.value; });
  profile?.addEventListener("change", () => { last.profile = profile.value; });
  write.addEventListener("click", async () => {
    write.disabled = true;
    say("");
    try {
      await api.post(path(), { key: prompt.key, text: text(), model: model.value, profile: profile?.value ?? null });
      right = null; // show the new one when it is there
      answers.replaceChildren();
      await open();
    } catch (error) {
      say(error.message);
      write.disabled = false;
    }
  });
  await open();
}

const splitId = (id) => [id.slice(0, id.indexOf("/")), id.slice(id.indexOf("/") + 1)];
const nameOf = (answer) => (answer.number ? `Trial ${answer.number}` : "The experiment's own answer");

function comparison({ answers, run, loaded }, figureUrl, { right, choose, cancel }) {
  const find = (number) => answers.find((a) => a.number === number);
  const left = find(last.left) ?? answers[0];
  const newest = answers.length > 1 ? answers.at(-1) : null;

  const column = (answer, side) => {
    const menu = select(`trial-${side}`, answers.map((a) => [a.number, nameOf(a)]), answer.number);
    menu.setAttribute("aria-label", `Answer on the ${side}`);
    menu.addEventListener("change", () => choose(side, Number(menu.value)));
    const facts = [answer.profile_label && `for: ${answer.profile_label}`, answer.model && `by ${answer.model.split("/").at(-1)}`].filter(Boolean).join(", ");
    return h("div", {}, menu, h("p", { class: "muted made" }, facts),
      renderAnswer(answer.markdown, figureUrl, true),
      answer.prompt ? showMore(() => h("pre", { class: "code prompt-text" }, answer.prompt), "Show its prompt", "Hide its prompt") : null);
  };
  let second;
  if (run?.state === "writing") {
    second = h("div", {}, h("div", { class: "working" }, h("div", { class: "bar-steps" }, h("span", { class: "kind-writing current" })),
      h("div", { class: "working-row" }, h("p", { role: "status" }, h("strong", {}, "Writing the answer"), " ", stopwatch(run.seconds + (Date.now() - loaded) / 1000)),
        h("button", { type: "button", class: "secondary", onclick: cancel }, "Cancel"))));
  } else if (run?.state === "failed" && right === null) {
    second = h("div", {}, h("div", { class: "notice" }, h("strong", {}, "The answer could not be written"), h("p", { class: "text" }, run.error)),
      run.log ? showMore(() => renderCode(run.log), "Show log", "Hide log") : null,
      newest ? h("button", { type: "button", class: "more", onclick: () => choose("right", newest.number) }, "Show the earlier trials") : null);
  } else if (find(right) ?? newest) second = column(find(right) ?? newest, "right");
  else second = h("p", { class: "muted empty" }, "The answer written with your prompt will be shown here.");
  return h("div", { class: "comparison" }, column(left, "left"), second);
}
