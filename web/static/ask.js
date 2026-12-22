// The form for asking a new question.

import { api } from "./api.js";
import { confirmDialog, h } from "./dom.js";

/** The form for a new experiment; `onCreated({source, name})` is called once it exists. */
export function askForm({ models, profiles, examples, defaults }, onCreated) {
  const query = h("textarea", { id: "query", rows: "2", maxlength: "2000", required: "",
    placeholder: "What would you like to find out?" });
  const model = modelMenu("model", models, defaults.model);
  const profile = select("profile", profiles.map((p) => [p.name, p.label]), defaults.profile);
  const clarification = h("input", { type: "checkbox", role: "switch", autocomplete: "off", checked: defaults.clarification ? "" : null });
  const toggle = h("label", { class: "toggle", title: "The agent may then stop and ask you something, if guessing what you mean would be risky." },
    clarification, "Ask me if unclear");
  const button = h("button", { type: "submit", class: "primary" }, "Run experiment");
  const problem = h("p", { class: "problem", role: "alert", hidden: "" });

  const form = h("form", { class: "ask" },
    h("h1", {}, h("label", { for: "query" }, "Ask a question about a language")),
    h("div", { class: "composer" }, query,
      h("div", { class: "choices" }, field("model", "Model", model), field("profile", "Answer for", profile), toggle, button)), problem,
    examples.length ? h("div", { class: "examples" }, examples.map((example) => h("button", { type: "button", onclick: () => {
      query.value = example;
      query.focus();
    } }, example))) : null);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    button.disabled = true;
    problem.hidden = true;
    try {
      onCreated(await api.post(["experiments"], {
        query: query.value, model: model.value, profile: profile.value, clarification: clarification.checked,
      }));
    } catch (error) {
      problem.textContent = error.message;
      problem.hidden = false;
      button.disabled = false;
    }
  });
  query.addEventListener("keydown", (event) => { // Enter sends, Shift+Enter starts a new line
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!button.disabled) form.requestSubmit();
    }
  });
  return form;
}

/** A menu of the models. One with a warning is only chosen if the user confirms it. */
export function modelMenu(id, models, chosen) {
  const menu = select(id, models.map((m) => [m.name, m.name.split("/").at(-1)]), chosen);
  let last = menu.value; // the last one that needed no confirmation, or got it
  menu.addEventListener("change", async () => {
    const { warning } = models.find((m) => m.name === menu.value);
    if (warning && !await confirmDialog(`Use ${menu.value}?`, warning, "Use this model", `Keep ${last}`)) menu.value = last;
    last = menu.value;
  });
  return menu;
}

export const field = (id, label, control) => h("div", {}, h("label", { for: id }, label), control);
export const select = (id, choices, chosen) => h("select", { id, autocomplete: "off" },
  choices.map(([value, label]) => h("option", { value, selected: value === chosen ? "" : null }, label)));
