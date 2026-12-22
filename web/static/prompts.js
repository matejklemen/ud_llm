// The back room: all prompts of the system. Each can be read; some can be changed, tried
// out (trials.js), and reset to their default.

import { api } from "./api.js";
import { confirmDialog, h, showMore } from "./dom.js";
import { badge, componentName } from "./icons.js";
import { trialPanel } from "./trials.js";

// The order in which the agent uses them.
const ORDER = ["user_profiles", "planner", "shared", "clarification", "operationalize", "dataset_selection", "code_generation",
  "result_analysis", "visualization", "answer_summarization"];
const FIRST = "answer_summarization/main";

/** Unsaved texts, by prompt. They outlive a reload, but not the browser's tab. */
const drafts = {
  get(key) { try { return sessionStorage.getItem(`draft:${key}`); } catch { return null; } },
  set(key, text) { try { sessionStorage.setItem(`draft:${key}`, text); } catch { /* it then lasts until the prompt is left */ } },
  delete(key) { try { sessionStorage.removeItem(`draft:${key}`); } catch { /* nothing to delete */ } },
};

/** The whole view, showing the prompt `key` ("<component>/<name>"; the answer prompt if it is empty). */
export async function promptsRoom(key) {
  let prompts = await api("prompts");
  const { models } = await api("options");
  const chosen = () => prompts.find((p) => p.key === (key || FIRST)) ?? prompts[0];
  const room = h("div", { class: "room" });
  const draw = (message) => room.replaceChildren(sidebar(prompts, chosen(), resetAll), h("div", { class: "room-main" }, editor(chosen(), change, message),
    chosen().component === "answer_summarization" && chosen().editable ? trial : null));

  // Saves or resets on the server, then shows the newest state. Errors are the caller's.
  const change = async (path, data, message) => {
    prompts = await api.post(["prompts", ...path], data);
    draw(message);
  };
  const resetAll = async () => {
    const changed = prompts.filter((p) => p.changed);
    const names = changed.map((p) => fullName(p)).join("; ");
    if (!await confirmDialog("Reset all prompts?", `Your versions will be deleted: ${names}.`, "Reset all", "Cancel")) return;
    changed.forEach((p) => drafts.delete(p.key));
    try { await change(["reset"], { key: null }, "All prompts are back to their defaults."); } catch (error) { draw(error.message); }
  };
  // The trial panel stays when the prompt is saved, as it may be showing or writing answers.
  const trial = trialPanel(chosen(), models, () => room.querySelector("textarea.prompt").value);
  draw();
  return room;
}

const fullName = (p) => `${componentName(p.component)}, ${p.title}`;

function sidebar(prompts, chosen, resetAll) {
  const place = (component) => (ORDER.indexOf(component) + 1) || ORDER.length + 1;
  const components = [...new Set(prompts.map((p) => p.component))].sort((a, b) => place(a) - place(b));
  const link = (p) => h("li", {}, h("a", { href: `#/prompts/${p.key}`, "aria-current": p === chosen ? "page" : null },
    h("span", {}, p.title), p.changed ? h("span", { class: "changed" }, "changed") : null,
    !p.editable ? h("span", { class: "muted" }, "read only") : null));
  return h("nav", { class: "room-side", "aria-label": "Prompts" },
    h("a", { class: "back", href: "#/" }, "Back to experiments"), h("h1", {}, "Prompts"),
    components.map((component) => h("section", {}, h("h2", {}, badge(component), componentName(component)),
      h("ul", {}, prompts.filter((p) => p.component === component).sort((a, b) => Boolean(b.profile) - Boolean(a.profile)).map(link)))),
    prompts.some((p) => p.changed) ? h("button", { type: "button", class: "secondary", onclick: resetAll }, "Reset all to defaults") : null);
}

function editor(prompt, change, firstMessage) {
  const message = h("p", { class: "message", role: "status" }, firstMessage ?? "");
  const variables = Object.entries(prompt.variables);
  const head = [
    h("div", { class: "room-title" }, badge(prompt.component), h("h2", {}, prompt.title === "main" ? componentName(prompt.component) : prompt.title),
      prompt.title === "main" ? null : h("span", { class: "muted" }, componentName(prompt.component))),
    h("p", { class: "muted" }, prompt.description),
  ];
  const placeholders = variables.length ? showMore(() => h("dl", { class: "fields placeholders" }, variables.map(([name, text]) =>
    [h("dt", {}, h("code", {}, `{{${name}}}`)), h("dd", {}, text)]).flat()), "Show its placeholders", "Hide its placeholders") : null;
  if (!prompt.editable) return h("section", {}, head, placeholders, h("pre", { class: "code prompt-text" }, prompt.text), message);

  const text = h("textarea", { class: "prompt", "aria-label": "Prompt", spellcheck: "false" });
  text.value = drafts.get(prompt.key) ?? prompt.text;
  const state = h("span", { class: "muted" });
  const run = (button, path, data, done) => async () => {
    button.disabled = true;
    try {
      const draft = drafts.get(prompt.key);
      drafts.delete(prompt.key);
      try { await change(path, data(), done); } catch (error) {
        if (draft !== null) drafts.set(prompt.key, draft);
        throw error;
      }
    } catch (error) {
      message.textContent = error.message;
      button.disabled = false;
    }
  };
  const save = h("button", { type: "button", class: "primary" }, "Save for new experiments");
  const discard = h("button", { type: "button", class: "secondary" }, "Discard changes");
  const reset = h("button", { type: "button", class: "secondary" }, "Reset to default");
  save.addEventListener("click", run(save, [], () => ({ key: prompt.key, text: text.value }), "Saved. New experiments will use this prompt."));
  discard.addEventListener("click", () => {
    drafts.delete(prompt.key);
    text.value = prompt.text;
    show();
  });
  const doReset = run(reset, ["reset"], () => ({ key: prompt.key }), "This prompt is back to its default.");
  reset.addEventListener("click", async () => {
    if (await confirmDialog("Reset this prompt?", "Your version will be deleted, and new experiments will use the default again.", "Reset", "Cancel")) doReset();
  });

  const show = () => {
    const unsaved = text.value.trim() !== prompt.text.trim();
    state.textContent = unsaved ? "Not saved yet" : prompt.changed ? "Your version" : "Default";
    save.disabled = !unsaved;
    discard.hidden = !unsaved;
    reset.hidden = !prompt.changed;
  };
  text.addEventListener("input", () => {
    drafts.set(prompt.key, text.value);
    message.textContent = "";
    show();
  });
  show();
  return h("section", {}, head, placeholders, text, h("div", { class: "buttons" }, save, discard, reset, state), message,
    prompt.changed ? showMore(() => h("pre", { class: "code prompt-text" }, prompt.default), "Show the default", "Hide the default") : null);
}
