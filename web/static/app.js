// The views: a new question and all experiments (#/), one experiment (#/<source>/<name>),
// and the back room with the prompts (#/prompts/<component>/<name>).

import { decode, h, showMore } from "./dom.js";
import { askForm } from "./ask.js";
import { api, keepUpToDate } from "./api.js";
import { figureAddress, renderAnswer } from "./answers.js";
import { badge, icon } from "./icons.js";
import { planPicture, renderPlan } from "./plan.js";
import { isActive, runPanel } from "./progress.js";
import { promptsRoom } from "./prompts.js";

const page = document.getElementById("page");

// ---- views ------------------------------------------------------------------------ //
async function listView() {
  const [experiments, options] = await Promise.all([api("experiments"), api("options")]);
  const form = band(h("nav", {}, h("a", { href: "#/prompts" }, "Prompts")), askForm(options, (created) => { location.hash = `#/${created.source}/${encodeURIComponent(created.name)}`; }));
  if (!experiments.length) return ["Experiments", form, h("p", { class: "muted" }, "Your experiments will be listed here.")];

  const list = h("ul", { class: "experiments" });
  const none = h("p", { class: "muted", hidden: "" }, "No experiment matches.");
  const search = h("input", { class: "search", type: "search", placeholder: "Search", "aria-label": "Search experiments" });
  const filter = () => {
    const words = search.value.toLowerCase().split(/\s+/);
    for (const item of list.children) item.hidden = !words.every((word) => item.dataset.text.includes(word));
    none.hidden = [...list.children].some((item) => !item.hidden);
  };
  search.addEventListener("input", filter);
  const showList = (newest) => {
    list.replaceChildren(...newest.map(experimentItem));
    filter();
  };
  showList(experiments);
  keepUpToDate(list, experiments.some(isActive), 4000, async () => {
    const newest = await api("experiments");
    if (!list.contains(document.activeElement)) showList(newest); // do not take the focus away
    return newest.some(isActive);
  });
  return ["Experiments", form, h("h2", {}, "Experiments"), experiments.length > 5 ? search : null, list, none];
}

const experimentItem = (e) => h("li", { "data-text": `${e.query} ${e.name}`.toLowerCase() },
  h("a", { href: `#/${e.source}/${encodeURIComponent(e.name)}` },
    h("div", {}, h("div", { class: "query" }, e.query),
      h("div", { class: "facts" }, e.source === "runs" ? h("span", {}, e.name) : null, h("span", {}, date(e.updated)), progress(e))),
    e.steps.length ? planPicture(e.steps) : null));

async function experimentView(source, name) {
  const figureUrl = figureAddress(source, name);
  const load = () => api("experiments", source, name);

  // The three parts of the page. Each is only replaced when it has to be, so that what
  // the user has opened stays open while the experiment runs.
  const facts = (e) => band(backLink(), h("h1", {}, e.query), h("div", { class: "facts" },
    e.treebanks.length ? h("span", {}, icon("database"), e.treebanks.join(", ")) : null,
    e.profile ? h("span", {}, icon("person"), `Answer for: ${e.profile}${e.profile_detected ? " (detected)" : ""}`) : null,
    e.model ? h("span", {}, icon("gear"), e.model) : null,
    h("span", {}, icon("calendar"), date(e.updated)), progress(e)));
  const result = (e) => {
    const panel = e.run ? runPanel(e, () => refresh()) : null;
    const answer = e.answer ? h("div", {}, h("h2", {}, badge("answer_summarization"), "Answer"), renderAnswer(e.answer.markdown, figureUrl))
      : panel ? null : h("p", { class: "muted" }, "This experiment has no answer yet.");
    return Object.assign(h("section", { "aria-label": "Answer" }, panel, answer), { panel });
  };
  const planSection = ({ plan, answer }) => {
    if (!plan.steps.length) return h("section", { hidden: "" });
    const drawing = renderPlan(plan, { loadStep: (id) => api("experiments", source, name, "steps", id), figureUrl, answerStep: answer?.step });
    return Object.assign(h("section", {}, h("h2", {}, "Plan"), planIssues(plan), drawing, planMore(plan)), { drawing });
  };

  let shown = await load();
  const parts = { facts: facts(shown), result: result(shown), plan: planSection(shown) };
  const replace = (part, element) => {
    parts[part].replaceWith(element);
    parts[part] = element;
  };
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const stable = (e) => [e.answer, e.run?.state, e.run?.error, e.run?.step, isActive(e) || e.steps_done];
  const update = (newest) => {
    if (!same({ ...shown, run: shown.run?.state }, { ...newest, run: newest.run?.state })) replace("facts", facts(newest));
    if (!same(stable(shown), stable(newest))) replace("result", result(newest));
    else if (isActive(newest)) parts.result.panel.update(newest);
    // A plan that was made anew has other steps; otherwise only their states change.
    const ids = (e) => e.plan.steps.map((step) => [step.id, step.title]);
    if (!same(ids(shown), ids(newest))) replace("plan", planSection(newest));
    else parts.plan.drawing?.update(newest.plan.steps, newest.answer?.step);
    shown = newest;
    document.title = title(newest); // seen in the browser's tab while the user does something else
  };
  const watch = () => keepUpToDate(parts.plan, isActive(shown), 1500, async () => {
    update(await load());
    return isActive(shown);
  }, () => parts.plan, (text) => parts.result.panel?.problem?.(text));
  const refresh = async () => {
    const wasActive = isActive(shown);
    update(await load());
    if (!wasActive) watch(); // after "Continue", "Try again" or an answer
  };
  watch();
  return [title(shown), parts.facts, parts.result, parts.plan];
}

const title = (e) => (e.run?.state === "waiting" ? `Question for you: ${e.query}` : e.query);

/** The coloured top of a page. */
const band = (...content) => h("header", { class: "band" }, h("div", {}, content));
const backLink = () => h("a", { class: "back", href: "#/" }, "All experiments");

const date = (seconds) => new Date(seconds * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });

/** What is not finished about an experiment, if anything. */
function progress(e) {
  const attention = (text) => h("span", { class: "attention" }, text);
  const count = `${e.steps_done} of ${e.steps_total} steps done`;
  if (e.run?.state === "planning") return attention("being planned");
  if (e.run?.state === "running") return attention(`running, ${count}`);
  if (e.run?.state === "waiting") return attention("needs your answer");
  if (!e.steps_total) return attention({ failed: "planning failed", stopped: "planning was stopped" }[e.run?.state] ?? "has no plan yet");
  if (e.run?.state === "failed") return attention(`failed, ${count}`);
  if (!e.steps_done) return attention("planned, not run yet");
  return e.steps_done < e.steps_total ? attention(count) : null;
}

const bullets = (list) => h("ul", {}, list.map((item) => h("li", {}, String(item))));

function planIssues(plan) {
  if (!plan.issues.length) return null;
  return h("div", { class: "notice" }, "Checking this plan found problems:", bullets(plan.issues));
}

function planMore(plan) {
  const parts = [
    ["Goal", plan.interpretation && h("p", {}, plan.interpretation)],
    ["Assumptions", plan.assumptions?.length && bullets(plan.assumptions)],
    ["Open questions", plan.open_questions?.length && bullets(plan.open_questions)],
    ["Expected result", plan.expected_deliverable && h("p", {}, plan.expected_deliverable)],
  ].filter(([, content]) => content);
  if (!parts.length) return null;
  return h("div", { class: "plan-more" }, showMore(
    () => h("div", {}, parts.map(([title, content]) => [h("h3", {}, title), content]).flat()),
    "Show goal and assumptions", "Hide goal and assumptions"));
}

// ---- navigation --------------------------------------------------------------------- //
let latest = 0;
async function show() {
  const request = ++latest;
  const [source, name, ...more] = location.hash.replace(/^#\/?/, "").split("/").map(decode);
  let view;
  try {
    view = source === "prompts" ? ["Prompts", await promptsRoom([name, ...more].filter(Boolean).join("/"))]
      : name ? await experimentView(source, name) : await listView();
  } catch (error) {
    view = ["Error", band(backLink()), h("p", { class: "notice" }, error.message)];
  }
  if (request !== latest) return; // the user has already gone elsewhere
  const [title, ...content] = view;
  document.title = title;
  page.replaceChildren(...content.filter(Boolean));
  window.scrollTo(0, 0);
}

window.addEventListener("hashchange", show);
show();
