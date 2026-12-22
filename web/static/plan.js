// The plan: one row per step, joined by arcs like the words of a dependency tree.
// An arc means "the lower step uses the output of the upper one", and has the upper one's colour.

import { clampTall, h, showMore, svg } from "./dom.js";
import { badge, componentName, icon, kind, plainBadge } from "./icons.js";
import { renderCode, renderValue } from "./values.js";

const STATUS = { // "not run" has no label: the hollow icon and the page's top say so
  "running": "running",
  "failed": "failed",
  "waiting": "needs your answer",
  "unfinished": "started, but has no result",
};

/** `loadStep(id)` fetches a step's details; `figureUrl(path)` gives an image's address.
 *  The element's `update(steps, answerStep)` shows the steps' newest states. */
export function renderPlan(plan, options) {
  const list = h("ol");
  const arcs = svg("svg", { class: "arcs", "aria-hidden": "true" });
  const rows = plan.steps.map((step) => stepRow(step, options));
  list.append(...rows.map((row) => row.element));

  let pointed = null; // the step under the pointer or with the focus
  const draw = () => drawArcs(arcs, list, rows, pointed);
  for (const row of rows) {
    const point = (id) => () => { pointed = id; draw(); };
    row.button.addEventListener("pointerenter", point(row.step.id));
    row.button.addEventListener("pointerleave", point(null));
    row.button.addEventListener("focus", point(row.step.id));
    row.button.addEventListener("blur", point(null));
  }
  new ResizeObserver(draw).observe(list); // rows move when a step is opened
  const element = h("div", { class: "plan" }, arcs, list);
  element.update = (steps, answerStep) => {
    options.answerStep = answerStep;
    const newest = new Map(steps.map((step) => [step.id, step]));
    for (const row of rows) row.update(newest.get(row.step.id) ?? row.step);
  };
  return element;
}

function stepRow(step, options) {
  const sign = badge(step.component);
  const status = h("span", { class: "status" });
  const body = h("div", { class: "step-body", hidden: "", id: `step-${step.id}` });
  const button = h("button", { type: "button", "aria-expanded": "false", "aria-controls": body.id },
    sign, h("span", { class: "step-title" }, step.title), status, h("span", { class: "tag" }, componentName(step.component)));
  const row = { step, button, badge: sign,
    element: h("li", { class: `step ${kind(step.component)}${step.depth ? " nested" : ""}` }, button, body) };

  let loaded = false;
  const load = async () => {
    if (loaded || body.hidden) return;
    loaded = true;
    try {
      body.replaceChildren(renderStep(await options.loadStep(step.id), options));
    } catch (error) {
      loaded = false; // opening it again tries again
      body.replaceChildren(h("p", { class: "notice" }, error.message));
    }
  };
  button.addEventListener("click", () => {
    body.hidden = !body.hidden;
    button.setAttribute("aria-expanded", String(!body.hidden));
    load();
  });
  const showStatus = () => {
    status.textContent = STATUS[row.step.status] ?? "";
    status.classList.toggle("attention", ["failed", "waiting"].includes(row.step.status));
    sign.classList.toggle("not-done", row.step.status !== "done");
    sign.classList.toggle("running", row.step.status === "running");
  };
  row.update = (newest) => {
    const changed = newest.status !== row.step.status;
    row.step = newest;
    showStatus();
    if (changed) {
      loaded = false; // there is more to show now
      load();
    }
  };
  showStatus();
  return row;
}

// ---- the arcs ----------------------------------------------------------------- //
function drawArcs(arcs, list, rows, pointed) {
  const top = list.getBoundingClientRect().top;
  const steps = rows.filter((row) => !row.step.depth).map((row) => {
    const box = row.badge.getBoundingClientRect();
    return { ...row.step, at: box.top + box.height / 2 - top, open: row.button.ariaExpanded === "true" };
  });
  const box = rows[0].badge.getBoundingClientRect();
  const x = box.left + box.width / 2 - arcs.getBoundingClientRect().left;
  const chosen = (step) => (pointed ? step.id === pointed : step.open);

  const paths = [];
  forEachArc(steps, (source, target, span, implied) => {
    const active = chosen(source) || chosen(target);
    if (implied && !active) return; // shown for the chosen step only
    const width = span <= 1 ? 0 : Math.min(x - 4, 16 + span * 8) * 1.33;
    paths.push([active, svg("path", {
      d: `M${x} ${source.at}C${x - width} ${source.at} ${x - width} ${target.at} ${x} ${target.at}`,
      class: `${kind(source.component)}${active ? " active" : ""}`,
    })]);
  });
  paths.sort((a, b) => a[0] - b[0]); // active arcs on top
  arcs.classList.toggle("focused", steps.some(chosen));
  arcs.replaceChildren(...paths.map(([, path]) => path));
}

/** Calls `draw(source, target, distance, implied)` for every dependency. It is
 *  implied if the target also depends on the source through another step. */
function forEachArc(steps, draw) {
  const byId = new Map(steps.map((step, index) => [step.id, { ...step, index }]));
  const reaches = (from, to) => from === to || (byId.get(from)?.depends_on ?? []).some((id) => reaches(id, to));
  for (const target of byId.values()) {
    for (const source of target.depends_on.map((id) => byId.get(id)).filter(Boolean)) {
      const implied = target.depends_on.some((id) => id !== source.id && reaches(id, source.id));
      draw(source, target, target.index - source.index, implied);
    }
  }
}

/** A small picture of a plan, drawn sideways, for the list of experiments. */
export function planPicture(steps) {
  const gap = 18, height = 34, base = height - 6;
  const drawing = svg("svg", { class: "picture", width: steps.length * gap, height, "aria-hidden": "true" });
  forEachArc(steps, (source, target, span, implied) => {
    if (implied) return;
    const [from, to] = [source, target].map((step) => step.index * gap + gap / 2);
    const rise = span <= 1 ? 0 : Math.min(base - 2, 8 + span * 5) * 1.33;
    drawing.append(svg("path", { d: `M${from} ${base}C${from} ${base - rise} ${to} ${base - rise} ${to} ${base}`, class: kind(source.component) }));
  });
  steps.forEach((step, index) => drawing.append(svg("circle", {
    cx: index * gap + gap / 2, cy: base, r: 4.5, class: `${kind(step.component)}${step.status === "done" ? "" : " not-done"}`,
  })));
  return drawing;
}

// ---- an opened step ------------------------------------------------------------- //
function renderStep(step, { figureUrl, answerStep }) {
  const parts = [h("p", { class: "muted" }, step.description)];
  if (step.inputs.length) parts.push(panel("input", "Input", "", renderInputs(step.inputs, figureUrl)));
  const output = step.outputs.map((o) => renderOutput(o, step.id === answerStep, figureUrl));
  if (!output.length) {
    output.push(h("p", { class: "text muted" }, step.component === "subplan"
      ? "The steps below belong to this step and produce its output." : { running: "This step is running now.", waiting: "This step waits for your answer to the question above.", failed: "This step failed, so it has no output." }[step.status] ?? "This step has no output."));
  }
  const made = step.status === "done" || step.component === "subplan";
  parts.push(panel("output", made ? "Output" : "Output, not made yet", kind(step.component), ...output));
  if (step.status !== "not run") parts.push(showMore(() => renderProcess(step, figureUrl), "Show how it was made", "Hide how it was made"));
  return h("div", {}, parts);
}

/** A box with a marked heading: what goes into a step, or what comes out of it. */
function panel(iconName, title, colours, ...content) {
  return h("section", { class: `panel ${iconName} ${colours}` }, h("h3", {}, icon(iconName), title), h("div", { class: "panel-body" }, content));
}

/** One button per input, naming where it comes from; pressing it shows the value. */
function renderInputs(inputs, figureUrl) {
  const buttons = h("div", { class: "chips" });
  const values = h("div");
  for (const input of inputs) {
    const [sign, origin] = input.from_step ? [badge(input.from_component), input.from_step]
      : input.source === "external" ? [plainBadge("person"), "Your question"] : [plainBadge("gear"), "Set in the plan"];
    const button = h("button", { type: "button", class: `chip ${kind(input.from_component)}`, "aria-expanded": "false" },
      sign, h("span", {}, h("span", { class: "chip-name" }, input.name), h("span", { class: "chip-origin" }, origin)));
    let value = null;
    button.addEventListener("click", () => {
      const open = button.getAttribute("aria-expanded") !== "true";
      button.setAttribute("aria-expanded", String(open));
      value ??= h("div", { class: "input-value" }, h("h4", {}, input.name), input.available
        ? shortened(input.value ?? null, figureUrl, "input")
        : h("p", { class: "text muted" }, input.from_step ? `Not available yet: it is the output of "${input.from_step}".`
          : "Your question will be passed on when this step runs."));
      if (open) values.append(value); else value.remove();
    });
    buttons.append(button);
  }
  return h("div", {}, buttons, values);
}

/** A value, cut off if it is long. Figures are always shown whole. */
function shortened(value, figureUrl, name) {
  const element = h("div", {}, renderValue(value, figureUrl));
  return element.querySelector("figure") ? element : clampTall(element, 380, `Show full ${name}`, `Show less of the ${name}`);
}

function renderOutput(output, isAnswer, figureUrl) {
  const value = !output.available ? h("p", { class: "text muted" }, output.description || "Not made yet.")
    : isAnswer && typeof output.value === "string"
    ? h("p", { class: "text" }, "This is the answer shown at the top of the page.")
    : shortened(output.value, figureUrl, "output");
  return h("div", { class: "output-value" },
    h("h4", { title: output.description || null }, output.name, output.type ? h("span", { class: "tag" }, output.type) : null), value);
}

/** Everything else that was recorded: reasons, parameters, attempts, examples, logs. */
function renderProcess(step, figureUrl) {
  const parts = [];
  const add = (title, ...content) => parts.push(h("h3", {}, title), ...content);
  if (step.rationale) add("Why this step", h("p", { class: "text" }, step.rationale));
  if (Object.keys(step.parameters).length) add("Parameters", renderValue(step.parameters, figureUrl));
  if (step.attempts.length) {
    add("Attempts", ...step.attempts.map((attempt) => renderAttempt(attempt, figureUrl)));
  }
  if (step.examples.length) {
    add("Examples the model was given", ...step.examples.map((example, i) =>
      showMore(() => renderValue(example, figureUrl), `Show example ${i + 1}`, `Hide example ${i + 1}`)));
  }
  if (Object.keys(step.log).length) add("Log", renderValue(step.log, figureUrl));
  if (!parts.length) parts.push(h("p", { class: "muted" }, "Nothing else was recorded for this step."));
  return h("div", {}, parts);
}

/** One round of a component. Components log different fields; problems come first. */
function renderAttempt(attempt, figureUrl) {
  const { attempt: number, stage, source, code, hard_problems, soft_problems, problems, error, ...rest } = attempt;
  const found = [error, hard_problems, soft_problems, problems].flat().filter(Boolean);
  const name = number ? `Attempt ${number}` : stage ? `${stage[0].toUpperCase()}${stage.slice(1)}` : "Attempt";
  const isDesign = !number && !found.length;
  return h("div", { class: "attempt" },
    h("p", { class: "text" }, h("strong", {}, name), isDesign ? "" : `: ${found.length ? found.join("\n") : "no problems found"}`),
    showMore(() => h("div", {},
      source || code ? renderCode(source || code) : null,
      Object.keys(rest).length ? renderValue(rest, figureUrl) : null)));
}
