// The look of each component: an icon, and a kind that gives the colour (style.css, .kind-*).
// To add a component, add a line to COMPONENTS; an unknown one gets a grey dot.

import { h, svg } from "./dom.js";

const ICONS = {
  target: "M12 5a7 7 0 1 0 0 14a7 7 0 0 0 0-14M12 2v5M12 17v5M2 12h5M17 12h5",
  database: "M5 6c0-3.5 14-3.5 14 0s-14 3.5-14 0M5 6v12c0 3.5 14 3.5 14 0V6M5 12c0 3.5 14 3.5 14 0",
  code: "M8 7l-5 5 5 5M16 7l5 5-5 5M14 4l-4 16",
  play: "M8 5l11 7-11 7z",
  trend: "M4 4v16h16M8 14l3-4 3 3 5-7",
  bars: "M5 20v-7M12 20V4M19 20v-11",
  book: "M12 6c-2-1.5-5-2-8-2v14c3 0 6 .5 8 2 2-1.5 5-2 8-2V4c-3 0-6 .5-8 2zM12 6v14",
  speech: "M4 5h16v11h-9l-5 4v-4H4z",
  question: "M9 9a3 3 0 1 1 4.5 2.6c-1 .6-1.5 1.2-1.5 2.4M12 18h.01",
  nested: "M4 4h7v7H4zM13 13h7v7h-7zM7.5 11v5.5H13",
  dot: "M12 12h.01",
  calendar: "M4 6h16v14H4zM4 10h16M8 3v4M16 3v4",
  person: "M12 4a4 4 0 1 0 0 8a4 4 0 0 0 0-8M4 21c0-7 16-7 16 0",
  input: "M4 12h11M11 8l4 4-4 4M14 4h6v16h-6",
  output: "M10 4H4v16h6M9 12h11M16 8l4 4-4 4",
  gear: "M4 7h9M17 7h3M4 17h3M11 17h9M15 5v4M9 15v4",
};

const COMPONENTS = {
  planner: ["nested", "define"],
  user_profiles: ["person", "other"],
  shared: ["gear", "other"],
  operationalize: ["target", "define"],
  clarification: ["question", "define"],
  subplan: ["nested", "define"],
  dataset_selection: ["database", "data"],
  code_generation: ["code", "code"],
  code_execution: ["play", "code"],
  result_analysis: ["trend", "results"],
  visualization: ["bars", "results"],
  further_reading: ["book", "writing"],
  answer_summarization: ["speech", "writing"],
};

export function icon(name) {
  const drawing = svg("svg", { viewBox: "0 0 24 24", class: "icon", "aria-hidden": "true" });
  drawing.append(svg("path", { d: ICONS[name] }));
  return drawing;
}

/** A component's name for people; `planner`, `user_profiles` and `shared` only have prompts. */
export const componentName = (component) => component.replaceAll("_", " ");

/** The CSS class that sets a component's colours. */
export const kind = (component) => `kind-${COMPONENTS[component]?.[1] ?? "other"}`;

/** The round, coloured sign of a component. */
export function badge(component) {
  return h("span", { class: `badge ${kind(component)}` }, icon(COMPONENTS[component]?.[0] ?? "dot"));
}

/** A small sign for something that does not come from a component (e.g. the question). */
export const plainBadge = (name) => h("span", { class: "badge kind-other" }, icon(name));
