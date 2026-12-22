// Shows any value a component can produce: text, numbers, tables, code, figures, ...
// Components may return any JSON, so the form is chosen from the value's shape.

import { clamp, h, showMore } from "./dom.js";

const ROWS = 10; // how much of a long list is shown at first

const isObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
const isScalar = (v) => v === null || typeof v !== "object";
const scalarText = (v) => (v === null || v === undefined || v === "" ? "–" : String(v));

/** A small value on one line: "SVO, OVS" or "lower 0.1, upper 0.2". */
function inline(value) {
  if (value === undefined || isScalar(value)) return scalarText(value);
  if (Array.isArray(value)) return value.map(inline).join(", ") || "–";
  return Object.entries(value).map(([key, v]) => `${key} ${inline(v)}`).join(", ") || "–";
}

export function renderValue(value, figureUrl) {
  if (typeof value === "string") return renderText(value);
  if (isScalar(value)) return h("span", {}, scalarText(value));
  if (Array.isArray(value)) return renderList(value, figureUrl);
  if (typeof value.source === "string") return renderWith(renderCode(value.source), value, "source", figureUrl);
  if (Array.isArray(value.figures) && "figure_dir" in value) return renderFigures(value, figureUrl);
  return renderObject(value, figureUrl);
}

function renderText(text) {
  if (!text) return h("span", {}, "–");
  if (/^\s*[{[]/.test(text)) { // logs hold some results as JSON text
    try { return renderValue(JSON.parse(text)); } catch { /* ordinary text */ }
  }
  return clamp(h("p", { class: "text" }, text), text.length > 700 || text.split("\n").length > 12);
}

export function renderCode(source) {
  const code = source.trim();
  return clamp(h("pre", { class: "code" }, code), code.split("\n").length > 16);
}

/** The main part, and the object's other fields under "Show details". */
function renderWith(main, object, shownKey, figureUrl) {
  const rest = Object.fromEntries(Object.entries(object).filter(([key]) => key !== shownKey));
  if (!Object.keys(rest).length) return main;
  return h("div", {}, main, showMore(() => renderObject(rest, figureUrl), "Show details", "Hide details"));
}

function renderFigures(set, figureUrl) {
  const figures = set.figures.filter(isObject).map((f) =>
    h("figure", {}, figureImage(figureUrl(String(f.path)), f.title), h("figcaption", {}, f.caption || f.title || "")));
  if (!figures.length) figures.push(h("p", { class: "text" }, `No figure was made. ${set.skip_reason ?? ""}`));
  return renderWith(h("div", {}, figures), set, "figures", figureUrl);
}

/** An image; if its file is missing, a line of text saying so. */
export function figureImage(src, alt) {
  const image = h("img", { src, alt: alt ?? "" });
  image.addEventListener("error", () =>
    image.replaceWith(h("span", { class: "muted" }, `The figure "${alt || src}" is missing from the experiment folder.`)));
  return image;
}

function renderObject(object, figureUrl) {
  const entries = Object.entries(object);
  if (!entries.length) return h("span", {}, "–");
  // {"SVO": {count, share}, "SOV": {count, share}}: a table with the keys as its first column.
  if (entries.length > 1 && entries.every(([, v]) => isObject(v)) && sameKeys(entries.map(([, v]) => v))) {
    return renderTable(entries.map(([key, v]) => ({ "": key, ...v })));
  }
  return h("dl", { class: "fields" }, entries.map(([key, v]) => {
    const wide = !isScalar(v) && !(Array.isArray(v) && v.every(isScalar) && inline(v).length < 90) ? "wide" : null;
    return [h("dt", { class: wide }, key), h("dd", { class: wide },
      key === "code" && typeof v === "string" ? renderCode(v) : renderValue(v, figureUrl))];
  }).flat());
}

function renderList(list, figureUrl) {
  if (!list.length) return h("span", {}, "–");
  if (list.every(isObject) && sameKeys(list)) return renderTable(list);
  if (list.every(isScalar) && inline(list).length < 90) return h("span", {}, inline(list));
  const item = (v) => h("li", {}, renderValue(v, figureUrl));
  if (list.length === 1) return renderValue(list[0], figureUrl);
  return limited(list, (part) => h("ul", { class: "values" }, part.map(item)));
}

/** Whether a table is a good form: the rows share a few columns with simple content. */
function sameKeys(rows) {
  const columns = new Set(rows.flatMap(Object.keys));
  const simple = (v) => v === undefined || isScalar(v) || JSON.stringify(v).length < 60;
  return columns.size > 0 && columns.size <= 8
    && rows.every((row) => Object.keys(row).length >= columns.size / 2 && Object.values(row).every(simple));
}

function renderTable(rows) {
  const columns = [...new Set(rows.flatMap(Object.keys))];
  const numeric = (c) => rows.every((r) => r[c] === null || r[c] === undefined || typeof r[c] === "number");
  // Bars make three or more amounts easy to compare; numbers that only name something get none.
  const longest = Object.fromEntries(columns.map((c) => [c, Math.max(...rows.map((r) => Number(r[c]) || 0))]));
  const hasBars = (c) => rows.length > 2 && numeric(c) && longest[c] > 0 && rows.every((r) => !(r[c] < 0))
    && !/(^|_)(id|year|attempt|index)$/i.test(c);
  const cell = (c, v) => {
    const text = inline(v);
    if (hasBars(c)) {
      const bar = h("span", { class: "bar" });
      bar.style.width = `${(100 * (v ?? 0)) / longest[c]}%`;
      return h("td", { class: "amount" }, h("div", {}, h("span", { class: "number" }, text), h("span", { class: "track" }, bar)));
    }
    return h("td", { class: numeric(c) ? "number" : text.length > 60 ? "long" : text.length < 14 ? "short" : null }, text);
  };
  return limited(rows, (part) => h("div", { class: "scroll" }, h("table", {},
    h("thead", {}, h("tr", {}, columns.map((c) => h("th", { class: numeric(c) && !hasBars(c) ? "number" : null }, c)))),
    h("tbody", {}, part.map((row) => h("tr", {}, columns.map((c) => cell(c, row[c]))))))));
}

/** The first rows of a list, with a button for all of them. */
function limited(list, render) {
  if (list.length <= ROWS + 2) return render(list);
  const box = h("div", {}, render(list.slice(0, ROWS)));
  const button = h("button", { type: "button", class: "more" }, `Show all ${list.length}`);
  button.addEventListener("click", () => box.replaceChildren(render(list)));
  return h("div", {}, (box.append(button), box));
}
