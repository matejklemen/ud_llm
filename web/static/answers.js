// Showing an answer: Markdown written by a model, so it is cleaned before it is shown.

import { decode, h, moreButton } from "./dom.js";
import { figureImage } from "./values.js";

/** The address of an experiment's figure, given its path in the experiment's folder. */
export const figureAddress = (source, name) => (path) =>
  ["/api/experiments", ...[source, name, "figures"].map(encodeURIComponent), ...path.split("/").map(encodeURIComponent)].join("/");

/** The answer's first section; the others after "Show full answer", or at once if `full`. */
export function renderAnswer(markdown, figureUrl, full = false) {
  const content = DOMPurify.sanitize(marked.parse(markdown), {
    RETURN_DOM_FRAGMENT: true, FORBID_TAGS: ["style", "form", "input", "button"], FORBID_ATTR: ["style", "id"],
  });
  for (const image of content.querySelectorAll("img")) {
    const path = image.getAttribute("src") ?? "";
    image.replaceWith(figureImage(/^[a-z]+:|^\//i.test(path) ? path : figureUrl(decode(path)), image.alt));
  }
  for (const link of content.querySelectorAll("a")) {
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  }
  const element = h("div", { class: "answer short kind-writing" });
  element.append(content);
  const second = [...element.children].filter((child) => /^H[1-6]$/.test(child.tagName))
    .find((heading) => heading !== element.firstElementChild && heading.previousElementSibling?.tagName[0] !== "H");
  if (!second) return element;
  const rest = h("div", { class: "answer", hidden: full ? null : "" });
  while (second.nextSibling) rest.append(second.nextSibling);
  rest.prepend(second);
  return h("div", {}, element, rest,
    full ? null : moreButton((open) => { rest.hidden = !open; }, "Show full answer", "Show short answer"));
}
