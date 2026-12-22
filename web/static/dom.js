// Small helpers for building the page. Text is always inserted as text, never as HTML.

/** h("p", {class: "muted", onclick: f}, "text", otherElement, null, [more]) */
export function h(tag, attributes = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) element.addEventListener(name.slice(2), value);
    else if (value !== null && value !== undefined && value !== false) element.setAttribute(name, value);
  }
  element.append(...children.flat().filter((child) => child !== null && child !== undefined));
  return element;
}

export function svg(tag, attributes = {}) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  return element;
}

/** A "Show more" button; `toggle(open)` does the showing and hiding. */
export function moreButton(toggle, more = "Show more", less = "Show less") {
  const button = h("button", { type: "button", class: "more", "aria-expanded": "false" }, more);
  button.addEventListener("click", () => {
    const open = button.getAttribute("aria-expanded") !== "true";
    button.setAttribute("aria-expanded", String(open));
    button.textContent = open ? less : more;
    toggle(open);
  });
  return button;
}

/** Content that is only built when it is first opened. */
export function showMore(build, more, less) {
  const content = h("div", { hidden: "" });
  const button = moreButton((open) => {
    if (open && !content.hasChildNodes()) content.append(build());
    content.hidden = !open;
  }, more, less);
  return h("div", {}, button, content);
}

/** Cuts off content that turns out taller than `limit` pixels once it is on the page. */
export function clampTall(element, limit, more, less) {
  const box = h("div", {}, element);
  const observer = new ResizeObserver(() => {
    if (!element.offsetHeight) return; // not visible yet
    observer.disconnect();
    if (element.offsetHeight < limit * 1.3) return;
    element.style.maxHeight = `${limit}px`;
    element.classList.add("cut");
    const button = moreButton((open) => {
      element.style.maxHeight = open ? "none" : `${limit}px`;
      element.classList.toggle("cut", !open);
    }, more, less);
    // Opening something inside the cut-off part needs the room to show it.
    element.addEventListener("click", (event) => {
      if (event.target.closest(".more") && element.classList.contains("cut")) button.click();
    });
    box.append(button);
  });
  observer.observe(element);
  return box;
}

/** Cuts off a long element, with a button to see all of it. */
export function clamp(element, isLong) {
  if (!isLong) return element;
  element.classList.add("clamped");
  return h("div", {}, element, moreButton((open) => element.classList.toggle("clamped", !open)));
}

/** A pop-up question. Resolves to true for `yes`; to false for `no`, Escape, or a click outside. */
export function confirmDialog(title, text, yes, no) {
  return new Promise((resolve) => {
    const button = (label, style, value) => h("button", { type: "button", class: style, onclick: () => dialog.close(value) }, label);
    const dialog = h("dialog", { "aria-labelledby": "dialog-title" },
      h("div", { class: "dialog-body" }, h("h2", { id: "dialog-title" }, title), h("p", {}, text),
        h("div", { class: "dialog-buttons" }, button(no, "secondary", "no"), button(yes, "primary", "yes"))));
    dialog.addEventListener("click", (event) => { if (event.target === dialog) dialog.close("no"); });
    dialog.addEventListener("close", () => {
      dialog.remove();
      resolve(dialog.returnValue === "yes");
    });
    document.body.append(dialog);
    dialog.showModal();
  });
}

/** Text from an address; left as it is if it is not properly encoded. */
export function decode(text) {
  try { return decodeURIComponent(text); } catch { return text; }
}
