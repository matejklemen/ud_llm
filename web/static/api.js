// Requests to the server. A failure becomes an Error whose message can be shown to the user.

/** api("experiments", source, name) reads; api.post([...path], data) sends. */
export const api = (...path) => send(path);
api.post = (path, data = {}) => send(path, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
});

async function send(path, options) {
  let response;
  try {
    response = await fetch(["/api", ...path.map(encodeURIComponent)].join("/"), options);
  } catch {
    throw new Error("The server does not respond. Check that run_web.py is still running, then reload this page.");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    throw new Error(data?.error ?? "The server could not read this. The terminal running run_web.py shows why.");
  }
  return data;
}

/** Calls `update` every `pause` ms for as long as it returns true and the page is shown.
 *  `current()`: an element that is on the page as long as this view is. */
export function keepUpToDate(element, active, pause, update, current = () => element, onProblem = () => {}) {
  if (!active) return;
  setTimeout(async function check() {
    if (!current().isConnected) return; // the user has gone to another view
    let again = true;
    try {
      again = await update();
    } catch (error) {
      onProblem(error.message); // and keep trying
    }
    if (again) setTimeout(check, pause);
  }, pause);
}
