() => {
  const app = document.querySelector("#haikool");
  if (!app || app.dataset.ready) return;
  if (window.self === window.top && location.hostname.endsWith(".hf.space")) {
    app.classList.add("hk-standalone");
  }
  const get = (name) => app.querySelector("#hk-" + name);
  const scene = get("scene"),
    form = get("form"),
    output = get("output");
  const examples = JSON.parse(app.dataset.examples);
  let index = 0,
    lastResult,
    pending = false;
  const clearError = () => {
    get("error").hidden = true;
    scene.removeAttribute("aria-invalid");
  };
  function updateScene() {
    clearError();
    get("clear").hidden = scene.value.length === 0;
  }
  function preset(item) {
    scene.value = item.prompt;
    form.elements.namedItem("style").value = item.style;
    updateScene();
    scene.focus({ preventScroll: true });
    if (scene.getBoundingClientRect().top < 10)
      scene.scrollIntoView({ block: "center" });
  }
  function show(next) {
    const list = lastResult ? [...examples, lastResult] : examples;
    index = (next + list.length) % list.length;
    const item = list[index],
      result = index === examples.length;
    get("poem").textContent = item.poem;
    const source = result ? item.src : "./file=assets/" + item.image;
    get("open").hidden = !source;
    get("save").hidden = !source;
    if (source) get("image").src = source;
    get("image").alt = item.alt || "";
    get("image").classList.toggle("full", result);
    get("index").textContent = result
      ? "Your haiku"
      : "Example " + (index + 1) + " of " + examples.length;
    get("actions").hidden = !result;
    get("try").hidden = result;
    get("status").textContent = source
      ? ""
      : "The illustration was unavailable. You can still copy your poem.";
  }
  get("prev").onclick = () => show(index - 1);
  get("next").onclick = () => show(index + 1);
  get("try").onclick = () => preset(examples[index]);
  get("inspire").onclick = () => {
    const choices = examples.filter((item) => item.prompt !== scene.value);
    const item = choices[Math.floor(Math.random() * choices.length)];
    preset(item);
    show(examples.indexOf(item));
  };
  get("clear").onclick = () => {
    scene.value = "";
    updateScene();
    scene.focus();
  };
  scene.oninput = updateScene;
  scene.onkeydown = (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!pending) form.requestSubmit();
    }
  };
  get("about").onclick = () => get("details").showModal();
  get("open").onclick = () => {
    get("large").src = get("image").src;
    get("large").alt = get("image").alt;
    get("zoom").showModal();
  };
  for (const dialog of app.querySelectorAll("dialog")) {
    dialog.querySelector(".hk-close").onclick = () => dialog.close();
    dialog.onclick = (event) => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      if (
        event.clientX < rect.left ||
        event.clientX > rect.right ||
        event.clientY < rect.top ||
        event.clientY > rect.bottom
      )
        dialog.close();
    };
  }
  get("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText(get("poem").textContent);
      get("status").textContent = "Poem copied";
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(get("poem"));
      get("status").textContent =
        "Use your device’s Copy command to copy the selected poem.";
    }
  };
  get("save").onclick = () => {
    const link = document.createElement("a");
    link.href = get("image").src;
    const extension = link.pathname.match(/\.(webp|png|jpe?g)$/i);
    link.download = "haikool" + (extension ? extension[0] : "");
    link.click();
  };

  function busy(value) {
    pending = value;
    output.setAttribute("aria-busy", String(value));
    for (const input of app.querySelectorAll(
      "form button, form input, form textarea, #hk-output button",
    ))
      input.disabled = value;
    get("create").querySelector("span").textContent = value
      ? "Creating…"
      : "Create haiku";
    get("create").querySelector("svg").style.display = value ? "none" : "";
    get("create").querySelector("i").hidden = !value;
    app.querySelector(".hk-wait").hidden = !value;
    if (value) get("status").textContent = "";
  }

  const hint = app.querySelector(".hk-hint span");
  const button = get("create");
  const labels = {
    loading: "Loading models…",
    busy: "Generator in use",
    unavailable: "Generator unavailable",
    ready: "Create haiku",
  };
  const hints = {
    loading: "The Space is starting. You can write your scene now.",
    busy: "Another haiku is in progress. This button will unlock automatically.",
    unavailable: "Can’t connect to the generator. Checking again shortly.",
    ready: "Generation takes up to one minute.",
  };
  let poll;
  async function checkReady() {
    clearTimeout(poll);
    if (pending) return;
    let state = "unavailable";
    try {
      const response = await fetch("./api/availability", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ data: [] }),
        signal: AbortSignal.timeout(6000),
      });
      if (response.ok) {
        const [status] = (await response.json()).data;
        if (Object.hasOwn(labels, status)) state = status;
      }
    } catch {
      /* Retry temporary connectivity errors. */
    }
    if (pending) return;
    button.disabled = state !== "ready";
    hint.textContent = hints[state];
    button.querySelector("span").textContent = labels[state];
    if (button.disabled) poll = setTimeout(checkReady, 3500);
  }

  // Hand the prompt to Gradio's queued API and follow this one request.
  async function generate(prompt, style, signal) {
    const url = "./call/generate_haiku_and_image";
    signal.throwIfAborted();
    let stream;
    try {
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ data: [prompt, style] }),
        signal,
      });
      if (!response.ok) throw new Error("Cannot submit");
      const { event_id } = await response.json();
      if (!event_id) throw new Error("Queue unavailable");
      const result = await new Promise((resolve, reject) => {
        stream = new EventSource(url + "/" + encodeURIComponent(event_id));
        stream.addEventListener("complete", (event) => resolve(event.data));
        stream.onerror = () => reject(new Error("Generation failed"));
        signal.addEventListener("abort", () => reject(signal.reason), {
          once: true,
        });
      });
      const [poem, image] = JSON.parse(result);
      if (typeof poem !== "string" || !poem.trim())
        throw new Error("Incomplete result");
      if (!image?.path) return { poem };
      const src =
        "./file=" + image.path.split("/").map(encodeURIComponent).join("/");
      const picture = new Image();
      picture.src = src;
      try {
        await picture.decode();
      } catch {
        return { poem };
      }
      return {
        poem,
        src,
        alt: "Illustration for " + poem.replace(/\s+/g, " "),
      };
    } finally {
      stream?.close();
    }
  }

  form.onsubmit = async (event) => {
    event.preventDefault();
    if (pending || button.disabled) return;
    const prompt = scene.value.trim();
    const style = form.elements.namedItem("style").value;
    if (!prompt) {
      get("error").textContent =
        "Add a scene or choose Surprise me to get started.";
      get("error").hidden = false;
      scene.setAttribute("aria-invalid", "true");
      scene.focus();
      return;
    }
    clearError();
    busy(true);
    const started = Date.now();
    const clock = setInterval(() => {
      const elapsed = Math.floor((Date.now() - started) / 1000);
      const time =
        Math.floor(elapsed / 60) + ":" + String(elapsed % 60).padStart(2, "0");
      get("create").querySelector("span").textContent = "Creating… " + time;
    }, 1000);
    let success = false;
    const controller = new AbortController();
    const deadline = new Promise((_, reject) => {
      controller.signal.onabort = () => reject(controller.signal.reason);
    });
    const timer = setTimeout(() => controller.abort(), 59500);
    try {
      lastResult = await Promise.race([
        generate(prompt, style, controller.signal),
        deadline,
      ]);
      show(examples.length);
      success = true;
    } catch {
      get("error").textContent = controller.signal.aborted
        ? "This request reached the one-minute limit. Your scene is still here."
        : "We couldn’t finish this haiku. Your scene is still here. Please try again.";
      get("error").hidden = false;
    } finally {
      clearInterval(clock);
      clearTimeout(timer);
      busy(false);
      if (success) {
        get(lastResult.src ? "open" : "copy").focus({ preventScroll: true });
        if (
          output.getBoundingClientRect().bottom > innerHeight ||
          output.getBoundingClientRect().top < 0
        )
          output.scrollIntoView({ block: "start" });
      } else {
        checkReady();
        scene.focus();
      }
    }
  };
  updateScene();
  show(0);
  checkReady();
  app.dataset.ready = "true";
}
