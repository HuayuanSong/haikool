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
  const selectedPattern = () => form.elements.namedItem("pattern").value;
  const verse = get("poem");
  function fitPoem() {
    verse.style.fontSize = "";
    const base = parseFloat(getComputedStyle(verse).fontSize);
    if (verse.clientWidth > 0 && verse.scrollWidth > verse.clientWidth) {
      verse.style.fontSize =
        (base * (verse.clientWidth - 1)) / verse.scrollWidth + "px";
    }
  }
  new ResizeObserver(fitPoem).observe(output);
  document.fonts.ready.then(fitPoem);
  form.querySelector(".hk-meter").onchange = () => {
    if (index < examples.length) show(index);
  };
  function show(next) {
    const list = lastResult ? [...examples, lastResult] : examples;
    index = (next + list.length) % list.length;
    const item = list[index],
      result = index === examples.length;
    const long = (result ? item.pattern : selectedPattern()) === "7-13-7";
    output.classList.toggle("hk-long", long);
    verse.textContent = long && !result ? item.longPoem : item.poem;
    fitPoem();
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
      ? item.note || ""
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
    link.download = "haikool." + lastResult.extension;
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

  // The same Gradio protocol serves HaiKool and the public SDXL Space.
  async function call(url, data, signal) {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ data }),
      signal,
    });
    if (!response.ok) throw new Error("Cannot submit");
    const { event_id } = await response.json();
    return follow(url, event_id, signal);
  }

  async function follow(url, event_id, signal) {
    if (!event_id) throw new Error("Queue unavailable");
    signal.throwIfAborted();
    const stream = new EventSource(url + "/" + encodeURIComponent(event_id));
    let abort;
    try {
      const result = await new Promise((resolve, reject) => {
        stream.addEventListener("complete", (event) => resolve(event.data));
        stream.onerror = (event) => {
          const message = /quota|gpu time limit/i.test(event.data || "")
            ? "gpu-quota"
            : "generation-failed";
          reject(new Error(message));
        };
        abort = () => reject(signal.reason);
        signal.addEventListener("abort", abort, { once: true });
      });
      return JSON.parse(result);
    } finally {
      signal.removeEventListener("abort", abort);
      stream.close();
    }
  }

  const sdxl = "https://hysts-sdxl.hf.space/gradio_api";
  async function stableDiffusion(job, signal) {
    const endpoint = sdxl + "/call/predict";
    const [image] = job.event_id
      ? await follow(endpoint, job.event_id, signal)
      : await call(endpoint, job.data, signal);
    const url = new URL(image.url);
    if (!url.href.startsWith(sdxl + "/file="))
      throw new Error("Unexpected image URL");
    return loadPicture(url, signal);
  }

  async function loadPicture(url, signal) {
    const response = await fetch(url, {
      signal,
      redirect: "error",
      credentials: "omit",
    });
    if (!response.ok) throw new Error("Image unavailable");
    let blob = await response.blob();
    // Gradio 4 can serve WebP downloads with a generic binary MIME type.
    if (
      blob.type === "application/octet-stream" &&
      response.url.endsWith(".webp")
    ) {
      blob = blob.slice(0, blob.size, "image/webp");
    }
    const extension = {
      "image/webp": "webp",
      "image/png": "png",
      "image/jpeg": "jpg",
    }[blob.type];
    if (!extension) throw new Error("Unsupported image");
    const picture = new Image();
    const src = URL.createObjectURL(blob);
    try {
      picture.src = src;
      await picture.decode();
      signal.throwIfAborted();
      return { src, extension };
    } catch (error) {
      URL.revokeObjectURL(src);
      throw error;
    }
  }

  async function illustrate(prompt, poem, style, job, signal) {
    let reason = "Stable Diffusion XL couldn’t finish this image.";
    try {
      // Leave time for the CPU if the public GPU queue stalls.
      const budget = AbortSignal.any([signal, AbortSignal.timeout(24000)]);
      if (job?.event_id || job?.data) return await stableDiffusion(job, budget);
    } catch (error) {
      signal.throwIfAborted();
      if (error.message === "gpu-quota")
        reason = "The GPU quota has been reached.";
      if (error.name === "TimeoutError")
        reason = "Stable Diffusion XL took too long.";
    }
    const [image] = await call(
      "./call/illustrate_local",
      [prompt, poem, style],
      signal,
    );
    if (!image?.path) throw new Error("No local illustration");
    const url =
      "./file=" + image.path.split("/").map(encodeURIComponent).join("/");
    const picture = await loadPicture(url, signal);
    picture.note = reason + " Illustrated with Hyper-SD.";
    return picture;
  }

  form.onsubmit = async (event) => {
    event.preventDefault();
    if (pending || button.disabled) return;
    const prompt = scene.value.trim();
    const style = form.elements.namedItem("style").value;
    const pattern = selectedPattern();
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
    let poem;
    const controller = new AbortController();
    const deadline = new Promise((_, reject) => {
      controller.signal.onabort = () => reject(controller.signal.reason);
    });
    const timer = setTimeout(() => controller.abort(), 59500);
    try {
      const [text, jobJson] = await Promise.race([
        call("./call/compose", [prompt, style, pattern], controller.signal),
        deadline,
      ]);
      if (typeof text !== "string" || !text.trim())
        throw new Error("Incomplete haiku");
      poem = text;
      if (lastResult?.src) URL.revokeObjectURL(lastResult.src);
      lastResult = {
        poem,
        pattern,
        alt: "Illustration for " + poem.replace(/\s+/g, " "),
      };
      const picture = await Promise.race([
        illustrate(prompt, poem, style, JSON.parse(jobJson), controller.signal),
        deadline,
      ]);
      Object.assign(lastResult, picture);
    } catch {
      if (!poem) {
        get("error").textContent = controller.signal.aborted
          ? "This request reached the one-minute limit. Your scene is still here."
          : "We couldn’t finish this haiku. Your scene is still here. Please try again.";
        get("error").hidden = false;
      }
    } finally {
      clearInterval(clock);
      clearTimeout(timer);
      busy(false);
      if (!lastResult?.src || !poem) {
        button.disabled = true;
        button.querySelector("span").textContent = "Checking availability…";
        checkReady();
      }
      if (poem) {
        show(examples.length);
        get(lastResult.src ? "open" : "copy").focus({ preventScroll: true });
        if (
          output.getBoundingClientRect().bottom > innerHeight ||
          output.getBoundingClientRect().top < 0
        )
          output.scrollIntoView({ block: "start" });
      } else {
        scene.focus();
      }
    }
  };
  updateScene();
  show(0);
  checkReady();
  app.dataset.ready = "true";
};
