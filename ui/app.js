"use strict";
const $ = (id) => document.getElementById(id);
const sections = [...document.querySelectorAll("section")];
function navigate() {
  const active = sections.find((s) => "#" + s.id === location.hash) || sections[0];
  sections.forEach((s) => (s.hidden = s !== active));
  document.querySelectorAll("nav a").forEach((a) => {
    if (a.hash === "#" + active.id) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  $("health").open = false;
  window.scrollTo(0, 0);
  if (active.id === "forecast" && !$("history").value && !lastRun) useSample();
}
window.onhashchange = navigate;
document.querySelectorAll("nav svg").forEach((s) => s.setAttribute("viewBox", "0 0 24 24"));

async function call(url, body) {
  const options = { signal: AbortSignal.timeout(url === "/sentiment/batch" ? 120000 : 30000) };
  if (body) {
    options.method = "POST";
    options.body = body instanceof FormData ? body : JSON.stringify(body);
    if (!(body instanceof FormData)) options.headers = { "Content-Type": "application/json" };
  }
  const res = await fetch(url, options);
  const data = await res.json().catch(() => null);
  if (!res.ok || !data) {
    throw new Error(
      typeof data?.detail === "string"
        ? data.detail
        : "Service unavailable (" + res.status + "). Try again.",
    );
  }
  return data;
}

async function checkHealth() {
  $("refresh").disabled = true;
  const services = ["Forecast", "ResNet", "CLIP", "Sentiment"];
  const states = await Promise.all(
    services.map(async (name) => {
      try {
        return (await call("/" + name.toLowerCase() + "/health")).status === "ok";
      } catch {
        return false;
      }
    }),
  );
  $("services").replaceChildren(
    ...services.map((name, i) => el("div", name + " · " + (states[i] ? "Online" : "Unavailable"))),
  );
  const summary = $("health").querySelector("summary");
  summary.textContent = states.filter(Boolean).length + "/4 services online";
  summary.classList.toggle("online", states.every(Boolean));
  $("refresh").disabled = false;
}
$("refresh").onclick = checkHealth;
checkHealth();

function connect(id, task) {
  const form = $(id).querySelector("form");
  const status = form.querySelector("[role=status]");
  form.onsubmit = async (e) => {
    e.preventDefault();
    const start = performance.now();
    status.className = "";
    status.textContent = "Running…";
    form.querySelector("fieldset").disabled = true;
    try {
      await task();
      status.textContent = "Completed in " + Math.round(performance.now() - start) + " ms";
    } catch (error) {
      status.className = "bad";
      status.textContent = error.message;
    } finally {
      form.querySelector("fieldset").disabled = false;
    }
  };
  form.oninput = () => {
    status.textContent = "";
    if (id === "forecast" && $("legend").childElementCount) {
      $("source").textContent = "Previous run";
    } else if (id !== "forecast")
      $(id).querySelector("article").replaceChildren(el("p", "Run again for updated results."));
  };
}

// UCI Online Retail, 26 Aug–24 Sep 2011 (30 days ending 24 Sep).
const sample = [
  25626.44, 0.0, 10805.03, 0.0, 31866.31, 25380.17, 37370.15, 42322.02, 0.0, 17119.59, 37157.14,
  28349.91, 34413.53, 27195.8, 30075.62, 0.0, 35511.67, 29738.33, 55117.05, 23592.98, 78218.95, 27724.22,
  0.0, 15745.73, 49269.88, 109612.03, 48560.68, 59354.79, 40601.75, 0.0,
];
// Display only. These 14 held-out days are never sent to the model.
const actual = [
  31372.66, 29335.17, 36322.95, 43749.06, 46401.45, 44357.06, 0.0, 11634.53, 66376.82, 48810.65,
  75593.63, 62891.19, 53790.7, 0.0,
];
const colors = ["#00826a", "#6953cc", "#c85a13"];
let lastRun;
function useSample() {
  $("history").value = sample.join(", ");
  $("settings").requestSubmit();
}
$("sample").onclick = useSample;
connect("forecast", async () => {
  const history = $("history")
    .value.split(/[\s,;]+/)
    .filter(Boolean)
    .map(Number);
  if (history.length !== 30 || !history.every((v) => Number.isFinite(v) && v >= 0))
    throw new Error("Enter exactly 30 nonnegative numbers.");
  const days = $("days").valueAsNumber;
  const models = $("model").value === "both" ? ["lstm", "rnn"] : [$("model").value];
  const series = [{ name: "History", values: history, color: colors[0] }];
  if (!lastRun) {
    $("source").textContent = "History only";
    draw(series);
  } else {
    $("source").textContent = "Previous run";
  }
  const results = await Promise.all(
    models.map((model) => call("/forecast/forecast", { history, model, days })),
  );
  results.forEach(({ model, forecast }) => {
    if (forecast.length !== days || !forecast.every(Number.isFinite))
      throw new Error("Invalid prediction data.");
    series.push({
      name: model.toUpperCase(),
      values: forecast,
      color: colors[model === "lstm" ? 1 : 2],
    });
  });
  lastRun = series;
  const replay = history.every((x, i) => x === sample[i]);
  $("source").textContent = replay ? "UK retail · 2011" : "Custom data";
  draw(series);
  const rows = [["Day", ...series.slice(1).map((s) => s.name + " (GBP)"), "Weekly baseline (GBP)"]];
  if (replay) rows[0].push("Actual (GBP)");
  for (let i = 0; i < days; i++) {
    const row = [
      i + 1,
      ...series.slice(1).map((s) => s.values[i].toFixed(2)),
      history[23 + (i % 7)].toFixed(2),
    ];
    if (replay) row.push(actual[i].toFixed(2));
    rows.push(row);
  }
  $("context").textContent = replay
    ? "Day 1 is 25 September 2011. Actual sales are shown only for comparison."
    : "Your data is scored with a model trained on a single UK retailer.";
  $("numbers").replaceChildren(
    ...rows.map((row, i) => {
      const tr = el("tr");
      tr.append(...row.map((v) => el(i ? "td" : "th", v)));
      return tr;
    }),
  );
  $("daily").hidden = false;
  $("export").onclick = () => {
    const link = el("a");
    link.href = URL.createObjectURL(
      new Blob([rows.map((r) => r.join(",")).join("\n")], { type: "text/csv" }),
    );
    link.download = "shopsense-forecast.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
});

function draw(series) {
  const chart = $("chart");
  const w = chart.clientWidth,
    h = chart.clientHeight;
  if (!w) return;
  const history = series[0].values;
  const count = history.length + (series[1]?.values.length || 0);
  const values = series.flatMap((s) => s.values);
  const lo = Math.min(...values),
    hi = Math.max(...values);
  const tick = Math.max(1, Math.ceil((hi - lo) / 4));
  const base = Math.floor(lo) - tick / 2;
  const x = (i) => 44 + (i * (w - 60)) / (count - 1);
  const y = (v) => h - 34 - ((h - 50) * (v - base)) / (tick * 5);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const tip = el("div");
  tip.id = "tip";
  tip.hidden = true;
  tip.setAttribute("aria-live", "polite");
  chart.replaceChildren(svg, tip);
  function add(tag, attrs, text) {
    const node = document.createElementNS(svg.namespaceURI, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    svg.append(node);
    return node;
  }
  const gradient = add("linearGradient", { id: "fade", x2: 0, y2: 1 });
  gradient.innerHTML =
    '<stop stop-color="#17b58c" stop-opacity=".26"/><stop offset="1" stop-color="#17b58c" stop-opacity=".01"/>';
  if (series.length > 1)
    add("rect", { x: x(29), y: 12, width: w - x(29) - 10, height: h - 46, fill: "#f6f4ff" });
  for (let j = 0; j <= 4; j++) {
    const value = Math.floor(lo) + tick * j;
    add("line", {
      x1: x(0),
      x2: w - 10,
      y1: y(value),
      y2: y(value),
      stroke: "#dde6e1",
      "stroke-dasharray": "3 4",
    });
    add(
      "text",
      { x: 36, y: y(value) + 4, "text-anchor": "end" },
      value.toLocaleString("en-GB", { notation: "compact", maximumFractionDigits: 0 }),
    );
  }
  for (const i of w < 520 ? [0, 14, 29] : [0, 4, 9, 14, 19, 24, 29]) {
    add("text", { x: x(i), y: h - 8, "text-anchor": "middle" }, i === 29 ? "D30" : "D" + (i + 1));
  }
  if (count > 30 && x(count - 1) - x(29) > 40)
    add("text", { x: w - 8, y: h - 8, "text-anchor": "end" }, "+" + (count - 30) + "d");
  $("legend").replaceChildren();
  $("stats").replaceChildren();
  series.forEach(({ values, name, color }, index) => {
    const points = (index ? [history[29], ...values] : values).map((v, i) => [
      x(i + (index ? 29 : 0)),
      y(v),
    ]);
    if (!index)
      add("polygon", {
        points: [...points, [x(29), h - 34], [x(0), h - 34]].join(" "),
        fill: "url(#fade)",
      });
    add("polyline", {
      points: points.join(" "),
      stroke: color,
      "stroke-width": 2.6,
      "stroke-linejoin": "round",
      "stroke-dasharray": index ? "6 3" : "none",
      fill: "none",
    });
    if (index)
      points
        .slice(1)
        .forEach(([cx, cy]) => add("circle", { cx, cy, r: 3, fill: color, stroke: "white" }));
    const label = el("span", name);
    const line = el("i");
    line.style.borderColor = color;
    label.prepend(line);
    $("legend").append(label);
    const avg = el(
      "div",
      "£" +
        (values.reduce((a, b) => a + b, 0) / values.length).toLocaleString("en-GB", {
          maximumFractionDigits: 0,
        }),
    );
    avg.style.color = color;
    avg.prepend(el("small", name + " avg"));
    $("stats").append(avg);
  });
  let day = 29;
  const cursor = add("line", { y1: 12, y2: h - 34, stroke: "#36524f", visibility: "hidden" });
  function inspect(i) {
    day = Math.max(0, Math.min(count - 1, i));
    cursor.setAttribute("x1", x(day));
    cursor.setAttribute("x2", x(day));
    cursor.setAttribute("visibility", "visible");
    tip.hidden = false;
    tip.textContent =
      day < 30
        ? "Day " + (day + 1) + " · " + history[day].toFixed(2)
        : "Day +" +
          (day - 29) +
          "\n" +
          series
            .slice(1)
            .map((s) => s.name + " " + s.values[day - 30].toFixed(2))
            .join("\n");
    tip.style.left = Math.max(0, Math.min(w - tip.offsetWidth, x(day) + 10)) + "px";
  }
  chart.onpointermove = chart.onpointerdown = (e) =>
    inspect(Math.round((e.clientX - chart.getBoundingClientRect().left - 44) / (x(1) - x(0))));
  chart.onkeydown = (e) => {
    if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
      e.preventDefault();
      inspect(day + (e.key === "ArrowRight" ? 1 : -1));
    }
  };
  chart.onpointerleave = chart.onblur = () => {
    tip.hidden = true;
    cursor.setAttribute("visibility", "hidden");
  };
}
new ResizeObserver(() => {
  if (lastRun) draw(lastRun);
}).observe($("chart"));
// shrink big photos so the upload stays small
async function shrink(img, max) {
  const scale = Math.min(1, max / Math.max(img.naturalWidth, img.naturalHeight));
  const w = Math.max(1, Math.round(img.naturalWidth * scale));
  const h = Math.max(1, Math.round(img.naturalHeight * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(img, 0, 0, w, h);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
}
function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined && text !== null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}

function inr(n) {
  return "\u20B9" + Number((n / 100000).toFixed(2)) + " lakh";
}

call("/clip/makes")
  .then(({ makes }) => {
    for (const make of makes) $("make").append(new Option(make, make));
  })
  .catch(() => {
    $("make").disabled = true;
  });

function comparison(matches) {
  const wrap = el("div", null, "tablewrap");
  const table = el("table");
  table.setAttribute("aria-label", "Compare catalog matches");
  function row(label, format) {
    const tr = el("tr");
    tr.append(el("th", label));
    for (const match of matches) tr.append(el("td", format(match.car, match) || "Not listed"));
    table.append(tr);
  }
  row("Model", (c) => c.make + " " + c.model);
  row("Relative score", (_, m) => (m.confidence * 100).toFixed(1) + "%");
  row("Body", (c) => c.body);
  row("Engine (cc)", (c) =>
    (c.manufacturer_engine?.cc || [...new Set(c.variants.map((v) => v.cc))]).join(" / "),
  );
  row("Gearbox", (c) => [...new Set(c.variants.map((v) => v.gearbox))].join(" / "));
  row("Listed price", (c) =>
    c.current_price ? inr(c.current_price.min_inr) + " – " + inr(c.current_price.max_inr) : null,
  );
  wrap.append(table);
  return wrap;
}

function carCard(match, rank) {
  const car = match.car;
  const card = el("div", null, "carcard");
  card.appendChild(
    el(
      "h3",
      "#" +
        rank +
        " " +
        car.make +
        " " +
        car.model +
        " (" +
        (match.confidence * 100).toFixed(1) +
        "% relative match)",
    ),
  );
  card.appendChild(el("div", [car.generation, car.years, car.body].filter(Boolean).join(", "), "tag"));

  if (car.manufacturer_engine) {
    const link = el("a", "Manufacturer engine size · " + car.manufacturer_engine.cc.join(" / ") + " cc");
    link.href = car.manufacturer_engine.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    card.append(link);
  }
  const p = car.current_price;
  if (p && p.min_inr > 0) {
    card.appendChild(
      el(
        "div",
        p.type +
          " price (" +
          p.city +
          "): " +
          inr(p.min_inr) +
          " to " +
          inr(p.max_inr) +
          ", checked " +
          p.checked_on,
        "price",
      ),
    );
  }
  if (car.launch && car.launch.starting_price_inr > 0) {
    card.appendChild(
      el(
        "div",
        "Launched " +
          car.launch.year +
          " from " +
          inr(car.launch.starting_price_inr) +
          " (" +
          car.launch.note +
          ")",
        "tag",
      ),
    );
  }
  if (car.variants && car.variants.length) {
    const wrap = el("div", null, "tablewrap");
    const t = el("table");
    const head = el("tr");
    ["Variant", "Engine", "cc", "Power", "Torque", "Gearbox", "Price"].forEach((h) =>
      head.appendChild(el("th", h)),
    );
    t.appendChild(head);
    car.variants.forEach((v) => {
      const r = el("tr");
      [
        v.name,
        v.engine,
        v.cc,
        v.power,
        v.torque,
        v.gearbox,
        v.price_inr > 0 ? inr(v.price_inr) : "-",
      ].forEach((x) => r.appendChild(el("td", String(x))));
      t.appendChild(r);
    });
    wrap.appendChild(t);
    card.appendChild(wrap);
  }
  if (!car.variants || !car.variants.length) {
    card.appendChild(el("div", "Detailed variants and prices are unavailable.", "tag"));
  } else if (!car.verified) {
    card.appendChild(el("div", "Unverified data: check the manufacturer's website.", "bad"));
  }
  if (p && p.note) card.appendChild(el("div", "Price note: " + p.note, "tag"));
  if (car.source && car.variants.length) card.appendChild(el("div", "Source: " + car.source, "tag"));
  return card;
}
const RETAIL = [
  "shirt",
  "t-shirt",
  "dress",
  "jacket",
  "coat",
  "sweater",
  "hoodie",
  "jeans",
  "trousers",
  "skirt",
  "sneaker",
  "sandal",
  "boot",
  "high heel",
  "handbag",
  "backpack",
  "hat",
  "watch",
  "sunglasses",
  "chair",
  "sofa",
  "table",
  "lamp",
  "laptop",
  "phone",
  "headphones",
  "bottle",
  "cup",
  "book",
  "plant",
];

function scores(title, results) {
  const group = el("div", null, "scores");
  group.append(el("h3", title));
  results.forEach(({ label, confidence }) => {
    const row = el("div", null, "row");
    row.append(el("span", label), el("b", (confidence * 100).toFixed(1) + "%"));
    const bar = el("progress");
    bar.value = confidence;
    bar.setAttribute("aria-label", label);
    group.append(row, bar);
  });
  return group;
}

$("exampleReview").onclick = () => {
  $("review").value = "The fabric feels great and the shoes fit perfectly. I love them!";
  $("review").dispatchEvent(new Event("input", { bubbles: true }));
};
$("reviewMode").onchange = () => {
  const csv = $("reviewMode").value === "csv";
  $("singleInput").hidden = csv;
  $("csvInput").hidden = !csv;
  $("review").required = !csv;
  $("csvFile").required = csv;
  $("analyze").textContent = csv ? "Analyze reviews →" : "Analyze review →";
};

function showBatch(out, { reviews, positive, negative }) {
  const total = reviews.length;
  const summary = scores("Share of reviews", [
    { label: "Positive · " + positive, confidence: positive / total },
    { label: "Negative · " + negative, confidence: negative / total },
  ]);
  const filter = el("select");
  filter.setAttribute("aria-label", "Filter by sentiment");
  filter.append(
    new Option("All reviews", "all"),
    new Option("Negative only", "negative"),
    new Option("Positive only", "positive"),
  );
  const list = el("div");
  filter.onchange = () => {
    list.replaceChildren();
    reviews.forEach((review, i) => {
      if (filter.value !== "all" && filter.value !== review.label) return;
      const item = el("div", null, "feedback");
      const heading = el(
        "b",
        "#" +
          (i + 1) +
          " · " +
          review.label +
          " · " +
          (review.confidence * 100).toFixed(1) +
          "% confidence",
        review.label,
      );
      item.append(heading, el("div", review.text));
      if (review.truncated) item.append(el("small", "Only the first 128 tokens were analyzed.", "bad"));
      list.append(item);
    });
    if (!list.childElementCount) list.append(el("p", "No reviews match this filter."));
  };
  filter.onchange();
  out.replaceChildren(el("h2", total === 1 ? "1 review" : total + " reviews"), summary, filter, list);
}

connect("reviews", async () => {
  const out = $("reviews").querySelector("article");
  if ($("reviewMode").value === "csv") {
    const file = $("csvFile").files[0];
    if (!file || file.size > 512 * 1024) throw new Error("Choose a CSV up to 512 KiB.");
    const body = new FormData();
    body.append("file", file);
    showBatch(out, await call("/sentiment/batch", body));
    return;
  }
  const text = $("review").value.trim();
  if (!text) throw new Error("Write a review first.");
  const result = await call("/sentiment/sentiment", { text });
  out.replaceChildren(el("h2", "Sentiment"), scores("Model confidence", [result]));
  if (result.truncated) out.append(el("p", "Only the beginning fit the 128-token limit.", "bad"));
});

for (const id of ["photo", "cars"]) {
  const section = $(id);
  const label = el("label");
  const input = el("input");
  input.type = "file";
  input.accept = "image/*";
  input.required = true;
  const preview = el("img");
  preview.alt = "Upload preview";
  preview.hidden = true;
  label.append(preview, el("span", "Drop an image or browse"), input);
  section.querySelector(".upload").append(label);
  input.onchange = () => {
    if (preview.src) URL.revokeObjectURL(preview.src);
    preview.hidden = true;
    if (input.files[0]) preview.src = URL.createObjectURL(input.files[0]);
  };
  preview.onload = () => (preview.hidden = false);
  preview.onerror = () => {
    input.value = "";
    section.querySelector("[role=status]").textContent = "Choose a readable image.";
  };
  connect(id, async () => {
    await preview.decode();
    const file = await shrink(preview, 512);
    const body = new FormData();
    body.append("file", file, "image.jpg");
    const out = section.querySelector("article");
    if (id === "cars") {
      if ($("make").value) body.append("make", $("make").value);
      const result = await call("/clip/cars", body);
      if (!result.matches.length) return out.replaceChildren(el("p", result.message));
      out.replaceChildren(
        el(
          "h2",
          result.uncertain ? "Uncertain match" : "Closest matches",
          result.uncertain ? "bad" : "",
        ),
        el("small", "Relative scores across " + result.catalog_size + " catalog cars."),
      );
      if (result.uncertain)
        out.append(
          el("div", (result.reasons || []).join(" ") + " Try another angle or check the make.", "bad"),
        );
      out.append(
        comparison(result.matches),
        el(
          "small",
          "Scores rank candidates, not the probability of a correct ID. Check prices and variants with the manufacturer.",
        ),
      );
      result.matches.forEach((match, i) => {
        const details = el("details");
        details.append(
          el("summary", match.car.make + " " + match.car.model + " · Details and sources"),
          carCard(match, i + 1),
        );
        out.append(details);
      });
    } else {
      const cnn = await call("/resnet/predict", body);
      const guesses = cnn.results.map((r) => r.label.replace(/,/g, " "));
      const extra = $("extra")
        .value.split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const labels = [...new Set([...guesses, ...extra, ...RETAIL])];
      if (labels.length > 50)
        throw new Error("Remove " + (labels.length - 50) + " extra labels to stay within 50.");
      body.append("labels", labels.join(", "));
      const clip = await call("/clip/classify", body);
      out.replaceChildren(
        el("h2", "Prediction scores"),
        el("small", "CLIP scores are relative to the " + labels.length + " candidate labels."),
        scores("CLIP matches", clip.results),
        scores("ResNet18 guesses", cnn.results),
      );
    }
  });
}
navigate();
