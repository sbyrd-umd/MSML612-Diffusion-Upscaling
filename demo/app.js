const COLUMNS = [
  ["lowres", "Low-res", null],
  ["bicubic", "Bicubic", "bicubic"],
  ["srcnn", "SRCNN", "srcnn"],
  ["sr3", "SR3", "sr3"],
  ["sr3_noclass", "SR3, no class", "sr3_noclass"],
  ["truth", "Ground truth", null],
];

const PANEL = [
  "runway/runway81.tif",
  "storagetanks/storagetanks70.tif",
  "baseballdiamond/baseballdiamond12.tif",
];

let catalog = null;
let cursor = 0;
let panelStep = 0;
let playTimer = null;

const classSelect = document.getElementById("class");
const title = document.getElementById("title");
const grid = document.getElementById("grid");
const count = document.getElementById("count");
const player = document.getElementById("player");
const frame = document.getElementById("frame");
const playNote = document.getElementById("play-note");
const liveStatus = document.getElementById("live-status");
const liveImg = document.getElementById("live-img");
const liveMetrics = document.getElementById("live-metrics");

function list() {
  const name = classSelect.value;
  if (name === "all") return catalog.images;
  return catalog.images.filter((row) => row.class_name === name);
}

function current() {
  return list()[cursor];
}

function fmt(value, digits) {
  return Number(value).toFixed(digits);
}

function show(index) {
  const rows = list();
  if (!rows.length) {
    title.textContent = "No images in this class.";
    grid.innerHTML = "";
    return;
  }
  cursor = (index + rows.length) % rows.length;
  const row = rows[cursor];
  title.textContent = row.image;
  count.textContent = (cursor + 1) + " / " + rows.length;
  grid.innerHTML = "";
  COLUMNS.forEach(([key, label, metricKey]) => {
    const cell = document.createElement("div");
    const heading = document.createElement("p");
    heading.textContent = label;
    const image = document.createElement("img");
    image.src = row.tiles[key];
    image.alt = label;
    cell.append(heading, image);
    if (metricKey) {
      const metric = row.metrics[metricKey];
      const line = document.createElement("span");
      line.textContent =
        "PSNR " + fmt(metric.psnr, 2) +
        "  SSIM " + fmt(metric.ssim, 3) +
        "  LPIPS " + fmt(metric.lpips, 3);
      cell.append(line);
    }
    grid.append(cell);
  });

  clearInterval(playTimer);
  frame.removeAttribute("src");
  liveImg.hidden = true;
  liveImg.removeAttribute("src");
  liveStatus.textContent = "";
  liveMetrics.textContent = "";
  const animated = PANEL.includes(row.image);
  player.hidden = !animated;
  playNote.textContent = animated
    ? "New 50-step draw. It is not the scored sample above."
    : "";
}

function jumpTo(image) {
  classSelect.value = "all";
  const rows = list();
  const index = rows.findIndex((row) => row.image === image);
  show(index === -1 ? 0 : index);
}

classSelect.addEventListener("change", () => show(0));
document.getElementById("prev").addEventListener("click", () => show(cursor - 1));
document.getElementById("next").addEventListener("click", () => show(cursor + 1));
document.getElementById("panel").addEventListener("click", () => {
  jumpTo(PANEL[panelStep % PANEL.length]);
  panelStep += 1;
});
document.getElementById("best").addEventListener("click", () => jumpTo(catalog.best_lpips));
document.getElementById("worst").addEventListener("click", () => jumpTo(catalog.worst_psnr));

document.addEventListener("keydown", (event) => {
  if (event.key === "ArrowLeft") show(cursor - 1);
  if (event.key === "ArrowRight") show(cursor + 1);
});

document.getElementById("play").addEventListener("click", () => {
  const row = current();
  if (!row) return;
  clearInterval(playTimer);
  let step = 0;
  playTimer = setInterval(() => {
    frame.src = "data/frames/" + row.stem + "/" + String(step).padStart(2, "0") + ".png";
    step += 1;
    if (step === 50) clearInterval(playTimer);
  }, 100);
});

document.getElementById("live").addEventListener("click", async () => {
  const row = current();
  if (!row) return;
  liveStatus.textContent = "Sampling…";
  liveMetrics.textContent = "";
  liveImg.hidden = true;
  try {
    const response = await fetch("/sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: row.image }),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || "sample failed");
    liveImg.src = body.url + "?t=" + Date.now();
    liveImg.hidden = false;
    liveStatus.textContent = body.seconds + "s on " + body.device + ". New draw, not the scored sample.";
    liveMetrics.textContent =
      "PSNR " + fmt(body.psnr, 2) +
      "  SSIM " + fmt(body.ssim, 3) +
      "  LPIPS " + fmt(body.lpips, 3);
  } catch (error) {
    liveStatus.textContent = String(error);
  }
});

fetch("data/index.json")
  .then((response) => {
    if (!response.ok) throw new Error("missing data/index.json");
    return response.json();
  })
  .then((data) => {
    catalog = data;
    const names = [...new Set(data.images.map((row) => row.class_name))].sort();
    classSelect.innerHTML = '<option value="all">All classes</option>';
    names.forEach((name) => {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      classSelect.append(option);
    });
    jumpTo(PANEL[0]);
  })
  .catch((error) => {
    title.textContent = error.message + ". Run python demo/export_gallery.py first.";
  });
