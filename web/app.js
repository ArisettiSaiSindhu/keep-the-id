const $ = (id) => document.getElementById(id);
const show = (id, on) => ($(id).hidden = !on);
let current = 0; // guards against an old job updating the page after a new one starts

async function checkHealth() {
  try {
    const h = await (await fetch("/health")).json();
    $("health").textContent = h.ready ? `Tracker ${h.tracker_version} is ready` : h.error || "The tracker is starting…";
    if (!h.ready) setTimeout(checkHealth, 2000);
  } catch {
    $("health").textContent = "The tracker is not answering";
    setTimeout(checkHealth, 4000);
  }
}

function progress(step, value) {
  $("step").textContent = step;
  $("bar").value = value;
  $("percent").textContent = `${Math.round(value * 100)}%`;
}

function fail(message) {
  document.body.classList.remove("busy");
  show("working", false);
  show("problem", true);
  $("problem").textContent = message;
}

// XMLHttpRequest, because fetch cannot report upload progress.
function upload(file) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    const form = new FormData();
    form.append("file", file);
    request.open("POST", "/track");
    request.upload.onprogress = (e) => e.lengthComputable && progress("Uploading", e.loaded / e.total);
    request.onerror = () => reject(new Error("The upload did not reach the server. Check that it is running and try again."));
    request.onload = () => {
      let body = {};
      try { body = JSON.parse(request.responseText); } catch {}
      if (request.status === 202) resolve(body);
      else reject(new Error(body.error || `The server refused this clip (${request.status}).`));
    };
    request.send(form);
  });
}

async function run(file) {
  const mine = ++current;
  document.body.classList.add("busy");
  show("problem", false);
  show("result", false);
  $("video").pause();
  show("working", true);
  $("clip-name").textContent = file.name;
  progress("Uploading", 0);
  try {
    let job = await upload(file);
    const url = job.status_url;
    let misses = 0;
    while (job.status === "queued" || job.status === "processing") {
      progress(job.status === "queued" ? "Waiting for its turn" : "Tracking", job.progress);
      await new Promise((r) => setTimeout(r, 400));
      try {
        const answer = await fetch(url);
        job = await answer.json();
        if (!answer.ok) throw Object.assign(new Error(job.error), { final: answer.status === 404 });
        misses = 0;
      } catch (e) {
        if (e.final || ++misses > 10) throw new Error(e.final ? e.message : "Lost contact with the tracker. Please try again.");
        job = { status: "processing", progress: $("bar").value };
      }
    }
    if (mine !== current) return;
    if (job.status === "failed") return fail(job.message);
    finish(job);
  } catch (e) {
    fail(e.message);
  }
}

function finish(job) {
  document.body.classList.remove("busy");
  show("working", false);
  show("result", true);
  const video = $("video");
  video.src = $("download").href = job.video_url;
  video.play().catch(() => {});
  const n = job.tracks.length;
  $("count").textContent = n === 0 ? "No people or boats found" : n === 1 ? "1 ID" : `${n} IDs`;
  $("hint").hidden = n === 0;
  document.querySelector("table").hidden = n === 0;
  const time = (s) => `${s.toFixed(1)} s`;
  $("tracks").replaceChildren(...job.tracks.map((t) => {
    const row = document.createElement("tr");
    const at = (s) => (100 * s) / job.duration_s;
    const starts = [t.first_seen_s, ...t.hidden_s.map((gap) => gap[1])];
    const ends = [...t.hidden_s.map((gap) => gap[0]), t.last_seen_s];
    const bars = starts.map((s, i) => `<i style="left:${at(s)}%;width:${Math.max(1.5, at(ends[i] - s))}%;background:${t.color}"></i>`).join("");
    const hidden = t.hidden_s.reduce((sum, gap) => sum + gap[1] - gap[0], 0);
    const label = hidden ? `In view, except ${hidden.toFixed(1)} s hidden` : "In view the whole time";
    row.innerHTML = `<td><button type="button"><span class="swatch" style="background:${t.color}"></span>${t.id}</button></td>
      <td>${time(t.first_seen_s)}</td><td>${time(t.last_seen_s)}</td>
      <td><span class="span" role="img" title="${label}" aria-label="${label}">${bars}</span></td>`;
    row.onclick = () => { video.currentTime = t.first_seen_s; };
    row.track = t;
    return row;
  }));
}

$("video").ontimeupdate = () => {
  const now = $("video").currentTime;
  for (const row of $("tracks").rows) row.classList.toggle("now", now >= row.track.first_seen_s && now <= row.track.last_seen_s);
};
$("file").onchange = (e) => { if (e.target.files[0]) run(e.target.files[0]); e.target.value = ""; };
const drop = $("drop");
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  if (!document.body.classList.contains("busy") && e.dataTransfer.files[0]) run(e.dataTransfer.files[0]);
};
document.querySelectorAll("[data-sample]").forEach((b) => (b.onclick = async () => {
  try {
    const answer = await fetch(`samples/${b.dataset.sample}`);
    if (!answer.ok) throw new Error();
    run(new File([await answer.blob()], b.dataset.sample, { type: "video/mp4" }));
  } catch { fail("The sample clip could not be loaded."); }
}));
checkHealth();
