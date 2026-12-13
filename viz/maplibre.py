"""Animated MapLibre maps that color the basemap provider's own streets, frame by frame.

The basemap is OpenFreeMap's vector tiles (OpenStreetMap data, no API key). The
colored lines are not drawn from our own geometry: the page fetches the same
provider's zoom 14 tiles for Midtown, decodes their named road lines
(`transportation_name`) with Mapbox's vector-tile decoder, and keeps the streets
the simulator has routes for, matched by OSM name. So the colors sit exactly on
the provider's street grid, at every zoom (the provider's own lower-zoom tiles
leave minor street names out). Lines are cut into short pieces and only those
inside Midtown kept. Each piece takes its route's level in [0, 1] for the frame
and MapLibre colors it on a ramp. A page can carry several `View`s of the same
runs (say, congestion and ETA error), each with its own levels and ramp, and a
toggle to switch between them. The maps are turned so Manhattan's grid stands
upright.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from jinja2 import Template

MAPLIBRE = "https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl"
VECTOR_TILE = "https://cdn.jsdelivr.net/npm/@mapbox/vector-tile@2.0.4/+esm"
PBF = "https://cdn.jsdelivr.net/npm/pbf@4.0.1/+esm"
STYLE = "https://tiles.openfreemap.org/styles/dark"
TILES = "https://tiles.openfreemap.org/planet"  # TileJSON for the style's vector source

# Midtown, 14th to 59th Street and 12th to 1st Avenue, as (lon, lat), padded a
# little: southwest, northwest, northeast, southeast.
MIDTOWN = [
    (-74.0160, 40.7432),
    (-73.9950, 40.7743),
    (-73.9595, 40.7610),
    (-73.9805, 40.7300),
]

# Where congestion is drawn a little worse, as (lon, lat): Bryant Park, between
# Times Square and Grand Central.
CORE = (-73.9832, 40.7536)

# Green, yellow, red: traffic.
RAMP = [(26, 152, 80), (254, 224, 139), (215, 48, 39)]
# Quiet slate, orange, pale yellow: how wrong something is, on a dark map.
HEAT = [(72, 100, 128), (235, 104, 52), (255, 232, 160)]


@dataclass(frozen=True)
class View:
    """One way to color the streets."""

    name: str  # the toggle's label
    labels: tuple[str, str, str]  # under the ramp: what level 0, 0.5 and 1 mean
    ramp: tuple[tuple[int, int, int], ...] = tuple(RAMP)
    # Draw each piece a little worse toward the middle of Midtown. Purely
    # visual (the simulator is per route), so only for a view where that reads
    # as texture, not as data.
    boost: bool = False


CONGESTION = View("Congestion", ("Free flow", "Slow", "Jammed"), boost=True)


@dataclass(frozen=True)
class RunFrames:
    title: str
    levels: dict[str, np.ndarray]  # view name -> (frames, routes) in [0, 1]
    captions: list[str]  # one per frame


_PAGE = Template("""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<link rel="stylesheet" href="{{ maplibre }}.css">
<script src="{{ maplibre }}.js"></script>
<style>
  :root { --panel: rgba(18, 20, 24, 0.9); --text: #e8e8e8; --muted: #9aa0aa; }
  html, body { margin: 0; height: 100%; background: #0c0d10; color: var(--text);
    font: 13px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  .maps { position: absolute; inset: 0; display: flex; gap: 2px; }
  .map { position: relative; flex: 1; min-width: 0; }
  .label { position: absolute; z-index: 2; top: 10px; left: 10px; right: 10px; max-width: 260px;
    padding: 6px 10px; border-radius: 8px; background: var(--panel); pointer-events: none; }
  .label b { display: block; }
  .label span { font-size: 12px; color: #c4c8d0; font-variant-numeric: tabular-nums; }
  .panel { position: absolute; z-index: 3; left: 50%; bottom: 24px; transform: translateX(-50%);
    width: min(520px, calc(100vw - 32px)); box-sizing: border-box; padding: 12px 14px;
    border-radius: 10px; background: var(--panel); box-shadow: 0 2px 12px rgba(0, 0, 0, 0.4); }
  .panel h1 { font-size: 14px; margin: 0 0 6px; font-weight: 600; }
  .row { display: flex; align-items: center; gap: 10px; }
  .clock { font-variant-numeric: tabular-nums; font-size: 22px; font-weight: 600; min-width: 80px; }
  button { border: 0; border-radius: 6px; padding: 4px 10px; cursor: pointer;
    background: #3a3f47; color: #fff; font: inherit; }
  input[type=range] { flex: 1; min-width: 0; accent-color: #9aa4b2; }
  .views { display: flex; align-items: center; gap: 6px; margin-top: 8px; font-size: 12px; color: var(--muted); }
  .views button { background: transparent; color: var(--muted); box-shadow: inset 0 0 0 1px #3a3f47; }
  .views button[aria-pressed=true] { background: #e8e8e8; color: #14161a; box-shadow: none; }
  .views:has(button:only-of-type) { display: none; }
  .ramp { margin-top: 8px; height: 8px; border-radius: 4px; }
  .ramp-labels { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); }
  .note { margin-top: 6px; font-size: 11px; color: var(--muted); }
  .status { margin-top: 6px; font-size: 12px; color: #fee08b; }
  .status:empty { display: none; }
  @media (max-width: 760px) {
    .maps { flex-direction: column; }
    .panel { bottom: 8px; padding: 8px 10px; }
    .panel h1, .note { display: none; }
  }
</style>
</head>
<body>
<div class="maps">
  {% for run in data.runs %}
  <div class="map" id="map-{{ loop.index0 }}">
    <div class="label"><b>{{ run.title }}</b><span></span></div>
  </div>
  {% endfor %}
</div>
<div class="panel">
  <h1>{{ title }}</h1>
  <div class="row">
    <span class="clock" id="clock"></span>
    <button id="play">Pause</button>
    <input id="slider" type="range" min="0" max="{{ data.frames | length - 1 }}" step="any" value="0">
  </div>
  <div class="views" id="views"><span>Color streets by</span></div>
  <div class="ramp" id="ramp"></div>
  <div class="ramp-labels" id="ramp-labels"><span></span><span></span><span></span></div>
  <div class="note">{{ note }}</div>
  <div class="status" id="status">Loading the map…</div>
</div>
<script>
// Problems are shown in the panel, not only the console. This plain script
// runs even if the module below fails to load.
// Errors accumulate; the loading note is replaced by them, and cleared only if
// there are none.
const problems = [];
function showStatus(text) { document.getElementById("status").textContent = text; }
function report(text) {
  if (!problems.includes(text)) problems.push(text);
  showStatus(problems.join(" · "));
}
window.addEventListener("error", (e) => report(`Error: ${e.message}`));
window.addEventListener("unhandledrejection", (e) => report(`Error: ${e.reason?.message ?? e.reason}`));
setTimeout(() => {
  if (document.body.dataset.ready !== String(document.querySelectorAll(".map").length)) {
    report("The map has not loaded after 20 s. It needs internet access to OpenFreeMap, "
      + "unpkg.com and cdn.jsdelivr.net; the browser console has details.");
  }
}, 20000);
</script>
<script type="module">
import { VectorTile } from "{{ vector_tile }}";
import Pbf from "{{ pbf }}";

const data = {{ data_json }};
const midtown = {{ midtown_json }};
const core = {{ core_json }};
const framesPerSecond = {{ fps }};

// The route each OSM street name belongs to.
const routeOf = {};
data.routes.forEach((route, r) => route.names.forEach((name) => (routeOf[name] = r)));

// A world-sized polygon with Midtown cut out, to dim the rest of the city.
const mask = {
  type: "Feature",
  geometry: { type: "Polygon", coordinates: [
    [[-180, -85], [180, -85], [180, 85], [-180, 85], [-180, -85]],
    [...midtown, midtown[0]],
  ] },
};

// The view: Midtown's center, turned so the avenues run up the screen, zoomed
// to fit its length (along the avenues) and width in each map's box.
const [sw, nw, ne] = midtown;
const center = [midtown.reduce((a, p) => a + p[0], 0) / 4, midtown.reduce((a, p) => a + p[1], 0) / 4];
const meters = (a, b) => Math.hypot(
  (b[0] - a[0]) * 111320 * Math.cos((center[1] * Math.PI) / 180), (b[1] - a[1]) * 110540);
const bearing = (Math.atan2(
  (nw[0] - sw[0]) * Math.cos((center[1] * Math.PI) / 180), nw[1] - sw[1]) * 180) / Math.PI;
function camera(element) {
  // Meters per pixel at zoom 0 for MapLibre's 512 px tiles, at this latitude.
  const base = 78271.517 * Math.cos((center[1] * Math.PI) / 180);
  const fit = Math.min((element.clientWidth - 16) / meters(nw, ne), (element.clientHeight - 16) / meters(sw, nw));
  return { center, bearing, zoom: Math.log2(base * fit) };
}

// Whether a (lon, lat) point is inside the Midtown polygon (ray casting).
function inside([x, y]) {
  let hit = false;
  for (let i = 0, j = midtown.length - 1; i < midtown.length; j = i++) {
    const [xi, yi] = midtown[i], [xj, yj] = midtown[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

// The provider's zoom 14 tiles over Midtown, decoded to the road lines whose
// OSM names are routes, cut into their straight pieces inside Midtown, each
// tagged with its route.
async function loadStreets() {
  const z = 14, n = 2 ** z;
  const tileX = (lon) => Math.floor(((lon + 180) / 360) * n);
  const tileY = (lat) => {
    const r = (lat * Math.PI) / 180;
    return Math.floor(((1 - Math.log(Math.tan(r) + 1 / Math.cos(r)) / Math.PI) / 2) * n);
  };
  const lons = midtown.map((p) => p[0]), lats = midtown.map((p) => p[1]);
  const template = (await (await fetch("{{ tiles }}")).json()).tiles[0];
  const jobs = [];
  for (let x = tileX(Math.min(...lons)); x <= tileX(Math.max(...lons)); x++) {
    for (let y = tileY(Math.max(...lats)); y <= tileY(Math.min(...lats)); y++) {
      const url = template.replace("{z}", z).replace("{x}", x).replace("{y}", y);
      jobs.push(fetch(url).then((r) => r.arrayBuffer()).then((buffer) => {
        const layer = new VectorTile(new Pbf(buffer)).layers.transportation_name;
        const features = [];
        for (let i = 0; layer && i < layer.length; i++) {
          const feature = layer.feature(i);
          const route = routeOf[feature.properties.name];
          if (route === undefined) continue;
          const avenue = data.routes[route].group === 0;
          const { geometry } = feature.toGeoJSON(x, y, z);
          const lines = geometry.type === "LineString" ? [geometry.coordinates] : geometry.coordinates;
          for (const line of lines) {
            for (let k = 1; k < line.length; k++) {
              // Pieces of about 40 m, so the cut at Midtown's edge is clean.
              const from = line[k - 1], to = line[k];
              const steps = Math.max(1, Math.ceil(meters(from, to) / 40));
              const at = (t) => [from[0] + (to[0] - from[0]) * t, from[1] + (to[1] - from[1]) * t];
              for (let step = 0; step < steps; step++) {
                const a = at(step / steps), b = at((step + 1) / steps);
                const middle = at((step + 0.5) / steps);
                if (!inside(middle)) continue;
                const boost = 0.8 + 0.5 * Math.exp(-((meters(middle, core) / 1500) ** 2));
                features.push({
                  type: "Feature",
                  geometry: { type: "LineString", coordinates: [a, b] },
                  // rid is the feature id (1-based: 0 is not a usable id), shared by
                  // every piece of a route, so one state update recolors the whole street.
                  properties: { rid: route + 1, avenue, boost },
                });
              }
            }
          }
        }
        return features;
      }));
    }
  }
  return { type: "FeatureCollection", features: (await Promise.all(jobs)).flat() };
}
const streets = loadStreets();
streets.catch((e) => report(`Could not load the streets: ${e.message}`));

// Each piece's color is its route's level in the current view (times the
// piece's boost, in a view that asks for it) on that view's ramp. The level is
// feature state, set per route for every frame: MapLibre repaints state changes
// at once, where replacing the color rule itself would rebuild every tile.
let view = data.views[0];
const css = (c) => `rgb(${c.join(",")})`;
const colorRule = () => {
  const level = ["coalesce", ["feature-state", "level"], 0];
  const stops = view.ramp.flatMap((c, k) => [k / (view.ramp.length - 1), css(c)]);
  return ["interpolate", ["linear"],
    ["min", 1, view.boost ? ["*", level, ["get", "boost"]] : level], ...stops];
};

const width = (avenue, street) => ["case", ["get", "avenue"], avenue, street];

const ready = data.runs.map(() => false);
const maps = data.runs.map((run, r) => {
  const map = new maplibregl.Map({
    container: `map-${r}`,
    style: "{{ style }}",
    ...camera(document.getElementById(`map-${r}`)),
    attributionControl: { compact: true },
    // Keeps frames readable for screenshots and recordings of the demo.
    preserveDrawingBuffer: true,
  });
  map.on("error", (e) => {
    console.error(`map ${r}:`, e.error?.message ?? e);
    report(`Map ${r + 1}: ${e.error?.message ?? e}`);
  });
  if (r === 0) map.addControl(new maplibregl.NavigationControl(), "bottom-left");
  map.on("load", async () => {
    // Draw above the roads, below the street names and other labels after them.
    const layers = map.getStyle().layers;
    const lastRoad = layers.findLastIndex((l) => l["source-layer"] === "transportation");
    const firstSymbol = layers.slice(lastRoad + 1).find((l) => l.type === "symbol")?.id;
    map.addSource("mask", { type: "geojson", data: mask });
    map.addLayer({ id: "mask", type: "fill", source: "mask",
      paint: { "fill-color": "#000", "fill-opacity": 0.55 } }, firstSymbol);
    map.addSource("streets", { type: "geojson", data: await streets, promoteId: "rid" });
    map.addLayer({
      id: "traffic",
      type: "line",
      source: "streets",
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": colorRule(),
        "line-opacity": 0.95,
        "line-width": ["interpolate", ["linear"], ["zoom"],
          11, width(1.5, 0.8), 13, width(3.5, 1.8), 15, width(8, 5), 17, width(16, 10)],
      },
    }, firstSymbol);
    ready[r] = true;
    document.body.dataset.ready = ready.filter(Boolean).length;
    if (ready.every(Boolean)) {
      if (!problems.length) showStatus("");
      // If the maps loaded but drew nothing, say so and say what the browser has.
      map.once("idle", () => {
        const drawn = map.queryRenderedFeatures().length;
        if (drawn > 0) return;
        const gl = map.painter?.context?.gl;
        const info = gl?.getExtension("WEBGL_debug_renderer_info");
        const renderer = gl ? gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER) : "none";
        report(`Loaded, but nothing was drawn: ${map.style?.sourceCaches?.openmaptiles?.getIds?.().length ?? "?"} tiles, `
          + `WebGL ${gl instanceof WebGL2RenderingContext ? 2 : 1} on ${renderer}`);
      });
    }
    draw(position);
  });
  return map;
});
const captions = [...document.querySelectorAll(".label span")];
window.demo = { data, maps, streets, ready, show };  // for poking at the page from the console

// Moving any map moves the others.
let syncing = false;
maps.forEach((map) => map.on("move", () => {
  if (syncing) return;
  syncing = true;
  const view = { center: map.getCenter(), zoom: map.getZoom(), bearing: map.getBearing(), pitch: map.getPitch() };
  maps.forEach((other) => other !== map && other.jumpTo(view));
  syncing = false;
}));

const clock = document.getElementById("clock");
const play = document.getElementById("play");
const slider = document.getElementById("slider");

function draw(position) {
  const i = Math.floor(position);
  const j = Math.min(i + 1, data.frames.length - 1);
  const f = position - i;
  const nearest = f < 0.5 ? i : j;
  data.runs.forEach((run, r) => {
    captions[r].textContent = run.captions[nearest];
    if (!ready[r]) return;
    const all = run.levels[view.name];
    all[i].forEach((now, route) => maps[r].setFeatureState(
      { source: "streets", id: route + 1 }, { level: (now + (all[j][route] - now) * f) / 100 }));
  });
  clock.textContent = data.frames[nearest];
  slider.value = position;
}

// One button per view; choosing one recolors the maps and the legend.
const viewButtons = data.views.map((v) => {
  const button = document.createElement("button");
  button.textContent = v.name;
  button.addEventListener("click", () => show(v));
  document.getElementById("views").append(button);
  return button;
});
function show(v) {
  view = v;
  viewButtons.forEach((button, k) => button.setAttribute("aria-pressed", data.views[k] === v));
  document.getElementById("ramp").style.background = `linear-gradient(90deg, ${v.ramp.map(css).join(", ")})`;
  [...document.getElementById("ramp-labels").children].forEach((span, k) => (span.textContent = v.labels[k]));
  maps.forEach((map, r) => ready[r] && map.setPaintProperty("traffic", "line-color", colorRule()));
  draw(position);
}

let position = 0, playing = {{ autoplay | tojson }}, last = null;
play.textContent = playing ? "Pause" : "Play";
function tick(time) {
  if (playing && last !== null) {
    position = (position + ((time - last) / 1000) * framesPerSecond) % (data.frames.length - 1);
    draw(position);
  }
  last = time;
  requestAnimationFrame(tick);
}
play.addEventListener("click", () => {
  playing = !playing;
  play.textContent = playing ? "Pause" : "Play";
});
slider.addEventListener("input", () => {
  position = parseFloat(slider.value);
  draw(position);
});
show(view);
requestAnimationFrame(tick);
</script>
</body>
</html>
""")


def write_page(
    out: Path,
    routes: list[tuple[str, tuple[str, ...], int]],
    frames: list[str],
    runs: list[RunFrames],
    title: str,
    note: str = "",
    fps: float = 2.0,
    autoplay: bool = True,
    views: tuple[View, ...] = (CONGESTION,),
) -> None:
    """Write the side-by-side page. `routes` are (label, OSM names, group) with
    group 0 drawn wider (avenues); each run has (frames, routes) levels for
    every view, and the page opens on the first view."""
    for run in runs:
        for view in views:
            shape = run.levels[view.name].shape
            if shape != (len(frames), len(routes)):
                raise ValueError(
                    f"{run.title!r} {view.name} levels are {shape}, "
                    f"expected {(len(frames), len(routes))}"
                )
        if len(run.captions) != len(frames):
            raise ValueError(
                f"{run.title!r} has {len(run.captions)} captions for {len(frames)} frames"
            )
    data = {
        "frames": frames,
        "views": [
            {
                "name": view.name,
                "labels": list(view.labels),
                "ramp": [list(c) for c in view.ramp],
                "boost": view.boost,
            }
            for view in views
        ],
        "routes": [
            {"label": label, "names": list(names), "group": group}
            for label, names, group in routes
        ],
        "runs": [
            {
                "title": run.title,
                "levels": {
                    view.name: np.rint(np.clip(run.levels[view.name], 0, 1) * 100)
                    .astype(int)
                    .tolist()
                    for view in views
                },
                "captions": run.captions,
            }
            for run in runs
        ],
    }
    html = _PAGE.render(
        title=title,
        note=note,
        data=data,
        data_json=json.dumps(data, separators=(",", ":")),
        midtown_json=json.dumps(MIDTOWN),
        core_json=json.dumps(CORE),
        maplibre=MAPLIBRE,
        vector_tile=VECTOR_TILE,
        pbf=PBF,
        tiles=TILES,
        style=STYLE,
        fps=fps,
        autoplay=autoplay,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
