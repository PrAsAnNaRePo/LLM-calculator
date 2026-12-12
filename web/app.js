/* VRAM Calculator UI — ApX-style controls + local API */

const state = {
  mode: "inference",
  cluster: false,
  models: [],
  gpus: [],
  modelKey: "gemma-4-e2b",
  timer: null,
  simTimer: null,
  simTtftTimer: null,
  simRaf: null,
  simRunning: false,
  lastResult: null,
  // Free-form values (type any number; slider snaps to nearest tick when dragged)
  params: {
    batch: 1,
    seq: 1024,
    users: 1,
    numGpus: 1,
  },
};

const SIM_IDLE = "Press play to start inference";
const SIM_SAMPLE =
  "Local LLMs need careful VRAM planning — weights, KV cache, sliding windows, and activations all matter. " +
  "This simulation types at the estimated generation speed after an optional TTFT delay.";

// Linear + log slider maps (index → value)
const BATCH_LINEAR = [1, 2, 3, 4, 5, 6, 7, 8];
const BATCH_LOG = [1, 2, 4, 8, 16, 32, 64, 128];
const USERS_LINEAR = [1, 2, 3, 4, 5, 6, 7, 8];
const USERS_LOG = [1, 2, 4, 8, 16, 32, 64, 128];
// Sequence: includes sub-8K values like ApX (1024) plus 8K…128K marks
const SEQ_STEPS = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144];
const SEQ_TICK_LABELS = ["256", "512", "1K", "2K", "4K", "8K", "16K", "32K", "64K", "128K", "256K"];

const WEIGHT_QUANTS = [
  "fp32", "fp16", "bf16", "fp8", "int8", "int4",
  "q8", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q4_0", "q3_k_m", "q2_k", "nf4",
];
const KV_QUANTS = [
  { v: "fp16", l: "FP16 / BF16 (Default)" },
  { v: "bf16", l: "BF16" },
  { v: "fp8", l: "FP8" },
  { v: "int8", l: "INT8" },
  { v: "int4", l: "INT4" },
];

const $ = (id) => document.getElementById(id);
const CIRC = 2 * Math.PI * 52; // gauge r=52

async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.error || res.statusText);
  }
  return res.json();
}

function toast(msg) {
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = msg;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), 2200);
}

function fillSelect(el, items, getVal, getLabel, selected) {
  el.innerHTML = "";
  for (const item of items) {
    const opt = document.createElement("option");
    opt.value = getVal(item);
    opt.textContent = getLabel(item);
    el.appendChild(opt);
  }
  if (selected) el.value = selected;
}

function groupGpus(gpus) {
  const groups = {
    "NVIDIA GPUs": [],
    "NVIDIA Superchips": [],
    "AMD GPUs": [],
    "AMD APUs": [],
    "Apple Silicon": [],
    Custom: [],
  };
  for (const g of gpus) {
    if (g.key.startsWith("custom")) groups.Custom.push(g);
    else if (g.vendor === "apple") groups["Apple Silicon"].push(g);
    else if (g.vendor === "amd" && g.type === "apu") groups["AMD APUs"].push(g);
    else if (g.vendor === "amd") groups["AMD GPUs"].push(g);
    else if (g.type === "apu") groups["NVIDIA Superchips"].push(g);
    else groups["NVIDIA GPUs"].push(g);
  }
  return groups;
}

function renderGpuSelect() {
  const sel = $("gpu");
  sel.innerHTML = "";
  const groups = groupGpus(state.gpus);
  for (const [name, list] of Object.entries(groups)) {
    if (!list.length) continue;
    const og = document.createElement("optgroup");
    og.label = name;
    for (const g of list) {
      const opt = document.createElement("option");
      opt.value = g.key;
      opt.textContent = g.label.includes("GB") ? g.label : `${g.label} (${g.memory}GB)`;
      og.appendChild(opt);
    }
    sel.appendChild(og);
  }
  if ([...sel.options].some((o) => o.value === "3060_12")) sel.value = "3060_12";
  else if ([...sel.options].some((o) => o.value === "rtx_4090")) sel.value = "rtx_4090";
}

function renderModelSelect() {
  const sel = $("modelSelect");
  const sorted = [...state.models].sort((a, b) => a.name.localeCompare(b.name));
  fillSelect(
    sel,
    sorted,
    (m) => m.slug,
    (m) => `${m.name}${m.num_of_params ? ` (${m.num_of_params}B)` : ""}`,
    state.modelKey
  );
  if (![...sel.options].some((o) => o.value === state.modelKey) && sorted[0]) {
    state.modelKey = sorted[0].slug;
    sel.value = state.modelKey;
  }
}

/** Clamp integer param to allowed range. */
function clampParam(kind, value) {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n)) return state.params[kind] || 1;
  const limits = {
    batch: [1, 4096],
    seq: [1, 1048576],
    users: [1, 100000],
    numGpus: [1, 512],
  };
  const [lo, hi] = limits[kind] || [1, 1e9];
  return Math.min(hi, Math.max(lo, n));
}

/** Current value used by calc (free-typed or slider). */
function sliderValue(kind) {
  if (kind === "batch") return state.params.batch;
  if (kind === "users") return state.params.users;
  if (kind === "seq") return state.params.seq;
  if (kind === "numGpus") return state.params.numGpus;
  return 1;
}

function nearestIndex(arr, value) {
  let best = 0;
  let bestDist = Infinity;
  for (let i = 0; i < arr.length; i++) {
    const d = Math.abs(arr[i] - value);
    if (d < bestDist) {
      bestDist = d;
      best = i;
    }
  }
  return best;
}

/** Move range control to nearest tick without changing free-form value. */
function syncRangeToValue(kind) {
  if (kind === "batch") {
    const arr = $("batchLog").checked ? BATCH_LOG : BATCH_LINEAR;
    $("batch").value = nearestIndex(arr, state.params.batch);
  } else if (kind === "users") {
    const arr = $("usersLog").checked ? USERS_LOG : USERS_LINEAR;
    $("users").value = nearestIndex(arr, state.params.users);
  } else if (kind === "seq") {
    $("seq").value = nearestIndex(SEQ_STEPS, state.params.seq);
  } else if (kind === "numGpus") {
    $("numGpus").value = Math.min(16, Math.max(1, state.params.numGpus));
  }
}

function setParam(kind, value, opts = {}) {
  const v = clampParam(kind, value);
  state.params[kind] = v;
  // Number inputs
  if (kind === "batch" && $("batchNum")) $("batchNum").value = String(v);
  if (kind === "users" && $("usersNum")) $("usersNum").value = String(v);
  if (kind === "seq" && $("seqNum")) $("seqNum").value = String(v);
  if (kind === "numGpus" && $("numGpusNum")) $("numGpusNum").value = String(v);
  if (!opts.skipRange) syncRangeToValue(kind);
  syncSliderLabels();
  if (!opts.silent) scheduleCalc();
}

/** Set from discrete slider drag (snaps to scale ticks). */
function setFromSlider(kind) {
  if (kind === "batch") {
    const arr = $("batchLog").checked ? BATCH_LOG : BATCH_LINEAR;
    const i = Math.min(arr.length - 1, Math.max(0, Number($("batch").value)));
    setParam("batch", arr[i], { skipRange: true });
  } else if (kind === "users") {
    const arr = $("usersLog").checked ? USERS_LOG : USERS_LINEAR;
    const i = Math.min(arr.length - 1, Math.max(0, Number($("users").value)));
    setParam("users", arr[i], { skipRange: true });
  } else if (kind === "seq") {
    const i = Math.min(SEQ_STEPS.length - 1, Math.max(0, Number($("seq").value)));
    setParam("seq", SEQ_STEPS[i], { skipRange: true });
  } else if (kind === "numGpus") {
    setParam("numGpus", Number($("numGpus").value), { skipRange: true });
  }
}

function setSliderFromValue(kind, value) {
  setParam(kind, value, { silent: true });
}

function syncSliderLabels() {
  // Ticks only — values live in number inputs
  const bTicks = $("batchLog").checked ? BATCH_LOG : BATCH_LINEAR;
  const uTicks = $("usersLog").checked ? USERS_LOG : USERS_LINEAR;
  if ($("batchTicks"))
    $("batchTicks").innerHTML = bTicks.map((v) => `<span>${v}</span>`).join("");
  if ($("usersTicks"))
    $("usersTicks").innerHTML = uTicks.map((v) => `<span>${v}</span>`).join("");
  if ($("seqTicks"))
    $("seqTicks").innerHTML = ["", "512", "2K", "8K", "32K", "128K"]
      .map((t) => `<span>${t}</span>`)
      .join("");
}

function setMode(mode) {
  state.mode = mode;
  $("tabInference").classList.toggle("active", mode === "inference");
  $("tabFinetune").classList.toggle("active", mode === "finetuning");
  $("infQuantSection").classList.toggle("hidden", mode !== "inference");
  $("ftMethodSection").classList.toggle("hidden", mode !== "finetuning");
  $("usersField").classList.toggle("hidden", mode !== "inference");
  $("prefixRow")?.classList.toggle("hidden", mode !== "inference");
  $("parallelismWrap")?.classList.toggle("hidden", mode !== "inference");
  // Simulator is inference-only
  $("simPanel")?.classList.toggle("hidden", mode !== "inference");
  updateFtVisibility();
  resetSimulation({ keepMeta: true });
  scheduleCalc();
}

function setCluster(on) {
  state.cluster = on;
  $("tabSingle").classList.toggle("active", !on);
  $("tabCluster").classList.toggle("active", on);
  $("clusterOpts").classList.toggle("hidden", !on);
  if (on) {
    const n = Number($("numNodes").value) || 1;
    const g = Number($("gpusPerNode").value) || 1;
    setParam("numGpus", n * g);
  } else {
    scheduleCalc();
  }
}

function updateFtVisibility() {
  const method = $("ftMethod").value;
  $("loraRankWrap").classList.toggle("hidden", method === "full");
  $("ftQuantWrap").classList.toggle("hidden", method !== "full");
}

function updateCustomVram() {
  const key = $("gpu").value;
  const custom = key === "custom_discrete" || key === "custom_apple_silicon";
  $("customVramWrap").classList.toggle("hidden", !custom);
  $("customVramLabel").textContent =
    key === "custom_apple_silicon" ? "Unified memory (GB)" : "Custom VRAM (GB)";
  renderDeviceStats();
}

function fmtInt(n) {
  if (n == null || n === "" || n === 0) return null;
  return Number(n).toLocaleString();
}

function renderDeviceStats() {
  const box = $("deviceStats");
  if (!box) return;
  const g = state.gpus.find((x) => x.key === $("gpu").value);
  if (!g) {
    box.classList.remove("visible");
    box.innerHTML = "";
    return;
  }

  const items = [];
  const push = (k, v) => {
    if (v != null && v !== "" && v !== "—" && v !== 0) items.push([k, v]);
  };

  // Common
  push("VRAM", `${g.memory} GB`);
  push("Memory", g.mem_type);
  if (g.bandwidth_gbps) push("Bandwidth", `${fmtInt(g.bandwidth_gbps)} GB/s`);
  if (g.bus_bits) push("Bus width", `${g.bus_bits}-bit`);
  push("Architecture", g.architecture);
  push("Process", g.process);

  if (g.vendor === "nvidia") {
    push("Compute capability", g.compute_capability);
    if (g.cuda_cores) push("CUDA cores", fmtInt(g.cuda_cores));
    if (g.tensor_cores) push("Tensor cores", fmtInt(g.tensor_cores));
    if (g.fp16_tflops) push("FP16", `${g.fp16_tflops} TFLOPS`);
    if (g.tdp_w) push("TDP", `${g.tdp_w} W`);
  } else if (g.vendor === "amd") {
    if (g.compute_units) push("Compute units", fmtInt(g.compute_units));
    if (g.stream_processors) push("Stream processors", fmtInt(g.stream_processors));
    if (g.fp16_tflops) push("FP16", `${g.fp16_tflops} TFLOPS`);
    if (g.tdp_w) push("TDP", `${g.tdp_w} W`);
  } else if (g.vendor === "apple") {
    if (g.gpu_cores) push("GPU cores", fmtInt(g.gpu_cores));
    if (g.neural_engine) push("Neural Engine", `${g.neural_engine}-core`);
    push("Memory", "Unified");
    if (g.fp16_tflops) push("FP16 (est.)", `${g.fp16_tflops} TFLOPS`);
    if (g.tdp_w) push("Package power", `~${g.tdp_w} W`);
  } else {
    if (g.fp16_tflops) push("FP16", `${g.fp16_tflops} TFLOPS`);
    if (g.tdp_w) push("TDP", `${g.tdp_w} W`);
  }

  if (!items.length) {
    box.classList.remove("visible");
    box.innerHTML = "";
    return;
  }

  box.classList.add("visible");
  box.innerHTML =
    items
      .map(
        ([k, v]) =>
          `<div class="ds-item"><span class="ds-k">${escapeHtml(k)}</span>` +
          `<span class="ds-v">${escapeHtml(String(v))}</span></div>`
      )
      .join("") +
    `<div class="ds-full">${escapeHtml(g.label)} · ${escapeHtml(g.vendor || "")}${g.category ? " · " + escapeHtml(g.category) : ""}</div>`;
}

function totalGpus() {
  if (state.cluster) {
    return Math.max(1, (Number($("numNodes").value) || 1) * (Number($("gpusPerNode").value) || 1));
  }
  return Math.max(1, state.params.numGpus || 1);
}

function buildPayload() {
  const gpu = $("gpu").value;
  const base = {
    llm_key: state.modelKey,
    gpu_key: gpu,
    custom_vram:
      gpu === "custom_discrete" || gpu === "custom_apple_silicon"
        ? Number($("customVram").value)
        : null,
    num_gpus: totalGpus(),
    batch_size: sliderValue("batch"),
    seq_length: sliderValue("seq"),
    enable_offloading: $("offload").checked,
    offload_target: $("offload").checked ? $("offloadTarget").value : null,
    percentage_offload: $("offload").checked ? Number($("offloadPct").value) / 100 : null,
    offload_kv_cache: $("offload").checked && $("offloadKv").checked,
    interconnect_type: totalGpus() > 1 ? $("interconnect").value : null,
    calc_mode: state.mode,
  };

  if (state.mode === "inference") {
    return {
      ...base,
      quantization: $("quant").value,
      kv_cache_quantization: $("kvQuant").value,
      concurrent_users: sliderValue("users"),
      enable_prefix_caching: $("prefixCache").checked,
      shared_prefix_ratio: Number($("prefixRatio").value) || 0,
      enable_continuous_batching: $("contBatch").checked,
      inference_parallelism: $("parallelism").value,
    };
  }
  return {
    ...base,
    finetuning_method: $("ftMethod").value,
    fine_tuning_quantization: $("ftQuant").value,
    lora_rank: Number($("loraRank").value) || 16,
    gradient_accumulation_steps: Number($("gradAccum").value) || 1,
    num_samples: Number($("numSamples").value) || 10000,
    num_epochs: Number($("numEpochs").value) || 3,
    optimization_config: {
      flash_attention: $("optFlash").checked,
      gradient_checkpointing: $("optGradCkpt").checked,
      use_8bit_optimizer: $("opt8bit").checked,
    },
  };
}

function scheduleCalc() {
  clearTimeout(state.timer);
  state.timer = setTimeout(runCalc, 100);
}

async function runCalc() {
  try {
    const payload = buildPayload();
    const path =
      state.mode === "inference"
        ? "/api/v1/vram-calculation/inference"
        : "/api/v1/vram-calculation/finetuning";
    const r = await api(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.lastResult = r;
    renderResults(r);
    // Update sim metadata only — never auto-start the typing demo
    updateSimMeta(r);
    resetSimulation({ keepMeta: true });
  } catch (e) {
    $("statusPill").textContent = "Error";
    $("statusPill").className = "status-pill status-error";
    stopSimulation();
    $("simBox").textContent = String(e.message || e);
    $("simBox").classList.remove("sim-active");
  }
}

function fmt(n, digits = 1) {
  if (n == null || Number.isNaN(n)) return "N/A";
  const d = Math.max(0, digits);
  if (Math.abs(n) >= 100 && d <= 1) return Number(n).toFixed(0);
  return Number(n).toFixed(d);
}

function statusClass(st) {
  return `status-pill status-${st || "error"}`;
}

function renderResults(r) {
  const pctRaw = r.actual_vram_percentage ?? r.vram_percentage ?? 0;
  const pctShow = Math.min(pctRaw, 999);
  // Gauge: fill up to 100% of circle; overshoot stays full red
  const fill = Math.min(100, Math.max(0, pctRaw));
  const arc = $("gaugeArc");
  arc.style.strokeDasharray = String(CIRC);
  arc.style.strokeDashoffset = String(CIRC * (1 - fill / 100));
  const st = r.memory_status || "error";
  const colors = {
    okay: "#2f9e44",
    moderate: "#f59f00",
    high: "#f76707",
    very_high: "#e8590c",
    insufficient: "#e03131",
    error: "#868e96",
  };
  arc.style.stroke = colors[st] || colors.error;

  $("vramPct").textContent = `${pctShow.toFixed(1)}%`;
  // 2 decimals — 1 decimal hid context growth when weights dominate (e.g. 11.4 flat)
  $("vramUsed").textContent = `${fmt(r.vram_usage, 2)} GB`;
  $("vramTotal").textContent = `${fmt(r.total_gpu_memory_gb, 0)} GB`;
  $("statusPill").textContent = (st || "").replace("_", " ");
  $("statusPill").className = statusClass(st);
  // Clarify capacity: per-GPU × count (avoids "48 GB" confusion on dual cards)
  const nGpu = r.num_gpus || state.params.numGpus || 1;
  const perGpu =
    nGpu > 0 ? (r.total_gpu_memory_gb || 0) / nGpu : r.total_gpu_memory_gb;
  const note = $("vramCapacityNote");
  if (note) {
    const kv = r.memory_details?.["KV Cache"];
    const seq = r.seq_length ?? state.params.seq;
    const sw = r.sliding_window;
    let ctxBit = `ctx ${Number(seq).toLocaleString()}`;
    if (sw?.enabled && r._eff_seq != null) {
      ctxBit += ` (KV eff. ~${Math.round(r._eff_seq).toLocaleString()}`;
      if (sw.window) ctxBit += `, SWA ${sw.window}`;
      ctxBit += ")";
    }
    const kvBit = kv != null ? ` · KV ${fmt(kv, 3)} GB` : "";
    if (nGpu > 1) {
      note.textContent = `${fmt(perGpu, 0)} GB × ${nGpu} GPUs · ${ctxBit}${kvBit}`;
    } else {
      note.textContent = `1 × ${fmt(perGpu, 0)} GB · ${ctxBit}${kvBit}`;
    }
  }

  if (state.mode === "inference") {
    const users = sliderValue("users");
    const batch = sliderValue("batch");
    // Generation Speed = single-stream rate (ApX: ~59 on this config), never time-sliced
    $("statTps").textContent =
      r.estimated_latency_tps == null ? "N/A" : `~${fmt(r.estimated_latency_tps)} tok/s`;
    // Per-user speed when concurrent users > 1 (ApX shows alongside generation speed)
    const showPerUser = users > 1 && r.per_user_tps != null;
    $("perUserRow").classList.toggle("hidden", !showPerUser);
    if (showPerUser) {
      $("statPerUser").textContent = `~${fmt(r.per_user_tps)} tok/s`;
    }
    $("statTtft").textContent = r.tftt == null ? "N/A" : `${fmt(r.tftt, 0)} ms`;
    $("statThru").textContent =
      r.estimated_throughput_tps == null
        ? "N/A"
        : `~${fmt(r.estimated_throughput_tps)} tok/s`;
    if (users > 1 && r.memory_status !== "insufficient") {
      $("concurrencyNote").textContent =
        `Generation Speed is single-stream decode. ` +
        `Per-User Speed = Total Throughput ÷ ${users}` +
        (users > batch
          ? ` (${users} users share batch ${batch}).`
          : ".");
    } else {
      $("concurrencyNote").textContent = "";
    }
  } else {
    $("perUserRow").classList.add("hidden");
    $("concurrencyNote").textContent = "";
    $("statTps").textContent = `${fmt(r.training_tps)} tok/s train`;
    $("statTtft").textContent = `${fmt(r.total_training_time_hours)} h`;
    $("statThru").textContent = `${fmt(r.samples_per_second)} samp/s`;
  }
  $("statPower").textContent = `${fmt(r.estimated_power_draw, 0)} W`;
  if ($("statCost2"))
    $("statCost2").textContent = `$${fmt(r.estimated_cloud_cost_per_hour, 2)}/h`;
  $("statRam").textContent = `${fmt(r.estimated_system_ram_required)} GB`;
  $("statOff").textContent = `${fmt(r.offloaded_memory)} GB`;
  $("profileLine").textContent = `Profile: ${r.profile || "—"}`;

  $("resultModelName").textContent = r.model_name || state.modelKey;
  renderChips(r);
  const m = state.models.find((x) => x.slug === state.modelKey);
  const link = m?.link_official_page || m?.link_weights || "#";
  $("specLink").href = link;
  $("specLink").style.display = link && link !== "#" ? "inline-block" : "none";

  const bd = $("breakdown");
  bd.innerHTML = "";
  const colorsBar = ["#228be6", "#9c36b5", "#15aabf", "#f59f00", "#fa5252", "#82c91e", "#e64980"];
  (r.memory_breakdown || []).forEach((it, i) => {
    const row = document.createElement("div");
    row.className = "break-row";
    // 3 decimals for small KV slices so context growth is visible
    const gbDigits = Number(it.size_gb) < 1 ? 3 : 2;
    row.innerHTML = `
      <div class="break-label">${escapeHtml(it.label)}</div>
      <div class="break-size">${Number(it.size_gb).toFixed(gbDigits)} GB · ${Number(it.value).toFixed(1)}%</div>
      <div class="break-bar"><i style="width:${Math.min(100, it.value)}%;background:${colorsBar[i % colorsBar.length]}"></i></div>`;
    bd.appendChild(row);
  });

}

function renderChips(r) {
  const chips = $("archChips");
  chips.innerHTML = "";
  const items = [];
  if (r.quantization) items.push(["Weights", String(r.quantization).toUpperCase()]);
  if (r.kv_cache_quantization)
    items.push(["KV Cache", String(r.kv_cache_quantization).toUpperCase()]);
  if (r.attention_structure)
    items.push(["Attention Structure", String(r.attention_structure).toUpperCase()]);
  const sw = r.sliding_window;
  if (sw && sw.enabled) {
    items.push([
      "Sliding Window",
      `${sw.window} (${sw.layer_pct}% LAYERS)`,
    ]);
  }
  if (r.position_embedding)
    items.push(["Positional Embeddings", String(r.position_embedding).toUpperCase()]);
  if (r.finetuning_method)
    items.push(["Method", String(r.finetuning_method).toUpperCase()]);

  for (const [k, v] of items) {
    const span = document.createElement("span");
    span.className = "chip";
    span.innerHTML = `<em>${escapeHtml(k)}:</em>${escapeHtml(v)}`;
    chips.appendChild(span);
  }
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function gpuLabel() {
  const g = state.gpus.find((x) => x.key === $("gpu").value);
  return g ? g.label : $("gpu").value;
}

function updateSimMeta(r) {
  const name = r?.model_name || state.modelKey;
  const quant = (r?.quantization || $("quant").value || "fp16").toUpperCase();
  const kv = (r?.kv_cache_quantization || $("kvQuant").value || "fp16").toUpperCase();
  const attn = (r?.attention_structure || "—").toUpperCase();
  const gpu = gpuLabel();
  const seq = sliderValue("seq");
  const ttft = r?.tftt;

  $("simMeta").textContent =
    `${name} (${quant} Weights / ${kv} KV Cache / ${attn}) on ${gpu}`;
  $("simSeqMeta").textContent = `Input sequence length: ${seq.toLocaleString()} tokens`;

  if (ttft != null && r?.memory_status !== "insufficient" && state.mode === "inference") {
    $("simTtftLabel").textContent = `Simulate TTFT (~${fmt(ttft, 0)}ms)`;
    $("simTtft").disabled = false;
  } else {
    $("simTtftLabel").textContent = "Simulate TTFT";
    $("simTtft").disabled = state.mode !== "inference";
  }

  const canPlay =
    state.mode === "inference" &&
    r &&
    r.memory_status !== "insufficient" &&
    r.estimated_latency_tps != null;
  $("btnSimPlay").disabled = !canPlay;
}

function stopSimulation() {
  clearInterval(state.simTimer);
  clearTimeout(state.simTtftTimer);
  if (state.simRaf != null) {
    cancelAnimationFrame(state.simRaf);
    state.simRaf = null;
  }
  state.simTimer = null;
  state.simTtftTimer = null;
  state.simRunning = false;
  $("btnSimPlay").textContent = "▶";
}

function resetSimulation(opts = {}) {
  stopSimulation();
  const box = $("simBox");
  box.classList.remove("sim-active");
  box.textContent = SIM_IDLE;
  if (!opts.keepMeta && state.lastResult) {
    updateSimMeta(state.lastResult);
  }
  // Re-enable play if config allows
  if (state.lastResult) updateSimMeta(state.lastResult);
}

function playSimulation() {
  const r = state.lastResult;
  if (!r || state.mode !== "inference") return;
  if (r.memory_status === "insufficient") {
    $("simBox").textContent =
      `${r.model_name || state.modelKey} does not fit ` +
      `(${fmt(r.vram_usage)} GB needed of ${fmt(r.total_gpu_memory_gb)} GB).\n` +
      `Try lower quant, more GPUs, shorter context, or offloading.`;
    return;
  }
  if (r.estimated_latency_tps == null) return;

  // Toggle: if already running, treat play as stop then idle
  if (state.simRunning) {
    resetSimulation({ keepMeta: true });
    return;
  }

  stopSimulation();
  state.simRunning = true;
  $("btnSimPlay").textContent = "■";
  const box = $("simBox");
  box.classList.add("sim-active");

  // Use live generation speed from last calc — must vary with model/GPU
  const tps = Math.max(0.5, Number(r.estimated_latency_tps) || 20);
  const sample = SIM_SAMPLE;
  const doTtft = $("simTtft").checked && r.tftt != null && r.tftt > 0;
  const ttftMs = doTtft ? Math.min(Number(r.tftt) || 0, 10000) : 0;

  /**
   * Pace typing by estimated tok/s.
   * Demo maps 1 character ≈ 1 token so speed is visibly proportional to tps.
   * Uses rAF + accumulator so high tps emits multiple chars/frame (no 18ms clamp).
   */
  const typeText = () => {
    let i = 0;
    let last = performance.now();
    let acc = 0;
    // ms per character at target tps (e.g. 10 tps → 100ms, 59 tps → ~17ms, 200 tps → 5ms)
    const msPerChar = 1000 / tps;
    box.innerHTML =
      `<span class="ttft-wait">Generating @ ~${fmt(tps)} tok/s</span>\n` +
      '<span class="cursor"></span>';

    const step = (now) => {
      if (!state.simRunning) return;
      const dt = Math.min(100, now - last); // avoid huge jumps after tab sleep
      last = now;
      acc += dt;
      let advanced = false;
      while (acc >= msPerChar && i < sample.length) {
        acc -= msPerChar;
        i += 1;
        advanced = true;
      }
      if (advanced || i === 0) {
        const head =
          `<span class="ttft-wait">Generating @ ~${fmt(tps)} tok/s</span>\n`;
        box.innerHTML =
          head +
          escapeHtml(sample.slice(0, i)) +
          (i < sample.length ? '<span class="cursor"></span>' : "");
      }
      if (i >= sample.length) {
        state.simRaf = null;
        state.simRunning = false;
        $("btnSimPlay").textContent = "▶";
        box.innerHTML =
          `<span class="ttft-wait">Done @ ~${fmt(tps)} tok/s</span>\n` +
          escapeHtml(sample);
        return;
      }
      state.simRaf = requestAnimationFrame(step);
    };
    state.simRaf = requestAnimationFrame(step);
  };

  if (ttftMs > 0) {
    box.innerHTML = `<span class="ttft-wait">Prefilling… TTFT ~${fmt(ttftMs, 0)} ms</span>`;
    state.simTtftTimer = setTimeout(() => {
      state.simTtftTimer = null;
      if (state.simRunning) typeText();
    }, ttftMs);
  } else {
    typeText();
  }
}

function buildShareUrl() {
  const payload = buildPayload();
  const q = new URLSearchParams();
  // Scalar fields only — keep the link portable across hosts
  const keys = [
    "calc_mode", "llm_key", "gpu_key", "custom_vram", "num_gpus",
    "batch_size", "seq_length", "quantization", "kv_cache_quantization",
    "concurrent_users", "finetuning_method", "fine_tuning_quantization",
    "lora_rank", "gradient_accumulation_steps", "enable_offloading",
    "offload_target", "percentage_offload", "offload_kv_cache",
    "interconnect_type", "inference_parallelism",
    "enable_prefix_caching", "shared_prefix_ratio", "enable_continuous_batching",
    "num_samples", "num_epochs",
  ];
  for (const k of keys) {
    const v = payload[k];
    if (v == null || v === false || v === "") continue;
    q.set(k, String(v));
  }
  // Prefer current origin (works for LAN IP / domain / reverse-proxy HTTPS).
  // Fall back to path-only if origin is opaque (rare embedded contexts).
  const path = location.pathname && location.pathname !== "" ? location.pathname : "/";
  const qs = q.toString();
  try {
    if (location.origin && location.origin !== "null") {
      return `${location.origin}${path}?${qs}`;
    }
  } catch {
    /* ignore */
  }
  return `${path}?${qs}`;
}

/** Copy text — HTTPS clipboard API, then execCommand fallback for plain HTTP. */
async function copyTextToClipboard(text) {
  if (typeof navigator !== "undefined" && navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      /* fall through to execCommand */
    }
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    // Keep in-viewport with tiny opacity — opacity:0 / off-screen fails on some mobile browsers
    ta.style.cssText =
      "position:fixed;top:0;left:0;width:2em;height:2em;padding:0;border:0;outline:0;" +
      "box-shadow:none;background:transparent;opacity:0.01;z-index:-1;";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    ta.setSelectionRange(0, text.length);
    // iOS selection path
    if (/ipad|iphone|ipod/i.test(navigator.userAgent || "")) {
      const range = document.createRange();
      range.selectNodeContents(ta);
      const sel = window.getSelection();
      if (sel) {
        sel.removeAllRanges();
        sel.addRange(range);
      }
      ta.setSelectionRange(0, text.length);
    }
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return !!ok;
  } catch {
    return false;
  }
}

function showShareModal(url, { copied = false } = {}) {
  let overlay = document.getElementById("shareOverlay");
  if (!overlay) {
    overlay = document.createElement("div");
    overlay.id = "shareOverlay";
    overlay.className = "share-overlay";
    overlay.innerHTML = `
      <div class="share-modal" role="dialog" aria-modal="true" aria-label="Share config">
        <h3>Share this config</h3>
        <p class="hint" id="shareHint">Copy the link below and send it to someone.</p>
        <textarea id="shareUrlBox" class="share-url" readonly rows="4"></textarea>
        <div class="share-actions">
          <button type="button" class="share-btn" id="shareCopyBtn">Copy link</button>
          <button type="button" class="share-btn share-btn-ghost" id="shareCloseBtn">Close</button>
        </div>
      </div>`;
    document.body.appendChild(overlay);
    overlay.addEventListener("click", (e) => {
      if (e.target === overlay) overlay.classList.remove("open");
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && overlay.classList.contains("open")) {
        overlay.classList.remove("open");
      }
    });
    document.getElementById("shareCloseBtn").onclick = () =>
      overlay.classList.remove("open");
  }
  const box = document.getElementById("shareUrlBox");
  const hint = document.getElementById("shareHint");
  box.value = url;
  if (hint) {
    hint.textContent = copied
      ? "Link copied to clipboard. You can also copy it from the box below."
      : "Clipboard may be blocked on HTTP — select the link and copy (Ctrl/Cmd+C).";
  }
  overlay.classList.add("open");
  document.getElementById("shareCopyBtn").onclick = async () => {
    const ok = await copyTextToClipboard(box.value || url);
    toast(ok ? "Config link copied" : "Select the link and copy manually (Ctrl/Cmd+C)");
    box.focus();
    box.select();
  };
  // Auto-select for easy manual copy (critical on non-HTTPS servers)
  setTimeout(() => {
    box.focus();
    box.select();
  }, 50);
}

async function shareConfig() {
  let url;
  try {
    url = buildShareUrl();
  } catch (e) {
    toast("Could not build share link: " + (e && e.message ? e.message : e));
    return;
  }

  // Put config in the address bar so refresh keeps it
  try {
    const path = location.pathname || "/";
    const u = new URL(url, location.href);
    history.replaceState(null, "", u.pathname + u.search);
  } catch {
    try {
      history.replaceState(null, "", url);
    } catch {
      /* ignore */
    }
  }

  // Mobile / PWA: system share sheet (works without clipboard on many devices)
  if (typeof navigator !== "undefined" && typeof navigator.share === "function") {
    try {
      await navigator.share({
        title: "LLM VRAM config",
        text: "Open this VRAM calculator config",
        url,
      });
      toast("Shared");
      return;
    } catch (e) {
      // AbortError = user cancelled — don't fall through to modal spam
      if (e && (e.name === "AbortError" || e.name === "NotAllowedError")) return;
    }
  }

  // Always open the dialog so share works on plain HTTP servers
  // (Clipboard API requires a secure context: HTTPS or localhost).
  const ok = await copyTextToClipboard(url);
  showShareModal(url, { copied: ok });
  toast(ok ? "Config link copied" : "Copy the link from the dialog");
}

function saveSetup() {
  const data = {
    gpu: $("gpu").value,
    customVram: $("customVram").value,
    numGpus: state.params.numGpus,
    batch: state.params.batch,
    seq: state.params.seq,
    users: state.params.users,
    cluster: state.cluster,
    numNodes: $("numNodes").value,
    gpusPerNode: $("gpusPerNode").value,
    interconnect: $("interconnect").value,
  };
  localStorage.setItem("vram_calculator_setup", JSON.stringify(data));
  toast("Hardware setup saved");
}

function loadSetup() {
  try {
    const raw = localStorage.getItem("vram_calculator_setup");
    if (!raw) return;
    const d = JSON.parse(raw);
    if (d.gpu && [...$("gpu").options].some((o) => o.value === d.gpu)) $("gpu").value = d.gpu;
    if (d.customVram) $("customVram").value = d.customVram;
    if (d.numGpus) setParam("numGpus", d.numGpus, { silent: true });
    if (d.batch) setParam("batch", d.batch, { silent: true });
    if (d.seq) setParam("seq", d.seq, { silent: true });
    if (d.users) setParam("users", d.users, { silent: true });
    if (d.interconnect) $("interconnect").value = d.interconnect;
    if (d.numNodes) $("numNodes").value = d.numNodes;
    if (d.gpusPerNode) $("gpusPerNode").value = d.gpusPerNode;
    if (d.cluster) setCluster(true);
    updateCustomVram();
    syncSliderLabels();
  } catch {
    /* ignore */
  }
}

function hasShareQuery() {
  const q = new URLSearchParams(location.search);
  // Any recognized share key means this is a shared config link
  const keys = [
    "llm_key", "gpu_key", "calc_mode", "batch_size", "seq_length",
    "quantization", "num_gpus", "concurrent_users", "finetuning_method",
  ];
  return keys.some((k) => q.has(k));
}

function applyQueryParams() {
  const q = new URLSearchParams(location.search);
  if (![...q.keys()].length) return false;

  if (q.get("calc_mode") === "finetuning") {
    // set mode UI without scheduling yet
    state.mode = "finetuning";
    $("tabInference")?.classList.remove("active");
    $("tabFinetune")?.classList.add("active");
    $("infQuantSection")?.classList.add("hidden");
    $("ftMethodSection")?.classList.remove("hidden");
    $("usersField")?.classList.add("hidden");
    $("simPanel")?.classList.add("hidden");
  } else if (q.get("calc_mode") === "inference") {
    state.mode = "inference";
    $("tabInference")?.classList.add("active");
    $("tabFinetune")?.classList.remove("active");
    $("infQuantSection")?.classList.remove("hidden");
    $("ftMethodSection")?.classList.add("hidden");
    $("usersField")?.classList.remove("hidden");
    $("simPanel")?.classList.remove("hidden");
  }

  const llm = q.get("llm_key");
  if (llm) {
    const match = state.models.find((m) => m.slug === llm || m.key === llm);
    if (match) {
      state.modelKey = match.slug || match.key;
      if ($("modelSelect")) $("modelSelect").value = state.modelKey;
    }
  }
  const gpuKey = q.get("gpu_key");
  if (gpuKey && $("gpu") && [...$("gpu").options].some((o) => o.value === gpuKey)) {
    $("gpu").value = gpuKey;
  }
  if (q.get("custom_vram") && $("customVram")) $("customVram").value = q.get("custom_vram");
  if (q.get("quantization") && $("quant")) {
    const qq = q.get("quantization");
    if ([...$("quant").options].some((o) => o.value === qq)) $("quant").value = qq;
  }
  if (q.get("kv_cache_quantization") && $("kvQuant")) {
    const kq = q.get("kv_cache_quantization");
    if ([...$("kvQuant").options].some((o) => o.value === kq)) $("kvQuant").value = kq;
  }
  if (q.get("batch_size")) setParam("batch", Number(q.get("batch_size")), { silent: true });
  if (q.get("seq_length")) setParam("seq", Number(q.get("seq_length")), { silent: true });
  if (q.get("concurrent_users")) setParam("users", Number(q.get("concurrent_users")), { silent: true });
  if (q.get("num_gpus")) {
    const n = Number(q.get("num_gpus"));
    setParam("numGpus", n, { silent: true });
    // Multi-GPU share links: reveal interconnect / parallelism
    if (n > 1 && $("clusterOpts")) {
      // keep single-rig UI but show interconnect when useful
    }
  }

  if (q.get("finetuning_method") && $("ftMethod"))
    $("ftMethod").value = q.get("finetuning_method");
  if (q.get("fine_tuning_quantization") && $("ftQuant"))
    $("ftQuant").value = q.get("fine_tuning_quantization");
  if (q.get("lora_rank") && $("loraRank")) $("loraRank").value = q.get("lora_rank");
  if (q.get("gradient_accumulation_steps") && $("gradAccum"))
    $("gradAccum").value = q.get("gradient_accumulation_steps");
  if (q.get("num_samples") && $("numSamples")) $("numSamples").value = q.get("num_samples");
  if (q.get("num_epochs") && $("numEpochs")) $("numEpochs").value = q.get("num_epochs");

  if (q.get("enable_offloading") === "true" && $("offload")) {
    $("offload").checked = true;
    $("offloadOpts")?.classList.remove("hidden");
  }
  if (q.get("offload_target") && $("offloadTarget"))
    $("offloadTarget").value = q.get("offload_target");
  if (q.get("percentage_offload") && $("offloadPct")) {
    const p = Number(q.get("percentage_offload"));
    if (Number.isFinite(p)) {
      $("offloadPct").value = String(p <= 1 ? Math.round(p * 100) : Math.round(p));
    }
  }
  if (q.get("offload_kv_cache") === "true" && $("offloadKv"))
    $("offloadKv").checked = true;
  if (q.get("interconnect_type") && $("interconnect"))
    $("interconnect").value = q.get("interconnect_type");
  if (q.get("inference_parallelism") && $("parallelism"))
    $("parallelism").value = q.get("inference_parallelism");

  if (q.get("enable_prefix_caching") === "true" && $("prefixCache")) {
    $("prefixCache").checked = true;
    $("advDetails")?.setAttribute("open", "");
  }
  if (q.get("shared_prefix_ratio") && $("prefixRatio"))
    $("prefixRatio").value = q.get("shared_prefix_ratio");
  if (q.get("enable_continuous_batching") === "true" && $("contBatch")) {
    $("contBatch").checked = true;
    $("advDetails")?.setAttribute("open", "");
  }

  updateCustomVram();
  updateFtVisibility();
  return true;
}

function wireEvents() {
  $("tabInference").onclick = () => setMode("inference");
  $("tabFinetune").onclick = () => setMode("finetuning");
  $("tabSingle").onclick = () => setCluster(false);
  $("tabCluster").onclick = () => setCluster(true);

  $("modelSelect").onchange = () => {
    state.modelKey = $("modelSelect").value;
    scheduleCalc();
  };
  $("gpu").onchange = () => {
    updateCustomVram(); // also refreshes device stats
    scheduleCalc();
  };
  $("ftMethod").onchange = () => {
    updateFtVisibility();
    scheduleCalc();
  };
  $("batchLog").onchange = () => {
    // Keep typed value; only retick scale
    syncRangeToValue("batch");
    syncSliderLabels();
    scheduleCalc();
  };
  $("usersLog").onchange = () => {
    syncRangeToValue("users");
    syncSliderLabels();
    scheduleCalc();
  };
  $("offload").onchange = () => {
    $("offloadOpts").classList.toggle("hidden", !$("offload").checked);
    scheduleCalc();
  };

  // Type-any-value number fields — update on input (debounced) so seq/batch
  // changes recalculate immediately, not only on blur.
  const numDebounce = {};
  const bindNum = (id, kind) => {
    const el = $(id);
    if (!el) return;
    const apply = () => {
      const raw = el.value;
      if (raw === "" || raw === "-" ) return; // still typing
      setParam(kind, raw);
    };
    el.addEventListener("input", () => {
      clearTimeout(numDebounce[kind]);
      numDebounce[kind] = setTimeout(apply, 200);
    });
    el.addEventListener("change", apply);
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        clearTimeout(numDebounce[kind]);
        apply();
        el.blur();
      }
    });
  };
  bindNum("batchNum", "batch");
  bindNum("seqNum", "seq");
  bindNum("usersNum", "users");
  bindNum("numGpusNum", "numGpus");

  // Sliders set discrete scale values (live while dragging)
  $("batch").addEventListener("input", () => setFromSlider("batch"));
  $("seq").addEventListener("input", () => setFromSlider("seq"));
  $("users").addEventListener("input", () => setFromSlider("users"));
  $("numGpus").addEventListener("input", () => setFromSlider("numGpus"));

  if ($("btnShare")) $("btnShare").onclick = (e) => {
    e.preventDefault();
    shareConfig();
  };
  if ($("btnSaveSetup")) $("btnSaveSetup").onclick = saveSetup;
  $("btnExport").onclick = () => {
    if (!state.lastResult) return;
    const blob = new Blob([JSON.stringify(state.lastResult, null, 2)], {
      type: "application/json",
    });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `vram-${state.modelKey}.json`;
    a.click();
  };

  $("btnSimPlay").onclick = () => playSimulation();
  $("btnSimReset").onclick = () => resetSimulation({ keepMeta: true });

  document.querySelectorAll(".rtab").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll(".rtab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const tab = btn.dataset.tab;
      $("tabPerf").classList.toggle("hidden", tab !== "perf");
      $("tabEnergy").classList.toggle("hidden", tab !== "energy");
    };
  });

  const ids = [
    "quant", "kvQuant", "customVram",
    "interconnect", "parallelism", "offloadTarget", "offloadPct", "offloadKv",
    "prefixCache", "prefixRatio", "contBatch", "ftQuant", "loraRank", "gradAccum",
    "numSamples", "numEpochs", "optFlash", "optGradCkpt", "opt8bit",
    "numNodes", "gpusPerNode",
  ];
  for (const id of ids) {
    const el = $(id);
    if (!el) continue;
    el.addEventListener("change", () => {
      if ((id === "numNodes" || id === "gpusPerNode") && state.cluster) {
        setParam("numGpus", totalGpus());
        return;
      }
      scheduleCalc();
    });
    el.addEventListener("input", () => {
      if (id === "numNodes" || id === "gpusPerNode") return;
      scheduleCalc();
    });
  }
}

async function init() {
  fillSelect($("quant"), WEIGHT_QUANTS, (x) => x, (x) => x.toUpperCase(), "fp16");
  fillSelect($("kvQuant"), KV_QUANTS, (x) => x.v, (x) => x.l, "fp16");

  // Configure range max from arrays
  $("batch").max = BATCH_LINEAR.length - 1;
  $("users").max = USERS_LINEAR.length - 1;
  $("seq").max = SEQ_STEPS.length - 1;
  // Seed free-form params + sync number inputs / ranges
  setParam("batch", 1, { silent: true });
  setParam("seq", 1024, { silent: true });
  setParam("users", 1, { silent: true });
  setParam("numGpus", 1, { silent: true });
  syncSliderLabels();
  wireEvents();

  const [models, gpus] = await Promise.all([api("/api/models"), api("/api/gpus")]);
  state.models = models;
  state.gpus = gpus;
  renderGpuSelect();
  renderModelSelect();
  // Shared links win over local saved setup (don't let localStorage clobber the URL)
  if (!hasShareQuery()) {
    loadSetup();
  }
  applyQueryParams();
  updateCustomVram();
  renderDeviceStats();
  updateFtVisibility();
  syncSliderLabels();
  resetSimulation();
  await runCalc();
}

init().catch((e) => {
  stopSimulation();
  if ($("simBox")) $("simBox").textContent = "Failed to load: " + e.message;
});
