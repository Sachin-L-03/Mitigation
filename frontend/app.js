/**
 * Paraphrase Sensitivity Mitigation — Minimalist Gemini-Style Chat Frontend
 * Flow:
 *   1. Question Input -> Generate 3 Variants (3 cards)
 *   2. Run Baseline -> Complete answers + Sensitive Layer divergence line graph
 *   3. Run Both · Mitigation -> Consistency gain + Side-by-side Original vs Mitigated +
 *      Answer divergence line graph (Baseline vs Mitigation) + Separate Visualizations button
 */

document.addEventListener("DOMContentLoaded", () => {
  // --------------------------------------------------------------------------
  // State
  // --------------------------------------------------------------------------
  const state = {
    sessionId: `session_${Date.now()}`,
    originalPrompt: "",
    currentParaphrases: [],
    lastExecutedPromptsKey: null,
    baselineResults: null,
    mitigationResults: null,
    layerAnalysis: null,
    metrics: null,
    visualizationsOpen: false,
    isExecuting: false,
  };

  const PRESETS = {
    mod_arith: {
      prompt: "What is the remainder when 7^25 is divided by 13?",
      ref: "7",
      cond: "E4_combined",
    },
    signed_math: {
      prompt: "What is (-3)^3 - (-2)^2?",
      ref: "-31",
      cond: "E4_combined",
    },
    date_duration: {
      prompt: "How many years elapsed between 1776 and 1789?",
      ref: "13",
      cond: "E4_combined",
    },
    capital_city: {
      prompt: "What is the capital city of Australia?",
      ref: "Canberra",
      cond: "E4_combined",
    },
    percentage: {
      prompt: "What is 15% of 240?",
      ref: "36",
      cond: "E4_combined",
    },
    periodic_table: {
      prompt: "What periodic table group is Fluorine in?",
      ref: "Group 17",
      cond: "E4_combined",
    },
    ambiguous_query: {
      prompt: "What is the speed of sound and light?",
      ref: "",
      cond: "E5_conservative",
    },
  };

  // --------------------------------------------------------------------------
  // DOM Elements
  // --------------------------------------------------------------------------
  const heroGreeting = document.getElementById("heroGreeting");
  const promptInput = document.getElementById("promptInput");
  const referenceAnswerInput = document.getElementById("referenceAnswerInput");
  const mitigationCondition = document.getElementById("mitigationCondition");
  const btnGenerateParaphrases = document.getElementById("btnGenerateParaphrases");

  const chatThread = document.getElementById("chatThread");
  const userQuestionEcho = document.getElementById("userQuestionEcho");
  const variantsSection = document.getElementById("variantsSection");
  const variantsGrid = document.getElementById("variantsGrid");
  const generatorSourceBadge = document.getElementById("generatorSourceBadge");
  const generatorLatencyText = document.getElementById("generatorLatencyText");

  const btnRunBaseline = document.getElementById("btnRunBaseline");
  const btnRunBoth = document.getElementById("btnRunBoth");
  const btnRunMitigationAfterBaseline = document.getElementById("btnRunMitigationAfterBaseline");
  const btnResetSession = document.getElementById("btnResetSession");

  const progressBarContainer = document.getElementById("progressBarContainer");
  const progressFill = document.getElementById("progressFill");
  const progressText = document.getElementById("progressText");

  const baselineSection = document.getElementById("baselineSection");
  const baselineAnswersGrid = document.getElementById("baselineAnswersGrid");

  const mitigationSection = document.getElementById("mitigationSection");
  const comparisonList = document.getElementById("comparisonList");

  const btnToggleVisualizations = document.getElementById("btnToggleVisualizations");
  const btnToggleVizLabel = document.getElementById("btnToggleVizLabel");
  const visualizationsSection = document.getElementById("visualizationsSection");

  const btnExportJson = document.getElementById("btnExportJson");
  const btnExportCsv = document.getElementById("btnExportCsv");

  const systemStatusDot = document.getElementById("systemStatusDot");
  const systemStatusText = document.getElementById("systemStatusText");
  const modelNameDisplay = document.getElementById("modelNameDisplay");
  const vramDisplay = document.getElementById("vramDisplay");

  const aboutModal = document.getElementById("aboutModal");
  const btnOpenAbout = document.getElementById("btnOpenAbout");
  const btnCloseModal = document.getElementById("btnCloseModal");
  const btnCloseModalBtn = document.getElementById("btnCloseModalBtn");

  // --------------------------------------------------------------------------
  // Initialization & Events
  // --------------------------------------------------------------------------
  checkSystemHealth();

  document.getElementById("presetChips").addEventListener("click", (e) => {
    if (e.target.classList.contains("preset-pill")) {
      const key = e.target.getAttribute("data-preset");
      const preset = PRESETS[key];
      if (!preset) return;
      promptInput.value = preset.prompt;
      referenceAnswerInput.value = preset.ref;
      mitigationCondition.value = preset.cond;
      document.querySelectorAll(".preset-pill").forEach((c) => c.classList.remove("active"));
      e.target.classList.add("active");
      generateParaphrases();
    }
  });

  promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      generateParaphrases();
    }
  });

  btnGenerateParaphrases.addEventListener("click", generateParaphrases);
  btnRunBaseline.addEventListener("click", () => executeBaseline());
  btnRunBoth.addEventListener("click", () => executeBothMitigation());
  if (btnRunMitigationAfterBaseline) {
    btnRunMitigationAfterBaseline.addEventListener("click", () => executeBothMitigation());
  }
  btnResetSession.addEventListener("click", resetSession);

  btnToggleVisualizations.addEventListener("click", () => {
    state.visualizationsOpen = !state.visualizationsOpen;
    visualizationsSection.style.display = state.visualizationsOpen ? "flex" : "none";
    btnToggleVizLabel.textContent = state.visualizationsOpen
      ? "Hide Visualizations"
      : "Show Visualizations";
    if (state.visualizationsOpen) {
      renderDetailedVisualizations();
      visualizationsSection.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  });

  btnExportJson.addEventListener("click", () => exportSession("json"));
  btnExportCsv.addEventListener("click", () => exportSession("csv"));

  btnOpenAbout.addEventListener("click", () => (aboutModal.style.display = "flex"));
  btnCloseModal.addEventListener("click", () => (aboutModal.style.display = "none"));
  btnCloseModalBtn.addEventListener("click", () => (aboutModal.style.display = "none"));

  // --------------------------------------------------------------------------
  // Health Check
  // --------------------------------------------------------------------------
  async function checkSystemHealth() {
    try {
      const resp = await fetch("/api/health");
      const data = await resp.json();
      if (data.status === "ok" && data.model) {
        const m = data.model;
        modelNameDisplay.textContent = m.model_name.replace("Qwen/", "").replace("-Instruct", "");
        vramDisplay.textContent = `${m.vram_allocated_gb} / ${m.vram_total_gb} GB`;

        if (m.mock_mode) {
          systemStatusDot.className = "status-dot";
          systemStatusText.textContent = "Mock Mode";
        } else if (m.is_loaded) {
          systemStatusDot.className = "status-dot online";
          systemStatusText.textContent = "GPU Ready";
        } else {
          systemStatusDot.className = "status-dot online";
          systemStatusText.textContent = "Ready";
        }
      }
    } catch {
      systemStatusDot.className = "status-dot error";
      systemStatusText.textContent = "Offline";
    }
  }

  // --------------------------------------------------------------------------
  // Step 1: Generate 3 Variants via Qwen
  // --------------------------------------------------------------------------
  async function generateParaphrases() {
    const promptText = promptInput.value.trim();
    if (!promptText) {
      promptInput.focus();
      return;
    }

    btnGenerateParaphrases.disabled = true;
    btnGenerateParaphrases.innerHTML = `<span class="spinner"></span> Generating...`;

    try {
      const resp = await fetch("/api/paraphrase/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: promptText, count: 4, use_qwen: true }),
      });

      if (!resp.ok) {
        const err = await resp.json();
        throw new Error(err.error || "Failed to generate variants");
      }

      const data = await resp.json();
      state.originalPrompt = promptText;
      state.currentParaphrases = data.paraphrases || [];
      state.baselineResults = null;
      state.mitigationResults = null;
      state.layerAnalysis = null;
      state.metrics = null;
      state.lastExecutedPromptsKey = null;
      state.visualizationsOpen = false;

      baselineSection.style.display = "none";
      mitigationSection.style.display = "none";
      visualizationsSection.style.display = "none";
      btnToggleVizLabel.textContent = "Show Visualizations";

      renderVariantCards(data);
      checkSystemHealth();
    } catch (err) {
      alert(`Error generating variants: ${err.message}`);
    } finally {
      btnGenerateParaphrases.disabled = false;
      btnGenerateParaphrases.innerHTML = `
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3l2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5L12 3z"/></svg>
        Generate Variants
      `;
    }
  }

  function renderVariantCards(meta) {
    heroGreeting.style.display = "none";
    chatThread.style.display = "flex";
    btnResetSession.style.display = "inline-block";

    userQuestionEcho.textContent = state.originalPrompt;

    const isQwen = meta.generation_source === "qwen2.5-7b-instruct";
    generatorSourceBadge.textContent = isQwen ? "Qwen2.5-7B-Instruct" : "Template Fallback (Mock)";
    generatorLatencyText.textContent = meta.generation_latency_ms
      ? `${meta.generation_latency_ms.toFixed(0)} ms`
      : "";

    variantsGrid.innerHTML = "";
    const variantItems = state.currentParaphrases.slice(1, 4);

    variantItems.forEach((v, idx) => {
      const card = document.createElement("div");
      card.className = "variant-card";
      const valCls = v.is_valid ? "valid" : "warning";
      const valLabel = v.is_valid ? "✓ Valid" : "⚠ Check";

      card.innerHTML = `
        <div class="variant-card-head">
          <span class="variant-label">Variant ${idx + 1} · ${escapeHtml(v.axis.split(" ")[0])}</span>
          <span class="val-dot ${valCls}" title="${escapeHtml(v.validation_notes)}">${valLabel}</span>
        </div>
        <textarea class="variant-edit-input" data-variant-index="${idx + 1}">${escapeHtml(v.text)}</textarea>
      `;
      variantsGrid.appendChild(card);
    });

    variantsSection.style.display = "flex";
    variantsSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function getApprovedPrompts() {
    const prompts = [state.originalPrompt];
    document.querySelectorAll(".variant-edit-input").forEach((el) => {
      const val = el.value.trim();
      if (val) prompts.push(val);
    });
    return prompts;
  }

  // --------------------------------------------------------------------------
  // Step 2A: Run Baseline -> Complete Answers + Layer Divergence Line Graph
  // --------------------------------------------------------------------------
  async function executeBaseline() {
    const prompts = getApprovedPrompts();
    if (prompts.length < 2) {
      alert("Please generate variants first.");
      return false;
    }

    const promptsKey = JSON.stringify(prompts);
    state.isExecuting = true;
    setButtonsDisabled(true);
    progressBarContainer.style.display = "flex";
    progressFill.style.width = "45%";
    progressText.textContent = "Running Baseline Model (Qwen2.5-7B) & profiling layer divergence...";

    const refAns = referenceAnswerInput.value.trim() || null;

    try {
      const resp = await fetch("/api/inference/baseline", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: state.sessionId,
          prompts: prompts,
          reference_answer: refAns,
        }),
      });

      if (!resp.ok) {
        const err = await resp.json();
        throw new Error(err.error || "Baseline execution failed");
      }

      const data = await resp.json();
      state.baselineResults = data;
      state.layerAnalysis = data.layer_analysis || null;
      state.lastExecutedPromptsKey = promptsKey;

      progressFill.style.width = "100%";
      progressText.textContent = "Baseline complete.";
      renderBaselineSection();
      checkSystemHealth();
      return true;
    } catch (err) {
      alert(`Baseline Error: ${err.message}`);
      return false;
    } finally {
      state.isExecuting = false;
      setButtonsDisabled(false);
      setTimeout(() => {
        progressBarContainer.style.display = "none";
        progressFill.style.width = "0%";
      }, 700);
    }
  }

  function renderBaselineSection() {
    if (!state.baselineResults) return;
    baselineSection.style.display = "flex";

    document.getElementById("baselineMetaTag").textContent = state.baselineResults.mock_mode
      ? "Mock Baseline"
      : `${state.baselineResults.model_name.replace("Qwen/", "")} · ${state.baselineResults.total_latency_ms} ms`;

    baselineAnswersGrid.innerHTML = "";
    (state.baselineResults.results || []).forEach((r, idx) => {
      const card = document.createElement("div");
      card.className = "answer-card";
      const label = idx === 0 ? "Original Question" : `Variant ${idx}`;
      const corrHtml = renderCorrectnessBadge(r.is_correct);

      card.innerHTML = `
        <div class="answer-card-head">
          <span class="answer-card-tag">${label}</span>
          ${corrHtml}
        </div>
        <div class="answer-prompt-preview">${escapeHtml(r.prompt_text)}</div>
        <div class="answer-body">${escapeHtml(r.answer || "(Empty output)")}</div>
        <div class="answer-foot">
          <span>Greedy decoding</span>
          <span>${Number(r.latency_ms || 0).toFixed(1)} ms</span>
        </div>
      `;
      baselineAnswersGrid.appendChild(card);
    });

    if (state.layerAnalysis) {
      renderBaselineLayerLineGraph(state.layerAnalysis);
    }

    baselineSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function renderBaselineLayerLineGraph(la) {
    const excl = la.excluded_first_layer != null ? `L${la.excluded_first_layer}` : "L0";
    document.getElementById("baselineSensitivePill").textContent =
      `Sensitive Layer (excl. ${excl}): L${la.sensitive_layer}`;
    document.getElementById("baselineEditPill").textContent =
      `Selected Target Layer: L${la.sensitive_layer}`;

    const host = document.getElementById("chartBaselineLayerLine");
    const layers = la.layers || [];
    const promptLabels =
      la.prompt_labels || ["Original", "Variant 1", "Variant 2", "Variant 3"];
    if (!layers.length) {
      host.innerHTML = "";
      return;
    }

    const W = 820;
    const H = 260;
    const padL = 56;
    const padR = 26;
    const padT = 36;
    const padB = 42;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const getPromptSeries = (l) =>
      l.per_prompt_divergence && l.per_prompt_divergence.length
        ? l.per_prompt_divergence
        : [0, ...(l.per_variant_divergence || [])];

    const allVals = layers.flatMap((l) => [l.live_divergence, ...getPromptSeries(l)]);
    const maxVal = Math.max(...allVals, 0.05) * 1.15;

    const xAt = (idx) =>
      layers.length === 1 ? padL + plotW / 2 : padL + (idx / (layers.length - 1)) * plotW;
    const yAt = (val) => padT + plotH - (val / maxVal) * plotH;

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="4 prompts divergence across layers line graph">`;

    // Y grid
    for (let g = 0; g <= 4; g++) {
      const v = (maxVal * g) / 4;
      const y = yAt(v);
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(255,255,255,0.07)" stroke-width="1"/>`;
      svg += `<text x="${padL - 8}" y="${y + 3}" text-anchor="end" fill="#70757a" font-size="10" font-family="JetBrains Mono, monospace">${v.toFixed(3)}</text>`;
    }

    // Highlight Sensitive Peak vertical band
    const peakIdx = layers.findIndex((l) => l.is_live_sensitive_peak);
    if (peakIdx >= 0) {
      const px = xAt(peakIdx);
      svg += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${padT + plotH}" stroke="#fdd663" stroke-dasharray="5 4" stroke-width="1.5" opacity="0.8"/>`;
      svg += `<rect x="${px - 54}" y="4" width="108" height="18" rx="9" fill="rgba(253, 214, 99, 0.16)" stroke="rgba(253, 214, 99, 0.5)"/>`;
      svg += `<text x="${px}" y="16" text-anchor="middle" fill="#fdd663" font-size="9.5" font-weight="700" font-family="JetBrains Mono, monospace">SENSITIVE: L${layers[peakIdx].layer}</text>`;
    }

    // All 4 prompt lines (Original + Variant 1 + Variant 2 + Variant 3)
    const colors = ["#81c995", "#8ab4f8", "#c58af9", "#f28b82"];
    promptLabels.forEach((lbl, pIdx) => {
      const pts = layers.map((l, i) => {
        const series = getPromptSeries(l);
        const val = series[pIdx] ?? l.live_divergence;
        return `${xAt(i)},${yAt(val)}`;
      });
      svg += `<polyline fill="none" stroke="${colors[pIdx % colors.length]}" stroke-width="2" opacity="0.85" points="${pts.join(" ")}"/>`;
      layers.forEach((l, i) => {
        const series = getPromptSeries(l);
        const val = series[pIdx] ?? l.live_divergence;
        svg += `<circle cx="${xAt(i)}" cy="${yAt(val)}" r="3.5" fill="${colors[pIdx % colors.length]}"/>`;
      });
    });

    // Mean divergence dashed curve
    const meanPts = layers.map((l, i) => `${xAt(i)},${yAt(l.live_divergence)}`);
    svg += `<polyline fill="none" stroke="#fdd663" stroke-width="2.4" stroke-dasharray="6 3" points="${meanPts.join(" ")}"/>`;
    const dense = layers.length > 12;
    const peakLayerNum = peakIdx >= 0 ? layers[peakIdx].layer : -1;
    layers.forEach((l, i) => {
      const cx = xAt(i);
      const cy = yAt(l.live_divergence);
      svg += `<circle cx="${cx}" cy="${cy}" r="${l.is_live_sensitive_peak ? 5.5 : dense ? 2.6 : 4}" fill="${l.is_excluded_first ? "#70757a" : "#fdd663"}" stroke="#131314" stroke-width="1.2"><title>Layer ${l.layer}: mean div ${Number(l.live_divergence).toFixed(5)}</title></circle>`;
      const showTick =
        !dense ||
        l.layer === 0 ||
        l.layer === layers[layers.length - 1].layer ||
        l.is_selected_to_edit ||
        (l.layer % 4 === 0 && Math.abs(l.layer - peakLayerNum) > 1);
      if (showTick) {
        const xLabelColor = l.is_selected_to_edit ? "#c58af9" : l.is_excluded_first ? "#70757a" : "#e3e3e3";
        const xLabelSuffix = l.is_selected_to_edit ? "*" : l.is_excluded_first ? "(excl)" : "";
        svg += `<text x="${cx}" y="${H - 14}" text-anchor="middle" fill="${xLabelColor}" font-size="${dense ? 9.5 : 11}" font-weight="700" font-family="JetBrains Mono, monospace">L${l.layer}${xLabelSuffix}</text>`;
      }
    });

    // Legend
    let lx = padL;
    promptLabels.forEach((lbl, idx) => {
      svg += `<line x1="${lx}" y1="${padT - 12}" x2="${lx + 14}" y2="${padT - 12}" stroke="${colors[idx % colors.length]}" stroke-width="2.2"/>`;
      svg += `<text x="${lx + 18}" y="${padT - 8}" fill="#9aa0a6" font-size="10">${escapeHtml(lbl)}</text>`;
      lx += 82;
    });
    svg += `<line x1="${lx}" y1="${padT - 12}" x2="${lx + 14}" y2="${padT - 12}" stroke="#fdd663" stroke-width="2.4" stroke-dasharray="5 3"/>`;
    svg += `<text x="${lx + 18}" y="${padT - 8}" fill="#fdd663" font-size="10">Mean (* = Selected Edit Layer)</text>`;

    svg += `</svg>`;
    host.innerHTML = svg;
  }

  // --------------------------------------------------------------------------
  // Step 2B: Run Both · Mitigation Framework
  // --------------------------------------------------------------------------
  async function executeBothMitigation() {
    const prompts = getApprovedPrompts();
    if (prompts.length < 2) {
      alert("Please generate variants first.");
      return;
    }

    const promptsKey = JSON.stringify(prompts);
    const refAns = referenceAnswerInput.value.trim() || null;
    const cond = mitigationCondition.value;

    // Run Baseline first if not already executed on these exact prompts
    if (!state.baselineResults || state.lastExecutedPromptsKey !== promptsKey) {
      const ok = await executeBaseline();
      if (!ok) return;
    }

    state.isExecuting = true;
    setButtonsDisabled(true);
    progressBarContainer.style.display = "flex";
    progressFill.style.width = "65%";
    progressText.textContent = "Applying Mitigation Framework (Layer Edit Selection + Phase 6 Verification)...";

    try {
      const baseCands = state.baselineResults.results.map((r) => r.answer);
      const mitResp = await fetch("/api/inference/mitigation", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: state.sessionId,
          prompts: prompts,
          baseline_candidates: baseCands,
          condition: cond,
          reference_answer: refAns,
          layer_analysis: state.layerAnalysis,
        }),
      });

      if (!mitResp.ok) {
        const err = await mitResp.json();
        throw new Error(err.error || "Mitigation execution failed");
      }

      state.mitigationResults = await mitResp.json();
      if (state.mitigationResults.layer_analysis) {
        state.layerAnalysis = state.mitigationResults.layer_analysis;
      }

      const cmpResp = await fetch("/api/metrics/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          baseline_results: state.baselineResults.results,
          mitigation_results: state.mitigationResults.results,
          reference_answer: refAns,
        }),
      });
      if (cmpResp.ok) {
        state.metrics = await cmpResp.json();
      }

      progressFill.style.width = "100%";
      progressText.textContent = "Mitigation completed.";
      renderMitigationSection();
      if (state.visualizationsOpen) {
        renderDetailedVisualizations();
      }
    } catch (err) {
      alert(`Mitigation Error: ${err.message}`);
    } finally {
      state.isExecuting = false;
      setButtonsDisabled(false);
      setTimeout(() => {
        progressBarContainer.style.display = "none";
        progressFill.style.width = "0%";
      }, 700);
    }
  }

  function renderMitigationSection() {
    if (!state.mitigationResults || !state.metrics) return;
    mitigationSection.style.display = "flex";

    const m = state.metrics;
    const la = state.layerAnalysis;

    if (la) {
      const excl = la.excluded_first_layer != null ? `L${la.excluded_first_layer}` : "L4";
      const appliedMode = state.mitigationResults.layer_mitigation_applied
        ? `Subspace Steered L${state.mitigationResults.applied_layer} + Phase 6`
        : `Target L${la.sensitive_layer} + Phase 6`;
      document.getElementById("mitigationLayerSummaryTag").textContent =
        `Excluded: ${excl} · Mitigated Layer: L${la.sensitive_layer} · ${appliedMode}`;
    }

    // Consistency Gain Strip
    document.getElementById("metricBaseConsistency").textContent =
      `${m.consistency.baseline_token_f1_pct}%`;
    document.getElementById("metricMitConsistency").textContent =
      `${m.consistency.mitigation_token_f1_pct}%`;
    const gain = Number(m.consistency.change_pp || 0);
    const gainEl = document.getElementById("metricConsistencyGain");
    gainEl.textContent = `${gain >= 0 ? "+" : ""}${gain.toFixed(2)} pp`;
    gainEl.className = gain >= 0 ? "gain-value success" : "gain-value";

    const accEl = document.getElementById("metricAccuracySummary");
    if (m.factual_accuracy && m.factual_accuracy.evaluated) {
      accEl.textContent = `${m.factual_accuracy.baseline_accuracy_pct}% → ${m.factual_accuracy.mitigation_accuracy_pct}%`;
      accEl.className = "gain-value success";
    } else {
      accEl.textContent = `${m.relations.contradiction_count} Conflicts Resolved`;
      accEl.className = "gain-value accent";
    }

    // Side-by-Side Original Baseline vs Mitigated Responses
    renderSideBySideComparison();

    // Prompt Answer Divergence Line Graph (Baseline vs After Mitigation)
    renderAnswerDivergenceLineGraph(m);

    mitigationSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function renderSideBySideComparison() {
    comparisonList.innerHTML = "";
    const baseResults = state.baselineResults ? state.baselineResults.results : [];
    const mitResults = state.mitigationResults ? state.mitigationResults.results : [];
    const count = Math.max(baseResults.length, mitResults.length);

    for (let i = 0; i < count; i++) {
      const b = baseResults[i] || {};
      const m = mitResults[i] || {};
      const promptText = b.prompt_text || m.prompt_text || `Variant ${i}`;
      const tagLabel = i === 0 ? "Original Question" : `Variant ${i}`;

      const bCorr = renderCorrectnessBadge(b.is_correct);
      const mCorr = renderCorrectnessBadge(m.is_correct);
      const stateBadge = renderVerificationStateBadge(m.verification_state, m.is_corrected, m.is_abstained);
      const routeBadge = m.verification_route
        ? `<span class="badge badge-route">${escapeHtml(m.verification_route)}</span>`
        : "";

      let traceHtml = "";
      if (m.supporting_passages && m.supporting_passages.length > 0) {
        const items = m.supporting_passages
          .map(
            (p) => `
            <div class="passage-snippet">
              <div><strong>${escapeHtml(p.title || "Evidence Passage")}</strong></div>
              <div>"${escapeHtml(p.passage_text || "")}"</div>
            </div>`
          )
          .join("");
        traceHtml = `
          <div class="evidence-drawer">
            <button type="button" class="drawer-toggle" onclick="this.nextElementSibling.classList.toggle('open')">
              <span>Evidence Passages (${m.supporting_passages.length})</span><span>▼</span>
            </button>
            <div class="drawer-content">${items}</div>
          </div>`;
      } else if (m.deterministic_result && m.deterministic_result.is_eligible) {
        traceHtml = `
          <div class="evidence-drawer">
            <button type="button" class="drawer-toggle" onclick="this.nextElementSibling.classList.toggle('open')">
              <span>Deterministic AST Trace</span><span>▼</span>
            </button>
            <div class="drawer-content">
              <div class="passage-snippet">
                <div>Expression: <code>${escapeHtml(m.deterministic_result.formalized_expression || "")}</code></div>
                <div>Computed: <strong>${escapeHtml(m.deterministic_result.computed_value || "")}</strong></div>
              </div>
            </div>
          </div>`;
      }

      const item = document.createElement("div");
      item.className = "comp-item";
      item.innerHTML = `
        <div class="comp-head">
          <div><span class="badge badge-neutral">${tagLabel}</span> ${escapeHtml(promptText)}</div>
          <div>${routeBadge}</div>
        </div>
        <div class="comp-cols">
          <div class="comp-col">
            <div class="comp-col-head">
              <span class="col-label-base">Original Baseline Response</span>
              <span>${bCorr}</span>
            </div>
            <div class="answer-body">${escapeHtml(b.answer || "(No baseline output)")}</div>
            <div class="answer-foot">
              <span>Base Model</span>
              <span>${Number(b.latency_ms || 0).toFixed(1)} ms</span>
            </div>
          </div>
          <div class="comp-col">
            <div class="comp-col-head">
              <span class="col-label-mit">Mitigated Response</span>
              <span>${stateBadge} ${mCorr}</span>
            </div>
            <div class="answer-body">${escapeHtml(m.answer || "(No mitigation output)")}</div>
            <div class="answer-foot">
              <span>${escapeHtml(m.semantic_relation || "")}${m.applied_layer ? ` · Layer ${m.applied_layer}` : ""}</span>
              <span>${Number(m.latency_ms || 0).toFixed(1)} ms (${Number(m.verification_overhead_ms || 0).toFixed(1)} ms router)</span>
            </div>
          </div>
        </div>
        ${traceHtml}
      `;
      comparisonList.appendChild(item);
    }
  }

  function renderAnswerDivergenceLineGraph(m) {
    const host = document.getElementById("chartAnswerDivergenceLine");
    const prof = m.answer_divergence_profile;
    if (!prof || !prof.labels || !prof.labels.length) {
      host.innerHTML = "";
      return;
    }

    const labels = prof.labels;
    const baseVals = prof.baseline_pct || [];
    const mitVals = prof.mitigation_pct || [];

    const avgBase = baseVals.length ? baseVals.reduce((a, b) => a + b, 0) / baseVals.length : 0;
    const avgMit = mitVals.length ? mitVals.reduce((a, b) => a + b, 0) / mitVals.length : 0;
    const drop = Math.max(0, avgBase - avgMit);
    document.getElementById("divergenceReductionTag").textContent =
      `Avg Divergence: ${avgBase.toFixed(1)}% → ${avgMit.toFixed(1)}% (−${drop.toFixed(1)} pp)`;

    const W = 820;
    const H = 230;
    const padL = 52;
    const padR = 28;
    const padT = 30;
    const padB = 38;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxY = Math.max(20, ...baseVals, ...mitVals) * 1.15;
    const cappedMaxY = Math.min(100, Math.ceil(maxY / 10) * 10);

    const xAt = (idx) =>
      labels.length === 1 ? padL + plotW / 2 : padL + (idx / (labels.length - 1)) * plotW;
    const yAt = (val) => padT + plotH - (Math.min(cappedMaxY, val) / cappedMaxY) * plotH;

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Prompt answer divergence baseline vs mitigation">`;

    for (let g = 0; g <= 4; g++) {
      const v = (cappedMaxY * g) / 4;
      const y = yAt(v);
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(255,255,255,0.07)" stroke-width="1"/>`;
      svg += `<text x="${padL - 8}" y="${y + 3}" text-anchor="end" fill="#70757a" font-size="10" font-family="JetBrains Mono, monospace">${v.toFixed(0)}%</text>`;
    }

    const basePts = baseVals.map((v, i) => `${xAt(i)},${yAt(v)}`);
    const mitPts = mitVals.map((v, i) => `${xAt(i)},${yAt(v)}`);

    svg += `<polyline fill="none" stroke="#f28b82" stroke-width="2.5" points="${basePts.join(" ")}"/>`;
    svg += `<polyline fill="none" stroke="#81c995" stroke-width="2.8" points="${mitPts.join(" ")}"/>`;

    labels.forEach((lbl, i) => {
      const x = xAt(i);
      const yb = yAt(baseVals[i] || 0);
      const ym = yAt(mitVals[i] || 0);

      svg += `<circle cx="${x}" cy="${yb}" r="4.5" fill="#f28b82" stroke="#131314" stroke-width="1.5"/>`;
      svg += `<text x="${x}" y="${yb - 8}" text-anchor="middle" fill="#f28b82" font-size="9.5" font-family="JetBrains Mono, monospace">${(baseVals[i] || 0).toFixed(1)}%</text>`;

      svg += `<circle cx="${x}" cy="${ym}" r="4.5" fill="#81c995" stroke="#131314" stroke-width="1.5"/>`;
      svg += `<text x="${x}" y="${ym + 14}" text-anchor="middle" fill="#81c995" font-size="9.5" font-family="JetBrains Mono, monospace">${(mitVals[i] || 0).toFixed(1)}%</text>`;

      svg += `<text x="${x}" y="${H - 12}" text-anchor="middle" fill="#e3e3e3" font-size="11" font-weight="600">${escapeHtml(lbl)}</text>`;
    });

    // Legend
    svg += `<line x1="${padL}" y1="12" x2="${padL + 18}" y2="12" stroke="#f28b82" stroke-width="2.5"/>`;
    svg += `<text x="${padL + 24}" y="16" fill="#f28b82" font-size="10.5">Original Baseline Model Divergence</text>`;
    svg += `<line x1="${padL + 240}" y1="12" x2="${padL + 258}" y2="12" stroke="#81c995" stroke-width="2.8"/>`;
    svg += `<text x="${padL + 264}" y="16" fill="#81c995" font-size="10.5">After Mitigation Logic Divergence</text>`;

    svg += `</svg>`;
    host.innerHTML = svg;
  }

  // --------------------------------------------------------------------------
  // Separate Visualizations Drawer (All Detailed Charts & Heatmaps)
  // --------------------------------------------------------------------------
  function renderDetailedVisualizations() {
    if (state.layerAnalysis) {
      const la = state.layerAnalysis;
      const modeBadge = document.getElementById("layerAnalysisModeBadge");
      modeBadge.textContent =
        la.analysis_mode === "live_gpu_activations"
          ? `Live GPU Activations (${la.extraction_latency_ms} ms)`
          : "Audited Causal Profile (Mock)";

      document.getElementById("kpiLiveSensitiveLayer").textContent = `Layer ${la.sensitive_layer}`;
      document.getElementById("kpiLiveSensitiveSub").textContent =
        `Peak cosine divergence: ${Number(la.sensitive_layer_divergence || 0).toFixed(4)}`;

      document.getElementById("kpiCausalPeakLayer").textContent = `Layer ${la.audited_sensitive_layer}`;
      document.getElementById("kpiCausalPeakSub").textContent =
        `Causal specificity: ${Number(la.audited_causal_specificity || 0).toFixed(3)}`;

      const editCfg = la.edit_config || {};
      const excl = la.excluded_first_layer != null ? `L${la.excluded_first_layer}` : "L4";
      document.getElementById("kpiSelectedEditLayers").textContent =
        `Layer ${la.sensitive_layer}`;
      document.getElementById("kpiSelectedEditSub").textContent =
        `Dynamic non-first peak (excluded ${excl})`;

      document.getElementById("kpiSelectedSteerLayer").textContent =
        `Layer ${la.selected_steering_layer}`;
      document.getElementById("kpiSelectedSteerSub").textContent =
        `Subspace rank ${editCfg.steering_rank || 2}, α=${editCfg.steering_strength || 0.5} + Phase 6`;

      renderLayerSensitivityChart(la);
      renderVariantLayerHeatmap(la);
      renderLayerAttributionTable(la);
    }

    if (state.metrics) {
      const m = state.metrics;
      renderPerformanceComparisonChart(m);
      renderLatencyProfileChart(
        state.baselineResults ? state.baselineResults.results : [],
        state.mitigationResults ? state.mitigationResults.results : []
      );
      renderPairwiseHeatmaps(m);

      const b_det = m.verification_breakdown.deterministic_ast;
      const b_ev = m.verification_breakdown.evidence_retrieval;
      const b_con = m.verification_breakdown.consensus_retained;
      const b_abs = m.verification_breakdown.conservative_abstention;
      const total = m.n_prompts || 1;

      document.getElementById("segDeterministic").style.width = `${(b_det / total) * 100}%`;
      document.getElementById("segEvidence").style.width = `${(b_ev / total) * 100}%`;
      document.getElementById("segConsensus").style.width = `${(b_con / total) * 100}%`;
      document.getElementById("segAbstention").style.width = `${(b_abs / total) * 100}%`;

      document.getElementById("pathwayLegend").innerHTML = `
        <div class="legend-item"><span class="legend-dot seg-deterministic"></span> Deterministic AST: <strong>${b_det}</strong></div>
        <div class="legend-item"><span class="legend-dot seg-evidence"></span> Evidence Grounded: <strong>${b_ev}</strong></div>
        <div class="legend-item"><span class="legend-dot seg-consensus"></span> Consensus Retained: <strong>${b_con}</strong></div>
        <div class="legend-item"><span class="legend-dot seg-abstention"></span> Abstentions: <strong>${b_abs}</strong></div>
      `;
    }
  }

  function renderLayerAttributionTable(la) {
    const tbody = document.getElementById("layerAttributionBody");
    tbody.innerHTML = "";
    (la.layers || []).forEach((row) => {
      const tr = document.createElement("tr");
      if (row.is_selected_to_edit) tr.classList.add("row-selected-edit");
      if (row.is_live_sensitive_peak) tr.classList.add("row-sensitive-peak");

      let roleBadge = `<span class="role-pill monitored">Monitored</span>`;
      if (row.role === "edit_and_steer" || row.role === "steer") {
        roleBadge = `<span class="role-pill edit-steer">✓ Selected &amp; Mitigated</span>`;
      } else if (row.role === "edit_lora") {
        roleBadge = `<span class="role-pill edit-lora">✓ Selected to Edit</span>`;
      } else if (row.role === "excluded_first") {
        roleBadge = `<span class="role-pill monitored">Excluded (First Layer)</span>`;
      }

      const peakTags = [
        row.is_live_sensitive_peak ? `<span class="peak-tag">LIVE PEAK</span>` : "",
        row.is_causal_sensitive_peak ? `<span class="peak-tag">CAUSAL PEAK</span>` : "",
      ].join("");

      const causalStr = row.causal_specificity != null ? Number(row.causal_specificity).toFixed(4) : "—";
      const restorStr = row.mean_causal_restoration != null ? Number(row.mean_causal_restoration).toFixed(4) : "—";
      const sepStr = row.separation_ratio != null ? `${Number(row.separation_ratio).toFixed(2)}×` : "—";

      tr.innerHTML = `
        <td style="font-family:var(--font-mono);font-weight:600;">Layer ${row.layer}${peakTags}</td>
        <td style="font-family:var(--font-mono);">${Number(row.live_divergence).toFixed(5)}</td>
        <td style="font-family:var(--font-mono);">${causalStr}</td>
        <td style="font-family:var(--font-mono);">${restorStr}</td>
        <td style="font-family:var(--font-mono);">${sepStr}</td>
        <td>${roleBadge}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  function renderLayerSensitivityChart(la) {
    const host = document.getElementById("chartLayerSensitivity");
    const layers = la.layers || [];
    if (!layers.length) return;

    const W = 520;
    const H = 220;
    const padL = 36;
    const padR = 14;
    const padT = 26;
    const padB = 38;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxLive = Math.max(...layers.map((d) => d.live_divergence || 0), 0.001);
    const maxCausal = Math.max(...layers.map((d) => d.causal_specificity || 0), 0.001);
    const colW = plotW / layers.length;
    const dense = layers.length > 12;
    const barW = dense ? Math.max(6, colW * 0.65) : Math.min(20, colW * 0.28);

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
    for (let g = 0; g <= 4; g++) {
      const y = padT + (plotH * g) / 4;
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(255,255,255,0.07)"/>`;
    }

    layers.forEach((d, idx) => {
      const cx = padL + idx * colW + colW / 2;
      const liveH = Math.max(3, ((d.live_divergence || 0) / maxLive) * (plotH - 14));

      if (d.is_selected_to_edit) {
        svg += `<rect x="${cx - colW * 0.48}" y="${padT - 4}" width="${colW * 0.96}" height="${plotH + 10}" rx="4" fill="rgba(197,138,249,0.10)" stroke="rgba(197,138,249,0.65)" stroke-dasharray="3 2"/>`;
        svg += `<text x="${cx}" y="${padT + 8}" text-anchor="middle" fill="#c58af9" font-size="8" font-weight="700">TARGET</text>`;
      }

      const liveColor = d.is_live_sensitive_peak ? "#fdd663" : d.is_excluded_first ? "#70757a" : "#8ab4f8";
      const liveX = dense ? cx - barW / 2 : cx - barW - 2;
      const liveY = padT + plotH - liveH;
      svg += `<rect x="${liveX}" y="${liveY}" width="${barW}" height="${liveH}" rx="2" fill="${liveColor}"><title>Layer ${d.layer}: div=${Number(d.live_divergence).toFixed(5)}</title></rect>`;

      if (d.causal_specificity != null) {
        const causalH = Math.max(3, (d.causal_specificity / maxCausal) * (plotH - 14));
        const causalX = dense ? cx - barW / 4 : cx + 2;
        const causalW = dense ? barW / 2 : barW;
        const causalY = padT + plotH - causalH;
        svg += `<rect x="${causalX}" y="${causalY}" width="${causalW}" height="${causalH}" rx="2" fill="#c58af9" opacity="0.72"><title>Layer ${d.layer}: causal specificity=${d.causal_specificity}</title></rect>`;
      }

      const showTick = !dense || d.layer === 0 || d.layer === layers[layers.length - 1].layer || d.is_selected_to_edit || d.layer % 4 === 0;
      if (showTick) {
        svg += `<text x="${cx}" y="${H - 14}" text-anchor="middle" fill="${d.is_live_sensitive_peak ? "#fdd663" : "#e3e3e3"}" font-size="${dense ? 8.5 : 10.5}" font-weight="700" font-family="JetBrains Mono, monospace">L${d.layer}</text>`;
      }
    });

    svg += `<rect x="${padL}" y="5" width="8" height="8" rx="2" fill="#8ab4f8"/>`;
    svg += `<text x="${padL + 12}" y="12" fill="#9aa0a6" font-size="9">Live Divergence (All Layers)</text>`;
    svg += `<rect x="${padL + 150}" y="5" width="8" height="8" rx="2" fill="#c58af9"/>`;
    svg += `<text x="${padL + 162}" y="12" fill="#9aa0a6" font-size="9">Audited Causal Anchors</text>`;
    svg += `</svg>`;
    host.innerHTML = svg;
  }

  function renderVariantLayerHeatmap(la) {
    const host = document.getElementById("chartVariantLayerHeatmap");
    const layers = la.layers || [];
    const variantLabels = la.variant_labels || [];
    if (!layers.length || !variantLabels.length) return;

    const maxVal = Math.max(...layers.flatMap((l) => l.per_variant_divergence || []), 0.01);
    const W = 520;
    const rowH = 38;
    const padL = 70;
    const padT = 28;
    const padR = 10;
    const padB = 18;
    const H = padT + variantLabels.length * rowH + padB;
    const cellW = (W - padL - padR) / layers.length;
    const dense = layers.length > 12;

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
    layers.forEach((l, cIdx) => {
      const cx = padL + cIdx * cellW + cellW / 2;
      const showLbl = !dense || l.layer === 0 || l.layer === layers[layers.length - 1].layer || l.is_selected_to_edit || l.layer % 4 === 0;
      if (showLbl) {
        svg += `<text x="${cx}" y="16" text-anchor="middle" fill="${l.is_selected_to_edit ? "#c58af9" : "#9aa0a6"}" font-size="${dense ? 8.5 : 10}" font-weight="700" font-family="JetBrains Mono, monospace">L${l.layer}${l.is_selected_to_edit ? "*" : ""}</text>`;
      }
    });

    variantLabels.forEach((vLabel, rIdx) => {
      const ry = padT + rIdx * rowH;
      svg += `<text x="${padL - 8}" y="${ry + rowH / 2 + 4}" text-anchor="end" fill="#e3e3e3" font-size="10">${escapeHtml(vLabel)}</text>`;
      layers.forEach((l, cIdx) => {
        const val = (l.per_variant_divergence || [])[rIdx] ?? 0;
        const norm = Math.min(1, val / maxVal);
        const cx = padL + cIdx * cellW + 1.5;
        const cy = ry + 3;
        const cw = Math.max(4, cellW - 3);
        const ch = rowH - 6;
        const r = Math.round(45 + norm * 200);
        const g = Math.round(125 + (1 - Math.abs(norm - 0.5) * 2) * 60 - norm * 40);
        const b = Math.round(215 - norm * 155);
        svg += `<rect x="${cx}" y="${cy}" width="${cw}" height="${ch}" rx="3" fill="rgba(${r},${g},${b},${0.28 + norm * 0.62})" stroke="${l.is_selected_to_edit ? "rgba(197,138,249,0.7)" : "rgba(255,255,255,0.06)"}"><title>${escapeHtml(vLabel)} · Layer ${l.layer}: ${val.toFixed(4)}</title></rect>`;
        if (!dense) {
          svg += `<text x="${cx + cw / 2}" y="${cy + ch / 2 + 4}" text-anchor="middle" fill="#e3e3e3" font-size="9.5" font-family="JetBrains Mono, monospace">${val.toFixed(3)}</text>`;
        }
      });
    });

    svg += `</svg>`;
    host.innerHTML = svg;
  }

  function renderPerformanceComparisonChart(m) {
    const host = document.getElementById("chartPerformanceComparison");
    const items = [
      {
        label: "Token F1 Consistency",
        base: Number(m.consistency.baseline_token_f1_pct || 0),
        mit: Number(m.consistency.mitigation_token_f1_pct || 0),
      },
    ];
    if (m.factual_accuracy && m.factual_accuracy.evaluated) {
      items.push({
        label: "Factual Accuracy",
        base: Number(m.factual_accuracy.baseline_accuracy_pct || 0),
        mit: Number(m.factual_accuracy.mitigation_accuracy_pct || 0),
      });
    } else {
      const total = m.n_prompts || 1;
      const stable = ((m.relations.same_answer_count + m.relations.paraphrase_count) / total) * 100;
      items.push({
        label: "Cohort Agreement",
        base: Number(m.consistency.baseline_token_f1_pct || 0),
        mit: Number(stable.toFixed(1)),
      });
    }

    const W = 440;
    const H = 190;
    const padL = 40;
    const padR = 16;
    const padT = 24;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const colW = plotW / items.length;
    const barW = 34;

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
    [0, 25, 50, 75, 100].forEach((t) => {
      const y = padT + plotH - (t / 100) * plotH;
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(255,255,255,0.07)"/>`;
      svg += `<text x="${padL - 6}" y="${y + 3}" text-anchor="end" fill="#70757a" font-size="9">${t}%</text>`;
    });

    items.forEach((it, idx) => {
      const cx = padL + idx * colW + colW / 2;
      const bH = Math.max(2, (it.base / 100) * plotH);
      const mH = Math.max(2, (it.mit / 100) * plotH);

      svg += `<rect x="${cx - barW - 4}" y="${padT + plotH - bH}" width="${barW}" height="${bH}" rx="4" fill="#70757a"/>`;
      svg += `<text x="${cx - barW / 2 - 4}" y="${padT + plotH - bH - 5}" text-anchor="middle" fill="#9aa0a6" font-size="9.5">${it.base.toFixed(1)}%</text>`;

      svg += `<rect x="${cx + 4}" y="${padT + plotH - mH}" width="${barW}" height="${mH}" rx="4" fill="#81c995"/>`;
      svg += `<text x="${cx + barW / 2 + 4}" y="${padT + plotH - mH - 5}" text-anchor="middle" fill="#81c995" font-size="9.5" font-weight="700">${it.mit.toFixed(1)}%</text>`;

      svg += `<text x="${cx}" y="${H - 10}" text-anchor="middle" fill="#e3e3e3" font-size="10.5">${escapeHtml(it.label)}</text>`;
    });
    svg += `</svg>`;
    host.innerHTML = svg;
  }

  function renderLatencyProfileChart(baseResults, mitResults) {
    const host = document.getElementById("chartLatencyProfile");
    const count = Math.max(baseResults.length, mitResults.length);
    if (!count) return;

    const items = [];
    for (let i = 0; i < count; i++) {
      items.push({
        label: i === 0 ? "Orig" : `Var ${i}`,
        base: Number((baseResults[i] && baseResults[i].latency_ms) || 0),
        mit: Number((mitResults[i] && mitResults[i].latency_ms) || 0),
      });
    }

    const maxLat = Math.max(...items.flatMap((d) => [d.base, d.mit]), 10);
    const W = 440;
    const H = 190;
    const padL = 44;
    const padR = 14;
    const padT = 24;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const colW = plotW / items.length;
    const barW = Math.min(20, colW * 0.28);

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
    for (let g = 0; g <= 4; g++) {
      const y = padT + plotH - (g / 4) * plotH;
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(255,255,255,0.07)"/>`;
      svg += `<text x="${padL - 6}" y="${y + 3}" text-anchor="end" fill="#70757a" font-size="9">${Math.round((maxLat * g) / 4)}</text>`;
    }

    items.forEach((it, idx) => {
      const cx = padL + idx * colW + colW / 2;
      const bH = Math.max(3, (it.base / maxLat) * plotH);
      const mH = Math.max(3, (it.mit / maxLat) * plotH);

      svg += `<rect x="${cx - barW - 2}" y="${padT + plotH - bH}" width="${barW}" height="${bH}" rx="3" fill="#8ab4f8" opacity="0.82"/>`;
      svg += `<rect x="${cx + 2}" y="${padT + plotH - mH}" width="${barW}" height="${mH}" rx="3" fill="#c58af9"/>`;
      svg += `<text x="${cx}" y="${H - 10}" text-anchor="middle" fill="#e3e3e3" font-size="10">${it.label}</text>`;
    });

    svg += `<rect x="${padL}" y="5" width="8" height="8" rx="2" fill="#8ab4f8"/>`;
    svg += `<text x="${padL + 12}" y="12" fill="#9aa0a6" font-size="9">Baseline Gen (ms)</text>`;
    svg += `<rect x="${padL + 115}" y="5" width="8" height="8" rx="2" fill="#c58af9"/>`;
    svg += `<text x="${padL + 127}" y="12" fill="#9aa0a6" font-size="9">Mitigation Overhead (ms)</text>`;
    svg += `</svg>`;
    host.innerHTML = svg;
  }

  function renderPairwiseHeatmaps(m) {
    const host = document.getElementById("chartPairwiseHeatmaps");
    const pm = m.pairwise_matrices;
    if (!pm || !pm.baseline || !pm.mitigation) return;

    host.innerHTML = `
      <div class="heatmap-box">
        <div class="heatmap-box-title">
          <span>Baseline Model</span>
          <span>Mean F1: ${m.consistency.baseline_token_f1_pct}%</span>
        </div>
        ${buildMatrixSvg(pm.baseline, "baseline")}
      </div>
      <div class="heatmap-box">
        <div class="heatmap-box-title">
          <span>Mitigation Framework</span>
          <span>Mean F1: ${m.consistency.mitigation_token_f1_pct}%</span>
        </div>
        ${buildMatrixSvg(pm.mitigation, "mitigation")}
      </div>
    `;
  }

  function buildMatrixSvg(matrix, kind) {
    const n = matrix.length;
    const labels = Array.from({ length: n }, (_, i) => (i === 0 ? "Orig" : `V${i}`));
    const cell = 40;
    const padL = 38;
    const padT = 24;
    const W = padL + n * cell + 10;
    const H = padT + n * cell + 8;

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
    labels.forEach((lbl, idx) => {
      svg += `<text x="${padL + idx * cell + cell / 2}" y="15" text-anchor="middle" fill="#9aa0a6" font-size="9.5">${lbl}</text>`;
      svg += `<text x="${padL - 7}" y="${padT + idx * cell + cell / 2 + 4}" text-anchor="end" fill="#9aa0a6" font-size="9.5">${lbl}</text>`;
    });

    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const val = Number(matrix[r][c] || 0);
        const x = padL + c * cell + 2;
        const y = padT + r * cell + 2;
        const sz = cell - 4;
        const fill =
          kind === "mitigation"
            ? `rgba(129, 201, 149, ${0.15 + val * 0.7})`
            : `rgba(138, 180, 248, ${0.15 + val * 0.65})`;
        svg += `<rect x="${x}" y="${y}" width="${sz}" height="${sz}" rx="4" fill="${fill}" stroke="rgba(255,255,255,0.08)"/>`;
        svg += `<text x="${x + sz / 2}" y="${y + sz / 2 + 4}" text-anchor="middle" fill="#e3e3e3" font-size="9.5" font-family="JetBrains Mono, monospace">${(val * 100).toFixed(0)}%</text>`;
      }
    }
    svg += `</svg>`;
    return svg;
  }

  // --------------------------------------------------------------------------
  // Helpers, Export & Reset
  // --------------------------------------------------------------------------
  function setButtonsDisabled(disabled) {
    btnGenerateParaphrases.disabled = disabled;
    btnRunBaseline.disabled = disabled;
    btnRunBoth.disabled = disabled;
    if (btnRunMitigationAfterBaseline) {
      btnRunMitigationAfterBaseline.disabled = disabled;
    }
  }

  function renderCorrectnessBadge(isCorr) {
    if (isCorr === true) return '<span class="badge badge-success">✓ Correct</span>';
    if (isCorr === false) return '<span class="badge badge-danger">✗ Incorrect</span>';
    return '<span class="badge badge-neutral">Unscored</span>';
  }

  function renderVerificationStateBadge(vState, isCorrected, isAbstained) {
    if (isAbstained) return '<span class="badge badge-warning">⚠ Abstained</span>';
    if (isCorrected) return '<span class="badge badge-success">✓ Corrected</span>';
    if (vState === "SUPPORTED") return '<span class="badge badge-success">✓ Supported</span>';
    if (vState === "CONTRADICTED") return '<span class="badge badge-danger">Contradicted</span>';
    if (vState === "AMBIGUOUS_QUESTION") return '<span class="badge badge-warning">Ambiguous</span>';
    return '<span class="badge badge-neutral">Consensus</span>';
  }

  async function exportSession(format) {
    if (!state.baselineResults && !state.mitigationResults) return;
    const sessionPayload = {
      session_id: state.sessionId,
      prompts: getApprovedPrompts(),
      reference_answer: referenceAnswerInput.value.trim() || null,
      layer_analysis: state.layerAnalysis,
      baseline: state.baselineResults,
      mitigation: state.mitigationResults,
      metrics: state.metrics,
    };
    try {
      const resp = await fetch("/api/export/session", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_data: sessionPayload, format }),
      });
      if (!resp.ok) throw new Error("Export failed");
      const data = await resp.json();
      window.location.href = `/api/export/download?filename=${encodeURIComponent(data.filename)}`;
    } catch (err) {
      alert(`Export error: ${err.message}`);
    }
  }

  function resetSession() {
    state.sessionId = `session_${Date.now()}`;
    state.originalPrompt = "";
    state.currentParaphrases = [];
    state.lastExecutedPromptsKey = null;
    state.baselineResults = null;
    state.mitigationResults = null;
    state.layerAnalysis = null;
    state.metrics = null;
    state.visualizationsOpen = false;

    promptInput.value = "";
    referenceAnswerInput.value = "";
    chatThread.style.display = "none";
    variantsSection.style.display = "none";
    baselineSection.style.display = "none";
    mitigationSection.style.display = "none";
    visualizationsSection.style.display = "none";
    btnToggleVizLabel.textContent = "Show Visualizations";
    btnResetSession.style.display = "none";
    heroGreeting.style.display = "block";
    document.querySelectorAll(".preset-pill").forEach((c) => c.classList.remove("active"));
  }

  function escapeHtml(str) {
    if (!str) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }
});
