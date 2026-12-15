(() => {
  "use strict";

  const modeButtons = document.querySelectorAll(".mode-btn");
  const recordPane = document.getElementById("record-mode");
  const uploadPane = document.getElementById("upload-mode");

  const recordBtn = document.getElementById("record-btn");
  const recordTimerEl = document.getElementById("record-timer");
  const waveformCanvas = document.getElementById("waveform");
  const waveformCtx = waveformCanvas.getContext("2d");

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const fileNameEl = document.getElementById("file-name");

  const analyzeBtn = document.getElementById("analyze-btn");
  const captureErrorEl = document.getElementById("capture-error");

  const capturePanel = document.getElementById("capture-panel");
  const statusPanel = document.getElementById("status-panel");
  const statusTextEl = document.getElementById("status-text");
  const resultsPanel = document.getElementById("results-panel");

  let mode = "record";
  let mediaStream = null;
  let mediaRecorder = null;
  let recordedChunks = [];
  let recordedBlob = null;
  let selectedFile = null;

  let audioContext = null;
  let analyserNode = null;
  let waveformRafId = null;
  let timerIntervalId = null;
  let recordingStartMs = 0;

  const STATUS_MESSAGES = [
    "Checking audio quality…",
    "Analyzing vocal patterns…",
    "Listening to what you said…",
    "Putting together your results…",
  ];

  // ---------- mode switching ----------

  modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      mode = btn.dataset.mode;
      modeButtons.forEach((b) => {
        b.classList.toggle("is-active", b === btn);
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
      recordPane.classList.toggle("is-hidden", mode !== "record");
      uploadPane.classList.toggle("is-hidden", mode !== "upload");
      updateAnalyzeEnabled();
    });
  });

  function updateAnalyzeEnabled() {
    const ready = mode === "record" ? !!recordedBlob : !!selectedFile;
    analyzeBtn.disabled = !ready;
  }

  // ---------- recording ----------

  recordBtn.addEventListener("click", async () => {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      stopRecording();
      return;
    }
    await startRecording();
  });

  async function startRecording() {
    captureErrorEl.classList.add("is-hidden");
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      showCaptureError("We couldn't access your microphone. Check your browser's permission settings and try again.");
      return;
    }

    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    const source = audioContext.createMediaStreamSource(mediaStream);
    analyserNode = audioContext.createAnalyser();
    analyserNode.fftSize = 2048;
    source.connect(analyserNode);
    drawWaveform();

    recordedChunks = [];
    recordedBlob = null;
    mediaRecorder = new MediaRecorder(mediaStream);
    mediaRecorder.addEventListener("dataavailable", (e) => {
      if (e.data.size > 0) recordedChunks.push(e.data);
    });
    mediaRecorder.addEventListener("stop", () => {
      recordedBlob = new Blob(recordedChunks, { type: mediaRecorder.mimeType || "audio/webm" });
      updateAnalyzeEnabled();
    });
    mediaRecorder.start();

    recordingStartMs = Date.now();
    timerIntervalId = setInterval(updateTimer, 250);
    updateTimer();

    recordBtn.classList.add("is-recording");
    recordBtn.querySelector(".rec-label").textContent = "Stop recording";
  }

  function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== "inactive") mediaRecorder.stop();
    if (mediaStream) mediaStream.getTracks().forEach((track) => track.stop());
    if (waveformRafId) cancelAnimationFrame(waveformRafId);
    if (audioContext) audioContext.close();
    clearInterval(timerIntervalId);

    recordBtn.classList.remove("is-recording");
    recordBtn.querySelector(".rec-label").textContent = "Start recording";
  }

  function updateTimer() {
    const elapsedS = Math.floor((Date.now() - recordingStartMs) / 1000);
    const mm = String(Math.floor(elapsedS / 60)).padStart(2, "0");
    const ss = String(elapsedS % 60).padStart(2, "0");
    recordTimerEl.textContent = `${mm}:${ss}`;
  }

  function drawWaveform() {
    const bufferLength = analyserNode.fftSize;
    const dataArray = new Uint8Array(bufferLength);
    const styles = getComputedStyle(document.documentElement);
    const accentColor = styles.getPropertyValue("--accent").trim() || "#0e9c8c";

    const render = () => {
      waveformRafId = requestAnimationFrame(render);
      analyserNode.getByteTimeDomainData(dataArray);

      const { width, height } = waveformCanvas;
      waveformCtx.clearRect(0, 0, width, height);
      waveformCtx.lineWidth = 2;
      waveformCtx.strokeStyle = accentColor;
      waveformCtx.beginPath();

      const sliceWidth = width / bufferLength;
      let x = 0;
      for (let i = 0; i < bufferLength; i++) {
        const v = dataArray[i] / 128.0;
        const y = (v * height) / 2;
        if (i === 0) waveformCtx.moveTo(x, y);
        else waveformCtx.lineTo(x, y);
        x += sliceWidth;
      }
      waveformCtx.lineTo(width, height / 2);
      waveformCtx.stroke();
    };
    render();
  }

  // ---------- upload ----------

  ["dragover", "dragenter"].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    })
  );
  ["dragleave", "dragend"].forEach((evt) =>
    dropzone.addEventListener(evt, () => dropzone.classList.remove("is-dragover"))
  );
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("is-dragover");
    if (e.dataTransfer.files.length > 0) handleFileSelected(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) handleFileSelected(fileInput.files[0]);
  });

  function handleFileSelected(file) {
    selectedFile = file;
    fileNameEl.textContent = file.name;
    updateAnalyzeEnabled();
  }

  function showCaptureError(message) {
    captureErrorEl.textContent = message;
    captureErrorEl.classList.remove("is-hidden");
  }

  // ---------- analyze ----------

  analyzeBtn.addEventListener("click", async () => {
    const blob = mode === "record" ? recordedBlob : selectedFile;
    if (!blob) return;

    if (mode === "record" && mediaRecorder && mediaRecorder.state === "recording") stopRecording();

    capturePanel.classList.add("is-hidden");
    resultsPanel.classList.add("is-hidden");
    statusPanel.classList.remove("is-hidden");

    let messageIndex = 0;
    statusTextEl.textContent = STATUS_MESSAGES[0];
    const statusIntervalId = setInterval(() => {
      messageIndex = (messageIndex + 1) % STATUS_MESSAGES.length;
      statusTextEl.textContent = STATUS_MESSAGES[messageIndex];
    }, 3000);

    const formData = new FormData();
    const filename = mode === "record" ? "recording.webm" : blob.name || "upload.wav";
    formData.append("audio", blob, filename);

    try {
      const response = await fetch("/api/analyze", { method: "POST", body: formData });
      const data = await response.json();
      clearInterval(statusIntervalId);
      statusPanel.classList.add("is-hidden");
      renderResults(data);
    } catch (err) {
      clearInterval(statusIntervalId);
      statusPanel.classList.add("is-hidden");
      renderResults({ status: "error", reason: "Something went wrong reaching the analysis service. Please try again." });
    }
  });

  // ---------- results rendering ----------

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // Server (report_template.py) pre-computes gauge_pct/value_pct and tone
  // for every card, so rendering here is purely presentational - no
  // client-side scoring logic to keep in sync with the backend.
  function buildGaugeCard(label, gaugePct, valueLabel, tone) {
    const card = el("div", "biomarker-card");
    const gauge = el("div", "gauge");
    gauge.style.setProperty("--pct", String(gaugePct));
    if (tone && tone !== "neutral") gauge.style.setProperty("--gauge-color", `var(--${tone})`);
    const value = el("span", "gauge-value", valueLabel.split(" ")[0]);
    gauge.appendChild(value);
    card.appendChild(gauge);
    card.appendChild(el("span", "biomarker-label", label));
    return card;
  }

  function buildQualityChecksStrip(qc) {
    const badges = [];
    if (qc.audio_authenticity_pct !== null && qc.audio_authenticity_pct !== undefined) {
      badges.push(`Liveness check: ${qc.audio_authenticity_pct}% genuine`);
    }
    if (qc.detected_language) {
      const pct = qc.detected_language_confidence !== null && qc.detected_language_confidence !== undefined
        ? ` (${Math.round(qc.detected_language_confidence * 100)}%)`
        : "";
      badges.push(`Detected language: ${qc.detected_language}${pct}`);
    }
    if (qc.content_type_label) {
      const pct = qc.content_type_confidence !== null && qc.content_type_confidence !== undefined
        ? ` (${Math.round(qc.content_type_confidence * 100)}%)`
        : "";
      badges.push(`Content type: ${qc.content_type_label}${pct}`);
    }
    if (!badges.length) return null;
    const strip = el("div", "quality-checks-strip");
    badges.forEach((text) => strip.appendChild(el("span", "quality-badge", text)));
    return strip;
  }

  function buildVoiceToneCard(voiceTone) {
    const card = el("div", "voice-tone-card");
    const header = el("div", "voice-tone-header");
    header.appendChild(el("span", "clinical-label", "Voice Tone"));
    header.appendChild(el("span", "voice-tone-label", voiceTone.label));
    card.appendChild(header);

    if (voiceTone.top_scores && voiceTone.top_scores.length) {
      const bars = el("div", "voice-tone-bars");
      voiceTone.top_scores.forEach(([label, score]) => {
        const row = el("div", "voice-tone-bar-row");
        row.appendChild(el("span", "voice-tone-bar-label", label));
        const track = el("div", "voice-tone-bar-track");
        const fill = el("div", "voice-tone-bar-fill");
        fill.style.width = `${Math.round(score * 100)}%`;
        track.appendChild(fill);
        row.appendChild(track);
        row.appendChild(el("span", "voice-tone-bar-pct", `${Math.round(score * 100)}%`));
        bars.appendChild(row);
      });
      card.appendChild(bars);
    }
    card.appendChild(
      el("p", "clinical-meta", "Independent read from your voice's tone, separate from what you said")
    );
    return card;
  }

  function formatSessionLine(session) {
    const date = new Date(session.analyzed_at);
    const dateStr = date.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
    const minutes = Math.round(session.duration_s / 6) / 10; // one decimal place
    return `Analyzed ${minutes} min of audio on ${dateStr} · ${session.audio_quality_label} (${session.audio_quality_score}/100)`;
  }

  function buildOverallScoreCard(score, summary) {
    const card = el("div", "overall-score-card");
    const gauge = el("div", "gauge gauge-large");
    gauge.style.setProperty("--pct", String(score));
    const tone = score >= 65 ? "good" : score >= 40 ? "elevated" : "high";
    gauge.style.setProperty("--gauge-color", `var(--${tone})`);
    const valueWrap = el("div", "gauge-large-value");
    valueWrap.appendChild(el("span", "gauge-large-number", String(score)));
    valueWrap.appendChild(el("span", "gauge-large-max", "/100"));
    gauge.appendChild(valueWrap);
    card.appendChild(gauge);
    card.appendChild(el("span", "overall-score-label", "Overall Wellness Score"));
    if (summary) card.appendChild(el("p", "overall-score-quote", `“${summary}”`));
    return card;
  }

  function buildClinicalCard(card) {
    const wrap = el("div", `clinical-card tone-${card.tone}`);
    wrap.appendChild(el("span", "clinical-label", card.label));
    const scoreRow = el("div", "clinical-score-row");
    if (card.score !== null && card.score !== undefined) {
      scoreRow.appendChild(el("span", "clinical-score", card.score.toFixed(4)));
    }
    scoreRow.appendChild(el("span", `clinical-classification tone-${card.tone}`, card.classification));
    wrap.appendChild(scoreRow);
    const metaBits = [];
    if (card.confidence !== null && card.confidence !== undefined) metaBits.push(`Confidence: ${Math.round(card.confidence * 100)}%`);
    if (metaBits.length) wrap.appendChild(el("span", "clinical-meta", metaBits.join(" · ")));
    return wrap;
  }

  function buildIndicatorCard(card) {
    const wrap = el("div", `indicator-card tone-${card.tone}`);
    wrap.appendChild(el("span", "indicator-label", card.label));
    const valueRow = el("div", "indicator-value");
    valueRow.appendChild(el("span", "indicator-number", String(card.value_pct)));
    valueRow.appendChild(el("span", "indicator-percent", "%"));
    wrap.appendChild(valueRow);
    return wrap;
  }

  function buildAcousticFeatureCard(feature) {
    const wrap = el("div", "feature-card");
    wrap.appendChild(el("span", "feature-value", feature.value));
    wrap.appendChild(el("span", "feature-label", feature.label.toUpperCase()));
    return wrap;
  }

  function drawRadarChart(points) {
    const canvas = document.createElement("canvas");
    canvas.width = 480;
    canvas.height = 420;
    canvas.className = "radar-canvas";
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "Biomarker radar chart");
    const ctx = canvas.getContext("2d");
    const cx = canvas.width / 2;
    const cy = canvas.height / 2 - 10;
    const radius = 140;
    const n = points.length;
    const styles = getComputedStyle(document.documentElement);
    const gridColor = styles.getPropertyValue("--border").trim() || "#ccc";
    const fillColor = styles.getPropertyValue("--accent").trim() || "#0e9c8c";
    const textColor = styles.getPropertyValue("--muted").trim() || "#666";

    const angleFor = (i) => (Math.PI * 2 * i) / n - Math.PI / 2;

    // grid rings
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    for (let ring = 1; ring <= 4; ring++) {
      ctx.beginPath();
      for (let i = 0; i <= n; i++) {
        const a = angleFor(i % n);
        const r = (radius * ring) / 4;
        const x = cx + r * Math.cos(a);
        const y = cy + r * Math.sin(a);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // axis labels + spokes
    ctx.fillStyle = textColor;
    ctx.font = "12px -apple-system, sans-serif";
    points.forEach((p, i) => {
      const a = angleFor(i);
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + radius * Math.cos(a), cy + radius * Math.sin(a));
      ctx.stroke();

      const labelR = radius + 24;
      const lx = cx + labelR * Math.cos(a);
      const ly = cy + labelR * Math.sin(a);
      ctx.textAlign = Math.abs(Math.cos(a)) < 0.2 ? "center" : Math.cos(a) > 0 ? "left" : "right";
      ctx.textBaseline = Math.abs(Math.sin(a)) < 0.2 ? "middle" : Math.sin(a) > 0 ? "top" : "bottom";
      ctx.fillText(p.label, lx, ly);
    });

    // data polygon
    ctx.beginPath();
    points.forEach((p, i) => {
      const a = angleFor(i);
      const r = (radius * p.concern_pct) / 100;
      const x = cx + r * Math.cos(a);
      const y = cy + r * Math.sin(a);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.fillStyle = fillColor + "33";
    ctx.fill();
    ctx.strokeStyle = fillColor;
    ctx.lineWidth = 2;
    ctx.stroke();

    points.forEach((p, i) => {
      const a = angleFor(i);
      const r = (radius * p.concern_pct) / 100;
      ctx.beginPath();
      ctx.arc(cx + r * Math.cos(a), cy + r * Math.sin(a), 3.5, 0, Math.PI * 2);
      ctx.fillStyle = fillColor;
      ctx.fill();
    });

    return canvas;
  }

  function renderResults(data) {
    resultsPanel.innerHTML = "";
    resultsPanel.classList.remove("is-hidden");

    if (data.status !== "ok") {
      const note = el("p", "result-note", data.reason || "We couldn't complete your analysis.");
      resultsPanel.appendChild(note);
      resultsPanel.appendChild(buildTryAgainButton());
      return;
    }

    if (data.overall_score !== null && data.overall_score !== undefined) {
      resultsPanel.appendChild(buildOverallScoreCard(data.overall_score, data.summary));
    } else if (data.summary) {
      resultsPanel.appendChild(el("p", "result-summary", data.summary));
    }

    if (data.session) {
      resultsPanel.appendChild(el("p", "result-meta", formatSessionLine(data.session)));
    }

    if (data.quality_checks) {
      const strip = buildQualityChecksStrip(data.quality_checks);
      if (strip) resultsPanel.appendChild(strip);
    }

    const clinical = data.clinical || {};
    const clinicalKeys = Object.keys(clinical);
    if (clinicalKeys.length) {
      const clinicalGrid = el("div", "clinical-grid");
      for (const key of ["depression", "anxiety"]) {
        if (clinical[key]) clinicalGrid.appendChild(buildClinicalCard(clinical[key]));
      }
      resultsPanel.appendChild(clinicalGrid);
      resultsPanel.appendChild(
        el("p", "section-caption", "Acoustic estimates derived from voice features · not a clinical diagnosis")
      );
    }

    if (data.voice_tone) {
      resultsPanel.appendChild(buildVoiceToneCard(data.voice_tone));
    }

    const indicators = data.indicators || {};
    const indicatorKeys = Object.keys(indicators);
    if (indicatorKeys.length) {
      const indicatorGrid = el("div", "indicator-grid");
      indicatorKeys.forEach((key) => indicatorGrid.appendChild(buildIndicatorCard(indicators[key])));
      resultsPanel.appendChild(indicatorGrid);
      resultsPanel.appendChild(
        el("p", "section-caption", "Heuristic acoustic indicators — not validated clinical constructs")
      );
    }

    if (data.radar && data.radar.length >= 3) {
      const radarWrap = el("div", "radar-wrap");
      radarWrap.appendChild(el("h3", "section-heading", "Biomarker Radar"));
      radarWrap.appendChild(drawRadarChart(data.radar));
      radarWrap.appendChild(el("p", "section-caption", "Higher = more concern on that dimension"));
      resultsPanel.appendChild(radarWrap);
    }

    const features = data.acoustic_features || [];
    if (features.length) {
      const featureWrap = el("div", "feature-section");
      featureWrap.appendChild(el("h3", "section-heading", "Acoustic Voice Features"));
      const featureGrid = el("div", "feature-grid");
      features.forEach((f) => featureGrid.appendChild(buildAcousticFeatureCard(f)));
      featureWrap.appendChild(featureGrid);
      resultsPanel.appendChild(featureWrap);
    }

    const patterns = data.language_patterns;
    if (patterns && (patterns.negative_words?.length || patterns.positive_words?.length)) {
      if (patterns.negative_words?.length) {
        resultsPanel.appendChild(buildWordSection("Heavier-toned words noticed", patterns.negative_words, "chip-negative"));
      }
      if (patterns.positive_words?.length) {
        resultsPanel.appendChild(buildWordSection("Lighter-toned words noticed", patterns.positive_words, "chip-positive"));
      }
    }

    if (data.recommendations) {
      const rec = data.recommendations;
      const recWrap = el("div", "recommendations-box");
      recWrap.appendChild(el("h3", "section-heading", "Recommendations"));
      recWrap.appendChild(el("p", "recommendations-message", rec.message));
      const list = el("ul", "recommendations-list");
      (rec.actions || []).forEach((a) => list.appendChild(el("li", null, a)));
      recWrap.appendChild(list);
      recWrap.appendChild(el("p", "recommendations-followup", `Follow-up: re-test in ${rec.follow_up_days} days`));
      resultsPanel.appendChild(recWrap);
    }

    resultsPanel.appendChild(el("p", "result-note", data.disclaimer || ""));
    resultsPanel.appendChild(buildTryAgainButton());
  }

  function buildWordSection(title, words, chipClass) {
    const section = el("div", "word-section");
    section.appendChild(el("h3", null, title));
    const chips = el("div", "word-chips");
    words.forEach(([word, count]) => {
      chips.appendChild(el("span", `chip ${chipClass}`, `${word} · ${count}`));
    });
    section.appendChild(chips);
    return section;
  }

  function buildTryAgainButton() {
    const btn = el("button", "btn try-again-btn", "Try another recording");
    btn.type = "button";
    btn.addEventListener("click", resetToCapture);
    return btn;
  }

  function resetToCapture() {
    recordedBlob = null;
    recordedChunks = [];
    selectedFile = null;
    fileInput.value = "";
    fileNameEl.textContent = "";
    recordTimerEl.textContent = "00:00";
    updateAnalyzeEnabled();

    resultsPanel.classList.add("is-hidden");
    resultsPanel.innerHTML = "";
    statusPanel.classList.add("is-hidden");
    capturePanel.classList.remove("is-hidden");
  }
})();
