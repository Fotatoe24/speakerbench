import { useState, useEffect, useRef, useMemo } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";
import {
  Mic,
  Square,
  Upload,
  Trash2,
  Download,
  Sparkles,
  RotateCcw,
} from "lucide-react";

const STORAGE_KEY = "speakerbench-state-v1";

const ARCHITECTURES = ["CNN", "RNN", "BiLSTM", "Hybrid"];
const DEFAULT_MODELS = [
  ...ARCHITECTURES.map((a, i) => ({
    id: `m${i + 1}`,
    name: `${a} (with emotion)`,
    condition: "with",
    auc: "",
  })),
  ...ARCHITECTURES.map((a, i) => ({
    id: `m${i + 5}`,
    name: `${a} (no emotion)`,
    condition: "without",
    auc: "",
  })),
];

function uid() {
  return Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
}

function predKey(modelId, sampleId) {
  return `${modelId}:${sampleId}`;
}

function computeMetrics(samples, predictions, modelId) {
  const rows = samples.filter(
    (s) => s.groundTruth && predictions[predKey(modelId, s.id)]
  );
  const total = rows.length;
  if (total === 0) return null;

  const labelSet = new Set();
  rows.forEach((s) => {
    labelSet.add(s.groundTruth);
    labelSet.add(predictions[predKey(modelId, s.id)]);
  });
  const labels = Array.from(labelSet).sort();

  const confusion = {};
  labels.forEach((a) => {
    confusion[a] = {};
    labels.forEach((p) => (confusion[a][p] = 0));
  });

  let correct = 0;
  rows.forEach((s) => {
    const pred = predictions[predKey(modelId, s.id)];
    confusion[s.groundTruth][pred] += 1;
    if (pred === s.groundTruth) correct += 1;
  });

  const perClass = labels
    .filter((label) => rows.some((s) => s.groundTruth === label))
    .map((label) => {
      let tp = 0,
        fp = 0,
        fn = 0;
      rows.forEach((s) => {
        const pred = predictions[predKey(modelId, s.id)];
        if (s.groundTruth === label && pred === label) tp += 1;
        else if (s.groundTruth !== label && pred === label) fp += 1;
        else if (s.groundTruth === label && pred !== label) fn += 1;
      });
      const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
      const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
      const f1 =
        precision + recall > 0
          ? (2 * precision * recall) / (precision + recall)
          : 0;
      const support = rows.filter((s) => s.groundTruth === label).length;
      return { label, precision, recall, f1, support };
    });

  const macroPrecision =
    perClass.reduce((s, c) => s + c.precision, 0) / (perClass.length || 1);
  const macroRecall =
    perClass.reduce((s, c) => s + c.recall, 0) / (perClass.length || 1);
  const macroF1 =
    perClass.reduce((s, c) => s + c.f1, 0) / (perClass.length || 1);

  return {
    total,
    correct,
    accuracy: correct / total,
    macroPrecision,
    macroRecall,
    macroF1,
    perClass,
    confusion,
    labels,
  };
}

function downloadFile(filename, content, type) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function formatTime(totalSeconds) {
  const m = Math.floor(totalSeconds / 60)
    .toString()
    .padStart(2, "0");
  const s = (totalSeconds % 60).toString().padStart(2, "0");
  return `${m}:${s}`;
}

export default function SpeakerBench() {
  const [tab, setTab] = useState("dataset");
  const [loaded, setLoaded] = useState(false);
  const [samples, setSamples] = useState([]);
  const [models, setModels] = useState(DEFAULT_MODELS);
  const [predictions, setPredictions] = useState({});
  const [isRecording, setIsRecording] = useState(false);
  const [recSeconds, setRecSeconds] = useState(0);
  const [selectedModelForMatrix, setSelectedModelForMatrix] = useState("m1");
  const [csvText, setCsvText] = useState("");
  const [csvMsg, setCsvMsg] = useState("");
  const [showCsvImport, setShowCsvImport] = useState(false);

  const mediaRecorderRef = useRef(null);
  const chunksRef = useRef([]);
  const streamRef = useRef(null);
  const canvasRef = useRef(null);
  const audioCtxRef = useRef(null);
  const analyserRef = useRef(null);
  const rafRef = useRef(null);
  const timerRef = useRef(null);

  // Load persisted state (metadata only — audio blobs are session-only)
  useEffect(() => {
    (async () => {
      try {
        const res = await window.storage.get(STORAGE_KEY, false);
        if (res && res.value) {
          const parsed = JSON.parse(res.value);
          if (parsed.samples) {
            setSamples(
              parsed.samples.map((s) => ({
                ...s,
                audioURL: null,
                hasAudio: false,
              }))
            );
          }
          if (parsed.models) {
            setModels(
              parsed.models.map((m, i) => ({
                condition: DEFAULT_MODELS[i]?.condition ?? "with",
                auc: "",
                ...m,
              }))
            );
          }
          if (parsed.predictions) setPredictions(parsed.predictions);
        }
      } catch (e) {
        // nothing saved yet
      }
      setLoaded(true);
    })();
  }, []);

  useEffect(() => {
    if (!loaded) return;
    const persistSamples = samples.map(({ audioURL, hasAudio, ...rest }) => rest);
    (async () => {
      try {
        await window.storage.set(
          STORAGE_KEY,
          JSON.stringify({ samples: persistSamples, models, predictions }),
          false
        );
      } catch (e) {
        console.error("Failed to save SpeakerBench state:", e);
      }
    })();
  }, [samples, models, predictions, loaded]);

  const speakerSuggestions = useMemo(() => {
    const set = new Set();
    samples.forEach((s) => s.groundTruth && set.add(s.groundTruth));
    Object.values(predictions).forEach((p) => p && set.add(p));
    return Array.from(set).sort();
  }, [samples, predictions]);

  function addSampleFromSource(url, name) {
    setSamples((prev) => [
      ...prev,
      {
        id: uid(),
        name: name || `Sample ${prev.length + 1}`,
        groundTruth: "",
        audioURL: url,
        hasAudio: true,
        createdAt: Date.now(),
      },
    ]);
  }

  async function startRecording() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      recorder.onstop = () => {
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });
        const url = URL.createObjectURL(blob);
        addSampleFromSource(url, `Recording — ${new Date().toLocaleTimeString()}`);
        stream.getTracks().forEach((t) => t.stop());
      };
      recorder.start();
      mediaRecorderRef.current = recorder;
      setIsRecording(true);
      setRecSeconds(0);
      timerRef.current = setInterval(() => setRecSeconds((s) => s + 1), 1000);

      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      const audioCtx = new AudioContextClass();
      audioCtxRef.current = audioCtx;
      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 128;
      source.connect(analyser);
      analyserRef.current = analyser;
      drawLiveWaveform();
    } catch (e) {
      alert("Microphone access failed: " + e.message);
    }
  }

  function drawLiveWaveform() {
    const canvas = canvasRef.current;
    const analyser = analyserRef.current;
    if (!canvas || !analyser) return;
    const ctx = canvas.getContext("2d");
    const bufferLength = analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);
    const barCount = 40;

    function draw() {
      rafRef.current = requestAnimationFrame(draw);
      analyser.getByteFrequencyData(dataArray);
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);
      const step = Math.max(1, Math.floor(bufferLength / barCount));
      const barWidth = w / barCount;
      for (let i = 0; i < barCount; i++) {
        const v = dataArray[i * step] / 255;
        const barH = Math.max(3, v * h);
        ctx.fillStyle = "#4ee6c4";
        ctx.fillRect(i * barWidth + 1, h - barH, barWidth - 2, barH);
      }
    }
    draw();
  }

  function stopRecording() {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
    setIsRecording(false);
    if (timerRef.current) clearInterval(timerRef.current);
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    if (audioCtxRef.current) audioCtxRef.current.close().catch(() => {});
    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
  }

  function handleUpload(e) {
    const files = Array.from(e.target.files || []);
    files.forEach((file) => {
      const url = URL.createObjectURL(file);
      addSampleFromSource(url, file.name.replace(/\.[^/.]+$/, ""));
    });
    e.target.value = "";
  }

  function updateSample(id, patch) {
    setSamples((prev) => prev.map((s) => (s.id === id ? { ...s, ...patch } : s)));
  }

  function deleteSample(id) {
    setSamples((prev) => prev.filter((s) => s.id !== id));
    setPredictions((prev) => {
      const next = { ...prev };
      Object.keys(next).forEach((k) => {
        if (k.endsWith(":" + id)) delete next[k];
      });
      return next;
    });
  }

  function updateModelName(id, name) {
    setModels((prev) => prev.map((m) => (m.id === id ? { ...m, name } : m)));
  }

  function updateModelAuc(id, auc) {
    setModels((prev) => prev.map((m) => (m.id === id ? { ...m, auc } : m)));
  }

  function setPrediction(modelId, sampleId, value) {
    setPredictions((prev) => ({ ...prev, [predKey(modelId, sampleId)]: value }));
  }

  function parseCsvImport() {
    const lines = csvText
      .split("\n")
      .map((l) => l.trim())
      .filter(Boolean);
    let count = 0;
    let errors = 0;
    const next = { ...predictions };
    lines.forEach((line) => {
      const parts = line.split(",").map((p) => p.trim());
      if (parts.length < 3) {
        errors += 1;
        return;
      }
      const [sampleName, modelName, label] = parts;
      const sample = samples.find(
        (s) => s.name.toLowerCase() === sampleName.toLowerCase()
      );
      const model = models.find(
        (m) => m.name.toLowerCase() === modelName.toLowerCase()
      );
      if (!sample || !model || !label) {
        errors += 1;
        return;
      }
      next[predKey(model.id, sample.id)] = label;
      count += 1;
    });
    setPredictions(next);
    setCsvMsg(
      `Imported ${count} prediction${count === 1 ? "" : "s"}.${
        errors ? ` ${errors} line(s) skipped (no matching sample/model).` : ""
      }`
    );
  }

  const modelMetrics = useMemo(
    () => models.map((m) => ({ model: m, metrics: computeMetrics(samples, predictions, m.id) })),
    [models, samples, predictions]
  );

  const bestAccuracy = Math.max(
    0,
    ...modelMetrics.filter((x) => x.metrics).map((x) => x.metrics.accuracy)
  );

  const chartData = modelMetrics.map(({ model, metrics }) => ({
    name: model.name,
    condition: model.condition,
    accuracy: metrics ? Math.round(metrics.accuracy * 1000) / 10 : 0,
  }));

  const rankedModels = [...modelMetrics]
    .filter((x) => x.metrics)
    .sort((a, b) => b.metrics.accuracy - a.metrics.accuracy);

  function exportJSON() {
    const payload = modelMetrics.map(({ model, metrics }) => ({
      model: model.name,
      condition: model.condition,
      auc: model.auc || null,
      metrics,
    }));
    downloadFile(
      "speakerbench-results.json",
      JSON.stringify(payload, null, 2),
      "application/json"
    );
  }

  function exportCSV() {
    const rows = [
      [
        "Model",
        "Condition",
        "Samples Evaluated",
        "Correct",
        "Accuracy %",
        "Macro Precision",
        "Macro Recall",
        "Macro F1",
        "AUC-ROC",
      ],
    ];
    modelMetrics.forEach(({ model, metrics }) => {
      const condLabel = model.condition === "with" ? "With emotion" : "No emotion";
      if (!metrics) {
        rows.push([model.name, condLabel, "0", "0", "-", "-", "-", "-", model.auc || "-"]);
        return;
      }
      rows.push([
        model.name,
        condLabel,
        String(metrics.total),
        String(metrics.correct),
        (metrics.accuracy * 100).toFixed(1),
        metrics.macroPrecision.toFixed(3),
        metrics.macroRecall.toFixed(3),
        metrics.macroF1.toFixed(3),
        model.auc || "-",
      ]);
    });
    const csv = rows.map((r) => r.join(",")).join("\n");
    downloadFile("speakerbench-results.csv", csv, "text/csv");
  }

  async function resetAll() {
    if (!confirm("Clear all samples, model names, and predictions? This cannot be undone."))
      return;
    setSamples([]);
    setModels(DEFAULT_MODELS.map((m) => ({ ...m })));
    setPredictions({});
    try {
      await window.storage.delete(STORAGE_KEY, false);
    } catch (e) {
      // ignore
    }
  }

  const selectedMetrics = modelMetrics.find(
    (x) => x.model.id === selectedModelForMatrix
  )?.metrics;
  const maxConfCell = selectedMetrics
    ? Math.max(
        1,
        ...selectedMetrics.labels.flatMap((a) =>
          selectedMetrics.labels.map((p) => selectedMetrics.confusion[a][p])
        )
      )
    : 1;

  return (
    <div className="sb-root">
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;700&display=swap');

        .sb-root {
          --bg: #0a0f14;
          --surface: #121a22;
          --surface-2: #182029;
          --border: #253340;
          --text: #dfe8ef;
          --text-dim: #8194a3;
          --signal: #4ee6c4;
          --signal-dim: rgba(78,230,196,0.14);
          --violet: #8f7fe8;
          --warn: #f4b860;
          --mismatch: #ef6461;

          font-family: 'Inter', -apple-system, sans-serif;
          background: var(--bg);
          color: var(--text);
          min-height: 100%;
          border-radius: 14px;
          overflow: hidden;
        }
        .sb-root * { box-sizing: border-box; }
        .sb-mono { font-family: 'JetBrains Mono', ui-monospace, monospace; }

        .sb-header {
          display: flex; align-items: center; justify-content: space-between;
          gap: 16px; padding: 22px 26px;
          background: linear-gradient(180deg, var(--surface), var(--bg));
          border-bottom: 1px solid var(--border);
          flex-wrap: wrap;
        }
        .sb-brand { display: flex; align-items: center; gap: 16px; }
        .sb-title {
          font-family: 'Space Grotesk', sans-serif; font-weight: 700;
          font-size: 20px; letter-spacing: 0.02em; color: var(--text);
        }
        .sb-subtitle { font-size: 12.5px; color: var(--text-dim); margin-top: 2px; }
        .sb-wave { display: flex; align-items: flex-end; gap: 3px; height: 30px; }
        .sb-wave i {
          display: block; width: 4px; border-radius: 3px;
          background: var(--signal);
          animation: sb-idle 1.2s ease-in-out infinite;
        }
        .sb-wave i:nth-child(1) { height: 40%; animation-delay: 0s; }
        .sb-wave i:nth-child(2) { height: 80%; animation-delay: 0.15s; }
        .sb-wave i:nth-child(3) { height: 55%; animation-delay: 0.3s; }
        .sb-wave i:nth-child(4) { height: 95%; animation-delay: 0.45s; }
        .sb-wave i:nth-child(5) { height: 65%; animation-delay: 0.6s; }
        @keyframes sb-idle { 0%, 100% { transform: scaleY(0.55); } 50% { transform: scaleY(1); } }
        @media (prefers-reduced-motion: reduce) { .sb-wave i { animation: none; } }

        .sb-headstats { display: flex; gap: 18px; font-size: 12px; color: var(--text-dim); }
        .sb-headstats b { color: var(--text); font-weight: 600; }

        .sb-tabs {
          display: flex; gap: 4px; padding: 12px 26px 0;
          background: var(--bg); border-bottom: 1px solid var(--border);
        }
        .sb-tab {
          padding: 10px 18px; font-size: 13.5px; font-weight: 600;
          background: none; border: none; color: var(--text-dim);
          cursor: pointer; border-radius: 8px 8px 0 0; position: relative;
          transition: color .15s;
        }
        .sb-tab:hover { color: var(--text); }
        .sb-tab.active { color: var(--signal); }
        .sb-tab.active::after {
          content: ''; position: absolute; left: 10px; right: 10px; bottom: -1px;
          height: 2px; background: var(--signal); border-radius: 2px;
        }
        .sb-tab:focus-visible { outline: 2px solid var(--signal); outline-offset: 2px; }

        .sb-main { padding: 24px 26px 40px; }

        .sb-panel {
          background: var(--surface); border: 1px solid var(--border);
          border-radius: 14px; padding: 22px;
        }
        .sb-panel + .sb-panel { margin-top: 18px; }
        .sb-panel-title {
          font-family: 'Space Grotesk', sans-serif; font-size: 14.5px; font-weight: 700;
          margin-bottom: 4px; display: flex; align-items: center; gap: 8px;
        }
        .sb-panel-desc { font-size: 12.5px; color: var(--text-dim); margin-bottom: 16px; }

        .sb-record-row { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
        .sb-btn {
          display: inline-flex; align-items: center; gap: 8px;
          padding: 10px 18px; border-radius: 10px; font-size: 13px; font-weight: 600;
          border: 1px solid var(--border); background: var(--surface-2); color: var(--text);
          cursor: pointer; transition: border-color .15s, background .15s;
        }
        .sb-btn:hover { border-color: var(--signal); }
        .sb-btn:focus-visible { outline: 2px solid var(--signal); outline-offset: 2px; }
        .sb-btn.primary { background: var(--signal); color: #05201b; border-color: var(--signal); }
        .sb-btn.primary:hover { opacity: 0.92; }
        .sb-btn.danger { color: var(--mismatch); }
        .sb-btn.danger:hover { border-color: var(--mismatch); }
        .sb-btn.rec { background: var(--mismatch); color: #2a0805; border-color: var(--mismatch); }

        .sb-canvas-wrap {
          flex: 1; min-width: 220px; height: 44px; background: var(--bg);
          border: 1px solid var(--border); border-radius: 8px; overflow: hidden;
        }
        .sb-rectime { font-size: 12.5px; color: var(--mismatch); }

        input[type="file"] { display: none; }

        .sb-sample-list { margin-top: 18px; display: flex; flex-direction: column; gap: 10px; }
        .sb-sample-row {
          display: grid; grid-template-columns: 1.4fr 1.4fr 1.6fr auto;
          gap: 12px; align-items: center; padding: 12px 14px;
          background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px;
        }
        .sb-sample-name { font-size: 13.5px; font-weight: 600; }
        .sb-sample-name input {
          width: 100%; background: none; border: none; color: var(--text);
          font-size: 13.5px; font-weight: 600; font-family: inherit;
        }
        .sb-input {
          width: 100%; padding: 7px 10px; border-radius: 7px; font-size: 13px;
          background: var(--bg); border: 1px solid var(--border); color: var(--text);
          font-family: inherit;
        }
        .sb-input:focus-visible, .sb-input:focus { outline: 2px solid var(--signal); outline-offset: 1px; }
        .sb-empty {
          text-align: center; padding: 40px 20px; color: var(--text-dim); font-size: 13px;
        }

        .sb-table-wrap { overflow-x: auto; border-radius: 10px; border: 1px solid var(--border); }
        table.sb-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
        table.sb-table th, table.sb-table td {
          padding: 9px 12px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap;
        }
        table.sb-table thead th {
          background: var(--surface-2); position: sticky; top: 0; font-weight: 600; color: var(--text-dim);
        }
        table.sb-table td input {
          width: 130px; padding: 6px 8px; border-radius: 6px; font-size: 12.5px;
          background: var(--bg); border: 1px solid var(--border); color: var(--text); font-family: inherit;
        }
        table.sb-table td.gt-cell { color: var(--signal); font-weight: 600; }

        .sb-csv-toggle { font-size: 12px; color: var(--signal); background: none; border: none; cursor: pointer; margin-top: 12px; }
        .sb-csv-box { margin-top: 10px; }
        .sb-csv-box textarea {
          width: 100%; min-height: 100px; background: var(--bg); border: 1px solid var(--border);
          border-radius: 8px; color: var(--text); font-family: 'JetBrains Mono', monospace; font-size: 12px; padding: 10px;
        }
        .sb-csv-msg { font-size: 12px; color: var(--text-dim); margin-top: 8px; }

        .sb-grid8 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }
        @media (max-width: 900px) { .sb-grid8 { grid-template-columns: repeat(2, 1fr); } }
        @media (max-width: 520px) { .sb-grid8 { grid-template-columns: 1fr; } }

        .sb-mcard {
          background: var(--surface-2); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
        }
        .sb-mcard.best { border-color: var(--signal); box-shadow: 0 0 0 1px var(--signal-dim); }
        .sb-mcard-name { font-size: 13px; font-weight: 700; margin-bottom: 8px; }
        .sb-mcard-acc { font-family: 'JetBrains Mono', monospace; font-size: 24px; font-weight: 700; }
        .sb-bar { height: 6px; border-radius: 6px; background: var(--bg); margin: 10px 0; overflow: hidden; }
        .sb-bar-fill { height: 100%; border-radius: 6px; background: var(--signal); }
        .sb-mcard-sub { font-size: 11px; color: var(--text-dim); display: flex; justify-content: space-between; }
        .sb-mcard-empty { color: var(--text-dim); font-size: 12px; padding: 18px 0; text-align: center; }
        .sb-group-label {
          font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em;
          color: var(--text-dim); margin-bottom: 10px;
        }
        .sb-auc-row {
          display: flex; align-items: center; justify-content: space-between; gap: 8px;
          margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--border);
        }
        .sb-auc-row label { font-size: 11px; color: var(--text-dim); }
        .sb-auc-input {
          width: 64px; padding: 5px 7px; border-radius: 6px; font-size: 12px; text-align: right;
          background: var(--bg); border: 1px solid var(--border); color: var(--text); font-family: 'JetBrains Mono', monospace;
        }
        .sb-legend { display: flex; gap: 18px; margin-bottom: 14px; font-size: 12px; color: var(--text-dim); }
        .sb-legend span { display: inline-flex; align-items: center; gap: 6px; }
        .sb-legend i { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
        .sb-rank-condition {
          font-size: 10.5px; padding: 2px 8px; border-radius: 20px; margin-left: 8px;
          background: var(--surface-2); color: var(--text-dim); border: 1px solid var(--border);
        }

        .sb-rank-row {
          display: flex; align-items: center; justify-content: space-between;
          padding: 10px 4px; border-bottom: 1px solid var(--border); font-size: 13px;
        }
        .sb-rank-row:last-child { border-bottom: none; }
        .sb-rank-pos { font-family: 'JetBrains Mono', monospace; color: var(--text-dim); width: 26px; }

        .sb-conf-select {
          padding: 7px 10px; border-radius: 8px; background: var(--surface-2);
          border: 1px solid var(--border); color: var(--text); font-size: 13px; font-family: inherit;
        }
        .sb-conf-table { margin-top: 14px; border-collapse: collapse; font-size: 11.5px; }
        .sb-conf-table th, .sb-conf-table td { padding: 6px 9px; text-align: center; border: 1px solid var(--border); }
        .sb-conf-table th { color: var(--text-dim); font-weight: 600; background: var(--surface-2); }
        .sb-conf-table td.diag { font-weight: 700; color: #05201b; }

        .sb-export-row { display: flex; gap: 10px; margin-top: 18px; flex-wrap: wrap; }
        .sb-footer-reset { display: flex; justify-content: flex-end; padding: 0 26px 22px; }
      `}</style>

      <header className="sb-header">
        <div className="sb-brand">
          <span className="sb-wave" aria-hidden="true">
            <i></i><i></i><i></i><i></i><i></i>
          </span>
          <div>
            <div className="sb-title">SPEAKERBENCH</div>
            <div className="sb-subtitle">
              Real vs. Fake Voice Detection — CNN / RNN / BiLSTM / Hybrid, with &amp; without emotion features
            </div>
          </div>
        </div>
        <div className="sb-headstats">
          <span><b>{samples.length}</b> sample{samples.length !== 1 ? "s" : ""}</span>
          <span><b>{models.length}</b> models</span>
          <span><b>{Object.keys(predictions).length}</b> predictions logged</span>
        </div>
      </header>

      <nav className="sb-tabs">
        {[
          { id: "dataset", label: "Dataset" },
          { id: "predictions", label: "Predictions" },
          { id: "results", label: "Results" },
        ].map((t) => (
          <button
            key={t.id}
            className={`sb-tab ${tab === t.id ? "active" : ""}`}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </nav>

      <main className="sb-main">
        {tab === "dataset" && (
          <>
            <div className="sb-panel">
              <div className="sb-panel-title"><Mic size={16} /> Capture audio</div>
              <div className="sb-panel-desc">
                Record directly from your mic, or upload existing voice clips (RAVDESS / FoR or your own). Each sample needs a ground-truth label — "real" or "fake" — before it can be scored.
              </div>
              <div className="sb-record-row">
                {!isRecording ? (
                  <button className="sb-btn primary" onClick={startRecording}>
                    <Mic size={15} /> Start recording
                  </button>
                ) : (
                  <button className="sb-btn rec" onClick={stopRecording}>
                    <Square size={15} /> Stop ({formatTime(recSeconds)})
                  </button>
                )}
                <div className="sb-canvas-wrap">
                  <canvas ref={canvasRef} width={600} height={44} style={{ width: "100%", height: "100%" }} />
                </div>
                <label className="sb-btn" htmlFor="sb-upload">
                  <Upload size={15} /> Upload audio file(s)
                </label>
                <input
                  id="sb-upload"
                  type="file"
                  accept="audio/*"
                  multiple
                  onChange={handleUpload}
                />
              </div>
            </div>

            <div className="sb-panel">
              <div className="sb-panel-title">Samples</div>
              <div className="sb-panel-desc">
                Name each sample and enter the true speaker (ground truth). Audio playback is only available for the current session — labels and predictions are saved automatically.
              </div>

              {samples.length === 0 ? (
                <div className="sb-empty">No samples yet. Record or upload audio above to get started.</div>
              ) : (
                <div className="sb-sample-list">
                  {samples.map((s) => (
                    <div className="sb-sample-row" key={s.id}>
                      <div className="sb-sample-name">
                        <input
                          value={s.name}
                          onChange={(e) => updateSample(s.id, { name: e.target.value })}
                        />
                      </div>
                      <input
                        className="sb-input"
                        placeholder="real or fake"
                        list="sb-speaker-list"
                        value={s.groundTruth}
                        onChange={(e) => updateSample(s.id, { groundTruth: e.target.value })}
                      />
                      {s.hasAudio && s.audioURL ? (
                        <audio controls src={s.audioURL} style={{ width: "100%", height: 32 }} />
                      ) : (
                        <span style={{ fontSize: 12, color: "var(--text-dim)" }}>
                          Audio not restored after reload
                        </span>
                      )}
                      <button className="sb-btn danger" onClick={() => deleteSample(s.id)} aria-label={`Delete ${s.name}`}>
                        <Trash2 size={14} />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </>
        )}

        {tab === "predictions" && (
          <div className="sb-panel">
            <div className="sb-panel-title"><Sparkles size={16} /> Model predictions</div>
            <div className="sb-panel-desc">
              Rename each model, then enter what each one predicted for every sample. Run your models externally and transcribe results here, or bulk-import below.
            </div>

            {samples.length === 0 ? (
              <div className="sb-empty">Add samples in the Dataset tab first.</div>
            ) : (
              <div className="sb-table-wrap">
                <table className="sb-table">
                  <thead>
                    <tr>
                      <th>Sample</th>
                      <th>Ground truth</th>
                      {models.map((m) => (
                        <th key={m.id}>
                          <input
                            className="sb-input"
                            style={{ width: 120, fontWeight: 600 }}
                            value={m.name}
                            onChange={(e) => updateModelName(m.id, e.target.value)}
                          />
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {samples.map((s) => (
                      <tr key={s.id}>
                        <td>{s.name}</td>
                        <td className="gt-cell">{s.groundTruth || "—"}</td>
                        {models.map((m) => (
                          <td key={m.id}>
                            <input
                              list="sb-speaker-list"
                              placeholder="predicted"
                              value={predictions[predKey(m.id, s.id)] || ""}
                              onChange={(e) => setPrediction(m.id, s.id, e.target.value)}
                            />
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <button className="sb-csv-toggle" onClick={() => setShowCsvImport((v) => !v)}>
              {showCsvImport ? "Hide bulk import" : "Bulk import predictions (CSV)"}
            </button>
            {showCsvImport && (
              <div className="sb-csv-box">
                <div className="sb-panel-desc" style={{ marginBottom: 8 }}>
                  One row per line: <span className="sb-mono">sample_name, model_name, predicted_label</span>
                </div>
                <textarea
                  value={csvText}
                  onChange={(e) => setCsvText(e.target.value)}
                  placeholder={"Recording 1, Model 1, Speaker A\nRecording 1, Model 2, Speaker B"}
                />
                <div style={{ marginTop: 10 }}>
                  <button className="sb-btn primary" onClick={parseCsvImport}>Import predictions</button>
                </div>
                {csvMsg && <div className="sb-csv-msg">{csvMsg}</div>}
              </div>
            )}
          </div>
        )}

        {tab === "results" && (
          <>
            <div className="sb-panel">
              <div className="sb-panel-title">Model accuracy overview</div>
              <div className="sb-panel-desc">
                Accuracy against your ground-truth labels, computed only from samples that have both a ground truth and a prediction for that model. AUC-ROC comes from probability scores your models produce — paste it in manually from your notebook's evaluation output.
              </div>

              {[
                { key: "with", label: "With emotion features" },
                { key: "without", label: "Without emotion features" },
              ].map((group) => (
                <div key={group.key} style={{ marginBottom: 18 }}>
                  <div className="sb-group-label">{group.label}</div>
                  <div className="sb-grid8">
                    {modelMetrics
                      .filter(({ model }) => model.condition === group.key)
                      .map(({ model, metrics }) => {
                        const isBest = metrics && metrics.accuracy === bestAccuracy && bestAccuracy > 0;
                        return (
                          <div className={`sb-mcard ${isBest ? "best" : ""}`} key={model.id}>
                            <div className="sb-mcard-name">{model.name}</div>
                            {metrics ? (
                              <>
                                <div className="sb-mcard-acc">{(metrics.accuracy * 100).toFixed(1)}%</div>
                                <div className="sb-bar">
                                  <div className="sb-bar-fill" style={{ width: `${metrics.accuracy * 100}%` }} />
                                </div>
                                <div className="sb-mcard-sub">
                                  <span>{metrics.correct}/{metrics.total} correct</span>
                                  <span>F1 {(metrics.macroF1 * 100).toFixed(0)}%</span>
                                </div>
                              </>
                            ) : (
                              <div className="sb-mcard-empty">No predictions logged yet</div>
                            )}
                            <div className="sb-auc-row">
                              <label htmlFor={`auc-${model.id}`}>AUC-ROC</label>
                              <input
                                id={`auc-${model.id}`}
                                className="sb-auc-input"
                                placeholder="0.00–1.00"
                                value={model.auc}
                                onChange={(e) => updateModelAuc(model.id, e.target.value)}
                              />
                            </div>
                          </div>
                        );
                      })}
                  </div>
                </div>
              ))}
            </div>

            <div className="sb-panel">
              <div className="sb-panel-title">Accuracy comparison</div>
              <div className="sb-legend">
                <span><i style={{ background: "#4ee6c4" }}></i> With emotion features</span>
                <span><i style={{ background: "#8f7fe8" }}></i> Without emotion features</span>
              </div>
              <ResponsiveContainer width="100%" height={280}>
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#253340" />
                  <XAxis dataKey="name" tick={{ fontSize: 10, fill: "#8194a3" }} interval={0} angle={-20} textAnchor="end" height={60} />
                  <YAxis tick={{ fontSize: 11, fill: "#8194a3" }} unit="%" domain={[0, 100]} />
                  <Tooltip
                    contentStyle={{ background: "#182029", border: "1px solid #253340", borderRadius: 8, fontSize: 12 }}
                    formatter={(v) => [`${v}%`, "Accuracy"]}
                  />
                  <Bar dataKey="accuracy" radius={[6, 6, 0, 0]}>
                    {chartData.map((entry, i) => (
                      <Cell key={i} fill={entry.condition === "with" ? "#4ee6c4" : "#8f7fe8"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="sb-panel">
              <div className="sb-panel-title">Ranking</div>
              {rankedModels.length === 0 ? (
                <div className="sb-empty">No scored models yet.</div>
              ) : (
                rankedModels.map((x, i) => (
                  <div className="sb-rank-row" key={x.model.id}>
                    <span className="sb-rank-pos">#{i + 1}</span>
                    <span style={{ flex: 1, marginLeft: 10 }}>
                      {x.model.name}
                      <span className="sb-rank-condition">
                        {x.model.condition === "with" ? "w/ emotion" : "no emotion"}
                      </span>
                    </span>
                    <span className="sb-mono">{(x.metrics.accuracy * 100).toFixed(1)}%</span>
                  </div>
                ))
              )}
            </div>

            <div className="sb-panel">
              <div className="sb-panel-title">Confusion matrix</div>
              <div className="sb-panel-desc">Rows are the true speaker, columns are what the model predicted.</div>
              <select
                className="sb-conf-select"
                value={selectedModelForMatrix}
                onChange={(e) => setSelectedModelForMatrix(e.target.value)}
              >
                {models.map((m) => (
                  <option key={m.id} value={m.id}>{m.name}</option>
                ))}
              </select>

              {selectedMetrics ? (
                <table className="sb-conf-table">
                  <thead>
                    <tr>
                      <th></th>
                      {selectedMetrics.labels.map((p) => <th key={p}>{p}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {selectedMetrics.labels.map((a) => (
                      <tr key={a}>
                        <th>{a}</th>
                        {selectedMetrics.labels.map((p) => {
                          const count = selectedMetrics.confusion[a][p];
                          const opacity = count === 0 ? 0 : 0.25 + 0.6 * (count / maxConfCell);
                          const isDiag = a === p;
                          return (
                            <td
                              key={p}
                              className={isDiag ? "diag" : ""}
                              style={{
                                background: isDiag
                                  ? `rgba(78,230,196,${opacity})`
                                  : `rgba(239,100,97,${opacity})`,
                              }}
                            >
                              {count}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <div className="sb-empty">No scored predictions yet for this model.</div>
              )}

              <div className="sb-export-row">
                <button className="sb-btn" onClick={exportCSV}><Download size={14} /> Export results (CSV)</button>
                <button className="sb-btn" onClick={exportJSON}><Download size={14} /> Export results (JSON)</button>
              </div>
            </div>
          </>
        )}
      </main>

      <datalist id="sb-speaker-list">
        {speakerSuggestions.map((s) => <option value={s} key={s} />)}
      </datalist>

      <div className="sb-footer-reset">
        <button className="sb-btn danger" onClick={resetAll}>
          <RotateCcw size={14} /> Reset all data
        </button>
      </div>
    </div>
  );
}
