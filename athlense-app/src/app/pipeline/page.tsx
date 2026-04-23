"use client";

import { useState } from "react";

const models3D = [
  { id: "sam3d-body", name: "SAM 3D Body", detail: "840M · 30-50ms · 24GB+" },
  { id: "sam-body4d", name: "SAM-Body4D", detail: "~2B · Offline · 24GB+" },
  { id: "multi-hmr", name: "Multi-HMR", detail: "~300M · ~100ms · 16GB+" },
];

const trackers = [
  { id: "bot-sort", name: "BoT-SORT", detail: "Best accuracy" },
  { id: "byte-track", name: "ByteTrack", detail: "Best speed" },
  { id: "oc-sort", name: "OC-SORT", detail: "Camera motion robust" },
];

const detectors = [
  { id: "yolo11", name: "YOLO11" },
  { id: "rtmdet", name: "RTMDet" },
  { id: "grounded-sam2", name: "Grounded SAM 2" },
];

const poseEstimators = [
  { id: "rtmpose", name: "RTMPose-L", kp: "133" },
  { id: "yolo-pose", name: "YOLO11-Pose", kp: "17" },
  { id: "vitpose", name: "ViTPose+", kp: "133" },
];

function RadioGroup({ label, items, selected, onChange }: {
  label: string;
  items: { id: string; name: string; detail?: string; kp?: string }[];
  selected: string;
  onChange: (id: string) => void;
}) {
  return (
    <div style={{ background: "var(--surface)", borderRadius: 6, padding: 14, boxShadow: "0 1px 3px rgba(0,0,0,0.04)" }}>
      <p style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)", marginBottom: 8 }}>
        {label}
      </p>
      <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
        {items.map((item) => (
          <label
            key={item.id}
            style={{
              display: "flex",
              alignItems: "center",
              gap: 8,
              padding: "7px 8px",
              borderRadius: 4,
              cursor: "pointer",
              background: selected === item.id ? "var(--hover)" : "transparent",
              transition: "background 0.15s",
            }}
          >
            <input
              type="radio"
              checked={selected === item.id}
              onChange={() => onChange(item.id)}
              style={{ accentColor: "var(--accent)", margin: 0 }}
            />
            <div style={{ flex: 1, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontSize: 11, fontWeight: 600, color: "var(--text)" }}>{item.name}</span>
              {item.detail && (
                <span style={{ fontSize: 10, color: "var(--text-muted)" }}>{item.detail}</span>
              )}
              {item.kp && (
                <span style={{ fontSize: 10, fontFamily: "var(--font-geist-mono)", color: "var(--text-muted)" }}>{item.kp}kp</span>
              )}
            </div>
          </label>
        ))}
      </div>
    </div>
  );
}

export default function PipelinePage() {
  const [model, setModel] = useState("sam3d-body");
  const [tracker, setTracker] = useState("bot-sort");
  const [detector, setDetector] = useState("yolo11");
  const [pose, setPose] = useState("rtmpose");
  const [status, setStatus] = useState<"idle" | "running" | "done">("idle");

  return (
    <div style={{ padding: 24, maxWidth: 1000, margin: "0 auto" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 20 }}>
        <div>
          <h1 style={{ fontSize: 18, fontWeight: 700, color: "var(--text)", letterSpacing: "-0.02em" }}>
            Pipeline
          </h1>
          <p style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>
            Configure SAM3D analysis pipeline
          </p>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span style={{ fontSize: 10, color: "var(--text-muted)" }}>{status}</span>
          {status === "idle" ? (
            <button
              onClick={() => setStatus("running")}
              style={{ padding: "6px 14px", borderRadius: 4, background: "var(--text)", color: "var(--surface)", fontSize: 11, fontWeight: 600, border: "none", cursor: "pointer" }}
            >
              Run Pipeline
            </button>
          ) : status === "running" ? (
            <button
              onClick={() => setStatus("done")}
              style={{ padding: "6px 14px", borderRadius: 4, background: "transparent", border: "1px solid var(--danger)", color: "var(--danger)", fontSize: 11, fontWeight: 600, cursor: "pointer" }}
            >
              Stop
            </button>
          ) : (
            <button
              onClick={() => setStatus("idle")}
              style={{ padding: "6px 14px", borderRadius: 4, background: "transparent", border: "1px solid var(--border)", color: "var(--text-secondary)", fontSize: 11, fontWeight: 600, cursor: "pointer" }}
            >
              Reset
            </button>
          )}
        </div>
      </div>

      {/* Pipeline steps */}
      <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 20, flexWrap: "wrap" }}>
        {["Video Input", "Detection", "Tracking", "2D Pose", "3D Mesh", "Biomechanics"].map((step, i, arr) => (
          <div key={step} style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5, padding: "3px 8px", borderRadius: 4, background: "var(--hover)", fontSize: 10, color: "var(--text-secondary)" }}>
              <span style={{ fontFamily: "var(--font-geist-mono)", fontWeight: 700, fontSize: 9, color: "var(--text-muted)" }}>{i + 1}</span>
              {step}
            </span>
            {i < arr.length - 1 && <span style={{ color: "var(--text-muted)", fontSize: 10 }}>→</span>}
          </div>
        ))}
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
        <RadioGroup label="3D Mesh Recovery Model" items={models3D} selected={model} onChange={setModel} />
        <RadioGroup label="Multi-Person Tracker" items={trackers} selected={tracker} onChange={setTracker} />
        <RadioGroup label="Person Detector" items={detectors} selected={detector} onChange={setDetector} />
        <RadioGroup label="2D Pose Estimator" items={poseEstimators} selected={pose} onChange={setPose} />
      </div>

      {/* Parameters */}
      <div style={{ background: "var(--surface)", borderRadius: 6, padding: 14, marginTop: 12, boxShadow: "0 1px 3px rgba(0,0,0,0.04)" }}>
        <p style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)", marginBottom: 10 }}>
          Parameters
        </p>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12 }}>
          {[
            { label: "Frame Sampling", type: "select", options: ["All frames", "Uniform FPS (10)", "Uniform FPS (5)", "Uniform count (30)"] },
            { label: "Confidence Threshold", type: "number", default: "0.5" },
            { label: "Max Persons", type: "number", default: "12" },
            { label: "Pose Grounding", type: "select", options: ["Enabled", "Disabled"] },
          ].map((param) => (
            <div key={param.label}>
              <label style={{ fontSize: 10, color: "var(--text-muted)", display: "block", marginBottom: 3 }}>{param.label}</label>
              {param.type === "select" ? (
                <select style={{ width: "100%", fontSize: 11, padding: "5px 8px", borderRadius: 4, border: "1px solid var(--border)", background: "var(--surface)", color: "var(--text)" }}>
                  {param.options!.map((o) => <option key={o}>{o}</option>)}
                </select>
              ) : (
                <input
                  type="number"
                  defaultValue={param.default}
                  style={{ width: "100%", fontSize: 11, fontFamily: "var(--font-geist-mono)", padding: "5px 8px", borderRadius: 4, border: "1px solid var(--border)", background: "var(--surface)", color: "var(--text)" }}
                />
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
