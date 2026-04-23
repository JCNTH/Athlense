"use client";

import { useCallback, useEffect, useState } from "react";
import {
  fetchBiomechanics, fetchRisks, fetchRunsForClip, fetchPersons,
  type TrackedPerson, type BiomechanicsFrame, type RiskEvent, type InferenceRun,
} from "@/lib/api";
import { Sparkline } from "@/components/Sparkline";

interface ComparePanelProps {
  runId: string;
  clipId: string;
  persons: TrackedPerson[];
  currentFrame: number;
  onSeekToFrame: (frame: number) => void;
}

const METRICS = [
  { key: "knee_valgus_l" as const, label: "L Knee Valgus", thresh: 12, above: true, unit: "°" },
  { key: "knee_valgus_r" as const, label: "R Knee Valgus", thresh: 12, above: true, unit: "°" },
  { key: "knee_flexion_l" as const, label: "L Knee Flexion", thresh: 30, above: false, unit: "°" },
  { key: "knee_flexion_r" as const, label: "R Knee Flexion", thresh: 30, above: false, unit: "°" },
  { key: "hip_abduction_l" as const, label: "Hip Abduction L", thresh: 25, above: true, unit: "°" },
  { key: "trunk_lateral_flexion" as const, label: "Trunk Lat Flex", thresh: 15, above: true, unit: "°" },
];

type MetricKey = typeof METRICS[number]["key"];

export function ComparePanel({ runId, clipId, persons, currentFrame, onSeekToFrame }: ComparePanelProps) {
  // Mode: same-run person comparison or cross-run
  const [mode, setMode] = useState<"persons" | "runs">("persons");

  // Person comparison state
  const [leftPerson, setLeftPerson] = useState(persons[0]?.person_id ?? 0);
  const [rightPerson, setRightPerson] = useState(persons[1]?.person_id ?? persons[0]?.person_id ?? 0);

  // Cross-run state
  const [otherRuns, setOtherRuns] = useState<InferenceRun[]>([]);
  const [otherRunId, setOtherRunId] = useState<string | null>(null);
  const [otherPersons, setOtherPersons] = useState<TrackedPerson[]>([]);
  const [otherPerson, setOtherPerson] = useState(0);

  // Data
  const [leftBio, setLeftBio] = useState<BiomechanicsFrame[]>([]);
  const [rightBio, setRightBio] = useState<BiomechanicsFrame[]>([]);
  const [leftRisks, setLeftRisks] = useState<RiskEvent[]>([]);
  const [rightRisks, setRightRisks] = useState<RiskEvent[]>([]);

  // Load other runs for this clip
  useEffect(() => {
    fetchRunsForClip(clipId)
      .then(({ runs }) => setOtherRuns(runs.filter((r) => r.id !== runId)))
      .catch((err) => console.warn("fetchRunsForClip failed:", err));
  }, [clipId, runId]);

  // Load other run's persons when selected
  useEffect(() => {
    if (!otherRunId) return;
    fetchPersons(otherRunId)
      .then(({ persons: p }) => {
        setOtherPersons(p);
        if (p.length > 0) setOtherPerson(p[0].person_id);
      })
      .catch((err) => console.warn("fetchPersons for other run failed:", err));
  }, [otherRunId]);

  // Load biomechanics data
  const loadData = useCallback(async () => {
    try {
      const leftRunId = runId;
      const leftPid = mode === "persons" ? leftPerson : leftPerson;
      const rightRunId = mode === "persons" ? runId : (otherRunId || runId);
      const rightPid = mode === "persons" ? rightPerson : otherPerson;

      const [lBio, rBio, lRisk, rRisk] = await Promise.all([
        fetchBiomechanics(leftRunId, leftPid),
        fetchBiomechanics(rightRunId, rightPid),
        fetchRisks(leftRunId, leftPid),
        fetchRisks(rightRunId, rightPid),
      ]);
      setLeftBio(lBio.frames);
      setRightBio(rBio.frames);
      setLeftRisks(lRisk.events);
      setRightRisks(rRisk.events);
    } catch (err) {
      console.warn("Compare data load failed:", err);
    }
  }, [runId, otherRunId, leftPerson, rightPerson, otherPerson, mode]);

  useEffect(() => { loadData(); }, [loadData]);

  // Compute deltas
  const deltas = METRICS.map((m) => {
    const leftVals = leftBio.map((b) => b[m.key] ?? 0);
    const rightVals = rightBio.map((b) => b[m.key] ?? 0);
    const leftPeak = m.above ? Math.max(...leftVals, 0) : Math.min(...leftVals, 999);
    const rightPeak = m.above ? Math.max(...rightVals, 0) : Math.min(...rightVals, 999);
    const delta = leftPeak - rightPeak;
    return { ...m, leftPeak, rightPeak, delta };
  });

  const leftPersonData = persons.find((p) => p.person_id === leftPerson);
  const rightPersonData = mode === "persons"
    ? persons.find((p) => p.person_id === rightPerson)
    : otherPersons.find((p) => p.person_id === otherPerson);

  const leftLabel = leftPersonData?.label || `P${leftPerson}`;
  const rightLabel = rightPersonData?.label || `P${mode === "persons" ? rightPerson : otherPerson}`;

  if (persons.length < 2 && otherRuns.length === 0) {
    return (
      <div style={{ padding: "40px 0", textAlign: "center" }}>
        <p style={{ fontSize: 13, color: "var(--text-muted)" }}>
          Need at least 2 persons or another inference run on this clip to compare.
        </p>
        <p style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 4 }}>
          Run analysis with different settings, or select a clip with multiple detected persons.
        </p>
      </div>
    );
  }

  return (
    <div>
      {/* Mode selector + person/run selectors */}
      <div style={{ display: "flex", gap: 12, alignItems: "flex-end", marginBottom: 16, flexWrap: "wrap" }}>
        {/* Mode toggle */}
        <div>
          <MiniLabel>Compare</MiniLabel>
          <div style={{ display: "flex", gap: 2, background: "var(--hover)", borderRadius: 5, padding: 2 }}>
            <ModeBtn active={mode === "persons"} onClick={() => setMode("persons")}>Persons</ModeBtn>
            <ModeBtn active={mode === "runs"} onClick={() => setMode("runs")} disabled={otherRuns.length === 0}>Runs</ModeBtn>
          </div>
        </div>

        {/* Left selector */}
        <div>
          <MiniLabel>{mode === "persons" ? "Person A" : "Person"}</MiniLabel>
          <select value={leftPerson} onChange={(e) => setLeftPerson(parseInt(e.target.value))} style={selStyle}>
            {persons.map((p) => (
              <option key={p.person_id} value={p.person_id}>
                {p.label || `Person ${p.person_id}`}
              </option>
            ))}
          </select>
        </div>

        <span style={{ fontSize: 13, color: "var(--text-muted)", fontWeight: 600, alignSelf: "center", paddingTop: 14 }}>vs</span>

        {/* Right selector */}
        {mode === "persons" ? (
          <div>
            <MiniLabel>Person B</MiniLabel>
            <select value={rightPerson} onChange={(e) => setRightPerson(parseInt(e.target.value))} style={selStyle}>
              {persons.map((p) => (
                <option key={p.person_id} value={p.person_id}>
                  {p.label || `Person ${p.person_id}`}
                </option>
              ))}
            </select>
          </div>
        ) : (
          <>
            <div>
              <MiniLabel>Other Run</MiniLabel>
              <select value={otherRunId || ""} onChange={(e) => setOtherRunId(e.target.value)} style={selStyle}>
                <option value="">Select run...</option>
                {otherRuns.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.model_name} · {r.frames_processed}f · {r.persons_detected}p
                  </option>
                ))}
              </select>
            </div>
            {otherPersons.length > 0 && (
              <div>
                <MiniLabel>Person</MiniLabel>
                <select value={otherPerson} onChange={(e) => setOtherPerson(parseInt(e.target.value))} style={selStyle}>
                  {otherPersons.map((p) => (
                    <option key={p.person_id} value={p.person_id}>
                      {p.label || `Person ${p.person_id}`}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </>
        )}
      </div>

      {/* Paired sparklines */}
      {leftBio.length > 0 && rightBio.length > 0 && (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 20 }}>
          {METRICS.slice(0, 4).map((m) => (
            <Sparkline
              key={m.key}
              data={leftBio.map((b) => b[m.key] ?? 0)}
              overlayData={rightBio.map((b) => b[m.key] ?? 0)}
              overlayColor={rightPersonData?.color || "var(--danger)"}
              overlayLabel={rightLabel}
              threshold={m.thresh}
              label={m.label}
              thresholdLabel={`${m.thresh}°`}
              dangerBelow={!m.above}
              currentFrame={currentFrame}
              width={240}
            />
          ))}
        </div>
      )}

      {/* Delta table */}
      <div style={{ background: "var(--surface)", borderRadius: 6, overflow: "hidden", boxShadow: "0 1px 4px rgba(0,0,0,0.03)", marginBottom: 16 }}>
        <div style={{ padding: "10px 14px", display: "flex", justifyContent: "space-between" }}>
          <span style={{ fontSize: 10, fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em" }}>
            Peak Values Comparison
          </span>
        </div>
        {/* Header */}
        <div style={{ display: "flex", padding: "6px 14px", borderTop: "1px solid var(--divider)", background: "var(--hover)" }}>
          <span style={{ flex: 1, fontSize: 10, fontWeight: 600, color: "var(--text-muted)" }}>Metric</span>
          <span style={{ width: 70, textAlign: "right", fontSize: 10, fontWeight: 600, color: leftPersonData?.color || "var(--primary)" }}>{leftLabel}</span>
          <span style={{ width: 70, textAlign: "right", fontSize: 10, fontWeight: 600, color: rightPersonData?.color || "var(--danger)" }}>{rightLabel}</span>
          <span style={{ width: 60, textAlign: "right", fontSize: 10, fontWeight: 600, color: "var(--text-muted)" }}>Delta</span>
        </div>
        {deltas.map((d) => {
          const isSignificant = Math.abs(d.delta) > d.thresh * 0.3;
          return (
            <div key={d.key} style={{
              display: "flex", alignItems: "center", padding: "7px 14px",
              borderTop: "1px solid var(--divider)",
              background: isSignificant ? "var(--danger-light)" : "transparent",
            }}>
              <span style={{ flex: 1, fontSize: 12, color: "var(--text-secondary)" }}>{d.label}</span>
              <span style={{ width: 70, textAlign: "right", fontSize: 12, fontFamily: "var(--font-mono)", color: "var(--text)" }}>
                {d.leftPeak === 999 ? "—" : `${d.leftPeak.toFixed(1)}°`}
              </span>
              <span style={{ width: 70, textAlign: "right", fontSize: 12, fontFamily: "var(--font-mono)", color: "var(--text)" }}>
                {d.rightPeak === 999 ? "—" : `${d.rightPeak.toFixed(1)}°`}
              </span>
              <span style={{
                width: 60, textAlign: "right", fontSize: 11, fontFamily: "var(--font-mono)", fontWeight: isSignificant ? 600 : 400,
                color: isSignificant ? "var(--danger)" : "var(--text-muted)",
              }}>
                {d.delta === 0 ? "—" : `${d.delta > 0 ? "+" : ""}${d.delta.toFixed(1)}°`}
              </span>
            </div>
          );
        })}
      </div>

      {/* Risk summary comparison */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
        <RiskSummaryCard label={leftLabel} color={leftPersonData?.color} risks={leftRisks} />
        <RiskSummaryCard label={rightLabel} color={rightPersonData?.color} risks={rightRisks} />
      </div>
    </div>
  );
}

// ── Micro components ──

function MiniLabel({ children }: { children: React.ReactNode }) {
  return (
    <p style={{ fontSize: 9, fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", marginBottom: 4 }}>
      {children}
    </p>
  );
}

function ModeBtn({ active, onClick, children, disabled }: { active: boolean; onClick: () => void; children: React.ReactNode; disabled?: boolean }) {
  return (
    <button onClick={onClick} disabled={disabled} style={{
      padding: "4px 12px", borderRadius: 4, border: "none", cursor: disabled ? "default" : "pointer",
      fontSize: 11, fontWeight: active ? 600 : 400, fontFamily: "inherit",
      background: active ? "var(--surface)" : "transparent",
      color: active ? "var(--text)" : "var(--text-muted)",
      opacity: disabled ? 0.4 : 1,
      boxShadow: active ? "0 1px 2px rgba(0,0,0,0.05)" : "none",
    }}>
      {children}
    </button>
  );
}

function RiskSummaryCard({ label, color, risks }: { label: string; color?: string | null; risks: RiskEvent[] }) {
  const high = risks.filter((r) => r.severity === "high").length;
  const medium = risks.filter((r) => r.severity === "medium").length;
  const low = risks.filter((r) => r.severity === "low").length;

  return (
    <div style={{ background: "var(--surface)", borderRadius: 6, padding: "12px 14px", boxShadow: "0 1px 4px rgba(0,0,0,0.03)" }}>
      <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 8 }}>
        <span style={{ width: 8, height: 8, borderRadius: "50%", background: color || "var(--primary)" }} />
        <span style={{ fontSize: 12, fontWeight: 600, color: "var(--text)" }}>{label}</span>
        <span style={{ fontSize: 10, fontFamily: "var(--font-mono)", color: "var(--text-muted)", marginLeft: "auto" }}>
          {risks.length} events
        </span>
      </div>
      <div style={{ display: "flex", gap: 8 }}>
        {[
          { count: high, label: "HIGH", color: "var(--danger)" },
          { count: medium, label: "MED", color: "#8a6e14" },
          { count: low, label: "LOW", color: "var(--text-muted)" },
        ].map((s) => (
          <div key={s.label} style={{ display: "flex", alignItems: "center", gap: 4 }}>
            <span style={{ fontSize: 14, fontWeight: 700, fontFamily: "var(--font-mono)", color: s.color }}>{s.count}</span>
            <span style={{ fontSize: 8, fontWeight: 600, color: s.color, textTransform: "uppercase" }}>{s.label}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

const selStyle: React.CSSProperties = {
  fontSize: 11, padding: "5px 8px", borderRadius: 4,
  border: "1px solid var(--divider)", background: "var(--surface)",
  color: "var(--text)", fontFamily: "inherit",
};
