"use client";

import { useEffect, useRef, useState } from "react";
import type { SSEPayload } from "@/lib/api";

interface StepEntry {
  step: string;
  detail: string;
  status: string;
  pct?: number;
  elapsed_s?: number;
  ts: number; // local timestamp ms
}

export function SSEProgress({ event }: { event: SSEPayload | null }) {
  const [steps, setSteps] = useState<StepEntry[]>([]);
  const [startTime] = useState(() => Date.now());
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!event) {
      setSteps([]);
      return;
    }

    setSteps((prev) => {
      const entry: StepEntry = {
        step: event.step,
        detail: event.detail,
        status: event.status,
        pct: event.pct,
        elapsed_s: event.elapsed_s,
        ts: Date.now(),
      };

      // Replace if same step already exists and is still "active", otherwise append
      const idx = prev.findIndex((s) => s.step === event.step);
      if (idx >= 0) {
        const next = [...prev];
        next[idx] = entry;
        return next;
      }
      return [...prev, entry];
    });
  }, [event]);

  // Auto-scroll to bottom
  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [steps]);

  if (!event && steps.length === 0) return null;

  const isComplete = event?.step === "complete" && event?.status === "done";
  const isError = event?.status === "error";
  const currentPct = event?.pct;
  const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);

  return (
    <div style={{ padding: "8px 0" }}>
      {/* Progress bar */}
      {currentPct !== undefined && (
        <div style={{ marginBottom: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
            <span style={{
              fontSize: 10, fontWeight: 600,
              color: isError ? "var(--danger)" : isComplete ? "var(--success)" : "var(--text)",
            }}>
              {isComplete ? "Complete" : isError ? "Error" : `${currentPct}%`}
            </span>
            <span style={{ fontSize: 9, fontFamily: "var(--font-mono)", color: "var(--text-muted)" }}>
              {elapsed}s
            </span>
          </div>
          <div style={{ height: 3, background: "var(--divider)", borderRadius: 2, overflow: "hidden" }}>
            <div style={{
              height: "100%",
              width: `${currentPct}%`,
              background: isError ? "var(--danger)" : isComplete ? "var(--success)" : "var(--primary)",
              borderRadius: 2,
              transition: "width 0.3s ease",
            }} />
          </div>
        </div>
      )}

      {/* Step log */}
      <div
        ref={scrollRef}
        style={{
          maxHeight: 140, overflowY: "auto",
          background: "rgba(0,0,0,0.03)", borderRadius: 4, padding: "6px 8px",
          fontFamily: "var(--font-mono)", fontSize: 10, lineHeight: 1.6,
        }}
      >
        {steps.map((s, i) => {
          const icon = s.status === "done" ? "✓"
            : s.status === "error" ? "✗"
            : s.status === "active" ? "→"
            : "·";
          const color = s.status === "done" ? "var(--success)"
            : s.status === "error" ? "var(--danger)"
            : "var(--text)";
          const secsSinceStart = ((s.ts - startTime) / 1000).toFixed(1);

          return (
            <div key={`${s.step}-${i}`} style={{ display: "flex", gap: 6, color }}>
              <span style={{ flexShrink: 0, width: 10, textAlign: "center" }}>{icon}</span>
              <span style={{ flex: 1, color: s.status === "done" ? "var(--text-muted)" : "var(--text)" }}>
                {s.detail}
              </span>
              <span style={{ flexShrink: 0, color: "var(--text-muted)", fontSize: 9 }}>
                {s.elapsed_s ? `${s.elapsed_s.toFixed(1)}s` : `${secsSinceStart}s`}
              </span>
            </div>
          );
        })}
        {event?.status === "active" && (
          <div style={{ color: "var(--text-muted)", marginTop: 2 }}>
            <span style={{ animation: "pulse 1.5s ease-in-out infinite" }}>⏳</span>
            {" "}Working...
          </div>
        )}
      </div>
    </div>
  );
}
