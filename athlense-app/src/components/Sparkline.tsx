"use client";

interface SparklineProps {
  data: number[];
  threshold?: number;
  label: string;
  width?: number;
  height?: number;
  currentFrame?: number;
  thresholdLabel?: string;
  dangerBelow?: boolean;
  /** Optional second data series for comparison overlay */
  overlayData?: number[];
  overlayColor?: string;
  overlayLabel?: string;
}

export function Sparkline({
  data,
  threshold,
  label,
  width = 280,
  height = 44,
  currentFrame,
  thresholdLabel,
  dangerBelow,
  overlayData,
  overlayColor = "var(--danger)",
  overlayLabel,
}: SparklineProps) {
  if (!data.length) return null;

  // Compute scale from both series if overlay present
  const allValues = overlayData ? [...data, ...overlayData] : data;
  const max = Math.max(...allValues, threshold ?? -Infinity) * 1.1;
  const min = Math.min(...allValues, threshold ?? Infinity) * 0.9;
  const range = max - min || 1;

  const toPoints = (d: number[]) =>
    d.map((v, i) => {
      const x = (i / Math.max(d.length - 1, 1)) * width;
      const y = height - ((v - min) / range) * height;
      return `${x},${y}`;
    }).join(" ");

  const pts = toPoints(data);
  const overlayPts = overlayData ? toPoints(overlayData) : null;
  const threshY = threshold !== undefined ? height - ((threshold - min) / range) * height : null;

  return (
    <div style={{ marginBottom: 12 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span style={{ fontSize: 12, fontWeight: 500, color: "var(--text)" }}>{label}</span>
          {overlayLabel && (
            <span style={{ fontSize: 9, fontFamily: "var(--font-mono)", color: overlayColor, fontWeight: 600 }}>
              vs {overlayLabel}
            </span>
          )}
        </div>
        {thresholdLabel && (
          <span style={{ fontSize: 10, fontFamily: "var(--font-mono)", color: "var(--text-muted)" }}>
            {thresholdLabel}
          </span>
        )}
      </div>
      <svg width="100%" height={height} viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none">
        {threshY !== null && (
          <>
            <rect
              x={0}
              y={dangerBelow ? threshY : 0}
              width={width}
              height={dangerBelow ? Math.max(0, height - threshY) : Math.max(0, threshY)}
              fill="var(--danger-light)"
            />
            <line x1={0} y1={threshY} x2={width} y2={threshY} stroke="var(--danger)" strokeWidth={0.5} strokeDasharray="4 3" opacity={0.35} />
          </>
        )}
        <polyline points={pts} fill="none" stroke="var(--primary)" strokeWidth={1.5} strokeLinejoin="round" />
        {overlayPts && (
          <polyline points={overlayPts} fill="none" stroke={overlayColor} strokeWidth={1.5} strokeLinejoin="round" opacity={0.7} strokeDasharray="3 2" />
        )}
        {currentFrame !== undefined && currentFrame < data.length && (
          <line
            x1={(currentFrame / Math.max(data.length - 1, 1)) * width}
            y1={0}
            x2={(currentFrame / Math.max(data.length - 1, 1)) * width}
            y2={height}
            stroke="var(--text)" strokeWidth={1} opacity={0.25}
          />
        )}
      </svg>
    </div>
  );
}
