"use client";

type Status = "idle" | "ready" | "running" | "done" | "error";

const statusConfig: Record<Status, { bg: string; text: string; dot: string }> = {
  idle: { bg: "#f5f5f5", text: "#737373", dot: "#a3a3a3" },
  ready: { bg: "#f0fdf4", text: "#15803d", dot: "#22c55e" },
  running: { bg: "#eff6ff", text: "#1d4ed8", dot: "#3b82f6" },
  done: { bg: "#f0fdf4", text: "#15803d", dot: "#22c55e" },
  error: { bg: "#fef2f2", text: "#b91c1c", dot: "#ef4444" },
};

export function StatusBadge({ status }: { status: Status }) {
  const config = statusConfig[status];
  return (
    <span
      className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[10px] font-semibold"
      style={{ background: config.bg, color: config.text }}
    >
      <span
        className={`w-[5px] h-[5px] rounded-full ${status === "running" ? "animate-pulse-dot" : ""}`}
        style={{ background: config.dot }}
      />
      {status}
    </span>
  );
}
