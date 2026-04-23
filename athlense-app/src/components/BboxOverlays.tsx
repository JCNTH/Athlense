"use client";

import type { BboxEntry, TrackedPerson } from "@/lib/api";

interface BboxOverlaysProps {
  bboxes: BboxEntry[];
  persons: TrackedPerson[];
  selectedPerson: number;
  videoEl: HTMLVideoElement;
  containerEl: HTMLDivElement | null;
  onClickPerson?: (pid: number) => void;
}

export function BboxOverlays({
  bboxes, persons, selectedPerson, videoEl, containerEl, onClickPerson,
}: BboxOverlaysProps) {
  const interactive = !!onClickPerson;
  const personMap = new Map(persons.map((p) => [p.person_id, p]));

  const frameW = videoEl.videoWidth || 1;
  const frameH = videoEl.videoHeight || 1;
  const containerRect = containerEl?.getBoundingClientRect();
  const elementW = containerRect?.width || 1;
  const elementH = containerRect?.height || 1;

  const videoAspect = frameW / frameH;
  const containerAspect = elementW / elementH;

  let renderedW: number, renderedH: number, offsetX: number, offsetY: number;
  if (videoAspect > containerAspect) {
    renderedW = elementW; renderedH = elementW / videoAspect;
    offsetX = 0; offsetY = (elementH - renderedH) / 2;
  } else {
    renderedH = elementH; renderedW = elementH * videoAspect;
    offsetX = (elementW - renderedW) / 2; offsetY = 0;
  }

  const scaleX = renderedW / frameW;
  const scaleY = renderedH / frameH;

  return (
    <>
      {bboxes.map((b, i) => {
        const person = personMap.get(b.person_id);
        const color = person?.color || "#5b7fa6";
        const label = person?.label || `P${b.person_id}`;
        const isSelected = b.person_id === selectedPerson;

        return (
          <div
            key={i}
            onClick={interactive ? () => onClickPerson!(b.person_id) : undefined}
            style={{
              position: "absolute",
              left: offsetX + b.bbox_x1 * scaleX,
              top: offsetY + b.bbox_y1 * scaleY,
              width: (b.bbox_x2 - b.bbox_x1) * scaleX,
              height: (b.bbox_y2 - b.bbox_y1) * scaleY,
              border: `${isSelected ? 2 : 1.5}px solid ${color}`,
              opacity: isSelected ? 1 : 0.7,
              cursor: interactive ? "pointer" : undefined,
              transition: "opacity 0.15s",
              pointerEvents: interactive ? "auto" : "none",
            }}
          >
            <span style={{
              position: "absolute", top: -16, left: 0,
              fontSize: 9, fontFamily: "var(--font-mono)", fontWeight: 700,
              padding: "1px 5px", borderRadius: 2,
              background: color, color: "#fff", whiteSpace: "nowrap",
            }}>
              {label}{interactive && ` ${(b.detection_confidence * 100).toFixed(0)}%`}
            </span>
          </div>
        );
      })}
    </>
  );
}
