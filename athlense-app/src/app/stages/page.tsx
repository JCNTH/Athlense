"use client";

// Legacy pipeline-stages page — removed 2026-04-16.
// The per-frame gallery is now part of the ACL-pilot Analyze view.
// This stub exists only to keep any bookmarks from 404ing.

import { useEffect } from "react";
import { useRouter } from "next/navigation";

export default function StagesPageRedirect() {
  const router = useRouter();
  useEffect(() => {
    router.replace("/acl-pilot");
  }, [router]);
  return (
    <main style={{ padding: "40px 32px", fontSize: 13, color: "var(--text-muted)" }}>
      The pipeline-stages gallery now lives inside the Analyze view. Redirecting…
    </main>
  );
}
