"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const tabs = [
  { label: "Library", href: "/" },
  { label: "Analyze", href: "/acl-pilot" },
];

export function Navbar() {
  const pathname = usePathname();

  return (
    <nav style={{
      position: "fixed", top: 0, left: 0, right: 0, zIndex: 50,
      display: "flex", alignItems: "center", height: 40, padding: "0 20px",
      background: "var(--bg)", borderBottom: "1px solid var(--divider)",
    }}>
      <div style={{ display: "flex", alignItems: "center", height: "100%", gap: 2 }}>
        {tabs.map((tab) => {
          const active = tab.href === "/" ? pathname === "/" : pathname.startsWith(tab.href);
          return (
            <Link
              key={tab.href}
              href={tab.href}
              style={{
                position: "relative",
                display: "flex", alignItems: "center", height: "100%",
                padding: "0 12px", textDecoration: "none",
                fontSize: 13, fontWeight: active ? 600 : 400,
                color: active ? "var(--text)" : "var(--text-muted)",
              }}
            >
              {tab.label}
              {active && (
                <div style={{
                  position: "absolute", bottom: -1, left: 12, right: 12,
                  height: 2, background: "var(--primary)", borderRadius: 1,
                }} />
              )}
            </Link>
          );
        })}
      </div>
    </nav>
  );
}
