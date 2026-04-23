"""Claude-powered AI insights for biomechanics analysis."""
import os
import json
import time
from typing import Optional

import re
import anthropic


def _extract_json(text: str) -> dict:
    """Robustly extract JSON from Claude's response (may include markdown fences)."""
    # Strip markdown code fences
    cleaned = re.sub(r'```json\s*', '', text)
    cleaned = re.sub(r'```\s*', '', cleaned)
    cleaned = cleaned.strip()

    # Try direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Try extracting the outermost JSON object
    # Find first { and last } with balanced braces
    depth = 0
    start = -1
    for i, ch in enumerate(cleaned):
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    return json.loads(cleaned[start:i + 1])
                except json.JSONDecodeError:
                    pass
                break

    # Last resort: return raw text as movement_summary
    return {
        "movement_summary": text,
        "risk_assessment": None,
        "risk_level": "unknown",
        "shoe_interaction_notes": None,
        "training_recommendations": None,
        "key_moments": [],
    }


async def generate_insights(
    sport: str,
    persons_data: list[dict],
    risk_events: list[dict],
    focus: str = "acl_risk",
    model: str = "claude-sonnet-4-6",
) -> dict:
    """
    Send biomechanics data to Claude for natural language analysis.

    Args:
        sport: Type of sport (soccer, basketball, etc.)
        persons_data: List of {person_id, label, biomechanics_timeline}
        risk_events: List of risk event dicts
        focus: Analysis focus (acl_risk, shoe_interaction, training, general)
        model: Claude model to use

    Returns:
        Dict with structured insight sections + usage metadata
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set")

    client = anthropic.AsyncAnthropic(api_key=api_key)

    # Build the user prompt with biomechanics data
    user_parts = [f"Analyze this {sport} footage.\n"]

    for pd in persons_data:
        pid = pd.get("person_id", 0)
        label = pd.get("label", f"Person {pid}")
        timeline = pd.get("timeline", [])

        user_parts.append(f"\n## {label} (Person {pid})")

        if timeline:
            # Summarize key metrics
            valgus_l = [f.get("knee_valgus_l", 0) for f in timeline if f.get("knee_valgus_l") is not None]
            flexion_l = [f.get("knee_flexion_l", 0) for f in timeline if f.get("knee_flexion_l") is not None]

            if valgus_l:
                peak_v = max(valgus_l)
                peak_v_frame = valgus_l.index(peak_v)
                user_parts.append(f"- Peak knee valgus (L): {peak_v:.1f}° at frame {peak_v_frame} (threshold: 12°)")

            if flexion_l:
                min_f = min(flexion_l)
                min_f_frame = flexion_l.index(min_f)
                user_parts.append(f"- Min knee flexion (L): {min_f:.1f}° at frame {min_f_frame} (threshold: 30°)")

            # Include a condensed timeline
            if len(timeline) <= 15:
                for f in timeline:
                    user_parts.append(
                        f"  Frame {f.get('frame_seq', '?')}: "
                        f"valgus_L={f.get('knee_valgus_l', '?'):.1f}° "
                        f"flexion_L={f.get('knee_flexion_l', '?'):.1f}° "
                        f"hip_abd_L={f.get('hip_abduction_l', '?'):.1f}° "
                        f"trunk_lat={f.get('trunk_lateral_flexion', '?'):.1f}°"
                    )
            else:
                # Sample every Nth frame
                step = max(1, len(timeline) // 10)
                for f in timeline[::step]:
                    user_parts.append(
                        f"  Frame {f.get('frame_seq', '?')}: "
                        f"valgus_L={f.get('knee_valgus_l', '?'):.1f}° "
                        f"flexion_L={f.get('knee_flexion_l', '?'):.1f}°"
                    )

    # Risk events
    if risk_events:
        user_parts.append(f"\n## Risk Events ({len(risk_events)} total)")
        for ev in risk_events:
            user_parts.append(
                f"- Frame {ev.get('frame_seq', '?')}: {ev.get('event_type', '?')} "
                f"({ev.get('severity', '?')}) — {ev.get('description', '')}"
            )

    # Focus-specific instructions
    focus_instructions = {
        "acl_risk": "Focus on ACL injury risk factors, mechanism analysis, and prevention strategies.",
        "shoe_interaction": "Focus on cleat-surface interaction, rotational traction, and how shoe design affects injury risk. This analysis is for ASICS shoe design research.",
        "training": "Focus on neuromuscular training recommendations for injury prevention.",
        "general": "Provide a comprehensive analysis covering all aspects.",
    }

    system_prompt = f"""You are a sports biomechanics analyst specializing in ACL injury prevention and athletic performance. You analyze 3D human mesh recovery data from SAM 3D Body to assess movement quality and injury risk.

{focus_instructions.get(focus, focus_instructions['general'])}

Respond with ONLY valid JSON (no markdown code fences, no extra text). Use exactly these fields:
{{
  "movement_summary": "2-3 sentence overview",
  "risk_assessment": "ACL risk analysis with frame references (keep under 500 words)",
  "risk_level": "high|medium|low|none",
  "shoe_interaction_notes": "Foot-ground interaction analysis for ASICS shoe design (keep under 300 words)",
  "training_recommendations": "Neuromuscular training protocol (keep under 300 words)",
  "key_moments": [{{"frame": <int>, "description": "<one sentence>", "severity": "high|medium|low"}}]
}}
IMPORTANT: Output ONLY the JSON object. No markdown, no code fences, no explanation before or after."""

    user_prompt = "\n".join(user_parts)

    t0 = time.time()
    response = await client.messages.create(
        model=model,
        max_tokens=4000,
        messages=[{"role": "user", "content": user_prompt}],
        system=system_prompt,
    )

    latency_ms = (time.time() - t0) * 1000

    # Parse response — Claude may wrap JSON in markdown code fences
    raw_text = response.content[0].text
    parsed = _extract_json(raw_text)

    return {
        **parsed,
        "raw_response": raw_text,
        "model_name": model,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "latency_ms": round(latency_ms, 1),
    }
