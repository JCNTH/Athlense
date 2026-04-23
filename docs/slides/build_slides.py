"""
Build the research-report slide deck:
"Web Tools and 3D Detection Pipelines for Wearable and Vision-Based Biomechanics"
Julian Ng-Thow-Hing — April 22, 2026

Run:
    pip install python-pptx
    python build_slides.py
Outputs: research_report.pptx
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

FONT = "Calibri"

NAVY = RGBColor(0x1F, 0x2D, 0x3D)
SLATE = RGBColor(0x4F, 0x5D, 0x75)
MUTED = RGBColor(0x7B, 0x86, 0x94)
CREAM = RGBColor(0xF4, 0xF3, 0xEE)
SURFACE = RGBColor(0xFA, 0xFA, 0xF7)
ACCENT = RGBColor(0xC4, 0x12, 0x30)  # Carnegie Red
DIVIDER = RGBColor(0xDD, 0xDD, 0xD5)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def new_prs():
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def set_bg(slide, color=CREAM):
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SLIDE_W, SLIDE_H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = color
    bg.line.fill.background()
    bg.shadow.inherit = False
    slide.shapes._spTree.remove(bg._element)
    slide.shapes._spTree.insert(2, bg._element)
    return bg


def add_text(slide, left, top, width, height, text, *, size=18, bold=False,
             color=NAVY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             font=FONT, line_spacing=1.2):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0)
    tf.margin_right = Inches(0)
    tf.margin_top = Inches(0)
    tf.margin_bottom = Inches(0)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_bullets(slide, left, top, width, height, items, *, size=18,
                color=NAVY, bullet_color=ACCENT, line_spacing=1.25,
                space_after=6):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0)
    tf.margin_right = Inches(0)
    tf.margin_top = Inches(0)
    tf.margin_bottom = Inches(0)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        dot = p.add_run()
        dot.text = "•  "
        dot.font.name = FONT
        dot.font.size = Pt(size)
        dot.font.bold = True
        dot.font.color.rgb = bullet_color
        body = p.add_run()
        body.text = item
        body.font.name = FONT
        body.font.size = Pt(size)
        body.font.color.rgb = color
    return tb


def add_divider(slide, left, top, width, color=DIVIDER, thickness=1.2):
    line = slide.shapes.add_connector(1, left, top, left + width, top)
    line.line.color.rgb = color
    line.line.width = Pt(thickness)
    return line


def add_image_placeholder(slide, left, top, width, height, label="Image"):
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    box.fill.solid()
    box.fill.fore_color.rgb = SURFACE
    box.line.color.rgb = DIVIDER
    box.line.width = Pt(0.75)
    box.shadow.inherit = False
    tf = box.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.1)
    tf.margin_right = Inches(0.1)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = f"[ {label} ]"
    r.font.name = FONT
    r.font.size = Pt(14)
    r.font.color.rgb = MUTED
    r.font.italic = True
    return box


def add_footer(slide, page_num, total):
    add_text(slide, Inches(0.5), Inches(7.05), Inches(6), Inches(0.35),
             "Web Tools and 3D Detection Pipelines for Biomechanics  ·  Julian Ng-Thow-Hing",
             size=10, color=MUTED)
    add_text(slide, Inches(11.3), Inches(7.05), Inches(1.7), Inches(0.35),
             f"{page_num} / {total}", size=10, color=MUTED,
             align=PP_ALIGN.RIGHT)


def add_title_block(slide, title, subtitle=None):
    add_text(slide, Inches(0.6), Inches(0.45), Inches(12), Inches(0.7),
             title, size=30, bold=True, color=NAVY)
    if subtitle:
        add_text(slide, Inches(0.6), Inches(1.05), Inches(12), Inches(0.4),
                 subtitle, size=14, color=SLATE)
    add_divider(slide, Inches(0.6), Inches(1.55), Inches(12.15))


# ---------------------------------------------------------------------------
# Slide builders
# ---------------------------------------------------------------------------

BLANK = 6


def slide_title(prs, total):
    s = prs.slides.add_slide(prs.slide_layouts[BLANK])
    set_bg(s, CREAM)

    # accent bar
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(2.3),
                             Inches(0.1), Inches(2.7))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()

    add_text(s, Inches(0.9), Inches(2.3), Inches(11.5), Inches(2),
             "Web Tools and 3D Detection Pipelines",
             size=44, bold=True, color=NAVY, line_spacing=1.1)
    add_text(s, Inches(0.9), Inches(3.3), Inches(11.5), Inches(1),
             "for Wearable and Vision-Based Biomechanics",
             size=28, color=SLATE, line_spacing=1.1)

    add_divider(s, Inches(0.9), Inches(4.55), Inches(5), color=ACCENT,
                thickness=1.5)

    add_text(s, Inches(0.9), Inches(4.75), Inches(11), Inches(0.45),
             "Julian Ng-Thow-Hing", size=18, bold=True, color=NAVY)
    add_text(s, Inches(0.9), Inches(5.15), Inches(11), Inches(0.4),
             "April 22, 2026", size=14, color=MUTED)


def slide_intro(prs, page, total):
    s = prs.slides.add_slide(prs.slide_layouts[BLANK])
    set_bg(s)
    add_title_block(s, "Introduction",
                    "Tools that turn raw sensor or video data into interpretable biomechanics.")

    add_bullets(s, Inches(0.6), Inches(1.9), Inches(7.8), Inches(5), [
        "Research is bottlenecked by custom code written per study.",
        "Goal: browser-accessible tools across the lab's main data modalities.",
        "Two web apps refined and deployed:  IMULab  ·  DeepGaitLab.",
        "New project (Athlense) — monocular 3D for person-to-person interaction and injury risk.",
    ], size=19)

    add_image_placeholder(s, Inches(8.8), Inches(1.9), Inches(4.1),
                          Inches(4.8), "Overview graphic / lab modalities")
    add_footer(s, page, total)


def slide_overview(prs, page, total):
    s = prs.slides.add_slide(prs.slide_layouts[BLANK])
    set_bg(s)
    add_title_block(s, "Projects at a Glance",
                    "Three modalities · one shared design philosophy.")

    cards = [
        ("IMULab", "Xsens IMU → joint kinematics",
         ["9-axis IMU ingest", "Lower-limb IK", "CSV / .mot export"]),
        ("DeepGaitLab", "Multi-camera → 3D reconstruction",
         ["YOLO · SAMURAI · ViTPose", "Multi-view triangulation", "SMPL body fit"]),
        ("Athlense", "Monocular video → 3D mesh",
         ["SAM2 mask propagation", "SAM 3D-Body recovery", "Per-frame biomechanics"]),
    ]
    x = Inches(0.6)
    y = Inches(1.95)
    w = Inches(4.05)
    h = Inches(4.65)
    gap = Inches(0.15)
    for i, (name, tag, bullets) in enumerate(cards):
        cx = x + (w + gap) * i
        card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, cx, y, w, h)
        card.adjustments[0] = 0.05
        card.fill.solid()
        card.fill.fore_color.rgb = SURFACE
        card.line.color.rgb = DIVIDER
        card.line.width = Pt(0.75)
        card.shadow.inherit = False

        add_text(s, cx + Inches(0.35), y + Inches(0.3), w - Inches(0.7),
                 Inches(0.6), name, size=22, bold=True, color=NAVY)
        add_text(s, cx + Inches(0.35), y + Inches(0.85), w - Inches(0.7),
                 Inches(0.5), tag, size=13, color=SLATE)
        add_divider(s, cx + Inches(0.35), y + Inches(1.35),
                    w - Inches(0.7), color=ACCENT, thickness=1.2)
        add_bullets(s, cx + Inches(0.35), y + Inches(1.55),
                    w - Inches(0.7), h - Inches(1.8), bullets, size=14,
                    line_spacing=1.3, space_after=4)
    add_footer(s, page, total)


def slide_imulab(prs, page, total):
    s = prs.slides.add_slide(prs.slide_layouts[BLANK])
    set_bg(s)
    add_title_block(s, "IMULab",
                    "imulab.org  ·  Web app for Xsens IMU kinematics.")

    add_bullets(s, Inches(0.6), Inches(1.9), Inches(6.5), Inches(5), [
        "Upload raw 9-axis Xsens recordings in the browser.",
        "Returns hip, knee, ankle joint angles automatically.",
        "No MATLAB or OpenSim required for the user.",
        "Interactive 3D viewer for sensor placement.",
        "Export: joint-angle CSV, OpenSim .mot, overlay video.",
        "Landing page targeted at non-programmers.",
    ], size=18)

    add_image_placeholder(s, Inches(7.4), Inches(1.9), Inches(5.5),
                          Inches(2.3), "IMULab landing page")
    add_image_placeholder(s, Inches(7.4), Inches(4.4), Inches(5.5),
                          Inches(2.3), "3D sensor placement viewer")
    add_footer(s, page, total)


def slide_deepgaitlab(prs, page, total):
    s = prs.slides.add_slide(prs.slide_layouts[BLANK])
    set_bg(s)
    add_title_block(s, "DeepGaitLab",
                    "deepgaitlab.com  ·  Web app for multi-camera 3D reconstruction.")

    add_bullets(s, Inches(0.6), Inches(1.9), Inches(6.5), Inches(5), [
        "Upload synchronized multi-view videos in the browser.",
        "Calibration: upload file or run auto-calibration.",
        "Person detection — YOLO v8.",
        "Tracking + segmentation — SAMURAI.",
        "67+ anatomical landmarks — ViTPose-Large.",
        "Multi-view triangulation + SMPL body fit.",
        "Live per-stage progress streamed to the UI.",
    ], size=17, line_spacing=1.22)

    add_image_placeholder(s, Inches(7.4), Inches(1.9), Inches(5.5),
                          Inches(2.3), "DeepGaitLab workspace")
    add_image_placeholder(s, Inches(7.4), Inches(4.4), Inches(5.5),
                          Inches(2.3), "3D reconstruction output")
    add_footer(s, page, total)


def slide_athlense(prs, page, total):
    s = prs.slides.add_slide(prs.slide_layouts[BLANK])
    set_bg(s)
    add_title_block(s, "Athlense",
                    "Monocular 3D reconstruction pipeline for sports video.")

    add_bullets(s, Inches(0.6), Inches(1.9), Inches(6.5), Inches(5), [
        "Ingest: broadcast clips, lab recordings, YouTube.",
        "Multi-person detection — YOLO11.",
        "Mask propagation across frames — SAM2.",
        "Per-person 3D mesh recovery — SAM 3D-Body.",
        "Per-frame biomechanics — joint angles, phase, GRF proxy.",
        "Target: person-to-person interaction + ACL-risk (ASICS).",
    ], size=18)

    add_image_placeholder(s, Inches(7.4), Inches(1.9), Inches(5.5),
                          Inches(2.3), "Multi-person tracking frame")
    add_image_placeholder(s, Inches(7.4), Inches(4.4), Inches(5.5),
                          Inches(2.3), "SAM 3D-Body mesh overlay")
    add_footer(s, page, total)


def slide_athlense_pipeline(prs, page, total):
    s = prs.slides.add_slide(prs.slide_layouts[BLANK])
    set_bg(s)
    add_title_block(s, "Athlense — Pipeline",
                    "Video → masks → meshes → biomechanics.")

    stages = [
        ("Ingest", "video / YouTube"),
        ("YOLO11", "person detection"),
        ("SAM2", "mask propagation"),
        ("SAM 3D-Body", "3D mesh recovery"),
        ("Biomechanics", "angles · phase · GRF"),
    ]
    x0 = Inches(0.6)
    y = Inches(2.3)
    w = Inches(2.35)
    h = Inches(1.5)
    gap = Inches(0.15)
    for i, (title, sub) in enumerate(stages):
        cx = x0 + (w + gap) * i
        box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, cx, y, w, h)
        box.adjustments[0] = 0.08
        box.fill.solid()
        box.fill.fore_color.rgb = SURFACE
        box.line.color.rgb = ACCENT if i in (2, 3) else DIVIDER
        box.line.width = Pt(1.0 if i in (2, 3) else 0.75)
        box.shadow.inherit = False
        add_text(s, cx, y + Inches(0.3), w, Inches(0.5), title,
                 size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        add_text(s, cx, y + Inches(0.85), w, Inches(0.4), sub,
                 size=12, color=SLATE, align=PP_ALIGN.CENTER)
        if i < len(stages) - 1:
            arrow = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,
                                       cx + w + Inches(0.005),
                                       y + Inches(0.62),
                                       gap - Inches(0.01), Inches(0.25))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = ACCENT
            arrow.line.fill.background()

    add_bullets(s, Inches(0.6), Inches(4.3), Inches(12), Inches(2.5), [
        "SAM2 mask propagation keeps per-person identity across frames.",
        "SAM 3D-Body (SMPL-X, 840M params) runs per frame on GPU.",
        "Biomechanics layer is thin — the reconstruction does the heavy lifting.",
    ], size=17)
    add_footer(s, page, total)


def slide_results_webapps(prs, page, total):
    s = prs.slides.add_slide(prs.slide_layouts[BLANK])
    set_bg(s)
    add_title_block(s, "Results — Web Apps",
                    "IMULab and DeepGaitLab are live and functional end-to-end.")

    add_text(s, Inches(0.6), Inches(1.9), Inches(6), Inches(0.4),
             "IMULab", size=20, bold=True, color=NAVY)
    add_bullets(s, Inches(0.6), Inches(2.35), Inches(6), Inches(2.5), [
        "Auth, upload, sensor placement, IK, export.",
        "CSV + OpenSim .mot + overlay video download.",
        "Encrypted per-user data isolation (Supabase).",
    ], size=16)

    add_text(s, Inches(7), Inches(1.9), Inches(6), Inches(0.4),
             "DeepGaitLab", size=20, bold=True, color=NAVY)
    add_bullets(s, Inches(7), Inches(2.35), Inches(6), Inches(2.5), [
        "All ML stages wired on cloud GPUs.",
        "Uploaded + auto-calibration both supported.",
        "Per-stage progress streamed live to the UI.",
    ], size=16)

    add_image_placeholder(s, Inches(0.6), Inches(4.9), Inches(6), Inches(1.9),
                          "IMULab results screenshot")
    add_image_placeholder(s, Inches(7), Inches(4.9), Inches(6), Inches(1.9),
                          "DeepGaitLab results screenshot")
    add_footer(s, page, total)


def slide_results_athlense(prs, page, total):
    s = prs.slides.add_slide(prs.slide_layouts[BLANK])
    set_bg(s)
    add_title_block(s, "Results — Athlense",
                    "Phases 1–4 complete on test soccer footage.")

    add_bullets(s, Inches(0.6), Inches(1.9), Inches(6.5), Inches(5), [
        "Backend: FastAPI + Supabase + YouTube ingest + frame extraction.",
        "Inference: SAM 3D-Body + IoU tracker + biomechanics + risk detection.",
        "Frontend: 3-tab Library → Workspace → Results, R3F mesh viewer.",
        "AI insights: natural-language biomechanics via Claude Sonnet 4.6.",
        "Outputs: per-frame meshes, joint angles, ACL-risk flags.",
    ], size=17)

    add_image_placeholder(s, Inches(7.4), Inches(1.9), Inches(5.5),
                          Inches(2.3), "Workspace — tracking + masks")
    add_image_placeholder(s, Inches(7.4), Inches(4.4), Inches(5.5),
                          Inches(2.3), "Results — mesh + joint-angle plot")
    add_footer(s, page, total)


def slide_conclusions(prs, page, total):
    s = prs.slides.add_slide(prs.slide_layouts[BLANK])
    set_bg(s)
    add_title_block(s, "Conclusions",
                    "Infrastructure so studies are bottlenecked by design, not tooling.")

    add_bullets(s, Inches(0.6), Inches(1.95), Inches(7.8), Inches(5), [
        "Three projects cover the lab's main data modalities.",
        "All three expose heavy compute behind a clean API.",
        "Browser-accessible — non-programmers can drive the pipelines.",
        "Same data layout across projects — a unified dashboard is realistic.",
    ], size=19)

    add_image_placeholder(s, Inches(8.8), Inches(1.95), Inches(4.1),
                          Inches(4.8), "System diagram / data flow")
    add_footer(s, page, total)


def slide_future(prs, page, total):
    s = prs.slides.add_slide(prs.slide_layouts[BLANK])
    set_bg(s)
    add_title_block(s, "Future Work",
                    "What's next for each platform.")

    add_text(s, Inches(0.6), Inches(1.9), Inches(6), Inches(0.4),
             "IMULab", size=20, bold=True, color=NAVY)
    add_bullets(s, Inches(0.6), Inches(2.35), Inches(6), Inches(4.5), [
        "Broader sensor support beyond Xsens.",
        "Upper-body kinematics (shoulder, elbow, trunk).",
        "Guided sensor-to-segment calibration flow.",
    ], size=16)

    add_text(s, Inches(7), Inches(1.9), Inches(6), Inches(0.4),
             "Athlense", size=20, bold=True, color=NAVY)
    add_bullets(s, Inches(7), Inches(2.35), Inches(6), Inches(4.5), [
        "Extract more from person-to-person interactions.",
        "Contact-instant biomechanics (valgus, flexion).",
        "Large-scale retrospective injury analysis.",
        "Sex-disaggregated modeling (female ACL risk).",
        "Validation vs marker-based mocap.",
    ], size=16)
    add_footer(s, page, total)


def slide_thanks(prs, total):
    s = prs.slides.add_slide(prs.slide_layouts[BLANK])
    set_bg(s)

    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(2.8),
                             Inches(0.1), Inches(1.9))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()

    add_text(s, Inches(0.9), Inches(2.8), Inches(12), Inches(1),
             "Thank you.", size=48, bold=True, color=NAVY)
    add_text(s, Inches(0.9), Inches(3.9), Inches(12), Inches(0.5),
             "imulab.org  ·  deepgaitlab.com", size=18, color=SLATE)
    add_text(s, Inches(0.9), Inches(4.4), Inches(12), Inches(0.5),
             "Julian Ng-Thow-Hing  ·  April 22, 2026", size=14, color=MUTED)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build():
    prs = new_prs()
    builders = [
        slide_title,
        slide_intro,
        slide_overview,
        slide_imulab,
        slide_deepgaitlab,
        slide_athlense,
        slide_athlense_pipeline,
        slide_results_webapps,
        slide_results_athlense,
        slide_conclusions,
        slide_future,
        slide_thanks,
    ]
    total = len(builders)
    for i, fn in enumerate(builders, start=1):
        if fn is slide_title or fn is slide_thanks:
            fn(prs, total)
        else:
            fn(prs, i, total)
    out = "research_report.pptx"
    prs.save(out)
    print(f"wrote {out}  ({total} slides)")


if __name__ == "__main__":
    build()
