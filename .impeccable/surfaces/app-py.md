---
version: 1
slug: "app-py"
primary_target: "app.py"
related_targets: []
---

## Scope

- Visitor mode: Operate. Streamlit app, phone first. Week plan gets a new layout; Add and Wardrobe get the new look and keep their layouts.
- Job: see the whole week, open a day, understand the outfit, rate it. Faculty can still reach all the ML evidence.
- Target: at 375 x 812, all seven days and the first outfit photos are visible without scrolling.
- Must not change: planner.py, preference.py, storage.py, vision.py, colours.py, wardrobe data, ratings, scores, rules and training. Add stays the first tab. Plans still last only for the session.
- Outfits have 2 to 5 pieces. Photos can be sideways and are never edited.
- Visible on Week plan: compatibility is an untrained baseline. Personalised plans also say "Early taste estimate. Not yet reliable."

## Direction contract

THESIS: The wardrobe's real colours are the map of the week. Refuses a long feed of identical outfit cards with model numbers first.

OWN-WORLD: Fabric mill sample books. Cool white page #F3F6FC, near-black ink #17152B, full-width ultramarine header #2A3FD0, raspberry #D81E6A for the main action and chosen rating. Hanken Grotesk, 4px corners, neat sample labels, dark-outlined chips with pinked (zigzag) lower edges. No grain, polaroids, tilts or jitter.

STORY: The user compares seven colour strips, opens a day, reads one reason, rates the outfit, then re-plans. Details sit under "Why this outfit?", "What changed" and "My style preferences".

FIRST VIEWPORT: Ultramarine header with the name and three tabs. Below it, "Your week" and the plan button. Then seven equal colour strips, each aligned above its day in one picker row. Then a short honesty note, the day's name and large labelled photos.

FORM: Swatch book, position 5 on the grounded list. seed:a368e6e126aea386. Code-led. Signature interaction: choosing a day switches the open outfit and marks its strip with an outline and the day button with its selected state. Motion is 150 to 250 ms, shows state changes only, and is off with reduced motion.

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance

## Open decisions

- Whether wardrobe photos and personal data should remain in the GitHub repository (unrelated to this build).
