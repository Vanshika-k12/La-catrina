"""La Catrina - AI wardrobe and weekly outfit planner (Streamlit)."""
import base64
import html
import io
import os
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="La Catrina", page_icon=":material/checkroom:", layout="centered")
# Colours, type and corners live in .streamlit/config.toml; styles.css adds what the theme can't.
st.html(Path(__file__).with_name("styles.css"))

# The header and a message appear before the slow imports (PyTorch, CLIP), so the page is never blank.
with st.container(key="app-head"):
    st.title("La Catrina", anchor=False)
startup = st.container(key="startup")
boot = startup.empty()
if "vision" not in sys.modules:
    boot.info("Starting La Catrina. The first start can take a minute or two.",
              icon=":material/hourglass_top:")

from PIL import Image  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import planner  # noqa: E402
import preference  # noqa: E402
import storage  # noqa: E402
import vision  # noqa: E402
from colours import COLOUR_NAMES, name_to_rgb, rgb_to_hex  # noqa: E402

boot.empty()


def note(text):
    """Small print in a colour that meets AA contrast on the page background."""
    st.html(f"<p class='lc-note'>{html.escape(text)}</p>")


def chip(hex_colour):
    """Small zigzag-edged colour swatch. Decorative: always shown next to a text label."""
    return (f"<span class='lc-cut chip' aria-hidden='true'><b><span>"
            f"<i style='background:{hex_colour}'></i></span></b></span>")


def table_html(rows, caption, stack=False):
    """Plain table whose headings wrap, so no value is cut off on a phone.
    stack=True turns each row into a labelled block on narrow screens."""
    heads = list(rows[0])
    head = "".join(f"<th scope='col' role='columnheader'>{html.escape(h)}</th>" for h in heads)
    body = "".join("<tr role='row'>" + "".join(
        f"<td role='cell' data-label='{html.escape(h, quote=True)}'>{html.escape(str(r[h]))}</td>"
        for h in heads) + "</tr>" for r in rows)
    return (f"<table class='lc-table{' stack' if stack else ''}' role='table'>"
            f"<caption class='lc-sr'>{html.escape(caption)}</caption>"
            f"<thead role='rowgroup'><tr role='row'>{head}</tr></thead>"
            f"<tbody role='rowgroup'>{body}</tbody></table>")


ss = st.session_state
ss.setdefault("up_n", 0)
ss.setdefault("add_msg", None)


@st.cache_resource(show_spinner="Loading CLIP model (first run downloads ~600 MB)...")
def get_clip():
    return vision.load_clip()


@st.cache_data(show_spinner=False)
def thumb_b64(path, mtime, size=160):
    img = Image.open(path)
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def thumb(item, size=160):
    p = storage.photo_path(item)
    return thumb_b64(p, os.path.getmtime(p), size)


def swatches_html(colours):
    return "<ul class='lc-colours'>" + "".join(
        f"<li>{chip(rgb_to_hex(c['rgb']))}{c['name']} {int(c['share'] * 100)}%</li>"
        for c in colours if c["share"] >= 0.01) + "</ul>"


def add_photos(uploads):
    clip = get_clip()
    items = storage.load_wardrobe()
    known = {it["sha1"] for it in items}
    added, skipped = [], []
    bar = st.progress(0.0, text="Analysing photos...")
    for k, f in enumerate(uploads):
        data = f.getvalue()
        h = storage.content_hash(data)
        if h in known:
            skipped.append(f"{f.name} (already in wardrobe)")
            continue
        try:
            img = vision.prepare_image(Image.open(io.BytesIO(data)), max_side=800)
        except Exception:
            skipped.append(f"{f.name} (not a readable image)")
            continue
        cat, probs, emb = vision.analyse(clip, img)
        colours = vision.dominant_colours(img)
        filename = storage.unique_photo_name(f.name)
        storage.save_photo(img, filename)
        items.append({"id": h[:12], "sha1": h, "filename": filename,
                      "category": cat, "predicted_category": cat, "category_probs": probs,
                      "colours": colours, "main_colour": colours[0]["name"],
                      "predicted_main_colour": colours[0]["name"],
                      "embedding": emb, "corrected": False})
        known.add(h)
        added.append(f"{filename}: {cat} ({probs[cat]:.0%}), {colours[0]['name']}")
        bar.progress((k + 1) / len(uploads), text=f"Analysed {k + 1}/{len(uploads)}")
    storage.save_wardrobe(items)
    return added, skipped


with startup:
    get_clip()

tab_add, tab_wardrobe, tab_plan = st.tabs(
    [":material/add_a_photo: Add", ":material/checkroom: Wardrobe",
     ":material/calendar_month: Week plan"], key="main-tabs")

# ---------------------------------------------------------------- Add
with tab_add, st.container(width=704):
    files = st.file_uploader("Clothing photos (on a phone this can open the camera)",
                             type=["jpg", "jpeg", "png", "webp"],
                             accept_multiple_files=True, key=f"up_{ss.up_n}")
    shot = None
    if st.toggle("Optional: in-page camera (needs HTTPS or localhost)"):
        shot = st.camera_input("Take a photo", key=f"cam_{ss.up_n}")
    uploads = list(files or []) + ([shot] if shot else [])
    if st.button(f"Add {len(uploads)} photo(s) to wardrobe", type="primary", disabled=not uploads):
        ss.add_msg = add_photos(uploads)
        ss.up_n += 1  # resets the uploader so photos aren't processed twice
        st.rerun()
    if ss.add_msg:
        added, skipped = ss.add_msg
        if added:
            st.success("Added:\n\n" + "\n\n".join(f"- {a}" for a in added))
        for s in skipped:
            st.warning(f"Skipped {s}")

# ---------------------------------------------------------------- Wardrobe
with tab_wardrobe, st.container(width=704):
    items = storage.load_wardrobe()
    if not items:
        st.info("Your wardrobe is empty. Add photos in the Add tab.")
    else:
        n_fixed = sum(it["corrected"] for it in items)
        note(f"{len(items)} items, {n_fixed} corrected by you. Fix anything CLIP got wrong.")
    for it in items:
        c1, c2 = st.columns([1, 2])
        alt = html.escape(f"{it['main_colour']} {it['category']}", quote=True)
        if os.path.exists(storage.photo_path(it)):
            c1.html(f"<img class='lc-photo' src='data:image/jpeg;base64,{thumb(it, 320)}' alt='{alt}'>")
        else:
            c1.html("<div class='lc-photo lc-missing'>Photo not found</div>")
        with c2.form(key=f"edit_{it['id']}", border=False):
            conf = it["category_probs"][it["predicted_category"]]
            st.html(f"<strong>{html.escape(it['filename'])}</strong> · "
                    f"CLIP: {it['predicted_category']} ({conf:.0%})"
                    + ("<span class='lc-tag'>Corrected</span>" if it["corrected"] else ""))
            st.html(swatches_html(it["colours"]))
            cat = st.selectbox("Category", vision.CATEGORIES,
                               index=vision.CATEGORIES.index(it["category"]), key=f"cat_{it['id']}")
            col = st.selectbox("Main colour", COLOUR_NAMES,
                               index=COLOUR_NAMES.index(it["main_colour"]), key=f"col_{it['id']}")
            if st.form_submit_button("Save"):
                items = storage.load_wardrobe()
                for x in items:
                    if x["id"] == it["id"]:
                        x["category"], x["main_colour"] = cat, col
                        x["corrected"] = (cat != x["predicted_category"]
                                          or col != x["predicted_main_colour"])
                storage.save_wardrobe(items)
                st.toast(f"Saved {it['filename']}: {cat}, {col}")
                st.rerun()
        st.divider()

# ---------------------------------------------------------------- Week plan
BASELINE_NOTE = "Compatibility scores are an untrained baseline."
EARLY_NOTE = "Early taste estimate. Not yet reliable."


def piece_label(piece):
    return f"{piece['main_colour']} {piece['category']}"


def short_desc(pieces, ids):
    return " + ".join(piece_label(pieces[i]) for i in ids if i in pieces)


def short_reason(explanation):
    """Colour reason from the planner's 'pieces: reason; CLIP match.' line.
    Falls back to the full line if its format ever changes."""
    _, found, rest = explanation.partition(": ")
    reason, split, match = rest.partition("; ")
    if not (found and split and reason and "CLIP style match" in match):
        return explanation
    return reason[0].upper() + reason[1:] + "."


def display_hex(item):
    """Colour measured in the photo whose name is the saved main colour. A corrected colour
    has no measured match, so it uses the palette swatch. Display only; never used for scoring."""
    for c in item["colours"]:
        if c["name"] == item["main_colour"]:
            return rgb_to_hex(c["rgb"])
    return rgb_to_hex(name_to_rgb(item["main_colour"]))


def strips_html(week, pieces, ratings, selected):
    """One zigzag colour strip per day, with the same information as hidden text."""
    cells = []
    for d in week:
        rating = ratings.get(storage.outfit_key(d["ids"]))
        bands = "".join(f"<i style='background:{pieces[i]['hex']}'></i>" for i in d["ids"])
        mark = ("" if rating is None else
                f"<span class='lc-mark' translate='no' aria-hidden='true'>"
                f"{'thumb_up' if rating else 'thumb_down'}</span>")
        words = html.escape(
            f"{d['day']}: {short_desc(pieces, d['ids'])}"
            + ("" if rating is None else ", liked" if rating else ", disliked")
            + (" (open)" if d["day"] == selected else ""))
        cells.append(f"<li class='{'on' if d['day'] == selected else ''}'>"
                     f"<span class='lc-cut' aria-hidden='true'><b><span>{bands}</span></b></span>"
                     f"{mark}<span class='lc-sr'>{words}</span></li>")
    return f"<ol class='lc-strips' aria-label='Outfit colours for each day'>{''.join(cells)}</ol>"


def outfit_html(items_by_id, pieces, ids):
    """Large labelled photos of every piece. A piece that is gone gets a message, not a gap."""
    figures = []
    for i in ids:
        label = html.escape(piece_label(pieces[i]), quote=True)
        if i in items_by_id and os.path.exists(storage.photo_path(items_by_id[i])):
            photo = (f"<img src='data:image/jpeg;base64,{thumb(items_by_id[i], 640)}' "
                     f"alt='{label}'>")
        elif i in items_by_id:
            photo = "<div class='lc-missing'>Photo not found</div>"
        else:
            photo = "<div class='lc-missing'>No longer in your wardrobe</div>"
        figures.append(f"<figure>{photo}<figcaption>{chip(pieces[i]['hex'])}"
                       f"<span>{label}</span></figcaption></figure>")
    return f"<div class='lc-pieces n{len(ids)}'>{''.join(figures)}</div>"


def fb_signature(feedback):
    return tuple(sorted((storage.outfit_key(f["items"]), int(f["label"])) for f in feedback))


def make_plan(items, feedback, weight):
    scorer, model = planner.build_scorer(items, feedback, weight)
    disliked = [f["items"] for f in feedback if f["label"] == 0]
    week, notes, cands = planner.plan_week(scorer, disliked_ids=disliked)
    by_id = {it["id"]: it for it in items}
    # How each planned piece looked at planning time, so colours always match the explanation.
    pieces = {i: {"category": by_id[i]["category"], "main_colour": by_id[i]["main_colour"],
                  "hex": display_hex(by_id[i])}
              for d in week or [] for i in d["ids"]}
    return {"week": week, "notes": notes, "n": len(cands), "n_feedback": model.n_used,
            "personalised": scorer.personalised, "weight": weight, "fb": fb_signature(feedback),
            "pieces": pieces, "version": ss.get("plan_version", 0) + 1}


def plan_now(keep_previous):
    """Button callback, so the new plan is ready before the page is drawn again."""
    old = ss.get("plan")
    ss.plan = make_plan(storage.load_wardrobe(), storage.load_feedback(),
                        ss.get("pref_weight", planner.PREF_WEIGHT))
    ss.prev_plan = old if keep_previous else None
    ss.plan_version = ss.plan["version"]


def rate(ids, label, chosen):
    """Button callback: save or change a rating; pressing the chosen one again removes it."""
    if chosen:
        storage.clear_feedback(ids)
    else:
        storage.set_feedback(ids, label)


def style_preferences(model, scorer, cands, feedback, items_by_id):
    """'My style preferences': feedback counts, model status, learned preferences, evaluation."""
    with st.container(key="style-prefs", width=704):
        st.header("My style preferences", anchor=False)
        with st.grid(3, min_column_width=90, gap="small"):
            st.metric("Liked", sum(f["label"] == 1 for f in feedback))
            st.metric("Disliked", sum(f["label"] == 0 for f in feedback))
            st.metric("Taste model", "Ready" if model.ready else "Not yet")
        note(model.reason + (" Ready means there are enough ratings to train the model. "
                             "It does not mean its predictions are accurate." if model.ready else
                             " Until then outfits are ranked on compatibility only."))
        if model.ready:
            likes, dislikes = planner.summarise_preferences(model)
            if likes or dislikes:
                if likes:
                    st.markdown("**You tend to like:** " + ", ".join(likes))
                if dislikes:
                    st.markdown("**You tend to avoid:** " + ", ".join(dislikes))
                note(f"Learned from {model.n_used} ratings - a small sample, so treat these as "
                     "tentative. They come straight from the model's largest weights.")
            else:
                note("No single feature stands out in your ratings yet.")
        st.slider("Personalisation weight", 0.0, 0.5, planner.PREF_WEIGHT, 0.05, key="pref_weight",
                  help="final score = (1 - weight) x compatibility + weight x predicted like. "
                       "0 = ignore ratings; higher = ratings matter more. Applies when you "
                       "(re-)plan.")
        with st.expander("How well does the model predict my ratings?"):
            evaluation_panel(model, scorer, cands, feedback, items_by_id)


def evaluation_panel(model, scorer, cands, feedback, items_by_id):
    X, y = planner.training_data(list(items_by_id.values()), feedback)
    ev = preference.evaluate(planner.FEATURE_NAMES, X, y)
    if not ev["ready"]:
        note(ev["reason"] + " No evaluation is shown for so few ratings.")
        return
    rows = [{"Metric": m.capitalize(), "Training (optimistic)": f"{ev['train'][m]:.2f}",
             "Cross-validated": f"{ev['cv'][m]:.2f}" if ev["cv"] else "-"}
            for m in ("accuracy", "precision", "recall", "f1")]
    st.html(table_html(rows, "Taste model scores on your ratings"))
    baseline = ev["majority_baseline_accuracy"]
    if ev["cv"] and ev["cv"]["accuracy"] <= baseline:
        st.markdown(f"**Not better than guessing yet:** {ev['cv']['accuracy']:.2f} cross-validated "
                    f"accuracy, against {baseline:.2f} for always guessing the more common rating.")
    note(f"Majority-class baseline accuracy: {baseline:.2f}. "
         + (f"Cross-validation: {ev['cv_folds']}-fold stratified; scaler and model re-fitted in "
            "every fold, so held-out ratings never influence training."
            if ev["cv"] else ev["cv_reason"])
         + f" Based on {ev['n']} ratings - too few for reliable numbers.")
    if scorer.personalised and len(cands) > 2:
        rho = spearmanr([c["base_rank"] for c in cands], [c["rank"] for c in cands]).statistic
        note(f"Personalised vs compatibility-only ranking of all {len(cands)} possible outfits: "
             f"Spearman correlation {rho:.2f} (1.00 = identical order).")
        liked, disliked = [], []
        for f in feedback:
            if all(i in scorer.index for i in f["items"]):
                idx = [scorer.index[i] for i in f["items"]]
                base = scorer.base_score(idx)
                base_rank = 1 + sum(c["base"] > base + 1e-12 for c in cands)
                (liked if f["label"] else disliked).append(
                    (base_rank, planner.rank_of(scorer, cands, idx)))
        if liked and disliked:
            mean = lambda v, k: sum(x[k] for x in v) / len(v)  # noqa: E731
            st.html(table_html(
                [{"Rated outfits": name, "Avg rank, compatibility only": f"{mean(v, 0):.1f}",
                  "Avg rank, personalised": f"{mean(v, 1):.1f}"}
                 for name, v in (("Liked", liked), ("Disliked", disliked))],
                "Average rank of the outfits you rated"))
            note("These outfits are the training data, so this shows the model fitting your "
                 "ratings, not how well it generalises.")


def what_changed(prev, plan, scorer, cands):
    """Before / after comparison, shown after a re-plan."""
    pairs = list(zip(prev["week"], plan["week"]))
    changed = sum(set(b["ids"]) != set(a["ids"]) for b, a in pairs)
    st.header("What changed", anchor=False)
    st.markdown(f"**{changed} of {len(pairs)} days** have a different outfit. "
                f"Ratings used before: {prev['n_feedback']}, after: {plan['n_feedback']}.")
    rows = []
    for b, a in pairs:
        row = {"Day": b["day"][:3], "Before score (rank)": f"{b['score']:.3f} ({b['rank']})",
               "Old outfit now": "-"}
        if cands and all(i in scorer.index for i in b["ids"]):
            idx = [scorer.index[i] for i in b["ids"]]
            row["Old outfit now"] = (f"{scorer.score(tuple(idx))['score']:.3f} "
                                     f"({planner.rank_of(scorer, cands, idx)})")
        row["After score (rank)"] = f"{a['score']:.3f} ({a['rank']})"
        row["Before outfit"] = short_desc(prev["pieces"], b["ids"])
        row["After outfit"] = short_desc(plan["pieces"], a["ids"])
        rows.append(row)
    with st.expander("Compare scores and ranks before and after"):
        note(f"Rank 1 = best of {plan['n']} possible outfits.")
        st.html(table_html(rows, "Each day's outfit, score and rank before and after the re-plan",
                           stack=True))


def open_outfit(d, plan, items_by_id, scorer, cands, feedback, ratings):
    """The chosen day: photos, one reason, rating buttons and the full details on tap."""
    pieces = plan["pieces"]
    known = scorer is not None and all(i in scorer.index for i in d["ids"])
    current = ratings.get(storage.outfit_key(d["ids"]))
    with st.container(key=f"outfit-{plan['version']}-{d['day']}", gap="small"):
        st.subheader(d["day"], anchor=False)
        photos, words = st.columns([3, 2], gap="medium")
        photos.html(outfit_html(items_by_id, pieces, d["ids"]))
        with words:
            st.html(f"<p class='lc-reason'>{html.escape(short_reason(d['explanation']))}</p>")
            if not known:
                note("A piece in this outfit is no longer in your wardrobe. Re-plan to replace it.")
            with st.container(key="rate-row"):
                for label, text, done, icon in ((1, "Like", "Liked", ":material/thumb_up:"),
                                                (0, "Dislike", "Disliked", ":material/thumb_down:")):
                    chosen = current == label
                    st.button(done if chosen else text, icon=":material/check:" if chosen else icon,
                              key=f"fb_{label}_{plan['version']}_{d['day']}",
                              type="primary" if chosen else "secondary", width="stretch",
                              on_click=rate, args=(d["ids"], label, chosen))
            if current is not None:
                note(f"Rating saved. Tap {'Liked' if current else 'Disliked'} again to remove it.")
            with st.expander("Why this outfit?"):
                st.markdown(d["explanation"])
                st.markdown(d["personal"] or
                            "Ranked on compatibility only (personalisation not active yet).")
                st.markdown(f"Score **{d['score']:.3f}** · rank **{d['rank']}** of {plan['n']} "
                            "possible outfits (1 is best).")
                if plan["fb"] != fb_signature(feedback) and known and cands:
                    idx = [scorer.index[i] for i in d["ids"]]
                    now = scorer.score(tuple(idx))
                    st.markdown(f"With your latest ratings this outfit now scores "
                                f"**{now['score']:.3f}** (rank {planner.rank_of(scorer, cands, idx)}"
                                f" of {len(cands)}).")
                note(BASELINE_NOTE + (" " + EARLY_NOTE if plan["personalised"] else ""))


with tab_plan, st.container(key="tab-week"):
    items = storage.load_wardrobe()
    items_by_id = {it["id"]: it for it in items}
    feedback = storage.load_feedback()
    ratings = storage.feedback_lookup(feedback)
    ss.setdefault("plan", None)
    ss.setdefault("prev_plan", None)
    weight = ss.get("pref_weight", planner.PREF_WEIGHT)
    plan, prev = ss.plan, ss.prev_plan
    has_week = bool(plan and plan["week"])
    missing = planner.missing_parts(items)

    # one trained model + candidate ranking per run, reflecting the latest saved ratings
    scorer_now = model_now = None
    cands_now = []
    if items:
        scorer_now, model_now = planner.build_scorer(items, feedback, weight)
        cands_now = planner.candidates(scorer_now) if not missing else []

    with st.container(key="week-head"):
        st.header("Your week", anchor=False)
        st.button("Plan my week", key="plan-btn", icon=":material/calendar_add_on:",
                  type="secondary" if has_week else "primary", disabled=bool(missing),
                  on_click=plan_now, args=(False,), width="stretch")
        if has_week:
            st.button("Re-plan with my feedback", key="replan-btn", icon=":material/refresh:",
                      type="primary", disabled=bool(missing), width="stretch",
                      on_click=plan_now, args=(True,))

    if not items:
        st.info("Your wardrobe is empty. Add photos of a top, a bottom and footwear in the Add tab. "
                "A dress counts as a top and a bottom.", icon=":material/add_a_photo:")
    elif missing:
        st.info("To plan a week, add " + ", ".join(missing) + " in the Add tab. If you already have "
                "one, check its category in the Wardrobe tab.", icon=":material/add_a_photo:")
    elif not has_week:
        note("Get seven outfits from the clothes in your wardrobe, then open each day to see why "
             "it was chosen and rate it.")
        note(BASELINE_NOTE)

    if has_week:
        week, pieces = plan["week"], plan["pieces"]
        days = [d["day"] for d in week]
        if ss.get("day_pick") not in days:
            ss.day_pick = days[0]
        with st.container(key="week-picker", gap=None):
            strips = st.empty()
            selected = st.segmented_control("Choose a day", days, required=True, key="day_pick",
                                            format_func=lambda day: day[:3], width="stretch",
                                            label_visibility="collapsed")
            strips.html(strips_html(week, pieces, ratings, selected))

        if plan["personalised"]:
            lead, rest = EARLY_NOTE, BASELINE_NOTE
        elif model_now is not None and not model_now.ready:
            lead, rest = "Ranked on compatibility only.", f"{model_now.reason} {BASELINE_NOTE}"
        else:
            lead, rest = "Ranked on compatibility only.", BASELINE_NOTE
        st.html("<div class='lc-notes'>"
                f"<p><strong>{html.escape(lead)}</strong> {html.escape(rest)}</p>"
                + "".join(f"<p class='limit'>{html.escape(n)}</p>" for n in plan["notes"])
                + "</div>")
        if any(i in items_by_id and (items_by_id[i]["category"], items_by_id[i]["main_colour"])
               != (p["category"], p["main_colour"]) for i, p in pieces.items()):
            st.info("You corrected a piece after this plan was made. Re-plan to use the correction.",
                    icon=":material/edit:")
        elif plan["fb"] != fb_signature(feedback):
            note("Your ratings have changed. Re-plan to use them.")

        open_outfit(next(d for d in week if d["day"] == selected), plan, items_by_id,
                    scorer_now, cands_now, feedback, ratings)

        if prev and prev["week"]:
            what_changed(prev, plan, scorer_now, cands_now)

    if items:
        style_preferences(model_now, scorer_now, cands_now, feedback, items_by_id)

note("AI wardrobe and weekly outfit planner. Compatibility scores are a baseline, not a trained model.")
