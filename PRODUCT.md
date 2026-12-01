# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

**Primary:** an everyday user on a phone, planning what to wear from clothes they already own. Their job is to turn their wardrobe into a week of outfits, correct what the app got wrong, and rate suggestions. When priorities conflict, this user comes first.

**Secondary:** faculty evaluators assessing the third-year engineering coursework (UCS553 mini project). They need to see and question how the ML works.

## Product Purpose

La Catrina turns photos of a person's own clothes into a digital wardrobe, plans seven outfits from it, and learns from Like / Dislike ratings.

It succeeds when:

- the user can go from photos to a valid, varied, explained week on a phone;
- corrections and ratings are saved, and ratings visibly affect later rankings;
- each algorithm has a clear purpose and can be explained in a faculty evaluation.

## Positioning

**La Catrina plans from your real clothes, and the app keeps them local.** Photos, corrections, ratings and model processing stay on the computer running the app, with no account, cloud backend or external database.

Limits on this claim. Do not describe the product as fully private or say that nothing ever leaves the device:

- On a phone, photos are sent over the local network to the computer running the app. The documented setup uses plain HTTP and has no sign-in, so anyone who can reach that address can use the app.
- The CLIP model is downloaded from Hugging Face on first use. Later loads may still contact Hugging Face.
- Streamlit's usage statistics are on by default, and the project does not turn them off.
- As of 2026-11-30, the GitHub repository contains 17 wardrobe photos, `data/wardrobe.json` and `data/feedback.json`. This is a repository choice, not app behaviour. Whether they should stay there is undecided.

## Operating Context

- The app runs on a computer. The user opens it in that computer's browser, or on a phone on the same Wi-Fi.
- It has three tabs:
  - **Add:** upload photos. On phones, the upload control can open the camera. The optional in-page camera needs HTTPS or localhost.
  - **Wardrobe:** review each item and correct its category or main colour.
  - **Week plan:** set the personalisation weight, plan the week, rate outfits, and re-plan to compare rankings. It also holds **My style preferences**.
- Clothes are usually photographed at home, on a bed or floor, in uneven light.
- For the coursework, the app is presented with a written report (`report/`), a slide deck (`ppt/`) and `PROJECT_CONTEXT.md`.

## Capabilities and Constraints

**Must be preserved.** UI work must not change any of the following unless the user explicitly asks:

- all existing ML functionality and recommendation logic
- outfit generation rules
- wardrobe data and user ratings
- backend logic

**Fixed constraints:**

- Python + Streamlit
- local, CPU-only and free: no GPU, database server, paid APIs or cloud hosting. Data stays in local JSON files.
- honest ML caveats (see Product Principles)

**Current behaviour:**

- **Categories:** CLIP zero-shot (`openai/clip-vit-base-patch32`) chooses one of shirt, T-shirt, jeans, trousers, skirt, dress, jacket, footwear or accessory. Tank tops and camisoles count as T-shirts.
- **Colours:** K-Means finds up to 3 distinct colours and names them from a 25-colour palette. Users can correct the main colour.
- **Outfits:** top + bottom, or a dress, plus required footwear. A jacket and an accessory are optional.
- **Compatibility:** 50% CLIP visual similarity and 50% HSV colour harmony. This is an untrained baseline.
- **Week:** 7 outfits with no exact repeats, at most 3 uses per piece, and disliked outfits skipped. If the wardrobe is too small, these limits are relaxed and the app says so. Missing required pieces are named.
- **Personalisation:** scikit-learn Logistic Regression on 42 named outfit features.
  - It starts at 6 ratings, including at least 2 likes and 2 dislikes. Before that, ranking uses compatibility only.
  - The default score is 70% rescaled compatibility and 30% predicted like. The user can set the preference weight from 0 to 0.5.
  - Likes cannot raise outfits in the bottom 25% for compatibility.
- **Ratings:** one per outfit. The user can change or clear it, and the model retrains on the next app run. The displayed week stays as planned until the user re-plans.

**Terminology:** Add, Wardrobe, Week plan, My style preferences, Like, Dislike, Plan my week, Re-plan with my feedback.

**Not available:** accounts, deleting a wardrobe item in the app, or weather, occasion or calendar context.

## Brand Commitments

- **Name:** La Catrina.
- **User's UI direction, in their own words:** "Maintain a aesthetic look with good spacing, responsive layouts, smooth interactions, and clear visual hierarchy and attractive visuals. more genz". "More genz" describes only the look; it does not narrow the audience (confirmed 2026-12-01). The chosen style is **Swatch Book**, approved on 2026-12-01 (see `.impeccable/surfaces/app-py.md`).
- **Swatch Book replaced the earlier vintage film look**, which was never a fixed commitment. `DESIGN.md` describes the current look.

## Evidence on Hand

- **Category accuracy:** 87.2% on 900 public product images (785/900, 95% CI 84.9–89.2%). See `eval_results/public_eval.md`. The 10/10 result on the project's own labelled photos is optimistic, because prompts were changed after seeing them.
- **Main colour:** on 869 public images, 21.9% exact name and 36.6% same colour family. On the 10 labelled photos, 4/10 exact.
- **Colour calibration experiment:** held-out product photos improved from 20.2% to 39.3%, but the 10 phone photos fell from 4/10 to 2/10. The app does not use it. See `eval_results/colour_calibration.md`.
- **Preference model on real ratings (checked 2026-11-30):** 10 ratings, 6 likes and 4 dislikes.
  - Cross-validated accuracy is 0.30, below the 0.60 majority-class baseline. Training accuracy is 0.90.
  - This is no evidence that the model predicts the user's taste yet. The sample is very small.
  - Reproduce with `python evaluate.py --preferences`; results change as ratings change. The preference results in `PROJECT_CONTEXT.md` predate these ratings.
- **Simulated users:** the 1.00 cross-validation results come from scripted preferences. Use them only as illustrations, never as evidence about real users.
- **Tests:** `test_personalisation.py` has 11 tests, using a synthetic wardrobe and temporary data.
- **Screenshots:** those in `report/La_Catrina_Report.docx` show the app as of 2026-11-25. The personalised screens use a demo wardrobe with sample ratings.
- **Wardrobe photos:** the real photos in `data/wardrobe/` are personal. Ask before using them in anything public.

There is no user study, testimonials, customer data, adoption figures or press. Do not invent any.

## Product Principles

1. **Start with the user's real wardrobe.** Suggest only pieces they own, and make corrections easy because detection will sometimes be wrong.
2. **Change the interface without changing the engine.** Scores, rules, data and ratings stay the same unless the user asks for a change.
3. **Do not overclaim.** Keep baseline and small-sample caveats visible, separate simulated results from real ones, and describe local storage accurately.
4. **Make personalisation earn its claims.** Explain it using real model factors, say nothing about taste before the model is ready, and treat readiness as permission to train, not proof of accuracy.
5. **Put the phone first and keep the ML inspectable.** The everyday task leads, and evaluators can still find the evidence.

## Accessibility & Inclusion

- WCAG AA text contrast. This was specified for the current interface, which was checked by calculating its main colour pairs, not with a full audit.
- Visible keyboard focus.
- Accessible names for icon-only controls.
- Respect for `prefers-reduced-motion`.
- Responsive layouts that work in a phone browser.
