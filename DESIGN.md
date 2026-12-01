---
name: La Catrina
description: A swatch-book outfit planner where the colours of your own clothes map the week.
colors:
  raspberry: "#D81E6A"
  ultramarine: "#2A3FD0"
  ultramarine-text: "#2437B8"
  page: "#F3F6FC"
  surface: "#FFFFFF"
  pale-blue: "#E3E9F7"
  ink: "#17152B"
  soft-ink: "#464A66"
  line: "#6C769F"
  table-line: "#B9C2DC"
typography:
  headline:
    fontFamily: "'Hanken Grotesk', sans-serif"
    fontSize: "26px"
    fontWeight: 800
  title:
    fontFamily: "'Hanken Grotesk', sans-serif"
    fontSize: "22px"
    fontWeight: 800
  subtitle:
    fontFamily: "'Hanken Grotesk', sans-serif"
    fontSize: "20px"
    fontWeight: 800
  metric:
    fontFamily: "'Hanken Grotesk', sans-serif"
    fontSize: "1.5rem"
    fontWeight: 600
  reason:
    fontFamily: "'Hanken Grotesk', sans-serif"
    fontSize: "1.0625rem"
    fontWeight: 600
    lineHeight: 1.4
  note:
    fontFamily: "'Hanken Grotesk', sans-serif"
    fontSize: "0.875rem"
    lineHeight: 1.45
  label:
    fontFamily: "'Hanken Grotesk', sans-serif"
    fontSize: "0.875rem"
    fontWeight: 600
    lineHeight: 1.25
  limit:
    fontFamily: "'Hanken Grotesk', sans-serif"
    fontSize: "0.8125rem"
    lineHeight: 1.4
rounded:
  base: "4px"
  mark: "50%"
spacing:
  tight: "4px"
  base: "8px"
  block: "12px"
components:
  button-primary:
    backgroundColor: "{colors.raspberry}"
    textColor: "{colors.surface}"
    rounded: "{rounded.base}"
    padding: "6px 12px"
    height: "44px"
  button-secondary:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.base}"
    padding: "6px 12px"
    height: "44px"
  tab:
    backgroundColor: "{colors.ultramarine}"
    textColor: "{colors.surface}"
    height: "44px"
  day-button:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.base}"
    height: "44px"
  day-button-hover:
    backgroundColor: "{colors.pale-blue}"
    textColor: "{colors.ink}"
  day-button-selected:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.surface}"
  select:
    backgroundColor: "{colors.pale-blue}"
    textColor: "{colors.ink}"
    rounded: "{rounded.base}"
    height: "44px"
  swatch-chip:
    width: "18px"
    height: "22px"
  photo-sample:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    typography: "{typography.label}"
    rounded: "{rounded.base}"
  corrected-tag:
    textColor: "{colors.ultramarine}"
    rounded: "{rounded.base}"
    padding: "0 8px"
  table-header:
    backgroundColor: "{colors.pale-blue}"
    textColor: "{colors.ink}"
    padding: "8px"
---

# Design System: La Catrina

## Overview

**Creative North Star: "The Swatch Book"**

La Catrina looks like a fabric mill's sample book. The interface is cool, flat and orderly: a full-width ultramarine header, a cool white page, ink text, small corners and neat labels. The zigzag edge of cut fabric appears only on colour swatches. The most varied colour comes from the user's clothes, not from decoration.

This is a task app, designed for phones first. The main action and visual choices come before model details. Evidence for the machine learning stays close by in expanders and tables, while the main limits stay visible. All three tabs share this look. Week plan has its own layout; Add and Wardrobe are simple single-column tasks.

The style has no film grain, polaroid frames, tilts or jitter. Photos keep their own colours and are never styled to look old. The layout may crop a photo, but the file itself is not edited.

**Key Characteristics:**
- A full-width ultramarine header on a cool white page.
- Zigzag-edged swatches filled with the user's clothing colours.
- Raspberry for main actions and chosen ratings, plus some Streamlit controls.
- One typeface, Hanken Grotesk, with strong headings and short labels.
- Flat surfaces, 4px corners and ink or blue-grey outlines.
- Clear model limits that stay visible.

## Colors

Cool neutrals and two strong interface colours leave room for the changing colours of the user's clothes.

### Primary
- **Raspberry** (`raspberry`): The main action and the chosen Like or Dislike button. White text on it has 4.87:1 contrast. It is also Streamlit's `primaryColor`, so Streamlit uses it for the slider track and thumb, a switched-on toggle and some hover and focus states. The text cursor in inputs is raspberry too. Tabs and the selected day replace Streamlit's raspberry with their own colours.

### Secondary
- **Ultramarine** (`ultramarine`): The header, links, text selection, the "Corrected" tag, the running-status background and the app's own focus outlines. White text on it has 7.72:1 contrast; as text on the page it has 7.13:1.
- **Ultramarine Text** (`ultramarine-text`): Streamlit's blue text colour, set through `blueTextColor`. It is not used for custom elements.

### Neutral
- **Cool White** (`page`): The page background.
- **White** (`surface`): Photo labels, day buttons, the gap around a selected swatch, the rating badge, and text and the tab marker on ultramarine.
- **Pale Blue** (`pale-blue`): Streamlit's secondary background for inputs, plus table headings, missing-photo messages and the hover colour for days.
- **Ink** (`ink`): Main text, swatch outlines and the selected day. Its contrast is 16.46:1 on the page.
- **Soft Ink** (`soft-ink`): Notes, plan limits, and row labels in stacked tables. Its contrast is 7.98:1 on the page.
- **Blue-Grey Line** (`line`): Control borders, dividers, scrollbars and lines between stacked table rows. Its contrast is 4.10:1 on the page, 4.44:1 on white and 3.65:1 on pale blue.
- **Table Line** (`table-line`): Table cell borders only. At 1.64:1 on the page, it is too faint for control borders.

### Clothing colours
These colours are data, not brand tokens, so none are listed in the token block. Each planned piece uses the first colour measured in its photo whose name matches its saved main colour. If none matches, such as after a correction, it uses the palette colour for that name. These swatch colours are stored with the plan and used only for display, never for scoring. Wardrobe swatches show measured colours that make up at least 1% of the result.

### Named Rules
**The Clothes Lead Rule.** Fill swatches with clothing colours, never brand colours. Never turn a clothing colour into a brand token or use a display colour for scoring.

**The Raspberry Rule.** In the app's own components, use a raspberry fill only for the main action or a chosen rating. Streamlit may also use it on built-in controls. Do not use it for the open tab, the selected day or general decoration.

**The Named Colour Rule.** Put a text label beside every small colour swatch. Give every day strip hidden text that lists its pieces, its rating if it has one, and whether it is open.

## Typography

**Display Font:** Hanken Grotesk (with sans-serif)
**Body Font:** Hanken Grotesk (with sans-serif)

**Character:** Hanken Grotesk is clear and friendly. Strong weight changes show importance without needing another typeface. Two self-hosted variable fonts cover weights 400 to 800 for Latin and extended Latin. Characters outside their ranges use the fallback font. The SIL Open Font License is in `static/OFL.txt`.

### Hierarchy
- **Headline** (800, 26px): The app name, in white on ultramarine.
- **Title** (800, 22px): Main sections such as "Your week", "What changed" and "My style preferences".
- **Subtitle** (800, 20px): The open day.
- **Metric** (600, 1.5rem): Rating counts and model status.
- **Reason** (600, 1.0625rem, 1.4): One short reason beside the open outfit, or below it on phones.
- **Body** (Streamlit's default): Explanations, form details and messages. The project does not set its size, weight or line height.
- **Note** (0.875rem, 1.45): Supporting text in soft ink, up to 70ch wide. The main model note uses the same size in ink, with an 800-weight opening and a 1.4 line height. Its block is up to 80ch wide.
- **Label** (600, 0.875rem, 1.25): Photo labels. Tabs, days, app buttons and expander headings are also 600 weight, but keep Streamlit's text size. The file uploader's own button is not included.
- **Limit** (0.8125rem, 1.4): Plan-specific limits in soft ink. The "Corrected" tag is the same size, at 600 weight.

### Named Rules
**The One Family Rule.** Use Hanken Grotesk for all text, with size and weight showing importance. Streamlit's Material Symbols font is only for icons.

## Layout

The page is one centred column, up to 1120px wide including its side padding. The header spans the whole window, and its contents line up with the page. Add, Wardrobe and "My style preferences" are up to 704px wide. The theme removes Streamlit's top padding and leaves 3rem at the bottom. Custom layouts mainly use 4px and 8px gaps, with some 12px gaps. Streamlit's own spacing handles the rest.

On Week plan, the order is the heading and plan buttons, the swatches and days, the model limits, then the open outfit. After a re-plan, "What changed" comes next. "My style preferences" comes last. Swatches and days use the same seven equal columns with 4px gaps. Strips are 52px tall on phones, 76px from 641px and 92px from 1000px.

- **Up to 640px:** "Plan my week" sits beside the heading, and "Re-plan with my feedback" gets its own row. The open outfit stacks, with the reason and ratings below the photos. The before-and-after table becomes labelled blocks, while the smaller model-score tables stay as grids.
- **From 641px:** The heading and both buttons share a row. Photos and text use a 3:2 split.
- **From 1000px:** Photos and swatches become taller; the structure stays the same.

Outfit photos use a six-column grid with 8px gaps:

- Two or four pieces sit two to a row.
- With three pieces, the first photo spans two rows.
- With five pieces, two photos sit above three smaller ones.

Photos are normally 124px tall on phones, 190px from 641px and 256px from 1000px. The bottom row of a five-piece outfit is 104px, 140px or 190px. Images fill their frames, so some edges may be cropped. In a three-piece outfit, the first photo grows to fill its two rows. Wardrobe photos are not cropped and are up to 160px wide.

Buttons, selects, expander headings and day buttons are at least 44px high. Tabs are at least 44px high and wide. The seven day buttons have no minimum width. With 16px side margins, they are about 46px wide at 375px and 38px wide at 320px. The space above each day, including its strip, is also part of its tap area. The slider and toggle keep Streamlit's sizes.

## Elevation & Depth

The app's own components are flat and use no shadows for depth. Backgrounds, white surfaces, outlines and the swatches' inner layers separate elements. The header uses a clipped `box-shadow` only to extend its background to the window edges, not to suggest depth. Streamlit still controls the shadows on its own pop-ups and messages.

### Named Rules
**The Flat Samples Rule.** Keep custom surfaces flat. Use background colours or outlines to separate them, not drop shadows or glows.

## Shapes

Custom controls, photo frames and tags have small 4px corners, and Streamlit's base and button corners are set to 4px too. The rating badge is a circle. Streamlit keeps the round shapes of its slider thumb and toggle.

Only swatches have a zigzag lower edge. Its teeth are 8px wide on day strips and 6px wide on chips. The same edge is cut into each layer, so the ink outline follows the zigzag even around pale colours. The outline is 1.5px on the top and sides, and the inner layers leave it visible along the zigzag. Day strips stack one equal band for each piece, in the plan's order. Chips show one colour.

### Named Rules
**The Cut Edge Rule.** Use the zigzag edge only on colour swatches. Keep the ink outline, and never add this edge to buttons, photos, panels or the header.

## Components

### Buttons
Buttons are direct and easy to tap.

- **Shape:** Small corners (`rounded.base`), at least 44px high, with 600-weight labels. Streamlit's normal padding is 6px by 12px.
- **Primary:** White text on raspberry. "Plan my week" is primary until a week exists. After that, "Re-plan with my feedback" is primary and "Plan my week" is secondary. The button for adding photos is primary once photos are selected.
- **Secondary:** Streamlit's light button with ink text and a blue-grey border. It is used for actions such as Save and for ratings that are not chosen.
- **Ratings:** Like and Dislike share two equal columns. A chosen rating is raspberry, shows a check and says "Liked" or "Disliked". A note explains how to remove it. The colour, icon and wording all show the choice.
- **Hover / Focus / Disabled:** Streamlit controls hover, pressed and disabled colours. Keyboard focus adds a 3px ultramarine outline with a 2px gap and replaces Streamlit's pink ring.

### Chips
Chips are small pieces of the swatch book, not buttons.

- **Colour chip:** 18px by 22px, with one clothing colour, an ink outline and a 6px zigzag. Screen readers skip it because its text label gives the name. Wardrobe labels also show each colour's share.
- **Corrected tag:** Ultramarine text and a 1px ultramarine outline, with no fill. It appears only on corrected items.

### Cards / Containers
Labels stay close to the photos they describe, like labels in a sample book.

- **Photo sample:** A photo above a white label with a colour chip and the piece's saved colour and category. It has 4px corners, no border and no shadow. Label padding is 7px by 8px, with an 8px gap beside the chip. The white area comes from the label, not an added photo frame.
- **Missing photo:** A pale blue area with a message. It says "Photo not found" or "No longer in your wardrobe", depending on the problem.
- **Expanders:** Streamlit panels with 4px corners and headings at least 44px high. They hold model details, explanations and comparisons.

### Inputs / Fields
Inputs use Streamlit's theme, with 4px corners and blue-grey borders.

- **Selects:** Pale blue and 44px high.
- **Uploader:** A pale blue area with a Streamlit button at least 44px high.
- **Slider:** A raspberry track and thumb. Its value is always ink, at 600 weight.
- **Focus:** The text cursor is raspberry. Text inputs, selects, the slider and the toggle keep Streamlit's focus styles. The app's ultramarine outline covers buttons, expander headings, links, tabs and day buttons.

### Navigation
The app name and the Add, Wardrobe and Week plan tabs share the ultramarine header. Each tab has an icon and a white 600-weight label. The open tab has a 4px white line below it. Keyboard focus adds a 3px white outline inside the tab (`outline-offset: -4px`). Streamlit animates the line and includes its own reduced-motion rule.

### Day Swatch Picker
This is the app's signature component. Each of the seven strips sits above its day in a single-choice picker. A hidden layer extends each day button over its strip, so tapping the colours opens that day. Focus and selection stay on the real day button. The strips are an ordered list with hidden descriptions, not a second set of controls.

- **Default:** Days are white with ink text and a 1.5px blue-grey border.
- **Hover:** The background turns pale blue, the border turns ink, and the text stays ink.
- **Selected:** The strip has a 3px ink outline on its top and sides, then a 3px white gap, then its colours. Both layers also follow the zigzag. The day turns ink with white, underlined text.
- **Rated:** A 20px white circle with a 1.5px ink outline shows a thumbs-up or thumbs-down. The strip's hidden text also says "liked" or "disliked".
- **Keyboard focus:** The day button has a 3px ultramarine outline with no gap.
- **Motion:** Day colours change over 150ms with `ease-out`. When a strip is selected, its outline grows over 180ms. When a day opens or a new plan appears, the outfit fades from 40% opacity and moves up 6px over 200ms. The last two use `cubic-bezier(0.16, 1, 0.3, 1)`. With `prefers-reduced-motion: reduce`, all three are off. Streamlit controls the motion of its own widgets.

### Model Notes
Model limits are part of the interface. A personalised plan always shows "Early taste estimate. Not yet reliable." in bold above the open outfit, followed by "Compatibility scores are an untrained baseline." Other plans start with "Ranked on compatibility only." and keep the same baseline note. If the taste model is not ready, they also explain why. When a week can be planned, the baseline note appears before the first plan too. Any limits relaxed for the plan are listed below these notes. Expanders may repeat the notes but must not replace them. A baseline note also appears below all three tabs.

"Ready" means the taste model has enough ratings to train, not that it is accurate. Keep that explanation beside the status. Training scores must say "optimistic". If cross-validated accuracy is no better than the majority-class baseline, say so in plain words. Keep evaluation scores separate from advice about the user's style.

### Data Tables
Tables use 14px text, aligned numbers, 8px cell padding, pale blue headings and thin borders. Headings wrap, and hidden captions describe each table. On phones, each row of the before-and-after table becomes a block with visible labels.

### Streamlit Styling Hooks
Theme settings are in `.streamlit/config.toml`. Use them first. `styles.css` repeats some of their colours as CSS variables and fixed values, so update both files when a colour changes.

Use Streamlit container keys when the theme cannot make a change. The stylesheet also uses Streamlit test IDs and widget classes, ARIA roles and states, React Aria details, child order and several `!important` rules. These are a maintenance risk: a Streamlit update could change them and break the layout, selected states, strip taps or focus outlines without causing a Python error. The rating badge also needs Streamlit's "Material Symbols Rounded" font.

This build was checked with Streamlit 1.67.0, but `requirements.txt` allows any version from 1.50. After changing versions, check all three tabs at phone and desktop widths. Also test the header and status message, strip taps, the selected day, keyboard focus, ratings, tables and reduced motion.

## Do's and Don'ts

### Do:
- **Do** use clothing colours in swatches, with a palette colour only when no measured colour matches the saved name.
- **Do** keep all seven strips lined up with their days and let people open a day by tapping its strip.
- **Do** show selection with more than colour: use an ink outline and white gap on the strip, and underline the day.
- **Do** put text beside every small colour chip, and use a check and a new label for a chosen rating.
- **Do** keep "Early taste estimate. Not yet reliable." and the baseline note visible together on personalised plans, outside expanders.
- **Do** keep buttons, tabs, expander headings, selects and day buttons at least 44px high.
- **Do** keep custom motion to short state changes (150ms to 200ms now) and turn it off when reduced motion is requested.
- **Do** use Streamlit theme settings first, then container keys. Recheck all styling hooks after a Streamlit update.

### Don't:
- **Don't** add grain, polaroid frames, tilts or jitter.
- **Don't** use raspberry for the open tab, the selected day or general decoration.
- **Don't** use the zigzag edge on anything except a colour swatch.
- **Don't** remove the ink outline from pale swatches or treat clothing colours as brand or scoring values.
- **Don't** rely on colour alone to show a choice or identify a small swatch.
- **Don't** hide the main model limits in an expander or treat "Ready" as proof of accuracy.
- **Don't** use the faint table line as a control border.
- **Don't** add drop shadows or glows to the app's own components.
