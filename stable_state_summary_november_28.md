# Morpheme Stable State Summary — November 28, 2026 (Start Over Point)

**Stable Sync Point Branch**: `main`  
**Latest Feature Commit ID**: `9373a4a706596aa4555f3ea70c531d044f7756f7`  
**Start Over Point Tags**: `START_OVER_POINT_NOVEMBER_28`, `START_OVER_POINT_TODAY`, `stable-2026-11-28`  
**Timestamp**: November 28, 2026 ~ 14:03 EST  
**Environments Synchronized**: Localhost (`http://127.0.0.1:5001`), GitHub (`gewurztraminerrr-cloud/Morpheme:main`), Production VPS (`https://morpheme.games`), and App Client.

---

## 1. System Synchronization State

| Environment | Status | Verification Notes |
| :--- | :--- | :--- |
| **Local Workspace** | ✅ Synchronized | Working tree clean, all files tracked and committed |
| **Local Server** | ✅ Synchronized | Running on port 5001 (`HTTP/1.1 200 OK`), verified via Selenium |
| **GitHub Remote** | ✅ Synchronized | Pushed to `origin/main` (`gewurztraminerrr-cloud/Morpheme`) |
| **Production VPS** | ✅ Synchronized | Deployed to 132.148.72.249, PM2 online (`HTTP/2 200 OK` on `https://morpheme.games/`) |
| **App / Client** | ✅ Synchronized | Mobile and desktop layouts tested and verified across all themes |

---

## 2. Key Features, Improvements & Bug Fixes (November 28, 2026)

### A. Random Word Tool Fix (Instant Generation & No Timeout)
- **Root Cause & Resolution**:
  - The endpoint `/api/tools/random_word` was previously executing `[w for w in filtered_words if w in DEFINITIONS_CACHE]` when `length="all"` (the default).
  - Because `DEFINITIONS_CACHE` uses an on-demand `DefinitionsProxy` backed by SQLite, running `w in DEFINITIONS_CACHE` across all 290,000+ words in CSW or 199,000+ words in NWL executed nearly 300,000 synchronous database queries, causing requests to hang for 90+ seconds and trigger gateway timeouts (504).
  - Replaced the exhaustive full-dictionary database iteration with fast in-memory length/letter filtering and bounded random candidate sampling (sampling up to 35 candidates for definition presence).
  - Reduced execution time from **92+ seconds to ~5 milliseconds**, restoring instantaneous random word generation across all length, letter, and dictionary options.

### B. Store in Tools Restoration (Desktop, Laptop, & Mobile)
- **Root Cause & Resolution**:
  - In commit `501ea793`, rules intended to hide inner panel titles (`h2`) inadvertently targeted `#page-tools .tool-header` with `display: none !important`.
  - Because `store.js` dynamically injects the top banner into `.tool-header`, the entire top section of the Store was hidden.
  - Refined the CSS selectors in `play.css` (lines 5658 and 12424) so only heading elements (`h2`) and `.setting-subpage-title` are hidden, preserving `.tool-header`.
  - Enforced `#tool-store .tool-header { display: flex !important; flex-direction: column !important; width: 100% !important; }` on both desktop and mobile viewports.
- **Restored Components**:
  - **Morpheme Boutique Storefront Hero Image**: Restored `/static/images/morpheme_store_front.jpg` on desktop and full-width card on mobile.
  - **Tournament Grid Showcase Image**: Restored `/static/images/morpheme_store_display.jpg` on desktop.
  - **Store Update Schedule Card**: Displays dynamic cycle dates ("Prices and products last updated on November 16, 2026" / "Next Store update will occur on December 16, 2026").
  - **Currency/Country Flag Badge**: Displays "Prices reflected for: [Flag] United States (USD)".
  - **Category Filter Buttons**: Displays "All Products (17)", "Tournament Hardware", "Phones & Tablets", "PC & Mac", "Dictionaries", and "Games & Gear".
- **Dynamic Re-rendering**:
  - Added `if (typeof window.renderMorphemeStore === 'function') window.renderMorphemeStore();` in `tools.js` under `window.showTool('store')` to ensure proper layout and custom scrollbar initialization whenever navigating to Store.

### C. Equal Padding Across Mods, Tools, and Settings (Desktop & Mobile)
- **Desktop & Laptop Equal Padding**:
  - Standardized inner content panels across Tools, Mods, and Settings to have equal padding in all directions (`14px` top, right, bottom, left).
  - Standardized bottom spacing across lists, forms, and custom scrollbar tracks for a neat, uniform appearance.
- **Mobile Equal Padding**:
  - Standardized `.tools-content` on mobile across Tools, Mods, and Settings to have equal padding in all directions (`10px` on all four sides).
  - Aligned the bottom clearance above the mobile bottom navigation bar so no panel has disproportionate or uneven gaps.

### D. Mods Tally Divisions Difficulty Toggle Switch Alignment
- **Right-Aligned Toggle Switch**:
  - Moved the toggle switch in the Tally Divisions Difficulty Mode panel in Mods to the right side of the card on both desktop/laptop and mobile devices (`margin-left: auto !important;`).
  - Mobile media query specifically sets `justify-content: space-between !important;` and `margin-left: auto !important;` on `.mod-toggle-label` / `.toggle-switch-wrapper`, placing the toggle switch neatly on the right side next to its descriptive title.

### E. Dynamic Word Lookup & Mods Tally Divisions Repopulate Examples Buttons (Desktop & Laptop)
- **Desktop/Laptop Sticky Bottom Positioning**:
  - Pinned the "Repopulate Examples" buttons along the bottom in both Word Charts (`#wc-refresh-tally-btn` in `#subtab-pane-wc-lookup`) and Mods (`#tally-repopulate-examples-btn` in `#mod-tab-tally-divisions`).
  - Users no longer have to scroll down to view or click them on desktop or laptop viewports.
- **Removed Vertical White Space**:
  - Tightened bottom padding on `#wc-examples-container` and `#tally-examples-container` to `0 !important`.
  - Tightened `.mod-action-card:last-of-type` in Mods to `padding-bottom: 6px !important; margin-bottom: 0 !important;`.
  - Set bottom bar container `padding: 0 !important; margin: 0 !important;`.
  - Set `#page-mods .tools-content` and `#mod-tab-tally-divisions` `padding-bottom: 0 !important;`.
- **Rounded Edges on Buttons & Containers**:
  - Applied `border-radius: 12px !important;` to the buttons and containers with matching border colors across dark, light gray, black, and white themes.
- **Rounded Bottom Corners in Dynamic Word Lookup**:
  - Ensured `#tool-word-chart #subtab-pane-wc-lookup .wc-lookup-bottom-bar` and `#wc-refresh-tally-btn` have `border-bottom-left-radius: 12px !important;` and `border-bottom-right-radius: 12px !important;` with `overflow: hidden !important;`.

### F. Mobile Bottom Padding Synchronization (Dynamic Word Lookup & Mods)
- **Consistent Distance Below Buttons on Mobile**:
  - Calibrated spacing below the "Repopulate Examples" button in Dynamic Word Lookup to a clean, comfortable `8px` above the mobile bottom navigation bar.
  - Synchronized Tally Divisions Difficulty in Mods to the exact same `8px` distance.
- **Eliminated Dramatic Padding Increase at Bottom of Mods**:
  - Fixed an issue where scrolling to the very bottom of Tally Divisions Difficulty in Mods caused the padding below the button to jump from 13px to 33px.
  - Removed the extra 20px bottom padding rule on `#mod-tab-tally-divisions` and tightened `#tally-examples-container` on mobile, keeping the distance below the button strictly stable at `8px` without any jumping.

### G. Dynamic Word Lookup Search Bar on Scroll
- **Natural Header Scrolling in Dynamic Word Lookup**:
  - Moved `.word-chart-search-bar` (word input textbox and "Check Point Value" button) inside `.wc-lookup-scroll-area` directly above `#wc-word-result-card`.
  - When users scroll down to browse division examples, the search bar scrolls cleanly out of view instead of remaining permanently glued to the top of the viewport.
  - When users scroll back to the top (`scrollTop === 0`), the search bar immediately appears again.

### H. Cache Busting & Asset Management
- **CSS & JS Cache Busted**:
  - Incremented stylesheet cache query parameter to `play.css?v=1795770030` across preload and stylesheet links in `templates/index.html`.
  - Incremented script cache query parameter to `tools.js?v=1795770017` in `templates/index.html`.
- **Theme Consistency**:
  - Verified full support and seamless appearance across dark mode, light gray (`theme-light-gray`), black (`theme-black`), and pure white (`theme-white`) themes.

---

## 3. Verification & Testing

- **Headless Chrome (Selenium) Automated Validation**:
  - **Random Word Tool**: Verified desktop and mobile execution (`Generate Random Word` successfully fetches and renders word, definition, division badge, and Wikipedia button within 1.5s).
  - **Live Production Check**: Verified `https://morpheme.games/` renders the Morpheme Boutique storefront image, schedule card, flag badge, and filter pills on both desktop (`1440x900`) and mobile (`390x844`).
  - **Equal Padding Check**: Verified uniform padding across all panels in Mods, Tools, and Settings.
  - **Toggle Switch Check**: Verified right-alignment of toggle switch in Tally Divisions Difficulty on mobile devices.
  - **Sticky & Scroll Check**: Verified sticky Repopulate Examples buttons and Dynamic Word Lookup search bar scrolling behavior.
- **Production Server Verification**:
  - `curl -I https://morpheme.games/` returned `HTTP/2 200 OK`.
  - Remote git commit hash verified.
  - PM2 process status: `online`.
- **Localhost Verification**:
  - `curl -I http://localhost:5001/` returned `HTTP/1.1 200 OK`.
