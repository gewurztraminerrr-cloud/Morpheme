# Morpheme Stable State Summary — December 1, 2026 (Start Over Point)

**Stable Sync Point Branch**: `main`  
**Latest Feature Commit ID**: `8febf187e2cac7fde21373df215dbdd32e426487`  
**Start Over Point Tags**: `START_OVER_POINT_DECEMBER_1`, `START_OVER_POINT_TODAY`, `stable-2026-12-01`  
**Timestamp**: December 1, 2026 ~ 12:04 EST  
**Environments Synchronized**: Localhost (`http://127.0.0.1:5001`), GitHub (`gewurztraminerrr-cloud/Morpheme:main`), Production VPS (`https://morpheme.games`), and App Client.

---

## 1. System Synchronization State

| Environment | Status | Verification Notes |
| :--- | :--- | :--- |
| **Local Workspace** | ✅ Synchronized | Working tree clean, all changes committed |
| **Local Server** | ✅ Synchronized | Running on port 5001 (`HTTP/1.1 200 OK`) |
| **GitHub Remote** | ✅ Synchronized | Pushed to `origin/main` (`gewurztraminerrr-cloud/Morpheme`) |
| **Production VPS** | ✅ Synchronized | Deployed to 132.148.72.249, PM2 online (`HTTP/2 200 OK` on `https://morpheme.games/`) |
| **App / Client** | ✅ Synchronized | Desktop, laptop, and mobile layouts verified |

---

## 2. Key Features, Improvements & Bug Fixes (November 28 – December 1, 2026)

### A. Desktop & Laptop Game Room Auto-Scroll (`app.js`, `play.js`)
- **Default Room Entry Scroll**: On desktops and laptops, entering any game room (`page-play`) defaults to scrolling down to the very bottom (`window.scrollGameRoomToBottomDesktop(true)`).
- **New Round Start Scroll**: At the start of every new round (`isNewRound`), the window automatically scrolls down to the very bottom, using `wordInput.focus({ preventScroll: true })` so focusing the input does not disrupt bottom alignment.

### B. Tools Word List Dropdowns (`templates/index.html`)
- **Consistent `WORD LIST: ` Prefix**: Updated all 12 word-list `<select>` dropdowns across Tools (`random-words-dict-select`, `random-dict`, `reverse-dict-dict`, `combo-dict`, `combo-explorer-dict`, `valid-dict`, `sub-dict`, `sub-dict-random`, `seq-dict`, `list-type-filter`, `work-on-dict-filter`, `unscramble-dict`) so every option starts with `WORD LIST: ` (e.g., `WORD LIST: CSW`, `WORD LIST: NWL`).

### C. Leaderboards & Achievements `?` Help Buttons (`leaderboard.js`, `tools.js`, `templates/index.html`)
- **Leaderboard Table Help**: Added a `?` button (`.title-help-btn`) next to all 10 Leaderboard table titles with detailed explanations of each metric.
- **Achievements Modal Help**: Added `#achievement-help-btn` next to `[username]'s Achievements` (`#achievement-title-text`) containing the full Achievements overview and 8 table descriptions from the FAQ.

### D. Combo Checker `?` Help Modal (`templates/index.html`)
- **Manual Tab & Microprocedures (MP)**: Restored the full MP explanation (`0MP`, `1MP`, `2MP` examples), the **`LIVEE (LIVE + E)` &rarr; `WEEVIL`** made-up sequence example, and **LIC (Letters In Common)**.
- **MP Explorer Dropdowns**: Added thorough explanations and word-association examples for **Difference** (`All, 0, 1, 2, 3`), **MP Value** (`0 MP, 1 MP, 2 MP, 3 MP, All`), and **Direction** (`Both, Forwards, Backwards`, using `STAR ↔ RATS` and `DIAPER ↔ REPAID`).

### E. Forum `?` Help Descriptions (`forum.js`, `templates/index.html`)
- **Community Board**: Displays the Forum FAQ overview.
- **General**: `"General discussion about Morpheme or anything, really."`
- **Screenshots/Recordings**: `"Show off your high scores and cool boards. You can link your proofs/plays from Youtube here! You are also able to screencap the results page(s) of rounds you played and display those here also!"`

### F. FAQ & "What Am I Looking At?" Updates (`templates/index.html`, `howtoplay.css`)
- **FAQ Updates**:
  - Added colon after `Also, my username here is:`.
  - Updated Easy/Medium/Hard difficulty explanation (0–15% Easy, 16–30% Medium, 31%+ Hard from the hardest-words file, with planned switch to tally divisions) and removed *"What determines the difficulty level of a board?"*.
  - Updated All Words Lime Green highlight wording and removed *"How many points do Bonus Words give, and how does length affect the score?"*.
  - Updated Expected Score explanation (*"based on the score at which you would have received 0 points for your performance"*).
  - Updated Subanagrams mobile Shuffle button location (timer bar on the right).
  - Updated Game Formats (Rotation `0 degrees`, Either/Or `R/E`, Penalty `Min` length requirement, Mania `each time`, Density white-tile dynamic shift, Equality Freq removed `(200+)`).
  - Updated *"Is there a faster way to view a user's profile?"* (clicking a player's username opens Mini Profile; colored rating square removed).
  - Updated Combo Checker FAQ (Manual + MP Explorer dropdowns).
  - Updated Board Generation (removed `(NWL/CSW)`, clarified Bonus Word is stamped last of the ~45 snaked words).
  - Updated Hidden Features #5 (*"Clicking on a user’s point value during intermission displays all the words they got in blue under All Words."*).
  - Updated CC/FC shortcut links to mention pressing **Back**.
  - Updated QU tile demo grid with `.faq-qu-*` theme-aware classes in `howtoplay.css` for crisp contrast in both dark and light/white themes.
  - Added `All across are 3m` in the Lobby matrix visual.
  - Updated Active Rooms (`First Come First Serve, Split Points, and Cube`, bold **`and/or`**) and removed *"How do I search or sort rooms by average rating in the Lobby?"*.
  - Updated sliding windows tip and Forum *"Scroll to Bottom"* description.
- **"What Am I Looking At?" Modal**:
  - Added the light blue Split Points **`Show Rooms`** button next to the red FCFS `Show Rooms` button.
  - Updated Selected Game Info example to `FCFS • 4x4 | 3m`.

### G. Cache Busting
- Incremented `howtoplay.css?v=1795700001`, `forum.js?v=1795770021`, `app.js?v=1795770002`, `play.js?v=1795686001`, `leaderboard.js?v=1793464001`, and `tools.js?v=1795770018` in `templates/index.html`.
