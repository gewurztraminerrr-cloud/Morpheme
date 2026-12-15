# Stable State Summary — December 14, 2026 (Start Over Point)

## Start Over Point Tag
```
START_OVER_POINT_DECEMBER_14
```
*(Also tagged as `stable-2026-12-14`)*

## Latest Commit ID
*(Populated upon commit of this summary — see final commit on `main`)*

## Synchronization Status

| Environment    | Status | Commit / Notes |
|----------------|--------|----------------|
| **localhost**      | ✅ Synchronized | `main` synced with `origin/main`, tracked files clean |
| **GitHub (main)**  | ✅ Synchronized | Pushed to `origin/main` with `START_OVER_POINT_DECEMBER_14` and `stable-2026-12-14` tags |
| **morpheme.games** | ✅ Synchronized | Deployed to `132.148.72.249` (PM2 `morpheme` online, verified live `HTTP/2 200`) |
| **App / Client**   | ✅ Synchronized | Web/PWA & Flutter WebView shell (`morpheme_word_game`, `v1.0.0+3`) synced with live `https://morpheme.games/` |

---

## Session Highlights & Updates (December 14, 2026)

1. **Tools → Random Word: Paired Blue-Bordered `Starts With / Contains` Filter** (`140a42cb`):
   - Replaced the standalone `#random-contains` dropdown in [`templates/index.html`](file:///Users/jeffbabiak/templates/index.html) with `.random-letter-filter-pair.list-letter-filter-pair` containing `#random-letter-mode-filter` (`Starts With` / `Contains`) and `#random-contains` (`All` / `Any`, `A`–`Z`), matching **Tools → Word Lists**.
   - Updated [`static/js/tools.js`](file:///Users/jeffbabiak/static/js/tools.js) (`setupRandomWordTool` & `generateRandomWord`) and [`app.py`](file:///Users/jeffbabiak/app.py) (`/api/tools/random_word`) to support `letter_mode` (`starts_with` vs `contains`).
   - Styled across desktop, tablet, and mobile in [`static/css/play.css`](file:///Users/jeffbabiak/static/css/play.css) and [`static/css/style.css`](file:///Users/jeffbabiak/static/css/style.css).

2. **Lobby Active Rooms: Exclude Guests from Average Rating** (`e1e0c267`):
   - Excluded `Guest_`-prefixed players from both the rating sum and player count divisor in [`static/js/lobby.js`](file:///Users/jeffbabiak/static/js/lobby.js) (`display_average_rating`) and [`app.py`](file:///Users/jeffbabiak/app.py) (`average_rating`).

3. **Guest Username Reservation & Scalable Guest IDs** (`13836fba`):
   - Reserved the `Guest_` prefix (case-insensitive) in [`app.py`](file:///Users/jeffbabiak/app.py) (`register`) so regular accounts cannot register `Guest_...` usernames.
   - Expanded [`guest_login`](file:///Users/jeffbabiak/app.py) in [`app.py`](file:///Users/jeffbabiak/app.py) from 5-digit IDs (`10000`–`99999`) to progressive 5-to-10 digit ranges (`10000`–`9,999,999,999`) across 24 attempts.

4. **FAQ Updates** (`3bc36cc9`, `f95106ff`):
   - Added **"What is everything on the Spinner Set?"** (`#faq-spinner-set-explained`) under **Game Rooms** in [`templates/index.html`](file:///Users/jeffbabiak/templates/index.html), explaining the Top Label, `Diff`, `Min`, `Dict`, `Words`, `Format`, `Bonus`, and the clickable **Spinner Set Odds** window.
   - Updated **"How do I get rid of the black strip along the top of my mobile device?"** (`#faq-mobile-black-strip`) ending sentence to: *"The content not part of the app appears. Swipe back up and let the content collapse quickly on its own."*

5. **Tools → Random Word & Is Valid: Responsive Length, Dictionary & Division Badges** (`8a2f379d`, `5b92f01b`, `e8f8a749`):
   - On **desktop/laptop (`min-width: 901px` / `body.is-desktop`)**: centered `#random-word-badges` and `#valid-word-badges` with the length, dictionary (`NWL`, `CSW`, `AW`), and `Div X of Y (Z of W pts)` badge inline on the same row.
   - On **mobile (`max-width: 900px` / `body.is-mobile`)**: placed `#random-word-div-badge` / `#valid-word-div-badge` centered on its own row directly beneath the dictionary badges using `.tool-word-div-break`.

6. **Leaderboards Username Search: Friends Dropdown Popup** (`4a377e92`):
   - Added `#lb-friends-dropdown` to `#lb-search-input` in [`static/js/leaderboard.js`](file:///Users/jeffbabiak/static/js/leaderboard.js) and [`static/css/play.css`](file:///Users/jeffbabiak/static/css/play.css), fetching `/api/friends/list` on click/focus, filtering as the user types, and highlighting the selected friend immediately.

7. **Mobile Round Replay Controls Layout** (`f7359063`):
   - Compacted `.history-walkthrough-section .replay-watch-btn` horizontally on mobile in [`static/css/play.css`](file:///Users/jeffbabiak/static/css/play.css) (`width: auto`, wrapping subtext) and styled `#skip-replay-btn` (`Show All`) with `white-space: nowrap; flex-shrink: 0;` so `Watch Replay`, `Show All`, and `User Entry / All` fit cleanly without wrapping or colliding.

8. **MP Word Explorer: `Already Present` Exclusions** (`65ddc1af`):
   - Added `is_already_present_excluded` in [`app.py`](file:///Users/jeffbabiak/app.py) to exclude `-IC`/`-ICS`, `-AL`/`-ALS`/`-ALLY`, `-RS`/`-ERS`/`-INGS`/`-LY`/`-NESS`/`-LESS`/`-FUL`, and common prefix derivations (`RE-`, `UN-`, `DIS-`, `MIS-`, `PRE-`, `NON-`) from both Input Words and Output Matches when Maneuver is `already_present`.

9. **Tools → Word Lists: Likelihood Numerical Ordering** (`97c6d294`):
   - Updated `build_likelihood_list` in [`app.py`](file:///Users/jeffbabiak/app.py) and `fetchListsData` / `openFullListModal` in [`static/js/tools.js`](file:///Users/jeffbabiak/static/js/tools.js) so all `*likelihood*` lists always sort by numerical likelihood score descending (most likely first), ignoring the Alphabetical/Random selector.
