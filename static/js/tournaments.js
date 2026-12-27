
window.initTournamentsPage = function () {
    console.log('Initializing Tournaments Page');

    // Fast-path: Render cached tournament state immediately to avoid blank flashes
    if (window.currentTournamentState) {
        try { renderTournament(window.currentTournamentState); } catch (e) {}
    } else {
        try {
            const cached = sessionStorage.getItem('morpheme_tournament_state');
            if (cached) {
                const parsed = JSON.parse(cached);
                window.currentTournamentState = parsed;
                currentTournamentState = parsed;
                renderTournament(parsed);
            }
        } catch (e) {}
    }

    fetchTournamentStatus();

    // Set up polling while on the page
    if (window.tournamentPollInterval) {
        clearInterval(window.tournamentPollInterval);
    }
    window.tournamentPollInterval = setInterval(() => {
        const page = document.getElementById('page-tournaments');
        if (page && page.classList.contains('active')) {
            fetchTournamentStatus();
        }
    }, 15000); // 15s poll for fresher state
};

window.stopTournamentPolling = function () {
    if (window.tournamentPollInterval) {
        clearInterval(window.tournamentPollInterval);
        window.tournamentPollInterval = null;
    }
    if (window._tournamentAbortController) {
        try { window._tournamentAbortController.abort(); } catch (e) {}
        window._tournamentAbortController = null;
    }
    if (window._tournamentRetryTimer) {
        clearTimeout(window._tournamentRetryTimer);
        window._tournamentRetryTimer = null;
    }
};

let currentTournamentState = null;
window.currentTournamentState = null;

function formatUserFlagHtml(flag) {
    if (!flag) return '';
    if (typeof window.getFlagHtml === 'function') {
        const rendered = window.getFlagHtml(flag, 'margin-right: 4px; margin-left: 0;');
        if (rendered && !rendered.startsWith('<img')) {
            return `<span class="user-flag" style="margin-right: 4px; font-size: 0.95rem; line-height: 1; vertical-align: middle; display: inline-block; -webkit-tap-highlight-color: transparent; -webkit-touch-callout: none; user-select: none;">${rendered}</span>`;
        }
        return rendered;
    }
    return `<span class="user-flag" style="margin-right: 4px; font-size: 0.95rem; line-height: 1; vertical-align: middle; display: inline-block; -webkit-tap-highlight-color: transparent; -webkit-touch-callout: none; user-select: none;">${flag}</span>`;
}

function formatTournamentStartDate(epochSeconds) {
    if (!epochSeconds) return '';
    const d = new Date(typeof epochSeconds === 'number' ? (epochSeconds < 1e11 ? epochSeconds * 1000 : epochSeconds) : epochSeconds);
    if (isNaN(d.getTime())) return '';

    const profileTz = (typeof window.getEffectiveTimezone === 'function')
        ? window.getEffectiveTimezone()
        : (window.currentUserTimezone && window.currentUserTimezone !== 'auto'
            ? window.currentUserTimezone
            : null);

    try {
        const dtf = new Intl.DateTimeFormat('en-US', {
            year: 'numeric',
            month: '2-digit',
            day: '2-digit',
            hour: 'numeric',
            minute: '2-digit',
            second: '2-digit',
            hour12: true,
            timeZoneName: 'short',
            timeZone: profileTz || undefined
        });

        const parts = dtf.formatToParts(d);
        const p = {};
        for (const part of parts) {
            p[part.type] = part.value;
        }

        const year = p.year;
        const month = p.month;
        const day = p.day;
        const hour = p.hour;
        const minute = p.minute;
        const second = p.second;
        let ampm = (p.dayPeriod || (d.getHours() >= 12 ? 'PM' : 'AM')).toUpperCase().replace(/\./g, '').trim();

        const rawTzAbbr = p.timeZoneName || '';
        const tzAbbr = (typeof window.getAppTimezoneAbbr === 'function')
            ? window.getAppTimezoneAbbr(profileTz, rawTzAbbr)
            : rawTzAbbr;
        let tzDisplay = tzAbbr;
        const tzLabels = window.TIMEZONE_LABELS;

        if (profileTz && tzLabels && tzLabels[profileTz]) {
            const rawLabel = tzLabels[profileTz].replace(/\s*\([^)]*\)$/, '').trim();
            if (rawLabel && !tzDisplay.toLowerCase().includes(rawLabel.toLowerCase())) {
                tzDisplay = tzDisplay ? `${tzDisplay} (${rawLabel})` : rawLabel;
            }
        } else if (tzDisplay) {
            tzDisplay = `${tzDisplay} (Device)`;
        }

        const tzDecl = tzDisplay ? ` ${tzDisplay}` : '';
        return `${year}-${month}-${day}, ${hour}:${minute}:${second} ${ampm}${tzDecl}`;
    } catch (e) {
        let hours = d.getHours();
        const minutes = String(d.getMinutes()).padStart(2, '0');
        const seconds = String(d.getSeconds()).padStart(2, '0');
        const ampm = hours >= 12 ? 'PM' : 'AM';
        hours = hours % 12 || 12;
        const year = d.getFullYear();
        const month = String(d.getMonth() + 1).padStart(2, '0');
        const day = String(d.getDate()).padStart(2, '0');
        return `${year}-${month}-${day}, ${hours}:${minutes}:${seconds} ${ampm}`;
    }
}
window.formatTournamentStartDate = formatTournamentStartDate;

window._tournamentFetchInProgress = false;

async function fetchTournamentStatus(retryCount = 0) {
    if (window._tournamentFetchInProgress && retryCount === 0) {
        return; // Prevent duplicate concurrent initial calls
    }
    window._tournamentFetchInProgress = true;

    if (window._tournamentAbortController) {
        try { window._tournamentAbortController.abort(); } catch (e) {}
    }
    const controller = new AbortController();
    window._tournamentAbortController = controller;
    const timeoutId = setTimeout(() => controller.abort(), 8000); // 8-second request timeout

    try {
        const response = await fetch('/api/tournament/status', {
            cache: 'no-store',
            signal: controller.signal
        });
        clearTimeout(timeoutId);

        if (!response.ok) throw new Error(`HTTP error ${response.status}`);

        const data = await response.json();
        currentTournamentState = data;
        window.currentTournamentState = data;

        try {
            sessionStorage.setItem('morpheme_tournament_state', JSON.stringify(data));
        } catch (e) {}

        if (data && data.user_status && data.user_status.matchup && data.user_status.matchup.user_id) {
            window.currentUserId = data.user_status.matchup.user_id;
            try { localStorage.setItem('morpheme_user_id', String(data.user_status.matchup.user_id)); } catch (e) {}
        }

        renderTournament(data);
        updateNavHighlight(data.user_status?.has_turn, data.status, data.user_status);
        window._tournamentRetryCount = 0;
    } catch (e) {
        clearTimeout(timeoutId);
        console.warn(`[Tournament] Error fetching status (attempt ${retryCount + 1}):`, e.message || e);

        // If we already have rendered data on screen, NEVER destroy the UI with an error message!
        // Instead, schedule a fast background retry.
        if (window.currentTournamentState) {
            if (retryCount < 2) {
                const nextDelay = (retryCount + 1) * 2000;
                window._tournamentRetryTimer = setTimeout(() => {
                    fetchTournamentStatus(retryCount + 1);
                }, nextDelay);
            }
            window._tournamentFetchInProgress = false;
            return;
        }

        // No cached data exists yet: try up to 3 automatic retries
        if (retryCount < 3) {
            const nextDelay = (retryCount + 1) * 1500;
            const actionArea = document.getElementById('tournament-action-area');
            if (actionArea && !actionArea.querySelector('.loading-spinner')) {
                actionArea.innerHTML = `<p class="placeholder" style="display:flex; align-items:center; justify-content:center; gap:8px;"><span class="loading-spinner"></span> Connecting to tournament...</p>`;
            }
            window._tournamentRetryTimer = setTimeout(() => {
                fetchTournamentStatus(retryCount + 1);
            }, nextDelay);
            window._tournamentFetchInProgress = false;
            return;
        }

        // All retries failed and no cached data: display graceful error with retry button
        const actionArea = document.getElementById('tournament-action-area');
        if (actionArea) {
            actionArea.innerHTML = `
                <div style="text-align: center; padding: 20px;">
                    <p style="color:var(--accent-color); font-weight:600; margin-bottom:12px;">Unable to load tournament information</p>
                    <button class="primary-action" onclick="window.fetchTournamentStatus(0)" style="padding: 8px 20px; font-size: 0.95rem; border-radius: 8px; cursor: pointer;">
                        ↻ Retry Now
                    </button>
                </div>
            `;
        }
    } finally {
        window._tournamentFetchInProgress = false;
    }
}
window.fetchTournamentStatus = fetchTournamentStatus;

function updateNavHighlight(hasTurn, status, userStatus) {
    const btn = document.getElementById('nav-tournaments-btn');
    if (btn) {
        if (hasTurn) {
            btn.classList.add('has-turn');
            btn.classList.remove('has-signup');
        } else {
            btn.classList.remove('has-turn');
            if (status === 'signup' && (!userStatus || userStatus.status === 'not_joined')) {
                btn.classList.add('has-signup');
            } else {
                btn.classList.remove('has-signup');
            }
        }
    }
}

function renderTournament(data) {
    window.renderTournament = renderTournament;
    // Guest Handling
    const guestBlock = document.getElementById('tournament-guest-block');
    const mainContent = document.getElementById('tournament-main-content');

    if (data.is_guest) {
        guestBlock.classList.remove('hidden');
        mainContent.classList.add('hidden');
        return;
    } else {
        guestBlock.classList.add('hidden');
        mainContent.classList.remove('hidden');
    }

    const status = data.status || 'none';
    const params = data.parameters || {};
    const history = data.history || [];
    const userStatus = data.user_status || {};

    // 1. Status Badge
    const badge = document.getElementById('tournament-status-badge');
    let label = status.toUpperCase();
    if (status === 'signup') label = 'REGISTRATION';
    if (status === 'active') label = 'LIVE';
    if (badge) {
        badge.textContent = label;
        badge.className = `tournament-status-badge status-${status}`;
    }

    // 2. Countdown
    updateCountdown(data);

    // 3. Parameters (Spinner Set)
    const pContainer = document.getElementById('tournament-params-container');
    if (pContainer) {
        if (params.board_dimensions) {
            const wordRange = params.word_count_range || '...';
            let wordsStr = wordRange;
            if (Array.isArray(wordRange)) {
                wordsStr = wordRange[1] > 50000 ? `${wordRange[0]}+` : `${wordRange[0]}-${wordRange[1]}`;
            }

            // Difficulty formatting: ensure only ONE single percentage is displayed (e.g. "Medium (42%)")
            const rawDiff = params.difficulty || 'Medium';
            const baseDiff = rawDiff.split('(')[0].trim() || 'Medium';
            let diffDisplay = baseDiff;
            if (params.uniqueness_ratio) {
                const pct = Math.round(params.uniqueness_ratio * 100);
                diffDisplay = `${baseDiff} (${pct}%)`;
            } else if (rawDiff.includes('(') && rawDiff.includes('%')) {
                diffDisplay = rawDiff;
            }

            pContainer.innerHTML = `
                <div class="param-item">
                    <span class="param-label">Board Size</span>
                    <span class="param-value">${params.board_dimensions}</span>
                </div>
                <div class="param-item">
                    <span class="param-label">Time Limit</span>
                    <span class="param-value">${params.time_limit}s</span>
                </div>
                <div class="param-item">
                    <span class="param-label">Difficulty</span>
                    <span class="param-value">${diffDisplay}</span>
                </div>
                <div class="param-item">
                    <span class="param-label">Word Count</span>
                    <span class="param-value">${wordsStr}</span>
                </div>
                <div class="param-item">
                    <span class="param-label">Board Format</span>
                    <span class="param-value">${params.board_format}</span>
                </div>
                <div class="param-item">
                    <span class="param-label">Min Word Length</span>
                    <span class="param-value">${params.min_word_length} Letters</span>
                </div>
                <div class="param-item">
                    <span class="param-label">Dictionary</span>
                    <span class="param-value">${String(params.dictionary || 'NWL').replace(/\+\s*AW/gi, '').replace(/\+\s*ADDED_WORDS/gi, '').trim()}${(params.use_added_words || String(params.dictionary || '').toUpperCase().includes('AW')) ? ' + AW' : ''}</span>
                </div>
                <div class="param-item">
                    <span class="param-label">Bonus Word</span>
                    <span class="param-value">${params.bonus_word_length || '?'} Letters</span>
                </div>
            `;
        } else {
            pContainer.innerHTML = '<p class="placeholder">Parameters pending...</p>';
        }
    }

    // 4. Action Area
    const actionArea = document.getElementById('tournament-action-area');
    const actionTitle = document.getElementById('action-title');

    if (actionArea) {
        actionArea.innerHTML = '';
        if (status === 'signup') {
            if (actionTitle) actionTitle.textContent = "Registration Open";
            renderSignupState(actionArea, data, userStatus);
        } else if (status === 'active') {
            if (actionTitle) actionTitle.textContent = "Tournament Active";
            renderActiveState(actionArea, data, userStatus);
        } else if (status === 'completed') {
            if (actionTitle) actionTitle.textContent = "Tournament Ended";
            renderCompletedState(actionArea, data);
        }
    }

    // 4.5 Leaderboard (Active and Completed)
    const lbCard = document.getElementById('tournament-leaderboard-card');
    const lbList = document.getElementById('tournament-leaderboard-list');
    if (lbCard && lbList) {
        const hasNotPlayedYet = userStatus.status === 'active' && userStatus.has_turn;
        // Only show players who have submitted (finished) their round
        const finishedScores = (data.round_scores || []).filter(s => s.submitted_at);
        if (finishedScores.length > 0 && !hasNotPlayedYet) {
            lbCard.classList.remove('hidden');
            lbList.innerHTML = finishedScores.map((s, idx) => {
                const isMe = s.username === window.currentUser;
                const highlight = isMe ? 'border: 1px solid rgba(46, 204, 113, 0.3); background: rgba(46, 204, 113, 0.05);' : '';
                const flagHtml = formatUserFlagHtml(s.country_flag);
                const ratingSquareHtml = window.renderRatingSquareHtml ? window.renderRatingSquareHtml(s.rating) : '';

                // Show replay button ONLY if board data and submitted words are returned by the backend
                const canReplay = s.board_data && s.submitted_words && s.submitted_words.length > 0;
                const replayBtnHtml = canReplay
                    ? `<button class="replay-btn-small" title="Watch Replay" onclick="watchTournamentReplay(${data.id}, ${data.current_round}, '${s.username}', false)">▶ Replay</button>`
                    : '';

                return `
                    <div class="t-leaderboard-item" style="${highlight}">
                        <div class="user-info">
                            <span class="rank">#${idx + 1}</span>
                            <span class="username" onclick="if (window.showMiniProfile) { window.getSelection()?.removeAllRanges(); window.showMiniProfile('${s.username}'); } event.stopPropagation();" onmousedown="event.preventDefault();" ontouchend="if (window.getSelection) window.getSelection().removeAllRanges();" style="cursor: pointer; -webkit-tap-highlight-color: transparent; -webkit-touch-callout: none; user-select: none; outline: none; display: inline-flex; align-items: center;" title="View Mini-Profile">${flagHtml}${ratingSquareHtml}<span>${s.username} ${isMe ? '(You)' : ''}</span></span>
                        </div>
                        <div class="score-group">
                            <span class="score">${s.score} <small style="font-size:0.6rem; opacity:0.6;">PTS</small></span>
                            <div style="display:flex; gap:8px;">
                                ${replayBtnHtml}
                            </div>
                        </div>
                    </div>
                `;
            }).join('');
        } else {
            lbCard.classList.add('hidden');
        }
    }

    // 4.6 Matchups (Pairings)
    const mCard = document.getElementById('tournament-matchups-card');
    const mList = document.getElementById('tournament-matchups-list');
    const viewAllBtn = document.getElementById('view-all-pairings-btn');

    if (mCard && mList) {
        const hasMatchups = (data.all_matchups && data.all_matchups.length > 0) || (data.all_tournament_matchups && data.all_tournament_matchups.length > 0);
        if (hasMatchups) {
            mCard.classList.remove('hidden');

            const targetRound = data.current_round || (data.all_tournament_matchups && data.all_tournament_matchups.length > 0 
                ? Math.max(...data.all_tournament_matchups.map(m => m.round_number || 1)) 
                : 1);

            const curRoundMatchups = (data.all_matchups && data.all_matchups.length > 0) 
                ? data.all_matchups 
                : (data.all_tournament_matchups || []).filter(m => (m.round_number || 1) === targetRound);

            let myMatchup = curRoundMatchups.find(m => 
                m.u1_name === window.currentUser || m.u2_name === window.currentUser
            ) || (data.all_tournament_matchups || []).slice().reverse().find(m => 
                m.u1_name === window.currentUser || m.u2_name === window.currentUser
            );
            
            if (myMatchup) {
                // Guarantee user flags are populated even if from historical or raw matchup records
                if (!myMatchup.u1_flag || !myMatchup.u2_flag) {
                    const uStat = data.user_status?.matchup;
                    if (uStat) {
                        if (myMatchup.user1_id === uStat.user_id && !myMatchup.u1_flag) myMatchup.u1_flag = uStat.my_flag;
                        if (myMatchup.user2_id === uStat.user_id && !myMatchup.u2_flag) myMatchup.u2_flag = uStat.my_flag;
                        if (myMatchup.user1_id === uStat.opponent_id && !myMatchup.u1_flag) myMatchup.u1_flag = uStat.opponent_flag;
                        if (myMatchup.user2_id === uStat.opponent_id && !myMatchup.u2_flag) myMatchup.u2_flag = uStat.opponent_flag;
                    }
                    if (Array.isArray(data.standings)) {
                        if (!myMatchup.u1_flag) {
                            const u1Stand = data.standings.find(s => s.username === myMatchup.u1_name);
                            if (u1Stand && u1Stand.country_flag) myMatchup.u1_flag = u1Stand.country_flag;
                        }
                        if (!myMatchup.u2_flag && myMatchup.user2_id !== -1) {
                            const u2Stand = data.standings.find(s => s.username === myMatchup.u2_name);
                            if (u2Stand && u2Stand.country_flag) myMatchup.u2_flag = u2Stand.country_flag;
                        }
                    }
                }
                mList.innerHTML = renderMatchupItemHTML(myMatchup);
            } else if (curRoundMatchups.length > 0) {
                mList.innerHTML = renderMatchupItemHTML(curRoundMatchups[0]);
            } else {
                mList.innerHTML = '<p class="placeholder">No active pairings yet</p>';
            }

            if (viewAllBtn) {
                viewAllBtn.onclick = handleViewAllPairingsClick;
            }
        } else {
            mCard.classList.add('hidden');
        }
    }

    // 4.7 Championship Standings (The Bracket / Ladder)
    const stdCard = document.getElementById('tournament-standings-card');
    const stdList = document.getElementById('tournament-standings-list');
    if (stdCard && stdList) {
        if (data.standings && data.standings.length > 0) {
            stdCard.classList.remove('hidden');
            stdList.innerHTML = data.standings.map(s => {
                const isMe = s.username === window.currentUser;
                const isWinner = s.final_rank === 1 && (data.status === 'completed' || s.status === 'completed');
                const statusClass = isWinner ? 'winner completed' : s.status; // 'active', 'eliminated', 'completed', 'winner'
                const isEliminated = s.status === 'eliminated';
                const rankInfo = isWinner 
                    ? `<small style="margin-left:5px; font-weight:700; color:#ffd700;">🏆 Champion</small>`
                    : (s.final_rank ? `<small style="margin-left:5px; opacity:0.7">Rank #${s.final_rank}</small>` : '');
                const nameStyle = isEliminated ? 'text-decoration: line-through; opacity: 0.45;' : '';
                const flagHtml = formatUserFlagHtml(s.country_flag);
                const ratingSquareHtml = window.renderRatingSquareHtml ? window.renderRatingSquareHtml(s.rating) : '';

                const clickAction = `if (window.showMiniProfile) { window.getSelection()?.removeAllRanges(); window.showMiniProfile('${s.username}'); } event.stopPropagation();`;
                return `
                    <div class="t-standing-item ${statusClass}" title="${isWinner ? 'Winner' : s.status}">
                        <span class="dot"></span>
                        <span class="t-username-clickable" onclick="${clickAction}" onmousedown="event.preventDefault();" ontouchend="if (window.getSelection) window.getSelection().removeAllRanges();" style="cursor: pointer; -webkit-tap-highlight-color: transparent; -webkit-touch-callout: none; user-select: none; outline: none; display: inline-flex; align-items: center; ${nameStyle}" title="View Mini-Profile">${flagHtml}${ratingSquareHtml}<span>${s.username} ${isMe ? '(You)' : ''}</span></span>
                        ${rankInfo}
                    </div>
                `;
            }).join('');
        } else {
            stdCard.classList.add('hidden');
        }
    }

    // 5. History
    const hBody = document.getElementById('tournament-history-body');
    if (hBody) {
        if (history.length === 0) {
            hBody.innerHTML = '<tr><td colspan="4" style="text-align:center; opacity:0.5; padding:40px;">No Hall of Fame records yet. Be the first champion!</td></tr>';
        } else {
            hBody.innerHTML = history.map(h => {
                const date = typeof window.formatAppDate === 'function' ? window.formatAppDate(h.completed_at) : new Date(h.completed_at * 1000).toLocaleDateString();
                const clickAction = `if (window.showMiniProfile) { window.getSelection()?.removeAllRanges(); window.showMiniProfile('${h.username}'); } event.stopPropagation();`;
                const flagHtml = formatUserFlagHtml(h.country_flag);
                const ratingSquareHtml = window.renderRatingSquareHtml ? window.renderRatingSquareHtml(h.rating) : '';
                return `
                    <tr>
                        <td>${date}</td>
                        <td style="font-weight:700; color:var(--accent-color); cursor:pointer; -webkit-tap-highlight-color: transparent; -webkit-touch-callout: none; user-select: none; outline: none; white-space: nowrap;" onclick="${clickAction}" onmousedown="event.preventDefault();" ontouchend="if (window.getSelection) window.getSelection().removeAllRanges();" title="View Mini-Profile">${flagHtml}${ratingSquareHtml}<span class="username">${h.username}</span></td>
                        <td>Championship Edition</td>
                        <td>
                            <div style="display:flex; align-items:center; gap:10px;">
                                <span>${h.winning_score || 0} pts (R${h.current_round})</span>
                                <button class="replay-btn-small" title="Replay Winning Round" onclick="watchTournamentWinnerReplay(${h.id}, '${h.username}')">▶</button>
                            </div>
                        </td>
                    </tr>
                `;
            }).join('');
        }
    }
}

function renderSignupState(container, data, userStatus) {
    const startDateFormatted = formatTournamentStartDate(data.start_date);
    if (userStatus.status !== 'not_joined') {
        container.innerHTML = `
            <div style="font-size:1.4rem; color:#2ecc71; margin-bottom:15px; font-weight:700;">✅ SUCCESSFULLY ENROLLED</div>
            <p style="opacity:0.8;">You are registered for this event. Prepare yourself! The tournament begins soon.</p>
            ${startDateFormatted ? `<p style="margin-top:20px; opacity:0.6;">Start Date: ${startDateFormatted}</p>` : ''}
        `;
    } else {
        const btn = document.createElement('button');
        btn.id = 'tournament-signup-btn';
        btn.className = 'primary-action tournament-signup-btn';
        btn.style.width = '100%';
        btn.style.padding = '18px';
        btn.style.fontSize = '1.1rem';
        btn.style.fontWeight = '800';
        btn.style.letterSpacing = '0.5px';
        btn.style.background = 'linear-gradient(135deg, #2ecc71, #27ae60)';
        btn.style.backgroundColor = '#2ecc71';
        btn.style.color = '#ffffff';
        btn.style.border = 'none';
        btn.style.borderRadius = '12px';
        btn.style.cursor = 'pointer';
        btn.style.boxShadow = '0 4px 15px rgba(46, 204, 113, 0.4)';
        btn.textContent = 'SIGN UP FOR TOURNAMENT';
        btn.onclick = joinTournament;
        container.appendChild(btn);

        if (startDateFormatted) {
            const info = document.createElement('p');
            info.style.marginTop = '20px';
            info.style.opacity = '0.6';
            info.innerHTML = `Start Date: ${startDateFormatted}`;
            container.appendChild(info);
        }
    }
}

function renderScoresListHTML(myScore, oppScore, oppName, myFlag, oppFlag) {
    const myName = window.currentUser || "You";
    const p1 = myScore >= oppScore 
        ? { name: myName, score: myScore, flag: myFlag } 
        : { name: oppName, score: oppScore, flag: oppFlag };
    const p2 = myScore >= oppScore 
        ? { name: oppName, score: oppScore, flag: oppFlag } 
        : { name: myName, score: myScore, flag: myFlag };
    
    const color1 = myScore === oppScore ? '#ffd700' : '#2ecc71';
    const color2 = myScore === oppScore ? '#ffd700' : '#e74c3c';
    const f1Html = formatUserFlagHtml(p1.flag);
    const f2Html = formatUserFlagHtml(p2.flag);
    
    return `
        <div style="margin-top: 15px; font-size: 1.1rem; border-top: 1px solid rgba(255,255,255,0.1); padding-top: 15px; text-align: left; display: inline-block; min-width: 250px; max-width: 100%; box-sizing: border-box;">
            <div style="font-weight:700; opacity:0.9; margin-bottom: 10px; text-align: center; font-size: 1rem; text-transform: uppercase; letter-spacing: 1px;">Scores:</div>
            <div style="display:flex; justify-content:space-between; align-items:center; gap: 20px; margin-bottom: 8px; color: ${color1}; font-weight: 700;">
                <span style="display:inline-flex; align-items:center; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; margin-right: 12px;">${f1Html}<span>${p1.name}</span></span>
                <span style="white-space:nowrap; flex-shrink:0;">${p1.score} pts</span>
            </div>
            <div style="display:flex; justify-content:space-between; align-items:center; gap: 20px; color: ${color2}; opacity: ${myScore === oppScore ? '1' : '0.9'}; font-weight: ${myScore === oppScore ? '700' : 'normal'};">
                <span style="display:inline-flex; align-items:center; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; margin-right: 12px;">${f2Html}<span>${p2.name}</span></span>
                <span style="white-space:nowrap; flex-shrink:0;">${p2.score} pts</span>
            </div>
        </div>
    `;
}

function renderActiveState(container, data, userStatus) {
    const matchup = userStatus.matchup;
    const total = data.total_participants || 0;

    if (userStatus.status === 'eliminated') {
        const rank = userStatus.final_rank || total;
        let scoresHtml = "";
        if (matchup) {
            const myScore = matchup.my_score || 0;
            const oppScore = matchup.opponent_score || 0;
            const myFlag = matchup.my_flag || (data.standings && data.standings.find(s => s.username === window.currentUser)?.country_flag) || '';
            const oppFlag = matchup.opponent_flag || (data.standings && data.standings.find(s => s.username === matchup.opponent_name)?.country_flag) || '';
            scoresHtml = renderScoresListHTML(myScore, oppScore, matchup.opponent_name, myFlag, oppFlag);
        }
        
        container.innerHTML = `
            <div style="background: rgba(231, 76, 60, 0.1); border: 2px solid #e74c3c; border-radius: 15px; padding: 25px; text-align: center; max-width: 500px; margin: 0 auto;">
                <div style="font-size:3rem; color:#e74c3c; font-weight:900; margin-bottom:10px; text-shadow: 0 0 20px rgba(231, 76, 60, 0.4);">YOU LOST</div>
                <div style="font-size:1.5rem; opacity:0.8; margin-bottom:20px;">Rank: #${rank} of ${total} players</div>
                ${scoresHtml}
                <p style="font-size:1.05rem; opacity:0.7; line-height:1.6; margin-top: 20px; text-align: center;">You fought well, but have been eliminated from this tournament. Keep practicing for the next one!</p>
            </div>
        `;
        return;
    }

    if (userStatus.status === 'not_joined') {
        container.innerHTML = `
            <div style="font-size:1.2rem; opacity:0.7; margin-bottom:10px;">Ongoing Championship</div>
            <p>Registration is closed for this event. Wait for the next signup period to compete.</p>
        `;
        return;
    }

    // Previous Round Victory banner (for users advancing to Round 2+)
    let prevMatchup = userStatus.prev_matchup;
    if (!prevMatchup && data.all_tournament_matchups && data.current_round > 1) {
        const curUser = window.currentUser || localStorage.getItem('morpheme_username');
        const curUserId = userStatus.user_id || window.currentUserId || (matchup && matchup.user_id);
        const prevRoundNum = data.current_round - 1;
        const prevM = data.all_tournament_matchups.find(m => 
            m.round_number === prevRoundNum && (
                (curUserId && (m.user1_id === curUserId || m.user2_id === curUserId)) ||
                (curUser && (m.u1_name === curUser || m.u2_name === curUser))
            )
        );
        if (prevM) {
            const isU1 = (curUserId && prevM.user1_id === curUserId) || (curUser && prevM.u1_name === curUser);
            prevMatchup = {
                id: prevM.id,
                round_number: prevM.round_number,
                user1_id: prevM.user1_id,
                user2_id: prevM.user2_id,
                winner_id: prevM.winner_id,
                user_id: isU1 ? prevM.user1_id : prevM.user2_id,
                opponent_id: isU1 ? prevM.user2_id : prevM.user1_id,
                opponent_name: isU1 ? (prevM.user2_id === -1 ? 'BYE' : prevM.u2_name) : prevM.u1_name,
                my_score: isU1 ? prevM.u1_score : prevM.u2_score,
                opponent_score: isU1 ? (prevM.user2_id === -1 ? 0 : prevM.u2_score) : prevM.u1_score
            };
        }
    }

    let wonPrev = false;
    if (prevMatchup && prevMatchup.winner_id) {
        const myId = userStatus.user_id || window.currentUserId || (matchup && matchup.user_id) || prevMatchup.user_id;
        if (myId && Number(prevMatchup.winner_id) === Number(myId)) {
            wonPrev = true;
        } else if (prevMatchup.user_id && Number(prevMatchup.winner_id) === Number(prevMatchup.user_id)) {
            wonPrev = true;
        } else if (prevMatchup.opponent_id && Number(prevMatchup.winner_id) !== Number(prevMatchup.opponent_id)) {
            wonPrev = true;
        }
    } else if (prevMatchup && prevMatchup.opponent_id === -1) {
        wonPrev = true;
    }
    if (wonPrev && prevMatchup && data.current_round > 1) {
        const prevRoundNum = prevMatchup.round_number || (data.current_round - 1);
        const isBye = prevMatchup.opponent_id === -1;
        const oppName = prevMatchup.opponent_name || "Opponent";
        const myPrevScore = (prevMatchup.my_score !== null && prevMatchup.my_score !== undefined) ? prevMatchup.my_score : 0;
        const oppPrevScore = (prevMatchup.opponent_score !== null && prevMatchup.opponent_score !== undefined) ? prevMatchup.opponent_score : 0;
        const myUserId = userStatus.user_id || window.currentUserId || (matchup && matchup.user_id) || 'user';
        const proceedKey = `morpheme_t_${data.id}_u_${myUserId}_proceeded_round_${data.current_round}`;
        const hasProceeded = sessionStorage.getItem(proceedKey) === 'true';

        if (!hasProceeded && userStatus.has_turn) {
            const myPrevFlag = prevMatchup.my_flag || (data.standings && data.standings.find(s => s.username === window.currentUser)?.country_flag) || '';
            const oppPrevFlag = prevMatchup.opponent_flag || (data.standings && data.standings.find(s => s.username === oppName)?.country_flag) || '';
            const prevScoresHtml = isBye ? "" : renderScoresListHTML(myPrevScore, oppPrevScore, oppName, myPrevFlag, oppPrevFlag);
            container.innerHTML = `
                <div style="background: rgba(46, 204, 113, 0.1); border: 2px solid #2ecc71; border-radius: 15px; padding: 25px; text-align: center; max-width: 500px; margin: 0 auto; box-shadow: 0 4px 20px rgba(46, 204, 113, 0.15);">
                    <div style="font-size: 2.2rem; color: #2ecc71; font-weight: 900; margin-bottom: 8px; text-shadow: 0 0 15px rgba(46, 204, 113, 0.4);">
                        🏆 YOU WON ROUND ${prevRoundNum}!
                    </div>
                    <div style="font-size: 1.15rem; opacity: 0.95; font-weight: 600; margin-bottom: 12px;">
                        ${isBye 
                            ? `Automatic win (BYE). Advanced to Round ${data.current_round}!` 
                            : `You defeated <strong style="color: #ffffff;">${oppName}</strong> (${myPrevScore} pts vs ${oppPrevScore} pts)`
                        }
                    </div>
                    <div style="display: inline-block; background: rgba(46, 204, 113, 0.2); color: #2ecc71; border: 1px solid rgba(46, 204, 113, 0.4); border-radius: 20px; padding: 4px 16px; font-size: 0.9rem; font-weight: 700; margin-bottom: 16px;">
                        ✓ ADVANCED TO ROUND ${data.current_round}
                    </div>
                    ${prevScoresHtml}
                    <div style="margin-top: 25px;">
                        <button id="proceed-to-round-btn" class="primary-action" style="width: 100%; padding: 18px; font-size: 1.15rem; background: #2ecc71; font-weight: 800; border-radius: 10px; cursor: pointer;">
                            PROCEED TO ROUND ${data.current_round} ➔
                        </button>
                    </div>
                </div>
            `;
            const proceedBtn = container.querySelector('#proceed-to-round-btn');
            if (proceedBtn) {
                proceedBtn.onclick = () => {
                    sessionStorage.setItem(proceedKey, 'true');
                    renderTournament(data);
                };
            }
            return;
        }

        // No lingering Won Round banner after proceeding
    }

    // Header with Round and Matchup
    let matchupHtml = "";
    if (matchup) {
        if (matchup.opponent_id === -1) {
            matchupHtml = `<div style="font-size:1.2rem; color:var(--accent-color); font-weight:600; margin-bottom:20px;">VERSUS: BYE (Auto-advancing)</div>`;
        } else {
            matchupHtml = `<div style="font-size:1.2rem; color:var(--accent-color); font-weight:600; margin-bottom:20px;">VERSUS: <span class="t-versus-opponent-name" style="color:var(--text-primary, #fff); cursor:pointer; -webkit-tap-highlight-color: transparent; -webkit-touch-callout: none; user-select: none; outline: none;" onclick="if (window.showMiniProfile) { window.getSelection()?.removeAllRanges(); window.showMiniProfile('${matchup.opponent_name}'); } event.stopPropagation();" onmousedown="event.preventDefault();" ontouchend="if (window.getSelection) window.getSelection().removeAllRanges();" title="View Mini-Profile">${matchup.opponent_name}</span></div>`;
        }
    }

    container.innerHTML = `
        <div class="tournament-round-header-row" style="display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap; margin-bottom: 8px;">
            <h2 style="margin: 0; text-align: left; white-space: nowrap;">Round ${data.current_round}</h2>
            <span class="t-current-round-badge" style="font-size: 0.85rem; font-weight: 700; background: rgba(59, 130, 246, 0.2); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.4); border-radius: 6px; padding: 3px 8px; white-space: nowrap; margin-left: auto;">Current Round</span>
        </div>
        ${matchupHtml}
    `;

    // If user has a BYE this round, display the BYE banner immediately
    if (matchup && matchup.opponent_id === -1) {
        container.innerHTML += `
            <div style="background: rgba(46, 204, 113, 0.1); border: 2px solid #2ecc71; border-radius: 15px; padding: 25px; text-align: center; animation: pulse 2s infinite; max-width: 500px; margin: 0 auto;">
                <div style="font-size:1.8rem; color:#2ecc71; font-weight:800; margin-bottom:5px;">ROUND ${data.current_round} BYE</div>
                <div style="font-size:1.1rem; opacity:0.8;">Automatic win this round. Round ${data.current_round + 1} will begin when Round ${data.current_round} ends.</div>
            </div>
        `;
    } else if (!userStatus.has_turn) {
        // I have played.
        if (matchup && matchup.opponent_id !== -1) {
            const myScore = matchup.my_score || 0;
            const oppScore = matchup.opponent_score; // null if not played

            if (oppScore === null) {
                // Opponent hasn't played
                container.innerHTML += `
                    <div style="background: rgba(243, 156, 18, 0.1); border: 1px solid #f39c12; border-radius: 12px; padding: 25px; text-align: center; max-width: 500px; margin: 0 auto;">
                        <div style="font-size:1.8rem; color:#f39c12; font-weight:800; margin-bottom:10px;">WAITING FOR OPPONENT</div>
                        <p style="opacity:0.9;">You finished with <strong>${myScore} pts</strong>. We'll show the result once ${matchup.opponent_name} finishes.</p>
                    </div>
                `;
            } else {
                // Both played — declare winner and loser immediately!
                const myScore = matchup.my_score || 0;
                const oppScore = matchup.opponent_score || 0;
                const myFlag = matchup.my_flag || (data.standings && data.standings.find(s => s.username === window.currentUser)?.country_flag) || '';
                const oppFlag = matchup.opponent_flag || (data.standings && data.standings.find(s => s.username === matchup.opponent_name)?.country_flag) || '';
                const scoresHtml = renderScoresListHTML(myScore, oppScore, matchup.opponent_name, myFlag, oppFlag);
                
                let iWon = false;
                if (matchup.winner_id) {
                    if (matchup.user_id && Number(matchup.winner_id) === Number(matchup.user_id)) {
                        iWon = true;
                    } else if (matchup.opponent_id && Number(matchup.winner_id) === Number(matchup.opponent_id)) {
                        iWon = false;
                    } else if (window.currentUserId && Number(matchup.winner_id) === Number(window.currentUserId)) {
                        iWon = true;
                    } else {
                        iWon = (myScore >= oppScore);
                    }
                } else {
                    iWon = (myScore >= oppScore);
                }

                if (iWon) {
                    container.innerHTML += `
                        <div style="background: rgba(46, 204, 113, 0.1); border: 2px solid #2ecc71; border-radius: 15px; padding: 25px; text-align: center; max-width: 500px; margin: 0 auto;">
                            <div style="font-size:2rem; color:#2ecc71; font-weight:900; margin-bottom:5px; text-shadow: 0 0 15px rgba(46, 204, 113, 0.4);">YOU WON THIS MATCH!</div>
                            <div style="font-size:1.1rem; opacity:0.9; margin-bottom:15px; font-weight:600;">Match result finalized. Round ${data.current_round + 1} will begin when Round ${data.current_round} ends.</div>
                            ${scoresHtml}
                        </div>
                    `;
                } else {
                    container.innerHTML += `
                        <div style="background: rgba(231, 76, 60, 0.1); border: 2px solid #e74c3c; border-radius: 15px; padding: 25px; text-align: center; max-width: 500px; margin: 0 auto;">
                            <div style="font-size:2rem; color:#e74c3c; font-weight:900; margin-bottom:5px; text-shadow: 0 0 15px rgba(231, 76, 60, 0.4);">YOU LOST THIS MATCH</div>
                            <div style="font-size:1.1rem; opacity:0.9; margin-bottom:15px; font-weight:600;">Match result finalized.</div>
                            ${scoresHtml}
                        </div>
                    `;
                }
            }
        } else if (matchup && matchup.opponent_id === -1) {
            // Bye
            container.innerHTML += `
                <div style="background: rgba(46, 204, 113, 0.1); border: 2px solid #2ecc71; border-radius: 15px; padding: 25px; text-align: center; animation: pulse 2s infinite; max-width: 500px; margin: 0 auto;">
                    <div style="font-size:1.8rem; color:#2ecc71; font-weight:800; margin-bottom:5px;">ROUND ${data.current_round} BYE</div>
                    <div style="font-size:1.1rem; opacity:0.8;">Automatic win this round. Round ${data.current_round + 1} will begin when Round ${data.current_round} ends.</div>
                </div>
            `;
        }
    } else {
        // I have NOT played.
        const btn = document.createElement('button');
        btn.className = 'primary-action';
        btn.style.width = '100%';
        btn.style.padding = '20px';
        btn.style.fontSize = '1.2rem';
        btn.style.background = '#2ecc71';
        btn.textContent = `PLAY YOUR TURN (ROUND ${data.current_round})`;
        btn.onclick = () => {
            launchTournamentGame(data.id, data.current_round);
        };
        container.appendChild(btn);

        const note = document.createElement('p');
        note.style.marginTop = '15px';
        note.style.color = '#2ecc71';
        note.style.fontWeight = '700';
        note.textContent = `Round ${data.current_round} has begun! It is your turn to play against ${matchup && matchup.opponent_name ? matchup.opponent_name : 'your opponent'}.`;
        container.appendChild(note);
    }
}

function renderCompletedState(container, data) {
    let winnerName = '';
    if (data && data.standings && Array.isArray(data.standings)) {
        const winner = data.standings.find(s => s.final_rank === 1);
        if (winner && winner.username) {
            winnerName = winner.username;
        }
    }
    if (!winnerName && data && data.history && Array.isArray(data.history)) {
        const histMatch = data.history.find(h => h.id === data.id);
        if (histMatch && histMatch.username) {
            winnerName = histMatch.username;
        } else if (data.history[0] && data.history[0].username) {
            winnerName = data.history[0].username;
        }
    }
    const congratulationsText = winnerName ? ` Congratulations to ${winnerName}!` : '';

    container.innerHTML = `
        <h2 style="color:#9b59b6; margin-bottom:15px; text-align:left;">Tournament Finalized</h2>
        <p style="opacity:0.8;">The champion has been crowned!${congratulationsText} The next tournament signup period will begin shortly.</p>
    `;
}

async function joinTournament() {
    try {
        const btn = document.querySelector('.primary-action, #tournament-signup-btn');
        if (btn) btn.disabled = true;

        const response = await fetch('/api/tournament/join', { method: 'POST' });
        const res = await response.json();

        if (res.success) {
            fetchTournamentStatus(); // Refresh
        } else {
            alert(res.error || "Failed to join tournament");
            if (btn) btn.disabled = false;
        }
    } catch (e) {
        console.error("Join error:", e);
        alert("Error connecting to server");
    }
}

function launchTournamentGame(tid, round) {
    localStorage.setItem('tournament_play_active', JSON.stringify({ tid, round }));
    if (window.navigateToPage) {
        window.navigateToPage('play');
    } else {
        window.location.href = '#page-play';
    }
}

let countdownInterval;
function updateCountdown(data) {
    if (countdownInterval) clearInterval(countdownInterval);

    let targetTime = 0;
    let label = '';
    if (data.status === 'signup') {
        targetTime = data.start_date;
        label = 'Tournament starts in: ';
    } else if (data.status === 'active') {
        targetTime = data.round_end_time;
        label = 'Round ends in: ';
    } else if (data.status === 'completed') {
        // Count down to the end of the grace period (when next signup begins)
        targetTime = data.grace_end_time || (data.completed_at + 432000); // fallback: 5 days
        label = 'Next signup begins in: ';
    }

    const labelEl = document.getElementById('tournament-countdown-label');
    if (labelEl) labelEl.textContent = label;

    if (!targetTime || targetTime <= 0) {
        const el = document.getElementById('tournament-countdown');
        if (el) {
            if (data.status === 'active') {
                el.textContent = 'Updating round...';
                // Trigger backend healing and re-fetch status in 2 seconds
                setTimeout(() => fetchTournamentStatus(), 2000);
            } else if (data.status === 'signup') {
                el.textContent = 'Starting soon...';
                setTimeout(() => fetchTournamentStatus(), 2000);
            } else {
                el.textContent = '0m 0s';
            }
        }
        return;
    }

    const tick = () => {
        const current = Date.now() / 1000;
        let diff = targetTime - current;

        if (diff <= 0) {
            diff = 0;
            clearInterval(countdownInterval);
            countdownInterval = null;
            const el = document.getElementById('tournament-countdown');
            if (el) {
                el.textContent = data.status === 'active' ? 'Updating round...' : '0m 0s';
            }
            // Always re-fetch on timer expiry — this triggers the backend to advance the cycle
            console.log('[Tournament] Countdown expired, re-fetching status...');
            setTimeout(() => fetchTournamentStatus(), 1500);
            return;
        }

        const d = Math.floor(diff / 86400);
        const h = Math.floor((diff % 86400) / 3600);
        const m = Math.floor((diff % 3600) / 60);
        const s = Math.floor(diff % 60);

        const str = d > 0 ? `${d}d ${h}h ${m}m ${s}s` : h > 0 ? `${h}h ${m}m ${s}s` : `${m}m ${s}s`;
        const el = document.getElementById('tournament-countdown');
        if (el) el.textContent = str;
    };

    tick();
    countdownInterval = setInterval(tick, 1000);
}
window.watchTournamentReplay = function (tid, roundNum, targetUsername, isSnapshot) {
    const tState = window.currentTournamentState || currentTournamentState;
    if (!tState || !tState.round_scores) return;

    const scoreData = tState.round_scores.find(s => s.username === targetUsername);
    if (!scoreData) {
        alert("Replay data not found.");
        return;
    }

    let parsedBoard = null;
    let allWords = [];
    let bonusWord = '';
    let bonusCell = null;
    let boardFormat = 'Normal';

    if (scoreData.board_data) {
        try {
            const parsed = typeof scoreData.board_data === 'string' ? JSON.parse(scoreData.board_data) : scoreData.board_data;
            if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
                parsedBoard = parsed.board;
                allWords = Array.isArray(parsed.all_words) ? parsed.all_words : [];
                bonusWord = parsed.bonus_word || '';
                bonusCell = parsed.bonus_cell || null;
                boardFormat = parsed.board_format || 'Normal';
            } else if (Array.isArray(parsed)) {
                parsedBoard = parsed;
            }
        } catch (e) {
            console.error("[watchTournamentReplay] Error parsing board_data:", e);
        }
    }

    // Prepare a mock "round" object that watchRoundHistory can use
    const mockRound = {
        room_id: `tournament_${tid}`,
        round_number: roundNum,
        board: parsedBoard,
        words: scoreData.submitted_words, // Already an array of objects
        all_words: allWords,
        bonus_word: bonusWord,
        bonus_cell: bonusCell,
        board_format: boardFormat,
        total_score: scoreData.score,
        round_duration: tState.parameters?.time_limit || 60,
        round_start_time: scoreData.round_start_time || (Date.now() / 1000 - 60),
        timestamp: (scoreData.submitted_at ? scoreData.submitted_at * 1000 : Date.now()),
        username: targetUsername,
        game_type: 'tournament'
    };

    // Temporarily inject into window.lastRenderedRounds so tools.js finds it
    if (!window.lastRenderedRounds) window.lastRenderedRounds = [];

    // Remove old tournament entries for this tid/round/user to avoid bloat
    window.lastRenderedRounds = window.lastRenderedRounds.filter(r =>
        !(r.room_id === mockRound.room_id && r.round_number === mockRound.round_number && r.username === targetUsername)
    );

    window.lastTournamentReplay = mockRound;

    if (window.watchRoundHistory) {
        window.watchRoundHistory(`tournament_${tid}`, roundNum, isSnapshot, null, null, null, targetUsername);
    }
};
window.watchTournamentWinnerReplay = async function (tid, username) {
    try {
        const res = await fetch(`/api/tournament/winner-turn/${tid}/${username}`);
        const data = await res.json();

        if (data.error) {
            alert("Could not load winner's replay: " + data.error);
            return;
        }

        let parsedBoard = null;
        let allWords = [];
        let bonusWord = '';
        let bonusCell = null;
        let boardFormat = 'Normal';

        if (data.board_data) {
            try {
                const parsed = typeof data.board_data === 'string' ? JSON.parse(data.board_data) : data.board_data;
                if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
                    parsedBoard = parsed.board;
                    allWords = Array.isArray(parsed.all_words) ? parsed.all_words : [];
                    bonusWord = parsed.bonus_word || '';
                    bonusCell = parsed.bonus_cell || null;
                    boardFormat = parsed.board_format || 'Normal';
                } else if (Array.isArray(parsed)) {
                    parsedBoard = parsed;
                }
            } catch (e) {
                console.error("[watchTournamentWinnerReplay] Error parsing board_data:", e);
            }
        }

        const mockRound = {
            room_id: `tournament_hist_${tid}`,
            round_number: data.current_round || 0,
            board: parsedBoard,
            words: data.submitted_words,
            all_words: allWords,
            bonus_word: bonusWord,
            bonus_cell: bonusCell,
            board_format: boardFormat,
            total_score: data.score,
            round_duration: data.parameters?.time_limit || 60,
            round_start_time: data.round_start_time || (data.submitted_at - 60),
            timestamp: (data.submitted_at ? data.submitted_at * 1000 : Date.now()),
            username: data.username,
            game_type: 'tournament'
        };

        window.lastTournamentReplay = mockRound;
        if (window.watchRoundHistory) {
            window.watchRoundHistory(`tournament_hist_${tid}`, mockRound.round_number, false, null, null, null, data.username);
        }
    } catch (e) {
        console.error(e);
        alert("Error connecting to server.");
    }
};
function renderMatchupItemHTML(m) {
    const curUser = window.currentUser || localStorage.getItem('morpheme_username');
    const u1_name = m.u1_name || 'Player 1';
    const u2_name = (m.user2_id === -1) ? 'BYE' : (m.u2_name || 'Player 2');

    const u1_isMe = u1_name === curUser;
    const u2_isMe = (m.user2_id !== -1) && (u2_name === curUser);
    const highlight = (u1_isMe || u2_isMe) ? 'border: 1px solid var(--accent-color, #e11d48); background: rgba(225, 29, 72, 0.12);' : 'background: rgba(255, 255, 255, 0.02); border: 1px solid rgba(255, 255, 255, 0.06);';

    const s1 = (m.u1_score === null || m.u1_score === undefined) ? '...' : m.u1_score;
    const s2 = (m.user2_id === -1) ? '-' : ((m.u2_score === null || m.u2_score === undefined) ? '...' : m.u2_score);

    const u1_winner = m.winner_id && m.winner_id === m.user1_id;
    const u2_winner = m.winner_id && m.winner_id === m.user2_id;

    const u1_flagHtml = formatUserFlagHtml(m.u1_flag);
    const u2_flagHtml = (m.user2_id !== -1) ? formatUserFlagHtml(m.u2_flag) : '';

    const u1_canClick = m.u1_name && m.u1_name !== 'Player 1';
    const u2_canClick = m.user2_id !== -1 && m.u2_name && m.u2_name !== 'Player 2' && m.u2_name !== 'BYE';

    const u1_click = u1_canClick ? `onclick="if (window.showMiniProfile) { window.getSelection()?.removeAllRanges(); window.showMiniProfile('${u1_name}'); } event.stopPropagation();" onmousedown="event.preventDefault();" ontouchend="if (window.getSelection) window.getSelection().removeAllRanges();"` : '';
    const u2_click = u2_canClick ? `onclick="if (window.showMiniProfile) { window.getSelection()?.removeAllRanges(); window.showMiniProfile('${u2_name}'); } event.stopPropagation();" onmousedown="event.preventDefault();" ontouchend="if (window.getSelection) window.getSelection().removeAllRanges();"` : '';

    return `
        <div class="t-matchup-item" style="${highlight} border-radius: 8px; padding: 6px 8px; display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px; box-sizing: border-box; width: 100%; max-width: 100%; overflow: hidden;">
            <div class="participant u1" style="flex: 1 1 0%; min-width: 0; display: flex; align-items: center; justify-content: space-between; gap: 4px; overflow: hidden; font-weight: ${u1_winner ? 'bold' : 'normal'};">
                <div class="user-info" style="display: flex; align-items: center; gap: 4px; min-width: 0; overflow: hidden; flex: 1 1 auto;">
                    ${u1_flagHtml ? `<span class="user-flag" style="-webkit-tap-highlight-color: transparent; -webkit-touch-callout: none; user-select: none; flex-shrink: 0; display: inline-flex; align-items: center;">${u1_flagHtml}</span>` : ''}
                    <span class="username ${u1_isMe ? 'me' : ''}" ${u1_click} style="min-width: 0; flex: 0 1 auto; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; ${u1_isMe ? 'color: var(--accent-color, #ff6b6b); font-weight: 700;' : ''} ${u1_canClick ? 'cursor: pointer;' : ''} -webkit-tap-highlight-color: transparent; -webkit-touch-callout: none; user-select: none; outline: none;" ${u1_canClick ? 'title="View Mini-Profile"' : ''}>${u1_name}</span>
                    ${u1_winner ? '<span title="Winner" style="flex-shrink: 0; color: #ffd700; font-size: 0.8rem; margin-left: 1px;">🏆</span>' : ''}
                </div>
                <span class="pts" style="flex-shrink: 0; opacity: 0.85; font-size: 0.8rem; background: rgba(0,0,0,0.25); padding: 2px 5px; border-radius: 4px;">${s1}</span>
            </div>
            <div class="vs" style="flex-shrink: 0; padding: 0 5px; opacity: 0.5; font-size: 0.7rem; font-weight: bold; width: auto;">VS</div>
            <div class="participant u2" style="flex: 1 1 0%; min-width: 0; display: flex; align-items: center; justify-content: space-between; gap: 4px; overflow: hidden; font-weight: ${u2_winner ? 'bold' : 'normal'};">
                ${m.user2_id === -1
                    ? `<span class="pts" style="flex-shrink: 0; opacity: 0.85; font-size: 0.8rem; background: rgba(0,0,0,0.25); padding: 2px 5px; border-radius: 4px;">-</span>
                       <div class="user-info" style="display: flex; align-items: center; justify-content: flex-end; min-width: 0; overflow: hidden; flex: 1 1 auto;">
                           <span style="opacity: 0.45; font-style: italic; flex-shrink: 0;">BYE</span>
                       </div>`
                    : `
                        <span class="pts" style="flex-shrink: 0; opacity: 0.85; font-size: 0.8rem; background: rgba(0,0,0,0.25); padding: 2px 5px; border-radius: 4px;">${s2}</span>
                        <div class="user-info" style="display: flex; align-items: center; justify-content: flex-end; gap: 4px; min-width: 0; overflow: hidden; flex: 1 1 auto;">
                            ${u2_winner ? '<span title="Winner" style="flex-shrink: 0; color: #ffd700; font-size: 0.8rem; margin-right: 1px;">🏆</span>' : ''}
                            ${u2_flagHtml ? `<span class="user-flag" style="-webkit-tap-highlight-color: transparent; -webkit-touch-callout: none; user-select: none; flex-shrink: 0; display: inline-flex; align-items: center;">${u2_flagHtml}</span>` : ''}
                            <span class="username ${u2_isMe ? 'me' : ''}" ${u2_click} style="min-width: 0; flex: 0 1 auto; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; ${u2_isMe ? 'color: var(--accent-color, #ff6b6b); font-weight: 700;' : ''} ${u2_canClick ? 'cursor: pointer;' : ''} -webkit-tap-highlight-color: transparent; -webkit-touch-callout: none; user-select: none; outline: none;" ${u2_canClick ? 'title="View Mini-Profile"' : ''}>${u2_name}</span>
                        </div>
                    `
                }
            </div>
        </div>
    `;
}

async function handleViewAllPairingsClick(e) {
    if (e) {
        try { e.preventDefault(); e.stopPropagation(); } catch (err) {}
    }
    let allMatchups = (currentTournamentState && currentTournamentState.all_tournament_matchups && currentTournamentState.all_tournament_matchups.length > 0)
        ? currentTournamentState.all_tournament_matchups
        : (currentTournamentState && currentTournamentState.all_matchups ? currentTournamentState.all_matchups : []);

    let curRound = (currentTournamentState && currentTournamentState.current_round) ? currentTournamentState.current_round : 1;

    if (!allMatchups || allMatchups.length === 0) {
        try {
            const resp = await fetch('/api/tournament/status', { cache: 'no-store' });
            if (resp.ok) {
                const freshData = await resp.json();
                currentTournamentState = freshData;
                allMatchups = (freshData.all_tournament_matchups && freshData.all_tournament_matchups.length > 0)
                    ? freshData.all_tournament_matchups
                    : (freshData.all_matchups || []);
                curRound = freshData.current_round || 1;
            }
        } catch (err) {
            console.error("Error fetching tournament status for matchups:", err);
        }
    }

    showAllPairingsModal(allMatchups, curRound);
}
window.handleViewAllPairingsClick = handleViewAllPairingsClick;

function showAllPairingsModal(matchups, currentRound) {
    if (!matchups || matchups.length === 0) {
        if (typeof window.showAlertModal === 'function') {
            window.showAlertModal("All Tournament Pairings", "No pairings available yet for this tournament.");
        } else {
            alert("No pairings available yet for this tournament.");
        }
        return;
    }

    const modal = document.getElementById('generic-info-modal');
    const titleEl = document.getElementById('generic-modal-title');
    const bodyEl = document.getElementById('generic-modal-body');
    const okBtn = document.getElementById('generic-modal-ok-btn');
    const closeBtn = document.getElementById('close-generic-modal');

    if (!modal || !titleEl || !bodyEl) {
        console.error("[Tournament] Modal elements not found:", { modal, titleEl, bodyEl });
        return;
    }

    titleEl.textContent = "All Tournament Pairings";
    
    const curUser = window.currentUser || localStorage.getItem('morpheme_username');

    // Group matchups by round_number
    const roundsMap = {};
    matchups.forEach(m => {
        const rNum = m.round_number || 1;
        if (!roundsMap[rNum]) roundsMap[rNum] = [];
        roundsMap[rNum].push(m);
    });

    const curRound = currentRound || 1;

    // Sort round numbers descending, with the current round at the top, decreasing downward
    const roundNumbers = Object.keys(roundsMap).map(Number).sort((a, b) => b - a);
    const curRoundIdx = roundNumbers.indexOf(curRound);
    if (curRoundIdx > 0) {
        roundNumbers.splice(curRoundIdx, 1);
        roundNumbers.unshift(curRound);
    }

    // Helper to render a round group's HTML
    const renderRoundGroupHTML = (rNum) => {
        const roundMatchups = roundsMap[rNum] || [];
        // Sort matchups so user's pairing is at top of round
        const sorted = [...roundMatchups].sort((a, b) => {
            const aHasMe = a.u1_name === curUser || a.u2_name === curUser;
            const bHasMe = b.u1_name === curUser || b.u2_name === curUser;
            if (aHasMe) return -1;
            if (bHasMe) return 1;
            return 0;
        });

        const isCurrent = (rNum === curRound);
        const roundLabel = (roundNumbers.length > 1) ? `Round ${rNum}${isCurrent ? ' (Current Round)' : ''}` : `Round ${rNum}`;

        return `
            <div class="tournament-round-group" style="background: rgba(255, 255, 255, 0.03); border: 1px solid var(--input-border, rgba(255, 255, 255, 0.1)); border-radius: 10px; padding: 10px 8px; box-sizing: border-box; width: 100%; overflow: hidden;">
                <div style="font-weight: 700; font-size: 0.9rem; margin-bottom: 8px; color: ${isCurrent ? 'var(--accent-color, #ff6b6b)' : 'var(--text-secondary, #94a3b8)'}; display: flex; justify-content: space-between; align-items: center; width: 100%; box-sizing: border-box;">
                    <span>${roundLabel}</span>
                    <span style="font-size: 0.75rem; font-weight: normal; opacity: 0.7;">${roundMatchups.length} matchup${roundMatchups.length > 1 ? 's' : ''}</span>
                </div>
                <div class="t-matchups-list" style="display: flex; flex-direction: column; gap: 4px; width: 100%; box-sizing: border-box;">
                    ${sorted.map(m => renderMatchupItemHTML(m)).join('')}
                </div>
            </div>
        `;
    };

    let html = `
        <div class="all-pairings-wrapper" style="display: flex; flex-direction: column; gap: 10px; width: 100%; box-sizing: border-box; text-align: left;">
            <div class="all-pairings-controls" style="display: flex; align-items: center; justify-content: space-between; gap: 10px; width: 100%; box-sizing: border-box;">
                <label for="all-pairings-round-select" style="font-size: 0.85rem; font-weight: 700; color: var(--text-secondary, #94a3b8); text-transform: uppercase; letter-spacing: 0.5px; white-space: nowrap;">Round:</label>
                <select id="all-pairings-round-select" class="all-pairings-round-select" style="flex: 1; padding: 7px 10px; font-size: 0.88rem; font-weight: 600; border-radius: 8px; cursor: pointer; outline: none; box-sizing: border-box;">
                    ${roundNumbers.map(rNum => {
                        const isCurrent = (rNum === curRound);
                        return `<option value="${rNum}">${isCurrent ? `Round ${rNum} (Current Round)` : `Round ${rNum}`}</option>`;
                    }).join('')}
                    ${roundNumbers.length > 1 ? '<option value="all">All Rounds</option>' : ''}
                </select>
            </div>
            <div id="all-pairings-list-container" class="all-pairings-container" style="display: flex; flex-direction: column; gap: 10px; width: 100%; box-sizing: border-box;">
            </div>
        </div>
    `;
    bodyEl.innerHTML = html;

    const selectEl = bodyEl.querySelector('#all-pairings-round-select');
    const listContainer = bodyEl.querySelector('#all-pairings-list-container');

    const updateDisplay = (val) => {
        if (!listContainer) return;
        if (val === 'all') {
            listContainer.innerHTML = roundNumbers.map(r => renderRoundGroupHTML(r)).join('');
        } else {
            listContainer.innerHTML = renderRoundGroupHTML(Number(val));
        }
    };

    if (selectEl) {
        selectEl.onchange = (e) => updateDisplay(e.target.value);
        updateDisplay(selectEl.value);
    }

    const card = modal.querySelector('.achievement-card');
    if (card) {
        card.style.maxWidth = '520px';
        card.style.width = '95%';
        card.style.boxSizing = 'border-box';
    }
    if (bodyEl) {
        bodyEl.style.padding = '12px 10px';
        bodyEl.style.boxSizing = 'border-box';
        bodyEl.style.overflowX = 'hidden';
        bodyEl.style.width = '100%';
    }

    modal.classList.add('all-pairings-modal');

    const closeModal = (e) => {
        if (e) {
            try { e.preventDefault(); e.stopPropagation(); } catch (err) {}
        }
        modal.classList.add('hidden');
        modal.classList.remove('all-pairings-modal');
        modal.style.display = 'none';
        modal.style.setProperty('display', 'none', 'important');
        if (card) {
            card.style.maxWidth = '';
            card.style.width = '';
            card.style.boxSizing = '';
        }
        if (bodyEl) {
            bodyEl.style.padding = '';
            bodyEl.style.boxSizing = '';
            bodyEl.style.overflowX = '';
            bodyEl.style.width = '';
        }
    };

    if (okBtn) okBtn.onclick = closeModal;
    if (closeBtn) closeBtn.onclick = closeModal;
    modal.onclick = (e) => {
        if (e.target === modal) closeModal(e);
    };

    modal.classList.remove('hidden');
    modal.style.display = 'flex';
    modal.style.setProperty('display', 'flex', 'important');
    modal.style.zIndex = '100001';
}
window.showAllPairingsModal = showAllPairingsModal;
