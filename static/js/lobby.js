// Lobby functions

// Global state for polling
let lobbyPollInterval = null;
let lobbyStatsInterval = null;
let currentLobbyConfig = null;
window.currentLobbyConfig = null;
window.activeRatingFilterValue = null;
window.closedRoomsSortByProximity = false;

function formatLobbyTime(seconds) {
    const s = parseInt(seconds);
    if (isNaN(s)) return '3m';
    if (s < 60) return `${s}s`;
    if (s < 3600) return `${Math.floor(s / 60)}m`;
    if (s < 86400) return `${Math.floor(s / 3600)}h`;
    return `${Math.floor(s / 86400)}d`;
}

function showLobbyToast(message, type = 'info') {
    let toast = document.getElementById('lobby-action-toast');
    if (!toast) {
        toast = document.createElement('div');
        toast.id = 'lobby-action-toast';
        toast.style.cssText = `
            position: fixed;
            top: 75px;
            left: 50%;
            transform: translateX(-50%);
            background: rgba(15, 23, 42, 0.95);
            color: #ffffff;
            border: 2px solid #38bdf8;
            padding: 12px 24px;
            border-radius: 30px;
            font-weight: 700;
            font-size: 0.95rem;
            z-index: 100000;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.5);
            transition: all 0.3s ease;
            pointer-events: none;
            text-align: center;
        `;
        document.body.appendChild(toast);
    }
    toast.style.borderColor = (type === 'error') ? '#ef4444' : (type === 'success') ? '#22c55e' : '#38bdf8';
    toast.textContent = message;
    toast.style.opacity = '1';
    toast.style.display = 'block';

    if (window._lobbyToastTimeout) clearTimeout(window._lobbyToastTimeout);
    const duration = (type === 'error') ? 3000 : 1500;
    window._lobbyToastTimeout = setTimeout(() => {
        if (toast) {
            toast.style.opacity = '0';
            setTimeout(() => { toast.style.display = 'none'; }, 200);
        }
    }, duration);
}
window.showLobbyToast = showLobbyToast;

async function enterLobbyRoom(rawBtn) {
    if (!rawBtn) return;
    const now = Date.now();
    if (window._isEnteringRoom && window._isEnteringRoomTime && (now - window._isEnteringRoomTime < 90000)) {
        console.warn('[Lobby] enterLobbyRoom already in progress, ignoring duplicate call');
        return;
    }
    window._isEnteringRoom = true;
    window._isEnteringRoomTime = now;
    window._userLeftRoom = false;
    if (typeof window.showLoadingOverlay === 'function') window.showLoadingOverlay('Loading...', 120000);
    if (window._lobbyEnterCooldown) {
        await new Promise(r => setTimeout(r, 100));
        window._lobbyEnterCooldown = false;
    }
    if (window._userIsBanned || (window._userTimeoutInfo && (window._userTimeoutInfo.banned || window._userTimeoutInfo.is_banned))) {
        window._isEnteringRoom = false;
        if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
        const rText = (window._userTimeoutInfo && (window._userTimeoutInfo.ban_reason || window._userTimeoutInfo.reason)) || 'Violation of community rules';
        if (typeof window.showPermanentBanModal === 'function') {
            window.showPermanentBanModal(rText);
        } else if (typeof window.showAlertModal === 'function') {
            window.showAlertModal('Account Permanently Banned', `Your account has been permanently banned.<br><br><strong>Reason:</strong> ${rText}`, true);
        } else {
            alert(`Account Permanently Banned\n\nReason: ${rText}`);
        }
        return;
    }
    if (window._userIsTimedOut || (window._userTimeoutInfo && window._userTimeoutInfo.timed_out)) {
        window._isEnteringRoom = false;
        if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
        if (typeof window.showTimeoutBanModal === 'function') window.showTimeoutBanModal(window._userTimeoutInfo);
        return;
    }
    const btn = (typeof rawBtn.closest === 'function') ? (rawBtn.closest('.game-btn, button') || rawBtn) : rawBtn;
    try {
        if (typeof stopLobbyPolling === 'function') stopLobbyPolling();
        if (typeof window.stopGamePolling === 'function') window.stopGamePolling();
        const gameType = (btn.dataset && btn.dataset.game) ? btn.dataset.game : 'accumulative';
        const timeLimit = (btn.dataset && btn.dataset.time) ? (parseInt(btn.dataset.time) || 45) : 45;
        const boardDimensions = (btn.dataset && btn.dataset.board) ? btn.dataset.board : '4x4';

        // Server-side /api/room/create automatically removes user from previous rooms via cleanup_user_rooms
        window.currentRoomId = null;
        window._isEnteringRoom = true;
        window._isEnteringRoomTime = Date.now();
        window._userLeftRoom = false;

        localStorage.removeItem('tournament_play_active');
        localStorage.removeItem('private_match_active');

        // 2. Perform room creation and loading inside the game room in the background with 120s timeout
        const createCtrl = new AbortController();
        const createTimer = setTimeout(() => createCtrl.abort(), 120000);
        let createResp;
        try {
            createResp = await fetch('/api/room/create', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    game_type: gameType,
                    time_limit: timeLimit,
                    board_dimensions: boardDimensions
                }),
                signal: createCtrl.signal
            });
        } finally {
            clearTimeout(createTimer);
        }

        let data = null;
        try {
            data = await createResp.json();
        } catch(e) {
            const txt = await createResp.text().catch(() => '');
            data = { error: txt };
        }

        if (createResp.status === 403 && data && data.timed_out) {
            window._isEnteringRoom = false;
            if (window.hideLoadingOverlay) window.hideLoadingOverlay(true);
            const rText = data.timeout_reason || 'Moderator timeout';
            const dText = data.remaining || 'a temporary timeout';
            const msg = `You are currently placed on a temporary timeout from all game rooms.<br><br><strong>Reason:</strong> <span style="color: var(--text-primary); font-weight: 600;">${rText}</span><br><br><strong>Time Remaining:</strong> <span style="color: #f59e0b; font-size: 1.15rem; font-weight: 700;">${dText}</span><br><br>To keep matches fair and respectful for all players, room access is temporarily restricted during a timeout period.<br><br>Please wait until your timeout expires before joining another match!`;
            if (window.showAlertModal) {
                window.showAlertModal('Account Timed Out', msg, true);
            } else {
                alert('Account Timed Out\n\nReason: ' + rText + '\nTime Remaining: ' + dText);
            }
            return;
        }

        if (createResp.ok && data && data.success && data.room_id) {
            if (window.currentPageId && window.currentPageId !== 'page-lobby' && window.currentPageId !== 'page-play') {
                console.log('[Lobby] User navigated away to ' + window.currentPageId + ' while room was creating. Aborting auto-navigation to page-play.');
                window._isEnteringRoom = false;
                if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
                return;
            }
            window.currentRoomId = data.room_id;
            localStorage.setItem('last_joined_room', data.room_id);
            window.isSpectatorMode = false;
            const isSub = (gameType === 'subanagrams' || (data.room_id && data.room_id.includes('subanagrams')));
            document.body.classList.toggle('is-subanagrams', isSub);

            // Switch to play page NOW that currentRoomId is confirmed
            if (typeof window.clearGameUIAndCache === 'function') {
                window.clearGameUIAndCache();
            }
            if (typeof window.showPage === 'function') {
                window.showPage('page-play');
            } else if (typeof showPage === 'function') {
                showPage('page-play');
            }
            if (typeof window.adjustPlayHeaderForDevice === 'function') {
                window.adjustPlayHeaderForDevice();
            }
            if (typeof window.switchPlayPanel === 'function') {
                window.switchPlayPanel('board', false);
            }

            const playBtn = document.getElementById('play-btn');
            if (playBtn) {
                playBtn.disabled = false;
                playBtn.title = "";
            }
            if (window.updateManualToolState) window.updateManualToolState();

            if (data.state && typeof window.updateGameState === 'function') {
                window.updateGameState(data.state);
            }
            if (data.state && (data.state.board || data.state.state === 'intermission' || data.state.state === 'loading' || data.state.state === 'waiting')) {
                window._isEnteringRoom = false;
                window._isCreatingRoom = false;
                if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
            }

            setTimeout(() => {
                const input = document.getElementById('word-input');
                if (input) {
                    input.disabled = false;
                    input.focus();
                }
            }, 50);

            if (window.startGamePolling) window.startGamePolling();
        } else {
            window._isEnteringRoom = false;
            if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
            const errMsg = (data && data.error) ? data.error : 'Server error entering room.';
            if (typeof window.showPage === 'function') window.showPage('page-lobby');
            if (data && (data.timed_out || errMsg.toLowerCase().includes('timed out'))) {
                const durationText = data.remaining || "your timeout expires";
                const reasonText = data.timeout_reason || "Moderator timeout";
                const msg = `You are currently placed on a temporary timeout from all game rooms.<br><br><strong>Reason:</strong> <span style="color: var(--text-primary); font-weight: 600;">${reasonText}</span><br><br><strong>Time Remaining:</strong> <span style="color: #f59e0b; font-size: 1.15rem; font-weight: 700;">${durationText}</span><br><br>To keep matches fair and respectful for all players, room access is temporarily restricted during a timeout period.<br><br>Please wait until your timeout expires before joining another match!`;
                if (window.showAlertModal) {
                    window.showAlertModal('Account Timed Out', msg, true);
                } else {
                    alert(errMsg);
                }
            } else {
                if (window.showAlertModal) {
                    window.showAlertModal('Unable to Enter Room', errMsg);
                } else {
                    alert(errMsg);
                }
            }
        }
    } catch (error) {
        window._isEnteringRoom = false;
        if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
        console.error('Error entering room:', error);
        if (typeof window.showPage === 'function') window.showPage('page-lobby');
        if (error.name === 'AbortError' || (error.message && error.message.toLowerCase().includes('signal'))) {
            showLobbyToast('Joining room took longer than expected. Please try again.', 'error');
        } else {
            showLobbyToast('Network error: ' + error.message, 'error');
        }
    }
}

async function handleAccumulativeClick(accBtn) {
    if (typeof window.showLoadingOverlay === 'function') window.showLoadingOverlay('Loading...', 120000);
    return enterLobbyRoom(accBtn);
}
window.handleAccumulativeClick = handleAccumulativeClick;

async function handleShowRoomsClick(listBtn) {
    if (window._lobbyEnterCooldown) return;
    if (typeof window.handleShowRoomsInline === 'function') {
        return window.handleShowRoomsInline(listBtn);
    }
    return enterLobbyRoom(listBtn);
}
window.handleShowRoomsClick = handleShowRoomsClick;

async function handleLobbyButtonClickCore(btn, evt) {
    if (evt && typeof evt.stopPropagation === 'function') {
        try { evt.stopPropagation(); } catch (e) {}
    }
    if (!btn) return;
    const realBtn = (typeof btn.closest === 'function') ? (btn.closest('.game-btn, button') || btn) : btn;
    const gameType = (realBtn && realBtn.dataset && realBtn.dataset.game) ? realBtn.dataset.game : 'accumulative';

    if (realBtn && (realBtn.classList.contains('acc-btn') || gameType === 'accumulative' || gameType === 'subanagrams')) {
        if (typeof window.showLoadingOverlay === 'function') {
            window.showLoadingOverlay('Loading...', 120000);
        }
        enterLobbyRoom(realBtn);
    } else {
        handleShowRoomsClick(realBtn);
    }
}
window.handleLobbyButtonClickCore = handleLobbyButtonClickCore;
window.handleLobbyButtonClick = handleLobbyButtonClickCore;

async function createRoom(config, minRating, maxRating) {
    if (window._lobbyEnterCooldown) {
        if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
        return;
    }
    if (window._isCreatingRoom) {
        console.warn('[createRoom] Room creation already in progress, ignoring duplicate call');
        if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
        return;
    }
    if (typeof window.showLoadingOverlay === 'function') window.showLoadingOverlay('Loading...', 120000);
    if (window._userIsTimedOut || (window._userTimeoutInfo && window._userTimeoutInfo.timed_out)) {
        if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
        if (typeof window.showTimeoutBanModal === 'function') window.showTimeoutBanModal(window._userTimeoutInfo);
        return;
    }
    const hasLimits = (minRating > 0 || maxRating < 9999);
    if (hasLimits) {
        if (minRating > maxRating) {
            if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
            const msg = `Minimum rating (${minRating}) cannot be greater than maximum rating (${maxRating}).`;
            if (window.showAlertModal) {
                window.showAlertModal('Invalid Rating Range', msg);
            } else {
                alert(msg);
            }
            return;
        }

        // Ensure current user ratings are loaded
        if (typeof window.loadCurrentUserConfigRatings === 'function' && (!window.currentUserConfigRatings || Object.keys(window.currentUserConfigRatings).length === 0)) {
            try {
                await window.loadCurrentUserConfigRatings();
            } catch(e) {}
        }

        let userRating = 1200;
        if (typeof window.getUserConfigRating === 'function') {
            userRating = window.getUserConfigRating(config.gameType, config.boardDimensions, config.timeLimit);
        }

        if (userRating < minRating || userRating > maxRating) {
            if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
            const maxStr = maxRating < 9999 ? maxRating : '∞';
            const rangeStr = `${minRating} - ${maxStr}`;
            const msg = `Your rating (${userRating}) does not fall within your specified range (${rangeStr}).<br><br>Your rating has to be in your specified range for the room creation to continue.`;
            if (window.showAlertModal) {
                window.showAlertModal('Rating Limit Notice', msg);
            } else {
                alert(msg.replace(/<br\s*[\/]?>/gi, '\n'));
            }
            return;
        }
    }

    window._isCreatingRoom = true;
    window._userLeftRoom = false;
    if (typeof window.stopGamePolling === 'function') window.stopGamePolling();
    window.currentRoomId = null;

    // CLEAR SPECIAL MODES: We are entering a normal room
    localStorage.removeItem('tournament_play_active');
    localStorage.removeItem('private_match_active');

    try {
        const createResp = await fetch('/api/room/create', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                game_type: config.gameType,
                time_limit: config.timeLimit,
                board_dimensions: config.boardDimensions,
                min_rating: minRating,
                max_rating: maxRating
            })
        });

        let data = null;
        try {
            data = await createResp.json();
        } catch (e) {
            const txt = await createResp.text().catch(() => 'Error parsing response');
            data = { error: txt };
        }

        if (!createResp.ok || !data || !data.success) {
            window._isCreatingRoom = false;
            if (window.hideLoadingOverlay) window.hideLoadingOverlay(true);
            const errMsg = (data && data.error) ? data.error : `Failed to create room (${createResp.status})`;
            if (window.showAlertModal) {
                window.showAlertModal('Rating Limit Notice', errMsg);
            } else {
                alert(errMsg.replace(/<br\s*[\/]?>/gi, '\n'));
            }
            return;
        }

        if (data.success) {
            if (window.currentPageId && window.currentPageId !== 'page-lobby' && window.currentPageId !== 'page-play') {
                console.log('[Lobby] User navigated away to ' + window.currentPageId + ' while room was creating. Aborting auto-navigation to page-play.');
                window._isCreatingRoom = false;
                if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
                return;
            }
            console.log('Room Created, Joining:', data.room_id);
            // Join and go to play page
            window.currentRoomId = data.room_id;
            localStorage.setItem('last_joined_room', data.room_id);
            window.isSpectatorMode = false; // Creator is always player
            stopLobbyPolling();

            // Switch to play page NOW that currentRoomId is confirmed
            if (typeof window.clearGameUIAndCache === 'function') {
                window.clearGameUIAndCache();
            }
            if (typeof window.showPage === 'function') {
                window.showPage('page-play');
            } else if (typeof showPage === 'function') {
                showPage('page-play');
            }
            if (typeof window.switchPlayPanel === 'function') {
                window.switchPlayPanel('board', false);
            }

            const playBtn = document.getElementById('play-btn');
            if (playBtn) {
                playBtn.disabled = false;
                playBtn.title = "";
            }
            if (window.updateManualToolState) window.updateManualToolState();
            
            if (data.state && typeof window.updateGameState === 'function') {
                window.updateGameState(data.state);
            }
            if (data.state && (data.state.board || data.state.state === 'intermission' || data.state.state === 'loading' || data.state.state === 'waiting')) {
                window._isEnteringRoom = false;
                window._isCreatingRoom = false;
                if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
            }

            // Force focus
            setTimeout(() => {
                const input = document.getElementById('word-input');
                if (input) {
                    input.disabled = false;
                    input.focus();
                }
            }, 100);

            if (window.startGamePolling) window.startGamePolling();
        } else {
            window._isCreatingRoom = false;
            if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
            if (typeof window.showPage === 'function') window.showPage('page-lobby');
            alert(data.error || 'Unable to create room');
        }
    } catch (err) {
        window._isEnteringRoom = false;
        window._isCreatingRoom = false;
        if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
        if (typeof window.showPage === 'function') window.showPage('page-lobby');
        console.error('Error creating room:', err);
        alert(err.message || 'Error creating room');
    } finally {
        document.querySelectorAll('.confirm-create-room-btn').forEach(btn => {
            btn.disabled = false;
        });
    }
}
window.createRoom = createRoom;

// Use event delegation on document as fallback
function setupLobbyEvents() {
    console.log('Setting up Lobby event delegation');
    document.addEventListener('click', async (e) => {
        const rawTarget = e.target;
        if (!rawTarget) return;
        const target = rawTarget.nodeType === 3 ? rawTarget.parentElement : rawTarget;
        if (!target || typeof target.closest !== 'function') return;

        // Never trigger lobby matchmaking / room navigation from inside the Lobby Guide modal
        if (target.closest('#lobby-guide-modal')) return;

        const accBtn = target.closest('.acc-btn');
        if (accBtn && !accBtn.hasAttribute('onclick')) {
            handleAccumulativeClick(accBtn);
            return;
        }

        const listBtn = target.closest('.fcfs-btn, .split-btn');
        if (listBtn && !listBtn.hasAttribute('onclick')) {
            handleShowRoomsClick(listBtn);
            return;
        }

        // Handle "Create Room" button click (inside the panel)
        const createBtn = target.closest('.confirm-create-room-btn');
        if (createBtn) {
            // Handled directly by inline onclick window.handleCreateRoomButtonClick
            return;
        }


        // Handle Join Room logic (dynamic button inside rooms-list)
        const joinBtn = target.closest('.join-room-btn');
        if (joinBtn) {
            if (joinBtn.hasAttribute('onclick')) {
                return;
            }
            const now = Date.now();
            if (window._isEnteringRoom && window._isEnteringRoomTime && (now - window._isEnteringRoomTime < 90000)) {
                console.warn('[Lobby] Join already in progress, ignoring duplicate call');
                return;
            }
            window._isEnteringRoom = true;
            window._isEnteringRoomTime = now;
            window._userLeftRoom = false;
            if (window.showLoadingOverlay) window.showLoadingOverlay('Loading...', 120000);
            if (window._userIsTimedOut || (window._userTimeoutInfo && window._userTimeoutInfo.timed_out)) {
                window._isEnteringRoom = false;
                if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
                if (typeof window.showTimeoutBanModal === 'function') window.showTimeoutBanModal(window._userTimeoutInfo);
                return;
            }
            joinBtn.style.opacity = '0.5';
            joinBtn.style.pointerEvents = 'none';
            const roomId = joinBtn.dataset.room;
            // SPECIAL CASE: Return to current room
            if (window.currentRoomId && roomId === window.currentRoomId) {
                console.log('Returning to current room (no re-join needed)');
                showPage('page-play');
                // Ensure polling restarts
                if (window.startGamePolling) window.startGamePolling();
                return;
            }

            // 1. INSTANT NAVIGATION: Switch directly to the game room page immediately!
            window._isEnteringRoom = true;
            if (typeof window.clearGameUIAndCache === 'function') {
                window.clearGameUIAndCache();
            }
            if (typeof window.showPage === 'function') {
                window.showPage('page-play');
            } else if (typeof showPage === 'function') {
                showPage('page-play');
            }
            if (typeof window.switchPlayPanel === 'function') {
                window.switchPlayPanel('board', false);
            }

            const playBtn = document.getElementById('play-btn');
            if (playBtn) {
                playBtn.disabled = false;
                playBtn.title = "";
            }
            if (window.updateManualToolState) window.updateManualToolState();

            // Stop lobby and previous game polling synchronously (server cleanup_user_rooms handles leaving old room)
            stopLobbyPolling();
            if (typeof window.stopGamePolling === 'function') window.stopGamePolling();
            if (typeof window.leaveCurrentRoom === 'function' && window.currentRoomId && window.currentRoomId !== roomId) {
                window.leaveCurrentRoom().catch(() => {});
            }
            window.currentRoomId = null;
            window._isEnteringRoom = true;
            window._isEnteringRoomTime = Date.now();
            window._userLeftRoom = false;
            const isSpectator = joinBtn.dataset.spectator === 'true';
            console.log(`Joining room: ${roomId} (Spectator: ${isSpectator})`);

            // CLEAR SPECIAL MODES: We are entering a normal room
            localStorage.removeItem('tournament_play_active');
            localStorage.removeItem('private_match_active');

            const joinCtrl = new AbortController();
            const joinTimer = setTimeout(() => joinCtrl.abort(), 120000);
            try {
                let response;
                try {
                    response = await fetch(`/api/room/${roomId}/join`, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ as_spectator: isSpectator }),
                        signal: joinCtrl.signal
                    });
                } finally {
                    clearTimeout(joinTimer);
                }
                
                let data = null;
                try {
                    data = await response.json();
                } catch(e) {
                    const txt = await response.text().catch(() => '');
                    data = { error: txt };
                }

                if (!response.ok) {
                    window._isEnteringRoom = false;
                    if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
                    if (typeof window.showPage === 'function') window.showPage('page-lobby');
                    const errMsg = (data && data.error) ? data.error : `Join failed (${response.status})`;
                    if (data && (data.timed_out || errMsg.toLowerCase().includes('timed out'))) {
                        const durationText = data.remaining || "your timeout expires";
                        const reasonText = data.timeout_reason || "Moderator timeout";
                        const msg = `You are currently placed on a temporary timeout from all game rooms.<br><br><strong>Reason:</strong> <span style="color: var(--text-primary); font-weight: 600;">${reasonText}</span><br><br><strong>Time Remaining:</strong> <span style="color: #f59e0b; font-size: 1.15rem; font-weight: 700;">${durationText}</span><br><br>To keep matches fair and respectful for all players, room access is temporarily restricted during a timeout period.<br><br>Please wait until your timeout expires before joining another match!`;
                        if (window.showAlertModal) {
                            window.showAlertModal('Account Timed Out', msg, true);
                        } else {
                            alert(errMsg);
                        }
                    } else if (errMsg.toLowerCase().includes('full')) {
                        if (window.showAlertModal) {
                            window.showAlertModal('Room Full', 'This room is now full.<br><br>Please press the Refresh button to update the list of Open Rooms and Closed Rooms.');
                        } else {
                            alert('This room is now full. Please press the Refresh button to update the list of Open Rooms and Closed Rooms.');
                        }
                        if (currentLobbyConfig) {
                            fetchAndRenderRooms(currentLobbyConfig.gameType, currentLobbyConfig.timeLimit, currentLobbyConfig.boardDimensions, false);
                        }
                    } else if (errMsg.toLowerCase().includes('not found')) {
                        if (window.showAlertModal) {
                            window.showAlertModal('Room Closed', 'This room has ended or is no longer active.');
                        } else {
                            alert('This room has ended or is no longer active.');
                        }
                        if (window.currentLobbyConfig && typeof window.fetchAndRenderRooms === 'function') {
                            window.fetchAndRenderRooms(window.currentLobbyConfig.gameType, window.currentLobbyConfig.timeLimit, window.currentLobbyConfig.boardDimensions);
                        }
                    } else {
                        if (window.showAlertModal) {
                            window.showAlertModal('Unable to Join', errMsg);
                        } else {
                            alert(errMsg);
                        }
                    }
                    return;
                }

                if (window.currentPageId && window.currentPageId !== 'page-play' && window.currentPageId !== 'page-lobby') {
                    console.log('[Lobby] User navigated away to ' + window.currentPageId + ' while join was in-flight, canceling room activation');
                    window._isEnteringRoom = false;
                    if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
                    return;
                }

                if (data.success) {
                    if (!isSpectator && data.role === 'spectator') {
                        window._isEnteringRoom = false;
                        if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
                        if (typeof window.showPage === 'function') window.showPage('page-lobby');
                        if (window.showAlertModal) {
                            window.showAlertModal('Room Full', 'This room is now full.<br><br>Please press the Refresh button to update the list of Open Rooms and Closed Rooms.');
                        } else {
                            alert('This room is now full. Please press the Refresh button to update the list of Open Rooms and Closed Rooms.');
                        }
                        if (currentLobbyConfig) {
                            fetchAndRenderRooms(currentLobbyConfig.gameType, currentLobbyConfig.timeLimit, currentLobbyConfig.boardDimensions, false);
                        }
                        return;
                    }
                    window.currentRoomId = roomId;
                    localStorage.setItem('last_joined_room', roomId);
                    if (data.role === 'spectator') {
                        window.isSpectatorMode = true;
                    } else {
                        window.isSpectatorMode = false;
                    }

                    if (data.state && typeof window.updateGameState === 'function') {
                        window.updateGameState(data.state);
                    }
                    if (data.state && (data.state.board || data.state.state === 'intermission' || data.state.state === 'loading' || data.state.state === 'waiting')) {
                        window._isEnteringRoom = false;
                        if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
                    }

                    // FORCE FOCUS
                    setTimeout(() => {
                        const input = document.getElementById('word-input');
                        if (input && !window.isSpectatorMode) {
                            input.disabled = false;
                            input.focus();
                        }
                    }, 100);

                    if (window.startGamePolling) window.startGamePolling();
                } else {
                    window._isEnteringRoom = false;
                    if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
                    if (typeof window.showPage === 'function') window.showPage('page-lobby');
                    const errMsg = data.error || 'Unknown error';
                    if (errMsg.toLowerCase().includes('full')) {
                        if (window.showAlertModal) {
                            window.showAlertModal('Room Full', 'This room is now full.<br><br>Please press the Refresh button to update the list of Open Rooms and Closed Rooms.');
                        } else {
                            alert('This room is now full. Please press the Refresh button to update the list of Open Rooms and Closed Rooms.');
                        }
                        if (currentLobbyConfig) {
                            fetchAndRenderRooms(currentLobbyConfig.gameType, currentLobbyConfig.timeLimit, currentLobbyConfig.boardDimensions, false);
                        }
                    } else if (errMsg.toLowerCase().includes('not found')) {
                        if (window.showAlertModal) {
                            window.showAlertModal('Room Closed', 'This room has ended or is no longer active.');
                        } else {
                            alert('This room has ended or is no longer active.');
                        }
                        if (window.currentLobbyConfig && typeof window.fetchAndRenderRooms === 'function') {
                            window.fetchAndRenderRooms(window.currentLobbyConfig.gameType, window.currentLobbyConfig.timeLimit, window.currentLobbyConfig.boardDimensions);
                        }
                    } else {
                        if (window.showAlertModal) {
                            window.showAlertModal('Unable to Join', 'Failed to join room: ' + errMsg);
                        } else {
                            alert('Failed to join room: ' + errMsg);
                        }
                    }
                }
            } catch (err) {
                window._isEnteringRoom = false;
                if (typeof window.hideLoadingOverlay === 'function') window.hideLoadingOverlay(true);
                if (typeof window.showPage === 'function') window.showPage('page-lobby');
                console.error('Join error:', err);
                const joinErrMsg = (err.name === 'AbortError' || (err.message && err.message.toLowerCase().includes('signal')))
                    ? 'Joining room took longer than expected. Please try again.'
                    : ('Failed to join room: ' + err.message);
                if (window.showAlertModal) {
                    window.showAlertModal('Error', joinErrMsg);
                } else {
                    alert(joinErrMsg);
                }
            } finally {
                joinBtn.style.opacity = '1';
                joinBtn.style.pointerEvents = 'auto';
            }
            return; // Handled
        }
    });

    console.log('Lobby event delegation setup complete');

    // Setup Open Rooms vs Closed Rooms tab selection
    window.currentRoomFilterTab = window.currentRoomFilterTab || 'open';
    window.setRoomFilterTab = function(tab) {
        window._currentLobbyPanel = 'rooms';
        window.currentRoomFilterTab = (tab === 'closed') ? 'closed' : 'open';
        if (window.currentRoomFilterTab === 'closed') {
            // Default to highest average rating first when Closed Rooms is pressed
            window.closedRoomsSortByProximity = false;
        }
        const openBtn = document.getElementById('open-rooms-filter-btn');
        const closedBtn = document.getElementById('closed-rooms-filter-btn');
        if (openBtn) {
            if (window.currentRoomFilterTab === 'open') openBtn.classList.add('active');
            else openBtn.classList.remove('active');
        }
        if (closedBtn) {
            if (window.currentRoomFilterTab === 'closed') closedBtn.classList.add('active');
            else closedBtn.classList.remove('active');
        }
        console.log('[Lobby] Room filter tab switched to:', window.currentRoomFilterTab);
        if (currentLobbyConfig) {
            fetchAndRenderRooms(
                currentLobbyConfig.gameType,
                currentLobbyConfig.timeLimit,
                currentLobbyConfig.boardDimensions,
                false
            );
        }
        const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
        if (isMobile) {
            const roomsEl = document.getElementById('mobile-panel-rooms');
            const lobbyGrid = document.querySelector('.lobby-grid');
            if (roomsEl && lobbyGrid) {
                lobbyGrid.scrollLeft = roomsEl.offsetLeft;
            }
        }
    };

    const openRoomsBtn = document.getElementById('open-rooms-filter-btn');
    if (openRoomsBtn) {
        ['pointerdown', 'touchstart', 'click'].forEach(evtType => {
            openRoomsBtn.addEventListener(evtType, (e) => {
                window._currentLobbyPanel = 'rooms';
                if (evtType === 'click') {
                    e.preventDefault();
                    window.setRoomFilterTab('open');
                }
            }, { passive: evtType !== 'click' });
        });
    }

    const closedRoomsBtn = document.getElementById('closed-rooms-filter-btn');
    if (closedRoomsBtn) {
        ['pointerdown', 'touchstart', 'click'].forEach(evtType => {
            closedRoomsBtn.addEventListener(evtType, (e) => {
                window._currentLobbyPanel = 'rooms';
                if (evtType === 'click') {
                    e.preventDefault();
                    window.setRoomFilterTab('closed');
                }
            }, { passive: evtType !== 'click' });
        });
    }

    // Setup Rating Filter Handlers (Enter key and input)
    function handleRatingFilterSearch() {
        const input = document.getElementById('rating-filter');
        if (input) {
            const val = input.value.trim();
            if (val === '') {
                window.activeRatingFilterValue = null;
                window.closedRoomsSortByProximity = false;
            } else {
                const parsed = parseInt(val);
                window.activeRatingFilterValue = isNaN(parsed) ? null : parsed;
                if (window.activeRatingFilterValue !== null) {
                    window.closedRoomsSortByProximity = true;
                }
            }
            
            console.log('[Lobby] Rating filter search executed. Value:', window.activeRatingFilterValue);
            
            // Trigger render/update of rooms immediately using current configuration
            if (currentLobbyConfig) {
                fetchAndRenderRooms(
                    currentLobbyConfig.gameType,
                    currentLobbyConfig.timeLimit,
                    currentLobbyConfig.boardDimensions,
                    false
                );
            }
        }
    }

    const ratingFilterInput = document.getElementById('rating-filter');
    if (ratingFilterInput) {
        ['focus', 'focusin', 'pointerdown', 'touchstart'].forEach(evt => {
            ratingFilterInput.addEventListener(evt, () => {
                window._currentLobbyPanel = 'rooms';
            }, { passive: true });
        });

        const enforceFiveDigitLimit = () => {
            const clean = ratingFilterInput.value.replace(/\D/g, '').slice(0, 5);
            if (ratingFilterInput.value !== clean) {
                ratingFilterInput.value = clean;
            }
        };

        ratingFilterInput.addEventListener('input', enforceFiveDigitLimit);
        ratingFilterInput.addEventListener('paste', () => {
            setTimeout(enforceFiveDigitLimit, 0);
        });

        let handledByEnter = false;
        ratingFilterInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.keyCode === 13) {
                e.preventDefault();
                handledByEnter = true;
                handleRatingFilterSearch();
                ratingFilterInput.blur();
                setTimeout(() => {
                    handledByEnter = false;
                }, 100);
                return;
            }

            // Allow navigation and edit shortcut keys
            if (e.ctrlKey || e.metaKey || [8, 9, 27, 35, 36, 37, 38, 39, 40, 46].includes(e.keyCode) ||
                ['Backspace', 'Delete', 'Tab', 'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End', 'Escape'].includes(e.key)) {
                return;
            }

            // Prevent non-numeric characters
            if (!/^[0-9]$/.test(e.key)) {
                e.preventDefault();
                return;
            }

            // Prevent entering more than 5 characters unless text is selected
            const selStart = ratingFilterInput.selectionStart;
            const selEnd = ratingFilterInput.selectionEnd;
            const hasSelection = (selStart !== null && selEnd !== null && selStart !== selEnd);
            if (ratingFilterInput.value.length >= 5 && !hasSelection) {
                e.preventDefault();
            }
        });

        ratingFilterInput.addEventListener('blur', () => {
            enforceFiveDigitLimit();
            window._currentLobbyPanel = 'rooms';
            const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
            if (isMobile) {
                const roomsEl = document.getElementById('mobile-panel-rooms');
                const lobbyGrid = document.querySelector('.lobby-grid');
                if (roomsEl && lobbyGrid) {
                    lobbyGrid.scrollLeft = roomsEl.offsetLeft;
                }
            }
            if (handledByEnter) return;
            handleRatingFilterSearch();
        });
    }

    const myRatingBtn = document.getElementById('my-rating-btn');
    if (myRatingBtn) {
        ['pointerdown', 'touchstart', 'click'].forEach(evtType => {
            myRatingBtn.addEventListener(evtType, (e) => {
                window._currentLobbyPanel = 'rooms';
                if (evtType === 'click') {
                    e.preventDefault();
                    const isGuestClick = myRatingBtn.disabled || !window.currentUser || String(window.currentUser).startsWith('Guest_') || Boolean(window.currentUserIsGuest);
                    if (isGuestClick) return;
                    const activeConfig = currentLobbyConfig || window.currentLobbyConfig;
                    if (!activeConfig) {
                        console.log('[Lobby] My Rating clicked, but no active config. Doing nothing.');
                        return;
                    }
                    const userRating = getUserConfigRating(
                        activeConfig.gameType,
                        activeConfig.boardDimensions,
                        activeConfig.timeLimit
                    );
                    const cleanRating = (userRating != null) ? String(userRating).replace(/\D/g, '').slice(0, 5) : '';
                    const input = document.getElementById('rating-filter');
                    if (input) {
                        input.value = cleanRating;
                    }
                    window.activeRatingFilterValue = cleanRating ? parseInt(cleanRating, 10) : null;
                    if (window.activeRatingFilterValue !== null) {
                        window.closedRoomsSortByProximity = true;
                    }
                    console.log('[Lobby] My Rating clicked. Value:', userRating);
                    fetchAndRenderRooms(
                        activeConfig.gameType,
                        activeConfig.timeLimit,
                        activeConfig.boardDimensions,
                        false
                    );
                }
            }, { passive: evtType !== 'click' });
        });
    }

    const lobbyRefreshBtn = document.getElementById('lobby-refresh-btn');
    if (lobbyRefreshBtn) {
        ['pointerdown', 'touchstart', 'click'].forEach(evtType => {
            lobbyRefreshBtn.addEventListener(evtType, () => {
                window._currentLobbyPanel = 'rooms';
            }, { passive: evtType !== 'click' });
        });
    }

    const mobileRoomsPanel = document.getElementById('mobile-panel-rooms');
    if (mobileRoomsPanel) {
        ['pointerdown', 'touchstart', 'mousedown'].forEach(evtType => {
            mobileRoomsPanel.addEventListener(evtType, () => {
                window._currentLobbyPanel = 'rooms';
            }, { passive: true });
        });
    }

    // Set up MutationObserver here, inside setupLobbyEvents, where DOM is guaranteed ready.
    // (The top-level getElementById runs before DOM and returns null, so the observer
    //  must be set up here instead.)
    const lobbyEl = document.getElementById('page-lobby');
    if (lobbyEl) {
        const lobbyObserver = new MutationObserver(() => {
            if (isOnLobby()) {
                // ALWAYS do an immediate full stats update on every lobby entry.
                // This is the primary mechanism for showing correct counts on entry.
                fetchLobbyStats('all');

                if (window.resetLobbyButtons) window.resetLobbyButtons();

                if (currentLobbyConfig) {
                    if (typeof updateMyRatingButton === 'function') {
                        updateMyRatingButton(currentLobbyConfig.gameType, currentLobbyConfig.boardDimensions, currentLobbyConfig.timeLimit);
                    }
                }

                // Start accumulative auto-poll interval if not already running
                if (!lobbyStatsInterval) startStatsPolling();

                // Mobile: snap to active lobby panel (default main) on initial entry only
                if (!window._lobbySnapToMainDone && !window._lobbySnapCancelled && (!window._currentLobbyPanel || window._currentLobbyPanel === 'main')) {
                    window.scrollLobbyToMainPanel();
                } else if (typeof window._restoreLobbyPanel === 'function' && !window._lobbySnapCancelled) {
                    window._restoreLobbyPanel();
                }
            } else {
                stopLobbyPolling();
                stopStatsPolling();
            }
        });
        lobbyObserver.observe(lobbyEl, { attributes: true, attributeFilter: ['class'] });
    }

    // Start stats polling if we land on lobby at page-load time
    if (isOnLobby()) {
        startStatsPolling();

        // Mobile layout: Snap to active lobby panel on load
        if (!window._lobbySnapToMainDone && !window._lobbySnapCancelled && (!window._currentLobbyPanel || window._currentLobbyPanel === 'main')) {
            window.scrollLobbyToMainPanel();
        } else if (typeof window._restoreLobbyPanel === 'function' && !window._lobbySnapCancelled) {
            window._restoreLobbyPanel();
        }
    } // end if (isOnLobby())

} // end setupLobbyEvents

// Backward-compat no-ops (Expand Rooms feature removed)
window.isRoomsListExpanded = function() { return false; };
window.isRoomsListCollapsed = function() { return true; };
window.expandRooms = function() {};
window.retractRooms = function() {};
window.toggleRoomsListExpand = function() {};
window.ensureRoomsToggleButton = function() {
    const btn = document.getElementById('lobby-rooms-toggle-btn');
    if (btn) btn.remove();
};
window.expandRoomsList = function() {};
window.collapseRoomsList = function() {};
window.toggleRoomsListCollapse = function() {};

const _LOBBY_PANELS = ['solo', 'main', 'rooms'];
window._currentLobbyPanel = 'main'; // tracks which lobby panel is in view

window._userIsTouchingLobbyGrid = false;
window._clearLobbySnapTimers = function() {
    if (Array.isArray(window._lobbySnapTimers)) {
        while (window._lobbySnapTimers.length) {
            clearTimeout(window._lobbySnapTimers.pop());
        }
    }
};

window.switchLobbyPanel = function(panelId, smooth = false) {
    if (window._userIsTouchingLobbyGrid) return;
    window._currentLobbyPanel = panelId || 'main';
    const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    if (!isMobile) return;
    const lobbyGrid = document.querySelector('.lobby-grid');
    if (!lobbyGrid) return;
    const el = document.getElementById('mobile-panel-' + window._currentLobbyPanel);
    if (!el) return;

    let targetLeft = el.offsetLeft;
    if (targetLeft <= 0 && window._currentLobbyPanel === 'main') {
        const solo = document.getElementById('mobile-panel-solo');
        targetLeft = (solo && solo.offsetWidth > 0) ? solo.offsetWidth : (lobbyGrid.clientWidth || window.innerWidth);
    }
    if (Math.abs(lobbyGrid.scrollLeft - targetLeft) <= 2) {
        return;
    }
    if (smooth && typeof lobbyGrid.scrollTo === 'function') {
        lobbyGrid.scrollTo({ left: targetLeft, behavior: 'smooth' });
    } else {
        lobbyGrid.scrollLeft = targetLeft;
    }
};

window.scrollLobbyToMainPanel = function(behavior = 'auto') {
    if (window._lobbySnapCancelled) return;
    if (window._userIsTouchingLobbyGrid) return;
    if (window._currentLobbyPanel && window._currentLobbyPanel !== 'main') return;
    window.switchLobbyPanel('main', behavior === 'smooth');
};

window._restoreLobbyPanel = function() {
    if (window._lobbySnapCancelled) return;
    if (window._userIsTouchingLobbyGrid) return;
    let target = window._currentLobbyPanel || 'main';
    window.switchLobbyPanel(target, false);
};

// Track which panel the user swiped to so window._currentLobbyPanel stays in sync.
(function _setupLobbyGridScrollTracker() {
    function updateActiveLobbyPanelTrack() {
        const lobbyPage = document.getElementById('page-lobby');
        if (!lobbyPage || !lobbyPage.classList.contains('active')) return;

        const activeEl = document.activeElement;
        if (activeEl && (activeEl.id === 'rating-filter' || (typeof activeEl.closest === 'function' && activeEl.closest('#mobile-panel-rooms')))) {
            window._currentLobbyPanel = 'rooms';
            return;
        }

        const lobbyGrid = document.querySelector('.lobby-grid');
        if (!lobbyGrid) return;
        const solo = document.getElementById('mobile-panel-solo');
        const main = document.getElementById('mobile-panel-main');
        const rooms = document.getElementById('mobile-panel-rooms');
        if (!main || !lobbyGrid) return;

        const panels = [
            { id: 'solo', el: solo },
            { id: 'main', el: main },
            { id: 'rooms', el: rooms }
        ].filter(p => p.el);

        const currentScroll = lobbyGrid.scrollLeft;
        let closestPanel = 'main';
        let minDiff = Infinity;
        for (const p of panels) {
            const diff = Math.abs(currentScroll - p.el.offsetLeft);
            if (diff < minDiff) {
                minDiff = diff;
                closestPanel = p.id;
            }
        }
        window._currentLobbyPanel = closestPanel;
        if (closestPanel !== 'main') {
            window._lobbySnapCancelled = true;
            if (typeof window._clearLobbySnapTimers === 'function') {
                window._clearLobbySnapTimers();
            }
        }
    }

    function cancelSnapOnInteraction() {
        window._lobbySnapCancelled = true;
        if (typeof window._clearLobbySnapTimers === 'function') {
            window._clearLobbySnapTimers();
        }
    }

    function _attachTracker() {
        const lobbyGrid = document.querySelector('.lobby-grid');
        if (!lobbyGrid) return;
        lobbyGrid.addEventListener('touchstart', () => {
            window._userIsTouchingLobbyGrid = true;
            cancelSnapOnInteraction();
        }, { passive: true });
        lobbyGrid.addEventListener('touchmove', () => {
            window._userIsTouchingLobbyGrid = true;
            cancelSnapOnInteraction();
        }, { passive: true });
        lobbyGrid.addEventListener('touchend', () => {
            window._userIsTouchingLobbyGrid = false;
            cancelSnapOnInteraction();
            updateActiveLobbyPanelTrack();
        }, { passive: true });
        lobbyGrid.addEventListener('touchcancel', () => {
            window._userIsTouchingLobbyGrid = false;
            cancelSnapOnInteraction();
        }, { passive: true });
        lobbyGrid.addEventListener('scroll', () => {
            cancelSnapOnInteraction();
            updateActiveLobbyPanelTrack();
        }, { passive: true });
        if ('onscrollend' in window) {
            lobbyGrid.addEventListener('scrollend', () => {
                window._userIsTouchingLobbyGrid = false;
                updateActiveLobbyPanelTrack();
            }, { passive: true });
        }
    }
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', _attachTracker);
    } else {
        _attachTracker();
    }
})();

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', setupLobbyEvents);
} else {
    setupLobbyEvents();
}

// Helper function to fetch and render rooms
async function fetchAndRenderRooms(gameType, timeLimit, boardDimensions, allowAutoCreate = false, minRating = 0, maxRating = 9999, force = false) {
    window.fetchAndRenderRooms = fetchAndRenderRooms;
    currentLobbyConfig = { gameType, timeLimit: parseInt(timeLimit) || 45, boardDimensions: boardDimensions || '4x4' };
    window.currentLobbyConfig = currentLobbyConfig;
    const roomsList = document.getElementById('rooms-list');

    // Ensure persistent structure for inputs so they aren't wiped on poll
    let roomsContainer = document.getElementById('dynamic-rooms-container');
    const placeholderView = document.getElementById('rooms-placeholder-view');
    if (placeholderView) {
        placeholderView.remove();
    }
    const isLoadingText = roomsContainer && roomsContainer.innerHTML.includes('Loading active rooms');

    // Safety check if we navigated away (bypass when force=true or when container is currently showing loading indicator)
    if (!force && !isLoadingText && !isOnLobby()) {
        console.log('fetchAndRenderRooms called but not on lobby, ignoring');
        return;
    }

    if (!roomsContainer && roomsList) {
        let createPanel = document.querySelector('.create-room-panel');
        const isGuest = window.currentUser && window.currentUser.startsWith('Guest_');
        if (!createPanel) {
            const createButtonHtml = `
                <div class="create-room-panel" ${isGuest ? 'style="filter: grayscale(1); opacity: 0.7;"' : ''}>
                    <div class="create-room-header-label">
                        ${isGuest ? 'Register to Create Custom Rooms' : 'Set Rating Limits (Optional)'}
                    </div>
                    <div class="rating-inputs-row">
                        <input type="text" inputmode="numeric" pattern="[0-9]*" maxlength="5" class="rating-input min-rating-input" placeholder="Min Rating" autocomplete="off" oninput="this.value=this.value.replace(/\\D/g,\'\').slice(0,5)" ${isGuest ? 'disabled' : ''}>
                        <input type="text" inputmode="numeric" pattern="[0-9]*" maxlength="5" class="rating-input max-rating-input" placeholder="Max Rating" autocomplete="off" oninput="this.value=this.value.replace(/\\D/g,\'\').slice(0,5)" ${isGuest ? 'disabled' : ''}>
                    </div>
                    <button class="confirm-create-room-btn" onclick="window.handleCreateRoomButtonClick(this, event)" ${isGuest ? 'disabled style="cursor:not-allowed;"' : ''}>
                        ${isGuest ? 'Registered Only' : '+ Create Room'}
                    </button>
                </div>
            `;
            const filterCont = document.querySelector('.rating-filter-container');
            if (filterCont) {
                filterCont.insertAdjacentHTML('beforebegin', createButtonHtml);
            } else {
                roomsList.insertAdjacentHTML('beforebegin', createButtonHtml);
            }
        }
        roomsContainer = document.createElement('div');
        roomsContainer.id = 'dynamic-rooms-container';
        roomsContainer.style.display = 'flex';
        roomsContainer.style.flexDirection = 'column';
        roomsContainer.style.gap = '12px';
        roomsContainer.innerHTML = '<p class="placeholder" style="padding: 16px; text-align: center; font-size: 0.95rem;">Loading active rooms...</p>';
        roomsList.appendChild(roomsContainer);
    }

    try {
        // Fetch active rooms for this configuration with cache busting and 4-second timeout
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 4000);
        const url = `/api/rooms?game_type=${gameType}&board_dimensions=${boardDimensions}&time_limit=${timeLimit}&_t=${Date.now()}`;
        const response = await fetch(url, { cache: 'no-store', signal: controller.signal });
        clearTimeout(timeoutId);
        if (!response.ok) throw new Error(`HTTP error ${response.status}`);
        const data = await response.json();

        if (data && data.timed_out) {
            if (typeof window.lockAllGameRoomsUI === 'function') {
                window.lockAllGameRoomsUI(data);
            }
        } else if (data && data.timed_out === false && window._userIsTimedOut) {
            if (typeof window.clearTimeoutLockUI === 'function') {
                window.clearTimeoutLockUI();
            }
        }

        let rooms = (data && data.rooms) ? data.rooms : [];

        // Recalculate average ratings (excluding Guests)
        rooms.forEach(room => {
            let totalRating = 0;
            let ratedCount = 0;
            if (room.players && Array.isArray(room.players)) {
                room.players.forEach(p => {
                    const uname = (p && p.username) ? String(p.username) : '';
                    if (uname.startsWith('Guest_')) return;
                    totalRating += (p && p.rating ? p.rating : 0);
                    ratedCount++;
                });
            }
            const avgRating = ratedCount > 0 ? Math.round(totalRating / ratedCount) : 0;
            room.display_average_rating = avgRating;
        });

        // Client-side safety filter: never display rooms with no players, regardless of what the server returned.
        // This guards against any race conditions between room creation and the lobby poll cycle.
        rooms = rooms.filter(room => room.players && room.players.length > 0);

        // Directly update the Show Rooms [N] button for this config from the rooms data we already have.
        // This is more reliable than a separate stats polling interval for custom non-accumulative rooms.
        if (gameType !== 'accumulative') {
            const totalPlayers = rooms.reduce((sum, r) => sum + (r.players ? r.players.length : 0), 0);
            document.querySelectorAll(
                `.game-btn[data-game="${gameType}"][data-board="${boardDimensions}"][data-time="${timeLimit}"]`
            ).forEach(btn => {
                const rawText = btn.textContent || '';
                let baseText = rawText.replace(/\s*\[\d+\]\s*$/, '').trim();
                if (!baseText) baseText = (gameType === 'accumulative') ? 'Start' : 'Show Rooms';
                const targetText = `${baseText}\n[${totalPlayers}]`;
                if (rawText.trim() !== targetText.trim()) btn.textContent = targetText;
            });
        }

        // Ensure we target the fresh active container element right before DOM mutation
        roomsContainer = document.getElementById('dynamic-rooms-container') || document.getElementById('rooms-list');
        const scrollParent = document.getElementById('rooms-list');
        const savedListScroll = scrollParent ? scrollParent.scrollTop : 0;
        const savedContainerScroll = roomsContainer ? roomsContainer.scrollTop : 0;

        // Classify each room as Open or Closed for the current user
        const currentUser = window.currentUser || '';
        const currentUserId = window.currentUserId ? String(window.currentUserId) : '';
        const savedRoomId = localStorage.getItem('last_joined_room') || '';
        const isCurrentUserGuest = !currentUser || currentUser.startsWith('Guest_') || Boolean(window.currentUserIsGuest);

        rooms.forEach(room => {
            const rId = String(room.room_id || '');
            const pCountVal = Number(room.player_count) || (room.players ? room.players.length : 0);
            const isFull = pCountVal >= (Number(room.max_players) || 8);
            const roomMin = Number(room.min_rating) || 0;
            const roomMax = Number(room.max_rating) || 9999;
            const hasLimits = roomMin > 0 || roomMax < 9999;
            const userRating = getUserConfigRating(room.game_type, room.board_dimensions, room.time_limit);
            const isRatingOutOfRange = hasLimits && (userRating < roomMin || userRating > roomMax || isCurrentUserGuest);
            const rGameLower = String(room.game_type || gameType || '').toLowerCase();
            const isGuestRestrictedMode = isCurrentUserGuest && (rGameLower === 'fcfs' || rGameLower === 'split' || rGameLower === 'split_points');

            // Check if current user is an active player inside this room
            const isUserInRoom = (room.players && Array.isArray(room.players) && room.players.some(p => {
                const uname = (p && p.username) ? String(p.username).trim().toLowerCase() : '';
                const myUname = (currentUser || '').trim().toLowerCase();
                const uid = (p && p.user_id) ? String(p.user_id) : '';
                return (uname && myUname && uname === myUname) || (uid && currentUserId && uid === currentUserId);
            })) || (window.currentPageId === 'page-play' && ((window.currentRoomId && rId === String(window.currentRoomId)) || (savedRoomId && rId === String(savedRoomId))));

            room._isUserInRoom = isUserInRoom;

            if (isUserInRoom) {
                // Instantly synchronize current room state in memory and storage ONLY if actively playing
                if (window.currentPageId === 'page-play') {
                    window.currentRoomId = rId;
                    localStorage.setItem('last_joined_room', rId);
                }
                room._isOpen = true; // User's active room is ALWAYS accessible and open to them
            } else {
                // Open Room: within rating limits, less than 8 players, and allowed for Guests
                room._isOpen = !isRatingOutOfRange && !isFull && !isGuestRestrictedMode;
            }
        });

        // Filter based on active tab ('open' vs 'closed') - user's own room is always kept
        const activeTab = window.currentRoomFilterTab || 'open';
        let filteredRooms = rooms.filter(room => {
            if (room._isUserInRoom) return true;
            return activeTab === 'open' ? room._isOpen : !room._isOpen;
        });

        // Sort: Place active room with current user AT THE TOP, followed by rating filter/proximity
        filteredRooms.sort((a, b) => {
            if (a._isUserInRoom && !b._isUserInRoom) return -1;
            if (!a._isUserInRoom && b._isUserInRoom) return 1;

            const isClosedTab = (activeTab === 'closed');
            const applyProximity = (!isClosedTab || Boolean(window.closedRoomsSortByProximity));

            const targetRating = window.activeRatingFilterValue;
            if (applyProximity && targetRating !== null && !isNaN(targetRating)) {
                const diffA = Math.abs(a.display_average_rating - targetRating);
                const diffB = Math.abs(b.display_average_rating - targetRating);
                return diffA - diffB;
            }
            // Default when proximity filter is empty or when Closed Rooms defaults: highest average rating first
            return (b.display_average_rating || 0) - (a.display_average_rating || 0);
        });

        if (filteredRooms.length === 0) {
            if (roomsContainer) {
                const gLower = String(gameType || '').toLowerCase();
                const isGuestRestrictedTab = isCurrentUserGuest && (gLower === 'fcfs' || gLower === 'split' || gLower === 'split_points');
                if (activeTab === 'open' && isGuestRestrictedTab) {
                    roomsContainer.innerHTML = `<p class="placeholder" style="padding: 16px; text-align: center; font-size: 0.95rem;">Guests are not allowed to play in First Come First Serve and Split Points rooms. You can watch users play by pressing "Closed Rooms" and then "Spectate", however! If you want to play as a Guest, select a room under ACCUMULATIVE or SUBANAGRAMS.</p>`;
                } else if (activeTab === 'open' && rooms.length > 0) {
                    roomsContainer.innerHTML = `<p class="placeholder" style="padding: 16px; text-align: center; font-size: 0.95rem;">No open rooms currently match your rating.<br><span style="color: #38bdf8; cursor: pointer; text-decoration: underline; font-weight: 700; display: inline-block; margin-top: 8px;" onclick="window.setRoomFilterTab('closed')">View ${rooms.length} Closed / Rated Room(s)</span></p>`;
                } else {
                    const emptyMsg = (activeTab === 'open')
                        ? 'No open rooms currently available for your rating. Click <strong>+ Create Room</strong> above to start one!'
                        : (isGuestRestrictedTab
                            ? 'No active rooms currently available to spectate in this configuration. Select another room configuration or play as a Guest under ACCUMULATIVE or SUBANAGRAMS.'
                            : 'No closed or full rooms currently active in this configuration.');
                    roomsContainer.innerHTML = `<p class="placeholder" style="padding: 16px; text-align: center; font-size: 0.95rem;">${emptyMsg}</p>`;
                }
            }
        } else {
            const html = filteredRooms.map(room => {
                let playersHtml = (room.players || []).map(p => {
                    // Override rating for Guest or Unrated users
                    const uname = (p && p.username) ? String(p.username) : 'Player';
                    const isGuest = uname.startsWith('Guest_');
                    const isUnrated = Boolean(p && p.is_unrated);
                    const displayRating = isGuest ? 0 : (isUnrated ? 'Unrated' : (p && p.rating !== undefined ? p.rating : 0));
                    const ratingColor = (isUnrated || isGuest) ? '#ffffff' : (window.getRatingColor ? window.getRatingColor(displayRating) : '#fff');
                    const shineClass = isUnrated ? '' : (window.getRatingShineClass ? window.getRatingShineClass(displayRating) : '');

                    return `<span class="room-player-pill" title="${isUnrated ? 'Unrated' : `Rating: ${displayRating}`}" style="display:inline-flex; align-items:center;">
                        <span class="rating-square${shineClass ? ` ${shineClass}` : ''}" onclick="window.showMiniProfile('${uname}')" style="background-color: ${ratingColor}; width: 11px; height: 11px; border-radius: 3px; margin-right: 5px; display:inline-block; cursor: pointer;"></span>    
                        ${uname} (${displayRating})
                    </span>`;
                }).join('');

                if (!playersHtml) {
                    playersHtml = '<span style="color: rgba(255,255,255,0.5); font-size: 0.85rem; font-style: italic;">No active players currently in room — Click Join to start!</span>';
                }

                const roomMin = Number(room.min_rating) || 0;
                const roomMax = Number(room.max_rating) || 9999;
                const hasLimits = roomMin > 0 || roomMax < 9999;
                const rId = String(room.room_id || '');
                const rState = String(room.state || 'active');

                const isUserBanned = Boolean(window._userIsBanned || (window._userTimeoutInfo && (window._userTimeoutInfo.banned || window._userTimeoutInfo.is_banned)));
                const isUserTimedOut = Boolean(isUserBanned || window._userIsTimedOut || (window._userTimeoutInfo && window._userTimeoutInfo.timed_out));
                let actionButtons = '';

                if (isUserTimedOut) {
                    const btnTitle = isUserBanned ? "Account Permanently Banned: Click for details" : "Account Timed Out: Click for details";
                    actionButtons = `<button class="join-room-btn timeout-locked" style="opacity: 0.45 !important; filter: grayscale(0.85) !important; cursor: not-allowed !important; pointer-events: auto !important;" title="${btnTitle}">Locked</button>`;
                } else if (room._isUserInRoom || (rId && (rId === window.currentRoomId || rId === savedRoomId))) {
                    actionButtons = `<button class="join-room-btn return-mode" data-room="${rId}" onclick="handleJoinRoomInline(this)" style="background: #e67e22; color: #ffffff; font-weight: 700;">Return to Game</button>`;
                } else if (activeTab === 'closed' || !room._isOpen) {
                    // Closed Rooms: ONLY allow Spectate button to be visible
                    actionButtons = `<button class="join-room-btn watch-mode" data-room="${rId}" data-spectator="true" onclick="handleJoinRoomInline(this)" style="background: #34495e;">Spectate</button>`;
                } else {
                    // Open Rooms: Spectate & Join
                    actionButtons += `<button class="join-room-btn watch-mode" data-room="${rId}" data-spectator="true" onclick="handleJoinRoomInline(this)" style="background: #34495e; margin-right: 5px;">Spectate</button>`;

                    let ratingText = '';
                    if (hasLimits) {
                        ratingText = `(${roomMin}-${roomMax < 9999 ? roomMax : '∞'})`;
                    }
                    actionButtons += `<button class="join-room-btn" data-room="${rId}" data-min-rating="${roomMin}" onclick="handleJoinRoomInline(this)">
                        Join ${ratingText}
                    </button>`;
                }

                // Display limitations
                const ratingRangeText = `${roomMin} - ${roomMax < 9999 ? roomMax : '∞'}`;

                return `
                <div class="room-item ${isUserTimedOut ? 'timeout-locked' : ''}">
                    <div class="room-header-row">
                        <div class="room-status ${rState}">${rState.toUpperCase()}</div>
                        <div class="room-meta">
                            ${hasLimits ? `<span class="rating-req-badge">Req: ${ratingRangeText}</span>` : ''}
                            <span class="room-avg-rating">Avg Rating: ${room.display_average_rating || 0}</span> 
                        </div>
                    </div>
                    <div class="room-players-row">
                        ${playersHtml}
                    </div>
                    ${actionButtons}
                </div>
                `;
            }).join('');

            if (roomsContainer) {
                roomsContainer.innerHTML = html;
                if (window._userIsTimedOut && typeof window.lockAllGameRoomsUI === 'function') {
                    window.lockAllGameRoomsUI(window._userTimeoutInfo);
                }
            }
        }

        // Restore scroll positions after render
        if (scrollParent && savedListScroll > 0) {
            try { scrollParent.scrollTop = savedListScroll; } catch(e) {}
        }
        if (roomsContainer && savedContainerScroll > 0) {
            try { roomsContainer.scrollTop = savedContainerScroll; } catch(e) {}
        }

        if (typeof updateMyRatingButton === 'function') {
            updateMyRatingButton(gameType, boardDimensions, timeLimit);
        }

    } catch (error) {
        console.error('Error fetching rooms:', error);
        if (roomsContainer) {
            roomsContainer.innerHTML = '<p class="placeholder" style="padding: 16px; text-align: center; font-size: 0.95rem;">No active rooms currently open. Click <strong>+ Create Room</strong> above to start one!</p>';
        }
    }
}

function startLobbyPolling() {
    // No auto-polling for FCFS/SP room lists.
    // Active rooms update only on user actions: clicking 'Show Rooms', pressing 🔄 Refresh, or creating a room.
}

function stopLobbyPolling() {
    if (lobbyPollInterval) {
        clearInterval(lobbyPollInterval);
        lobbyPollInterval = null;
    }
}

// Stats Polling
let isFetchingLobbyStats = false;
let lastLobbyTimeoutSyncTime = 0;

function startStatsPolling() {
    stopStatsPolling();

    // Immediately do a FULL update (all buttons)
    fetchLobbyStats('all');

    // Auto-poll every 1 second — continuously updates all buttons in the lobby
    lobbyStatsInterval = setInterval(() => {
        if (isOnLobby()) {
            fetchLobbyStats('all');
        }
    }, 1000);
}
window.startStatsPolling = startStatsPolling;

// Immediately trigger full stats fetch & continuous polling
startStatsPolling();
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => {
        startStatsPolling();
    });
}

function stopStatsPolling() {
    if (lobbyStatsInterval) {
        clearInterval(lobbyStatsInterval);
        lobbyStatsInterval = null;
    }
}
window.stopStatsPolling = stopStatsPolling;

window.syncLobbyTimeoutState = async function() {
    try {
        const toResp = await fetch(`/api/user/my_timeout_status?_t=${Date.now()}`, { cache: 'no-store' });
        const toData = await toResp.json();
        const isBanned = !!(toData && (toData.banned || toData.is_banned));
        const isTimedOut = !!(isBanned || (toData && toData.timed_out));
        if (isBanned) {
            window._userIsBanned = true;
            window._userIsTimedOut = true;
            window._userTimeoutInfo = toData;
            if (typeof window.lockAllGameRoomsUI === 'function') window.lockAllGameRoomsUI(toData);
        } else if (isTimedOut) {
            if (typeof window.lockAllGameRoomsUI === 'function') window.lockAllGameRoomsUI(toData);
        } else if (window._userIsTimedOut || window._userIsBanned) {
            if (typeof window.clearTimeoutLockUI === 'function') window.clearTimeoutLockUI();
        }
        return isTimedOut;
    } catch(e) {
        return false;
    }
};

// mode: 'all' (initial/entry) | 'accumulative_only' (auto-poll) | 'fcfs_sp_only' (Refresh click)
async function fetchLobbyStats(mode = 'all') {
    if (isFetchingLobbyStats) return;
    isFetchingLobbyStats = true;
    try {
        const now = Date.now();
        if (now - lastLobbyTimeoutSyncTime > 30000 && typeof window.syncLobbyTimeoutState === 'function') {
            lastLobbyTimeoutSyncTime = now;
            window.syncLobbyTimeoutState().catch(() => {});
        }
        const response = await fetch(`/api/lobby-stats?_t=${now}`, { cache: 'no-store' });
        const data = await response.json();
        if (data && (data.banned || data.is_banned)) {
            window._userIsBanned = true;
            window._userIsTimedOut = true;
            window._userTimeoutInfo = data;
            if (typeof window.lockAllGameRoomsUI === 'function') {
                window.lockAllGameRoomsUI(data);
            }
        } else if (data && data.timed_out) {
            if (typeof window.lockAllGameRoomsUI === 'function') {
                window.lockAllGameRoomsUI(data);
            }
        } else if (data && data.timed_out === false && (window._userIsTimedOut || window._userIsBanned)) {
            if (typeof window.clearTimeoutLockUI === 'function') {
                window.clearTimeoutLockUI();
            }
        }
        if (data && data.stats) {
            updateLobbyButtons(data.stats, mode);
        }
    } catch (error) {
        console.error('Error fetching lobby stats:', error);
    } finally {
        isFetchingLobbyStats = false;
    }
}
window.fetchLobbyStats = fetchLobbyStats;

// Lobby Refresh button handler
async function handleLobbyRefresh(btn) {
    const refreshBtn = btn || document.getElementById('lobby-refresh-btn');
    if (refreshBtn) {
        refreshBtn.classList.add('refreshing');
        refreshBtn.disabled = true;
    }

    try {
        let activeConfig = window.currentLobbyConfig || currentLobbyConfig;
        if (!activeConfig) {
            const activeBtn = document.querySelector('.game-btn.active') || document.querySelector('.fcfs-btn.active, .split-btn.active');
            if (activeBtn && activeBtn.dataset) {
                activeConfig = {
                    gameType: activeBtn.dataset.game || activeBtn.dataset.gameType || 'fcfs',
                    timeLimit: parseInt(activeBtn.dataset.time || activeBtn.dataset.timeLimit || '45'),
                    boardDimensions: activeBtn.dataset.board || activeBtn.dataset.boardDimensions || '4x4'
                };
                window.currentLobbyConfig = activeConfig;
                currentLobbyConfig = activeConfig;
            }
        }

        const statsPromise = fetchLobbyStats('all');
        let roomsPromise = null;
        if (activeConfig && typeof window.fetchAndRenderRooms === 'function') {
            const { gameType, timeLimit, boardDimensions } = activeConfig;
            roomsPromise = window.fetchAndRenderRooms(gameType, timeLimit, boardDimensions, false, 0, 9999, true);
        }

        await Promise.all([statsPromise, roomsPromise].filter(Boolean));
    } catch (err) {
        console.error('Error in handleLobbyRefresh:', err);
    } finally {
        if (refreshBtn) {
            setTimeout(() => {
                refreshBtn.classList.remove('refreshing');
                refreshBtn.disabled = false;
            }, 200);
        }
    }
}
window.handleLobbyRefresh = handleLobbyRefresh;

function updateLobbyButtons(stats, mode = 'all') {
    // Stats format: "game_type|board|time": count
    // Updates all lobby buttons (FCFS, Split, Cube, Accumulative, Subanagrams) automatically
    const buttons = document.querySelectorAll('.game-btn, .acc-btn, .fcfs-btn, .split-btn');
    buttons.forEach(btn => {
        const game = (btn.dataset.game || '').toLowerCase().replace('solo_', '');
        const board = (btn.dataset.board || '').toLowerCase();
        const time = btn.dataset.time;
        if (!game || !board || !time) return;

        const key = `${game}|${board}|${time}`;
        const count = (stats && stats[key] !== undefined) ? stats[key] : 0;

        const rawText = btn.textContent || '';
        let baseText = rawText.replace(/\s*\[\d+\]\s*$/, '').trim();
        if (!baseText) {
            baseText = (game === 'accumulative' || game === 'subanagrams') ? 'Start' : 'Show Rooms';
        }
        const targetText = `${baseText}\n[${count}]`;
        if (rawText.trim() !== targetText.trim()) {
            btn.textContent = targetText;
        }

        if (window._userIsTimedOut || window._userIsBanned) {
            btn.classList.add('timeout-locked');
            btn.removeAttribute('disabled');
            btn.style.pointerEvents = 'auto';
            btn.style.cursor = 'not-allowed';
        }
    });
}

function formatTime(seconds) {
    const s = parseInt(seconds);
    if (s < 60) return `${s}s`;
    if (s < 3600) return `${Math.floor(s / 60)}m`;
    if (s < 86400) return `${Math.floor(s / 3600)}h`;
    return `${Math.floor(s / 86400)}d`;
}

function isOnLobby() {
    const activePage = window.currentPageId || (document.querySelector('.page.active')?.id);
    if (activePage && activePage !== 'page-lobby' && activePage !== 'lobby') {
        return false;
    }
    const el = document.getElementById('page-lobby');
    if (!el) return false;
    return el.classList.contains('active') && el.style.display !== 'none';
}
window.isOnLobby = isOnLobby;

function leaveLobbyPresence() {
    if (typeof stopLobbyChatPolling === 'function') {
        stopLobbyChatPolling();
    }
    let sent = false;
    try {
        if (navigator.sendBeacon) {
            sent = navigator.sendBeacon('/api/lobby/leave');
        }
    } catch (e) {
        sent = false;
    }
    if (!sent) {
        try {
            fetch('/api/lobby/leave', { method: 'POST', keepalive: true }).catch(() => {});
        } catch (e) {
            fetch('/api/lobby/leave', { method: 'POST' }).catch(() => {});
        }
    }
}
window.leaveLobbyPresence = leaveLobbyPresence;

function getUserConfigRating(gameType, board, time) {
    const cleanType = String(gameType || '').replace('solo_', '');
    const cleanBoard = String(board || '4x4');
    const cleanTime = parseInt(time) || 45;
    const configKey = `${cleanType}|${cleanBoard}|${cleanTime}`;
    const ratings = window.currentUserConfigRatings || {};
    const val = ratings[configKey];
    if (val !== undefined && val !== null) {
        if (typeof val === 'object' && val.rating !== undefined && val.rating !== null) {
            return Number(val.rating) || 1200;
        }
        if (typeof val === 'number' && val > 0) {
            return val;
        }
    }
    return 1200;
}
window.getUserConfigRating = getUserConfigRating;

function renderRoomsPlaceholderView() {
    const roomsList = document.getElementById('rooms-list');
    if (!roomsList) return;
    roomsList.innerHTML = `
        <div id="rooms-placeholder-view">
            <p class="placeholder">No "Show Rooms" selected</p>
            <div class="placeholder-icon-wrap">
                <img src="/static/images/morpheme_transparent.png" class="placeholder-icon" alt="Morpheme Logo" style="pointer-events:none;">
            </div>
        </div>
    `;
}
window.renderRoomsPlaceholderView = renderRoomsPlaceholderView;

function resetLobbyButtons() {
    const gameButtons = document.querySelectorAll('.game-btn, .acc-btn, .fcfs-btn, .split-btn');
    gameButtons.forEach(btn => {
        btn.disabled = false;
        btn.style.opacity = '1';
        btn.style.pointerEvents = 'auto';
    });
    const isCurrentUserGuest = !window.currentUser || window.currentUser.startsWith('Guest_') || Boolean(window.currentUserIsGuest);
    const joinButtons = document.querySelectorAll('.join-room-btn');
    joinButtons.forEach(btn => {
        btn.disabled = false;
        btn.style.opacity = '1';
        btn.style.pointerEvents = 'auto';
    });
    const createPanels = document.querySelectorAll('.create-room-panel');
    createPanels.forEach(panel => {
        if (isCurrentUserGuest) {
            panel.style.filter = 'grayscale(1)';
            panel.style.opacity = '0.7';
        } else {
            panel.style.filter = '';
            panel.style.opacity = '';
        }
        const textDiv = panel.querySelector('div');
        if (textDiv) {
            textDiv.textContent = isCurrentUserGuest ? 'Register to Create Custom Rooms' : 'Set Rating Limits (Optional)';
        }
        panel.querySelectorAll('.rating-input').forEach(inp => {
            inp.disabled = isCurrentUserGuest;
        });
        const createBtn = panel.querySelector('.confirm-create-room-btn');
        if (createBtn) {
            createBtn.disabled = isCurrentUserGuest;
            createBtn.style.cursor = isCurrentUserGuest ? 'not-allowed' : 'pointer';
            createBtn.textContent = isCurrentUserGuest ? 'Registered Only' : '+ Create Room';
        }
    });
    const myRatingBtn = document.getElementById('my-rating-btn');
    if (myRatingBtn) {
        myRatingBtn.style.display = 'flex';
        myRatingBtn.disabled = isCurrentUserGuest;
        if (isCurrentUserGuest) {
            myRatingBtn.innerHTML = '<span class="my-rating-label">My Rating</span>';
            myRatingBtn.removeAttribute('data-rating');
            myRatingBtn.title = 'Register an account to use My Rating';
        } else {
            myRatingBtn.title = '';
            if (window.currentLobbyConfig) {
                const rating = getUserConfigRating(
                    window.currentLobbyConfig.gameType,
                    window.currentLobbyConfig.boardDimensions,
                    window.currentLobbyConfig.timeLimit
                );
                myRatingBtn.innerHTML = `<span class="my-rating-label">My Rating</span> <span class="my-rating-val">(${rating})</span>`;
                myRatingBtn.dataset.rating = rating;
            } else {
                myRatingBtn.innerHTML = '<span class="my-rating-label">My Rating</span>';
                myRatingBtn.removeAttribute('data-rating');
            }
        }
    }
}
window.resetLobbyButtons = resetLobbyButtons;
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => {
        resetLobbyButtons();
    });
} else {
    resetLobbyButtons();
}

async function updateMyRatingButton(gameType, board, time) {
    const btn = document.getElementById('my-rating-btn');
    if (!btn) return;
    const isGuest = !window.currentUser || String(window.currentUser).startsWith('Guest_') || Boolean(window.currentUserIsGuest);
    btn.style.display = 'flex';
    btn.disabled = isGuest;

    if (isGuest || !window.currentLobbyConfig) {
        btn.innerHTML = '<span class="my-rating-label">My Rating</span>';
        btn.removeAttribute('data-rating');
        btn.title = isGuest ? 'Register an account to use My Rating' : '';
        return;
    }

    btn.title = '';
    const initialRating = getUserConfigRating(gameType, board, time);
    btn.innerHTML = `<span class="my-rating-label">My Rating</span> <span class="my-rating-val">(${initialRating})</span>`;
    btn.dataset.rating = initialRating;

    if (window.currentUser && !window.currentUserIsGuest) {
        if (!window.currentUserConfigRatings || Object.keys(window.currentUserConfigRatings).length === 0) {
            if (typeof window.loadCurrentUserConfigRatings === 'function') {
                try {
                    await window.loadCurrentUserConfigRatings();
                    if (window.currentLobbyConfig) {
                        const updatedRating = getUserConfigRating(gameType, board, time);
                        btn.innerHTML = `<span class="my-rating-label">My Rating</span> <span class="my-rating-val">(${updatedRating})</span>`;
                        btn.dataset.rating = updatedRating;
                    }
                } catch (e) {
                    console.error('[Lobby] Error loading config ratings:', e);
                }
            }
        }
    }
}
window.updateMyRatingButton = updateMyRatingButton;
window.fetchAndRenderRooms = fetchAndRenderRooms;

// ============================================================
// LOBBY PLAYERS & CHAT DRAWER CONTROLLER
// ============================================================
let lobbyChatPollInterval = null;
let isLobbyChatDrawerOpen = false;
let isSendingLobbyChat = false;
let lastLobbyChatMessagesCount = 0;

function formatLobbyMessageTime(isoOrSeconds) {
    if (!isoOrSeconds && isoOrSeconds !== 0) return '';
    try {
        if (typeof window.formatAppDate === 'function') {
            return window.formatAppDate(isoOrSeconds, true);
        }
        let date;
        if (typeof isoOrSeconds === 'number') {
            date = new Date(isoOrSeconds < 1e11 ? isoOrSeconds * 1000 : isoOrSeconds);
        } else if (typeof isoOrSeconds === 'string') {
            const iso = (isoOrSeconds.includes('Z') || isoOrSeconds.includes('+')) ? isoOrSeconds.replace(' ', 'T') : isoOrSeconds.replace(' ', 'T') + 'Z';
            date = new Date(iso);
            if (isNaN(date.getTime())) {
                date = new Date(isoOrSeconds);
            }
        } else {
            date = new Date(isoOrSeconds);
        }
        if (isNaN(date.getTime())) return String(isoOrSeconds);
        
        const day = String(date.getDate()).padStart(2, '0');
        const month = String(date.getMonth() + 1).padStart(2, '0');
        const year = date.getFullYear();
        let hours = date.getHours();
        const minutes = String(date.getMinutes()).padStart(2, '0');
        const ampm = hours >= 12 ? 'PM' : 'AM';
        hours = hours % 12 || 12;
        return `${day}/${month}/${year} ${hours}:${minutes} ${ampm}`;
    } catch (e) {
        return '';
    }
}

function refreshLobbyChatDates() {
    const timeEls = document.querySelectorAll('#lobby-chat-history .lobby-chat-time');
    timeEls.forEach(el => {
        const ts = el.getAttribute('data-timestamp');
        if (ts) {
            el.textContent = formatLobbyMessageTime(ts);
        }
    });
}
window.refreshLobbyChatDates = refreshLobbyChatDates;

function closeLobbyChatDrawer() {
    isLobbyChatDrawerOpen = false;
    const drawer = document.getElementById('lobby-chat-drawer');
    if (drawer) {
        drawer.classList.remove('open');
        drawer.classList.remove('keyboard-open');
        drawer.style.bottom = '';
    }
    const input = document.getElementById('lobby-chat-input');
    if (input && document.activeElement === input) {
        input.blur();
    }
}
window.closeLobbyChatDrawer = closeLobbyChatDrawer;

function openLobbyChatDrawer() {
    isLobbyChatDrawerOpen = true;
    const drawer = document.getElementById('lobby-chat-drawer');
    if (drawer) {
        drawer.classList.add('open');
        fetchLobbyState();
        setTimeout(() => {
            const chatHistory = document.getElementById('lobby-chat-history');
            if (chatHistory) chatHistory.scrollTop = chatHistory.scrollHeight;
            const input = document.getElementById('lobby-chat-input');
            if (input && window.innerWidth > 900) input.focus();
        }, 100);
    }
}
window.openLobbyChatDrawer = openLobbyChatDrawer;

function toggleLobbyChatDrawer() {
    if (isLobbyChatDrawerOpen) {
        closeLobbyChatDrawer();
    } else {
        openLobbyChatDrawer();
    }
}
window.toggleLobbyChatDrawer = toggleLobbyChatDrawer;

let lastLobbyFetchSuccessTime = 0;
let isFetchingLobbyState = false;
let isDeviceSuspended = false;
let userInteractionConfirmedSinceWake = true;
let lastHeartbeatTime = Date.now();

function canParticipateInLobbyPresence() {
    if (!isOnLobby()) return false;
    if (isDeviceSuspended) return false;
    if (document.hidden || document.visibilityState !== 'visible') return false;
    if (typeof document.hasFocus === 'function' && !document.hasFocus()) return false;
    if (!userInteractionConfirmedSinceWake) return false;
    return true;
}
window.canParticipateInLobbyPresence = canParticipateInLobbyPresence;

async function fetchLobbyState() {
    if (!canParticipateInLobbyPresence()) return;
    if (isFetchingLobbyState) return;
    isFetchingLobbyState = true;
    try {
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 6000);
        const resp = await fetch('/api/lobby/chat', { cache: 'no-store', signal: controller.signal });
        clearTimeout(timeoutId);
        if (!resp.ok) return;
        const data = await resp.json();
        lastLobbyFetchSuccessTime = Date.now();
        renderLobbyState(data);
    } catch (e) {
        if (e && e.name !== 'AbortError') {
            console.error('[Lobby] Error fetching lobby state:', e);
        }
    } finally {
        isFetchingLobbyState = false;
    }
}
window.fetchLobbyState = fetchLobbyState;

function renderLobbyState(data) {
    if (!data) return;
    
    const count = (data.count !== undefined) ? data.count : (data.players ? data.players.length : 0);
    const players = data.players || [];
    const messages = data.messages || [];
    
    // 1. Update count badges
    const onlineCountEl = document.getElementById('lobby-online-count');
    if (onlineCountEl) onlineCountEl.textContent = count;
    
    const headerCountEl = document.getElementById('lobby-players-count-header');
    if (headerCountEl) headerCountEl.textContent = count;
    
    // 2. Render Players List
    const playersListEl = document.getElementById('lobby-players-list');
    if (playersListEl) {
        if (players.length === 0) {
            playersListEl.innerHTML = '<div class="lobby-empty-players">No players currently in lobby</div>';
        } else {
            let html = '';
            players.forEach(p => {
                const uname = p.username || 'Player';
                const isGuest = String(uname).startsWith('Guest_') || Boolean(p.is_guest);
                const flagHtml = (window.getFlagHtml && p.country_flag) ? window.getFlagHtml(p.country_flag) : (p.country_flag || '');
                const ratingVal = (!isGuest && p.rating !== undefined && p.rating !== null && p.rating > 0) ? Math.round(p.rating) : 0;
                const ratingColor = (isGuest || ratingVal <= 0) ? '#ffffff' : ((window.getRatingColor) ? window.getRatingColor(ratingVal) : '#ffffff');
                const shineClass = (!isGuest && ratingVal > 0 && window.getRatingShineClass) ? window.getRatingShineClass(ratingVal) : '';
                
                html += `
                    <div class="lobby-player-row" onclick="if (window.showMiniProfile) window.showMiniProfile('${uname}'); if (window.getSelection) window.getSelection().removeAllRanges(); event.preventDefault(); event.stopPropagation();" onmousedown="event.preventDefault();" ontouchend="if (window.getSelection) window.getSelection().removeAllRanges();" title="View ${uname}'s Profile">
                        ${flagHtml ? `<span class="lobby-player-flag">${flagHtml}</span>` : ''}
                        <span class="rating-square lobby-player-rating-square${shineClass ? ` ${shineClass}` : ''}" style="background-color: ${ratingColor};"></span>
                        <span class="lobby-player-name">${uname}</span>
                    </div>
                `;
            });
            playersListEl.innerHTML = html;
        }
    }
    
    // 3. Render Chat Messages (100 messages buffer)
    const chatHistoryEl = document.getElementById('lobby-chat-history');
    if (chatHistoryEl) {
        const isNearBottom = (chatHistoryEl.scrollHeight - chatHistoryEl.scrollTop <= chatHistoryEl.clientHeight + 60);
        const isFirstLoad = (lastLobbyChatMessagesCount === 0);
        
        let msgHtml = '';
        messages.forEach(m => {
            const author = m.username || 'Guest';
            const msgTs = m.timestamp || m.time;
            const timeStr = formatLobbyMessageTime(msgTs);
            const text = (m.message || '').replace(/</g, '&lt;').replace(/>/g, '&gt;');
            const flagHtml = (window.getFlagHtml && m.country_flag) ? window.getFlagHtml(m.country_flag) : (m.country_flag || '');
            const isGuestAuthor = String(author).startsWith('Guest_') || Boolean(m.is_guest);
            const ratingSquareHtml = window.renderRatingSquareHtml ? window.renderRatingSquareHtml(isGuestAuthor ? 0 : m.rating, 'lobby-chat-rating-square', isGuestAuthor) : '';
            
            msgHtml += `
                <div class="lobby-chat-msg">
                    <div class="lobby-chat-msg-header">
                        <span class="lobby-chat-author" onclick="if (window.showMiniProfile) window.showMiniProfile('${author}'); if (window.getSelection) window.getSelection().removeAllRanges(); event.preventDefault(); event.stopPropagation();" onmousedown="event.preventDefault();" ontouchend="if (window.getSelection) window.getSelection().removeAllRanges();">${flagHtml}${flagHtml ? ' ' : ''}${ratingSquareHtml}${author}</span>
                        <span class="lobby-chat-time" data-timestamp="${msgTs}">${timeStr}</span>
                    </div>
                    <div class="lobby-chat-text">${text}</div>
                </div>
            `;
        });
        chatHistoryEl.innerHTML = msgHtml;
        lastLobbyChatMessagesCount = messages.length;
        
        if (isNearBottom || isFirstLoad || messages.length !== lastLobbyChatMessagesCount) {
            chatHistoryEl.scrollTop = chatHistoryEl.scrollHeight;
        }
    }
}

function updateLobbyChatCounter() {
    const input = document.getElementById('lobby-chat-input');
    const counter = document.getElementById('lobby-chat-counter');
    if (!input || !counter) return;
    const len = (input.value || '').length;
    const remaining = Math.max(0, 1000 - len);
    counter.textContent = remaining;
    counter.style.color = (remaining === 0) ? '#f43f5e' : (remaining <= 100 ? '#fbbf24' : '');
}
window.updateLobbyChatCounter = updateLobbyChatCounter;

async function handleLobbyChatSubmit(e) {
    if (e && e.preventDefault) e.preventDefault();
    if (isSendingLobbyChat) return;
    
    const input = document.getElementById('lobby-chat-input');
    const sendBtn = document.getElementById('lobby-chat-send-btn');
    if (!input) return;
    
    let text = input.value.trim();
    if (!text) return;
    if (text.length > 1000) {
        text = text.slice(0, 1000);
    }
    
    // Clear input immediately and set single-send lock
    isSendingLobbyChat = true;
    input.value = '';
    updateLobbyChatCounter();
    if (sendBtn) sendBtn.disabled = true;

    // Optimistically append the message immediately so there is zero delay in UI
    const chatHistory = document.getElementById('lobby-chat-history');
    if (chatHistory) {
        const myName = (window.currentUser && window.currentUser.username) || (typeof window.currentUser === 'string' ? window.currentUser : 'You');
        const nowSec = Date.now() / 1000;
        const nowStr = formatLobbyMessageTime(nowSec);
        const safeText = text.replace(/</g, '&lt;').replace(/>/g, '&gt;');
        const optMsg = document.createElement('div');
        optMsg.className = 'lobby-chat-msg';
        optMsg.innerHTML = `
            <div class="lobby-chat-msg-header">
                <span class="lobby-chat-author">${myName}</span>
                <span class="lobby-chat-time" data-timestamp="${nowSec}">${nowStr}</span>
            </div>
            <div class="lobby-chat-text">${safeText}</div>
        `;
        chatHistory.appendChild(optMsg);
        chatHistory.scrollTop = chatHistory.scrollHeight;
    }
    
    try {
        const resp = await fetch('/api/lobby/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: text })
        });
        
        const data = await resp.json();
        if (resp.ok && (data.success || data.messages)) {
            renderLobbyState(data);
            if (chatHistory) chatHistory.scrollTop = chatHistory.scrollHeight;
        } else {
            if (data.timed_out) {
                if (typeof window.handleImmediateTimeout === 'function') {
                    window.handleImmediateTimeout(data);
                } else if (typeof window.showTimeoutBanModal === 'function') {
                    window.showTimeoutBanModal(data);
                } else {
                    alert(data.error || 'You are timed out.');
                }
            } else if (data.error) {
                if (typeof window.showLobbyToast === 'function') {
                    window.showLobbyToast(data.error, 'error');
                }
            }
        }
    } catch (err) {
        console.error('[Lobby] Error sending chat message:', err);
    } finally {
        isSendingLobbyChat = false;
        if (sendBtn) sendBtn.disabled = false;
    }
}
window.handleLobbyChatSubmit = handleLobbyChatSubmit;

function setupLobbyMobileKeyboardSupport() {
    const input = document.getElementById('lobby-chat-input');
    const sendBtn = document.getElementById('lobby-chat-send-btn');
    const drawer = document.getElementById('lobby-chat-drawer');
    const form = document.getElementById('lobby-chat-form');

    if (!input) return;

    if (form) {
        form.onsubmit = (e) => {
            e.preventDefault();
            handleLobbyChatSubmit(e);
        };
    }

    if (sendBtn) {
        sendBtn.addEventListener('mousedown', (e) => {
            e.preventDefault();
        });
        sendBtn.addEventListener('pointerdown', (e) => {
            e.preventDefault();
            handleLobbyChatSubmit(e);
        });
    }

    input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
            e.preventDefault();
            handleLobbyChatSubmit(e);
        }
    });

    input.addEventListener('input', updateLobbyChatCounter);
    input.addEventListener('paste', () => setTimeout(updateLobbyChatCounter, 10));

    let lobbyKeyboardWasShown = false;
    let lobbyBaselineH = 0;
    const curViewportH = () => (typeof window.getEffectiveViewportHeight === 'function' ? window.getEffectiveViewportHeight() : (window.visualViewport ? window.visualViewport.height : window.innerHeight));
    // Remember the full (keyboard-closed) viewport height whenever the input is not focused.
    const recordBaseline = () => {
        if (document.activeElement !== input) lobbyBaselineH = Math.max(curViewportH(), window.innerHeight);
    };
    recordBaseline();
    window.addEventListener('resize', recordBaseline);

    function updateLobbyKeyboardPosition() {
        if (!drawer || !drawer.classList.contains('open')) return;
        const isInputFocused = document.activeElement === input;
        const vv = window.visualViewport;
        // Works whether the browser resizes only the visual viewport (iOS) or the layout viewport too (Android).
        const shrink = lobbyBaselineH ? Math.max(0, lobbyBaselineH - curViewportH()) : 0;
        const vvKbHeight = vv ? Math.max(0, window.innerHeight - vv.height - (vv.offsetTop || 0)) : 0;
        const kbHeight = Math.max(vvKbHeight, window._nativeKeyboardInset || 0);

        if (isInputFocused && shrink > 100) {
            lobbyKeyboardWasShown = true;
            drawer.classList.add('keyboard-open');
            drawer.style.bottom = kbHeight > 50 ? kbHeight + 'px' : '';
            setTimeout(() => {
                input.scrollIntoView({ block: 'nearest', inline: 'nearest' });
                const chatHistory = document.getElementById('lobby-chat-history');
                if (chatHistory) chatHistory.scrollTop = chatHistory.scrollHeight;
            }, 40);
        } else if (!isInputFocused || (lobbyKeyboardWasShown && shrink <= 100)) {
            // Keyboard dismissed (e.g. OS hide-keyboard arrow, which does not blur the input):
            // restore the Players in Lobby half and release focus.
            lobbyKeyboardWasShown = false;
            drawer.classList.remove('keyboard-open');
            drawer.style.bottom = '';
            if (isInputFocused) input.blur();
        }
    }

    input.addEventListener('focus', () => {
        drawer.classList.add('keyboard-open');
        updateLobbyKeyboardPosition();
        setTimeout(updateLobbyKeyboardPosition, 50);
        setTimeout(updateLobbyKeyboardPosition, 150);
        setTimeout(updateLobbyKeyboardPosition, 300);
        const scrollBottom = () => {
            const chatHistory = document.getElementById('lobby-chat-history');
            if (chatHistory) chatHistory.scrollTop = chatHistory.scrollHeight;
        };
        setTimeout(scrollBottom, 50);
        setTimeout(scrollBottom, 150);
        setTimeout(scrollBottom, 300);
    });

    input.addEventListener('blur', () => {
        lobbyKeyboardWasShown = false;
        drawer.classList.remove('keyboard-open');
        drawer.style.bottom = '';
    });

    window.addEventListener('resize', updateLobbyKeyboardPosition);
    if (window.visualViewport) {
        window.visualViewport.addEventListener('resize', updateLobbyKeyboardPosition);
        window.visualViewport.addEventListener('scroll', updateLobbyKeyboardPosition);
    }
    window.addEventListener('nativekeyboardchange', updateLobbyKeyboardPosition);
}
window.setupLobbyMobileKeyboardSupport = setupLobbyMobileKeyboardSupport;

// Initialize mobile keyboard listeners on load
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', setupLobbyMobileKeyboardSupport);
} else {
    setupLobbyMobileKeyboardSupport();
}

function startLobbyChatPolling() {
    stopLobbyChatPolling();
    if (!canParticipateInLobbyPresence()) return;
    fetchLobbyState();
    lobbyChatPollInterval = setInterval(() => {
        if (canParticipateInLobbyPresence()) {
            fetchLobbyState();
        }
    }, 2000);
}
window.startLobbyChatPolling = startLobbyChatPolling;

function stopLobbyChatPolling() {
    if (lobbyChatPollInterval) {
        clearInterval(lobbyChatPollInterval);
        lobbyChatPollInterval = null;
    }
}
window.stopLobbyChatPolling = stopLobbyChatPolling;

// Start Lobby Chat & Presence Polling only if eligible
if (canParticipateInLobbyPresence()) {
    startLobbyChatPolling();
}

function resumeLobbyPresenceAndPolling() {
    if (!canParticipateInLobbyPresence()) return;
    if (typeof window.fetchLobbyStats === 'function') {
        try { window.fetchLobbyStats('all'); } catch(e) {}
    }
    if (typeof startStatsPolling === 'function') {
        startStatsPolling();
    }
    startLobbyChatPolling();
    fetchLobbyState();
}
window.resumeLobbyPresenceAndPolling = resumeLobbyPresenceAndPolling;

function handleUserReturnToLobby() {
    if (!isOnLobby()) return;
    isDeviceSuspended = false;
    userInteractionConfirmedSinceWake = true;
    lastHeartbeatTime = Date.now();
    if (canParticipateInLobbyPresence()) {
        resumeLobbyPresenceAndPolling();
    }
}
window.handleUserReturnToLobby = handleUserReturnToLobby;

// Sleep Gap Heartbeat Monitor:
// Detects operating system sleep / suspend (e.g. closed laptop lid, locked/off phone screen).
// While the device is asleep or suspended, presence is cleared and polling halted.
setInterval(() => {
    const now = Date.now();
    const elapsed = now - lastHeartbeatTime;
    lastHeartbeatTime = now;
    if (elapsed > 3000) {
        // System was asleep or background-suspended: mark suspended immediately
        isDeviceSuspended = true;
        userInteractionConfirmedSinceWake = false;
        stopLobbyChatPolling();
        leaveLobbyPresence();
    }
}, 1000);

// Lifecycle & Visibility listeners:
// When tab/window is hidden, blurred, or minimized (e.g. phone screen turned off or laptop shut),
// immediately exit lobby presence and stop polling so the user never lingers or ghost-reappears.
function handleLobbyVisibilityChange() {
    if (document.hidden || document.visibilityState === 'hidden') {
        isDeviceSuspended = true;
        userInteractionConfirmedSinceWake = false;
        stopLobbyChatPolling();
        leaveLobbyPresence();
    } else {
        isDeviceSuspended = false;
        userInteractionConfirmedSinceWake = true;
        lastHeartbeatTime = Date.now();
        if (isOnLobby()) {
            handleUserReturnToLobby();
            fetchLobbyStats('all');
        }
    }
}

// W3C standard specifies visibilitychange on document; register on document AND window for full cross-browser safety
document.addEventListener('visibilitychange', handleLobbyVisibilityChange);
window.addEventListener('visibilitychange', handleLobbyVisibilityChange);

// Page Lifecycle events
window.addEventListener('pageshow', () => {
    if (!document.hidden && document.visibilityState === 'visible') {
        isDeviceSuspended = false;
        userInteractionConfirmedSinceWake = true;
        lastHeartbeatTime = Date.now();
        if (isOnLobby()) {
            handleUserReturnToLobby();
            fetchLobbyStats('all');
        }
    }
});

document.addEventListener('resume', () => {
    if (!document.hidden && document.visibilityState === 'visible') {
        isDeviceSuspended = false;
        userInteractionConfirmedSinceWake = true;
        lastHeartbeatTime = Date.now();
        if (isOnLobby()) {
            handleUserReturnToLobby();
            fetchLobbyStats('all');
        }
    }
});

window.addEventListener('focus', () => {
    if (isOnLobby() && !document.hidden && document.visibilityState === 'visible') {
        isDeviceSuspended = false;
        userInteractionConfirmedSinceWake = true;
        handleUserReturnToLobby();
        fetchLobbyStats('all');
    }
});

window.addEventListener('blur', () => {
    // If user is focused on an in-app input/textarea, do not treat as window departure
    if (document.activeElement && (document.activeElement.tagName === 'INPUT' || document.activeElement.tagName === 'TEXTAREA')) {
        return;
    }
    if (isOnLobby()) {
        isDeviceSuspended = true;
        userInteractionConfirmedSinceWake = false;
        stopLobbyChatPolling();
        leaveLobbyPresence();
    }
});

// Pause polling and drop presence if browser freezes tab
window.addEventListener('freeze', () => {
    isDeviceSuspended = true;
    userInteractionConfirmedSinceWake = false;
    stopLobbyChatPolling();
    leaveLobbyPresence();
});

// Leave presence on pagehide and unload
window.addEventListener('pagehide', () => {
    isDeviceSuspended = true;
    userInteractionConfirmedSinceWake = false;
    leaveLobbyPresence();
});

window.addEventListener('beforeunload', () => {
    leaveLobbyPresence();
});

// Physical user interaction handlers:
// The user is confirmed active and can return to the lobby ONLY when they physically touch, click,
// or interact with the app upon opening their laptop or mobile device.
['pointerdown', 'touchstart', 'mousedown', 'keydown', 'click', 'mousemove'].forEach(evtName => {
    window.addEventListener(evtName, () => {
        if (isOnLobby() && (isDeviceSuspended || !userInteractionConfirmedSinceWake || !lobbyChatPollInterval || (Date.now() - lastLobbyFetchSuccessTime > 3500))) {
            handleUserReturnToLobby();
        }
    }, { passive: true });
});

// Background Watchdog: only revive if fully qualified to participate in lobby presence
setInterval(() => {
    if (canParticipateInLobbyPresence() && (!lobbyChatPollInterval || (Date.now() - lastLobbyFetchSuccessTime > 5000))) {
        resumeLobbyPresenceAndPolling();
    }
}, 3000);

// ==========================================
// --- New User Lobby Guide Modal Logic ---
// ==========================================

function initLobbyGuideState() {
    try {
        let isDismissed = localStorage.getItem('morpheme_lobby_guide_dismissed') === 'true';
        if (!isDismissed && window.userSettings && (window.userSettings.lobby_guide_dismissed === 'true' || window.userSettings.lobby_guide_dismissed === true)) {
            isDismissed = true;
            localStorage.setItem('morpheme_lobby_guide_dismissed', 'true');
        }
        const guideBtn = document.getElementById('lobby-new-user-guide-btn');
        const journeyBanner = document.getElementById('lobby-journey-banner');
        if (guideBtn && journeyBanner) {
            if (isDismissed) {
                guideBtn.style.display = 'none';
                journeyBanner.style.display = 'flex';
            } else {
                guideBtn.style.display = 'flex';
                journeyBanner.style.display = 'none';
            }
        }
        const guideToggle = document.getElementById('setting-lobby-guide-toggle');
        if (guideToggle) {
            guideToggle.checked = !isDismissed;
        }
    } catch (e) {
        console.error('Error reading lobby guide state:', e);
    }
}
window.initLobbyGuideState = initLobbyGuideState;

function initLobbyGuideScrollbar() {
    const scrollArea = document.getElementById('lobby-guide-modal-content');
    const track = document.getElementById('lobby-guide-scrollbar-track');
    const thumb = document.getElementById('lobby-guide-scrollbar-thumb');
    if (!scrollArea || !track || !thumb) return;

    let isDragging = false;
    let startY = 0;
    let startThumbTop = 0;
    let _rafId = null;

    function updateThumb() {
        if (isDragging && window.event && window.event.buttons === 0) {
            isDragging = false;
            thumb.classList.remove('dragging');
            document.body.style.userSelect = '';
        }
        if (isDragging) return;

        const scrollHeight = scrollArea.scrollHeight;
        const clientHeight = scrollArea.clientHeight || scrollArea.offsetHeight;
        const scrollTop = scrollArea.scrollTop;

        const trackHeight = track.clientHeight || clientHeight;
        if (!trackHeight || trackHeight <= 0) return;

        const maxScrollTop = scrollHeight - clientHeight;
        if (maxScrollTop <= 0) {
            track.style.display = 'none';
            thumb.style.display = 'none';
            return;
        }

        track.style.display = 'block';
        thumb.style.display = 'block';

        const ratio = clientHeight / scrollHeight;
        const thumbHeight = Math.max(36, Math.min(trackHeight, trackHeight * ratio));
        thumb.style.setProperty('height', `${thumbHeight}px`, 'important');

        const maxThumbTop = Math.max(0, trackHeight - thumbHeight);
        const thumbTop = maxScrollTop > 0 ? (scrollTop / maxScrollTop) * maxThumbTop : 0;
        thumb.style.setProperty('top', `${thumbTop}px`, 'important');
    }

    function scheduleUpdate() {
        if (_rafId) return;
        _rafId = requestAnimationFrame(() => {
            _rafId = null;
            updateThumb();
        });
    }

    window._updateLobbyGuideThumb = scheduleUpdate;

    if (scrollArea._guideScrollbarInit) {
        scheduleUpdate();
        return;
    }
    scrollArea._guideScrollbarInit = true;

    scrollArea.addEventListener('scroll', scheduleUpdate, { passive: true });
    window.addEventListener('resize', scheduleUpdate, { passive: true });

    if (window.ResizeObserver) {
        try {
            const ro = new ResizeObserver(scheduleUpdate);
            ro.observe(scrollArea);
            ro.observe(track);
        } catch (_) {}
    }

    if (window.MutationObserver) {
        try {
            const mo = new MutationObserver(scheduleUpdate);
            mo.observe(scrollArea, { childList: true, subtree: true, attributes: true });
        } catch (_) {}
    }

    function getClientY(e) {
        if (e.touches && e.touches.length > 0) return e.touches[0].clientY;
        if (e.changedTouches && e.changedTouches.length > 0) return e.changedTouches[0].clientY;
        return e.clientY !== undefined ? e.clientY : 0;
    }

    function onPointerDown(e) {
        isDragging = true;
        thumb.classList.add('dragging');
        document.body.style.userSelect = 'none';
        startY = getClientY(e);
        startThumbTop = parseFloat(thumb.style.top) || thumb.offsetTop || 0;
        if (e.pointerId !== undefined && typeof thumb.setPointerCapture === 'function') {
            try { thumb.setPointerCapture(e.pointerId); } catch (_) {}
        }
        document.addEventListener('mousemove', onPointerMove, { passive: false });
        document.addEventListener('mouseup', onPointerUp);
        document.addEventListener('touchmove', onPointerMove, { passive: false });
        document.addEventListener('touchend', onPointerUp);
        document.addEventListener('touchcancel', onPointerUp);
        document.addEventListener('pointermove', onPointerMove, { passive: false });
        document.addEventListener('pointerup', onPointerUp);
        document.addEventListener('pointercancel', onPointerUp);
        if (e.cancelable !== false && typeof e.preventDefault === 'function') {
            e.preventDefault();
        }
        e.stopPropagation();
    }

    function onPointerMove(e) {
        if (!isDragging) return;
        const clientY = getClientY(e);
        const deltaY = clientY - startY;
        const trackHeight = track.clientHeight || scrollArea.clientHeight;
        const thumbHeight = thumb.offsetHeight || parseFloat(thumb.style.height) || 36;
        const maxThumbTop = Math.max(0, trackHeight - thumbHeight);
        const newThumbTop = Math.max(0, Math.min(maxThumbTop, startThumbTop + deltaY));
        thumb.style.setProperty('top', `${newThumbTop}px`, 'important');

        const maxScrollTop = scrollArea.scrollHeight - scrollArea.clientHeight;
        if (maxThumbTop > 0) {
            scrollArea.scrollTop = (newThumbTop / maxThumbTop) * maxScrollTop;
        }
        if (e.cancelable !== false && typeof e.preventDefault === 'function') {
            e.preventDefault();
        }
        e.stopPropagation();
    }

    function onPointerUp(e) {
        if (!isDragging) return;
        isDragging = false;
        thumb.classList.remove('dragging');
        document.body.style.userSelect = '';
        if (e && e.pointerId !== undefined && typeof thumb.releasePointerCapture === 'function') {
            try { thumb.releasePointerCapture(e.pointerId); } catch (_) {}
        }
        document.removeEventListener('mousemove', onPointerMove);
        document.removeEventListener('mouseup', onPointerUp);
        document.removeEventListener('touchmove', onPointerMove);
        document.removeEventListener('touchend', onPointerUp);
        document.removeEventListener('touchcancel', onPointerUp);
        document.removeEventListener('pointermove', onPointerMove);
        document.removeEventListener('pointerup', onPointerUp);
        document.removeEventListener('pointercancel', onPointerUp);
        scheduleUpdate();
    }

    thumb.addEventListener('pointerdown', onPointerDown, { passive: false });
    thumb.addEventListener('mousedown', onPointerDown);
    thumb.addEventListener('touchstart', onPointerDown, { passive: false });

    track.addEventListener('pointerdown', (e) => {
        if (e.target === thumb) return;
        const rect = track.getBoundingClientRect();
        const clientY = getClientY(e);
        const clickY = clientY - rect.top;
        const trackHeight = track.clientHeight || scrollArea.clientHeight;
        const thumbHeight = thumb.offsetHeight || parseFloat(thumb.style.height) || 36;
        const maxThumbTop = Math.max(0, trackHeight - thumbHeight);
        const targetThumbTop = Math.max(0, Math.min(maxThumbTop, clickY - thumbHeight / 2));
        const maxScrollTop = scrollArea.scrollHeight - scrollArea.clientHeight;
        if (maxThumbTop > 0) {
            scrollArea.scrollTop = (targetThumbTop / maxThumbTop) * maxScrollTop;
        }
        scheduleUpdate();
    });

    track.addEventListener('wheel', (e) => {
        scrollArea.scrollTop += e.deltaY;
        scheduleUpdate();
        e.preventDefault();
    }, { passive: false });

    thumb.addEventListener('wheel', (e) => {
        scrollArea.scrollTop += e.deltaY;
        scheduleUpdate();
        e.preventDefault();
    }, { passive: false });

    const header = document.querySelector('.lobby-guide-modal-header');
    if (header) {
        header.addEventListener('wheel', (e) => {
            scrollArea.scrollTop += e.deltaY;
            scheduleUpdate();
            e.preventDefault();
        }, { passive: false });
    }

    scheduleUpdate();
}

function selectGuideWordPath(wordKey, btnElement) {
    const paths = {
        'stream': {
            word: 'STREAM',
            tiles: [
                { id: 'gb-0-0', num: 1 },
                { id: 'gb-0-1', num: 2 },
                { id: 'gb-1-1', num: 3 },
                { id: 'gb-2-1', num: 4 },
                { id: 'gb-1-2', num: 5 },
                { id: 'gb-1-3', num: 6 }
            ],
            type: 'Multi-Directional Zigzag Curve',
            desc: 'Start at <strong>S(0,0)</strong> → right to <strong>T(0,1)</strong> → diagonal down to <strong>R(1,1)</strong> → vertical down to <strong>E(2,1)</strong> → diagonal up-right to <strong>A(1,2)</strong> → horizontal right to <strong>M(1,3)</strong>. Fluid multi-angle connection without tile reuse.',
            pts: '+3 Points'
        },
        'stamp': {
            word: 'STAMP',
            tiles: [
                { id: 'gb-0-0', num: 1 },
                { id: 'gb-0-1', num: 2 },
                { id: 'gb-1-2', num: 3 },
                { id: 'gb-1-3', num: 4 },
                { id: 'gb-2-2', num: 5 }
            ],
            type: 'Multi-Directional Angle',
            desc: 'Start at <strong>S(0,0)</strong> → right to <strong>T(0,1)</strong> → diagonal down-right to <strong>A(1,2)</strong> → horizontal right to <strong>M(1,3)</strong> → diagonal down-left to <strong>P(2,2)</strong> (the P above the D). Sharp lateral and diagonal pathing.',
            pts: '+2 Points'
        },
        'parole': {
            word: 'PAROLE',
            tiles: [
                { id: 'gb-0-3', num: 1 },
                { id: 'gb-1-2', num: 2 },
                { id: 'gb-1-1', num: 3 },
                { id: 'gb-2-0', num: 4 },
                { id: 'gb-1-0', num: 5 },
                { id: 'gb-2-1', num: 6 }
            ],
            type: 'Multi-Directional Looping Curve',
            desc: 'Start at <strong>P(0,3)</strong> → diagonal down-left to <strong>A(1,2)</strong> → horizontal left to <strong>R(1,1)</strong> → diagonal down-left to <strong>O(2,0)</strong> → vertical up to <strong>L(1,0)</strong> → diagonal down-right to <strong>E(2,1)</strong>. Fluid multi-angle connection.',
            pts: '+3 Points'
        },
        'wonders': {
            word: 'WONDERS',
            tiles: [
                { id: 'gb-3-0', num: 1 },
                { id: 'gb-2-0', num: 2 },
                { id: 'gb-3-1', num: 3 },
                { id: 'gb-3-2', num: 4 },
                { id: 'gb-2-1', num: 5 },
                { id: 'gb-1-1', num: 6 },
                { id: 'gb-0-0', num: 7 }
            ],
            type: 'Multi-Directional Ascending Curve',
            desc: 'Start at <strong>W(3,0)</strong> → vertical up to <strong>O(2,0)</strong> → diagonal down-right to <strong>N(3,1)</strong> → horizontal right to <strong>D(3,2)</strong> → diagonal up-left to <strong>E(2,1)</strong> → vertical up to <strong>R(1,1)</strong> → diagonal up-left to <strong>S(0,0)</strong>. Fluid multi-angle connection spanning across the board.',
            pts: '+5 Points'
        }
    };
    paths['trap'] = paths['wonders'];
    paths['stop'] = paths['stamp'];
    paths['slow'] = paths['parole'];

    const data = paths[wordKey] || paths['stream'];

    // Update active pill button
    document.querySelectorAll('.guide-word-pill').forEach(b => b.classList.remove('active'));
    if (btnElement) {
        btnElement.classList.add('active');
    } else {
        const defaultBtn = document.getElementById(`guide-pill-${wordKey}`);
        if (defaultBtn) defaultBtn.classList.add('active');
    }

    // Reset all board cells
    document.querySelectorAll('.guide-board-cell').forEach(cell => {
        cell.classList.remove('highlighted');
        const badge = cell.querySelector('.guide-step-badge');
        if (badge) badge.remove();
    });

    // Highlight path tiles
    data.tiles.forEach(t => {
        const el = document.getElementById(t.id);
        if (el) {
            el.classList.add('highlighted');
            const b = document.createElement('span');
            b.className = 'guide-step-badge';
            b.textContent = t.num;
            el.appendChild(b);
        }
    });

    // Update text readouts
    const titleEl = document.getElementById('guide-path-word-title');
    const ptsEl = document.getElementById('guide-path-points-badge');
    const typeEl = document.getElementById('guide-path-type-label');
    const descEl = document.getElementById('guide-path-desc-text');
    const inputEl = document.getElementById('guide-mock-input-text');

    if (titleEl) titleEl.textContent = `Word: ${data.word.split('').join('-')}`;
    if (ptsEl) ptsEl.textContent = data.pts;
    if (typeEl) typeEl.textContent = `Movement Type: ${data.type}`;
    if (descEl) descEl.innerHTML = data.desc;
    if (inputEl) inputEl.textContent = data.word;
}
window.selectGuideWordPath = selectGuideWordPath;

function openLobbyGuideModal() {
    const modal = document.getElementById('lobby-guide-modal');
    if (!modal) return;
    modal.classList.remove('hidden');
    modal.style.display = 'flex';
    const content = document.getElementById('lobby-guide-modal-content');
    if (content) {
        content.scrollTop = 0;
    }
    initLobbyGuideScrollbar();
    selectGuideWordPath('stream');
    requestAnimationFrame(() => {
        if (window._updateLobbyGuideThumb) window._updateLobbyGuideThumb();
    });
    setTimeout(() => {
        if (window._updateLobbyGuideThumb) window._updateLobbyGuideThumb();
    }, 50);
    setTimeout(() => {
        if (window._updateLobbyGuideThumb) window._updateLobbyGuideThumb();
    }, 150);
    setTimeout(() => {
        if (window._updateLobbyGuideThumb) window._updateLobbyGuideThumb();
    }, 300);
}
window.openLobbyGuideModal = openLobbyGuideModal;

function closeLobbyGuideModal(permanentlyDismiss) {
    const modal = document.getElementById('lobby-guide-modal');
    if (modal) {
        modal.classList.add('hidden');
        modal.style.display = 'none';
    }
    try {
        const dismissedStr = permanentlyDismiss ? 'true' : 'false';
        localStorage.setItem('morpheme_lobby_guide_dismissed', dismissedStr);

        if (!window.userSettings) {
            window.userSettings = (typeof window.getDefaultSettings === 'function') ? window.getDefaultSettings() : {};
        }
        window.userSettings.lobby_guide_dismissed = dismissedStr;

        if (typeof window.saveSettingsToStorage === 'function') {
            window.saveSettingsToStorage();
        } else {
            const username = (window.currentUser || (typeof currentUser !== 'undefined' && currentUser) || localStorage.getItem('morpheme_username') || '').trim();
            const key = username ? `morpheme_settings_${username.toLowerCase()}` : 'morpheme_settings_guest';
            try {
                localStorage.setItem(key, JSON.stringify(window.userSettings));
            } catch (e) {}
        }

        const guideToggle = document.getElementById('setting-lobby-guide-toggle');
        if (guideToggle) {
            guideToggle.checked = !permanentlyDismiss;
        }

        const payload = JSON.stringify({ key: 'lobby_guide_dismissed', value: dismissedStr });
        fetch('/api/settings/update', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: payload
        }).catch(() => {});
        fetch('/api/save_setting', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: payload
        }).catch(() => {});
    } catch (e) {
        console.error('Error saving lobby guide state:', e);
    }
    initLobbyGuideState();
}
window.closeLobbyGuideModal = closeLobbyGuideModal;

function openGuideDiagramLightbox(triggerEl) {
    const lightbox = document.getElementById('guide-diagram-lightbox');
    const mount = document.getElementById('guide-diagram-lightbox-mount');
    if (!lightbox || !mount) return;

    // Mount the full horizontal diagram enlarged in the lightbox
    const originalTable = document.querySelector('#guide-matrix-diagram-box .guide-matrix-table-horizontal') || document.querySelector('#guide-matrix-diagram-box .guide-matrix-table-inner');
    if (originalTable) {
        mount.innerHTML = '';
        const clone = originalTable.cloneNode(true);
        clone.classList.remove('guide-matrix-table-horizontal');
        clone.style.setProperty('display', 'flex', 'important');
        clone.style.minWidth = '500px';
        clone.style.margin = '0 auto';
        clone.style.transform = 'none';
        mount.appendChild(clone);
    }
    lightbox.classList.add('active');
}
window.openGuideDiagramLightbox = openGuideDiagramLightbox;

function closeGuideDiagramLightbox(e) {
    if (e && e.target && e.target.closest('.guide-lightbox-content') && !e.target.closest('.guide-lightbox-close-btn') && e.target.tagName !== 'BUTTON') {
        return;
    }
    const lightbox = document.getElementById('guide-diagram-lightbox');
    if (lightbox) {
        lightbox.classList.remove('active');
    }
}
window.closeGuideDiagramLightbox = closeGuideDiagramLightbox;

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initLobbyGuideState);
} else {
    initLobbyGuideState();
}

// --- STRICT NUMERIC GUARDS FOR RATING INPUTS ---
// Disallows letters, symbols, signs, decimals or any other non-digit character in "Set Rating Limits" textboxes.
(function initRatingInputNumericGuards() {
    // 1. Block non-numeric keystrokes on keydown and enforce max 5 digits
    document.addEventListener('keydown', (e) => {
        const target = e.target;
        if (!target || !target.classList || !target.classList.contains('rating-input')) return;

        // Allow navigation and editing control keys
        const allowedKeys = ['Backspace', 'Delete', 'Tab', 'Escape', 'Enter', 'ArrowLeft', 'ArrowRight', 'Home', 'End'];
        if (allowedKeys.includes(e.key)) return;

        // Up/Down arrows increment/decrement by 100 (capped at 99999 for 5 digits)
        if (e.key === 'ArrowUp') {
            e.preventDefault();
            const current = parseInt(target.value) || 0;
            target.value = String(Math.min(99999, Math.max(0, current + 100)));
            target.dispatchEvent(new Event('input', { bubbles: true }));
            return;
        }
        if (e.key === 'ArrowDown') {
            e.preventDefault();
            const current = parseInt(target.value) || 0;
            target.value = String(Math.max(0, current - 100));
            target.dispatchEvent(new Event('input', { bubbles: true }));
            return;
        }

        // Allow standard shortcuts (Ctrl/Cmd + A, C, V, X, Z)
        if (e.ctrlKey || e.metaKey) return;

        // Block all non-digit keys (letters, 'e', 'E', '+', '-', '.', punctuation, spaces, etc.)
        if (!/^[0-9]$/.test(e.key)) {
            e.preventDefault();
            return;
        }

        // Enforce 5-digit limit on key entry
        const selectedLen = Math.abs((target.selectionEnd || 0) - (target.selectionStart || 0));
        if (target.value.length >= 5 && selectedLen === 0) {
            e.preventDefault();
        }
    });

    // 2. Block non-numeric character insertions and enforce max 5 digits before input happens
    document.addEventListener('beforeinput', (e) => {
        const target = e.target;
        if (!target || !target.classList || !target.classList.contains('rating-input')) return;
        if (e.data) {
            if (!/^[0-9]+$/.test(e.data)) {
                e.preventDefault();
                return;
            }
            const selectedLen = Math.abs((target.selectionEnd || 0) - (target.selectionStart || 0));
            if (target.value.length - selectedLen + e.data.length > 5) {
                e.preventDefault();
            }
        }
    });

    // 3. Clean up any non-digit characters and truncate to 5 digits on input (catches IME, autofill, etc.)
    document.addEventListener('input', (e) => {
        const target = e.target;
        if (!target || !target.classList || !target.classList.contains('rating-input')) return;
        const cleaned = target.value.replace(/[^0-9]/g, '').slice(0, 5);
        if (target.value !== cleaned) {
            target.value = cleaned;
        }
    });

    // 4. Filter pasted content so only digits are inserted, capped at 5 digits
    document.addEventListener('paste', (e) => {
        const target = e.target;
        if (!target || !target.classList || !target.classList.contains('rating-input')) return;
        e.preventDefault();
        const text = (e.clipboardData || window.clipboardData).getData('text') || '';
        const digits = text.replace(/[^0-9]/g, '');
        if (digits) {
            const start = target.selectionStart || 0;
            const end = target.selectionEnd || 0;
            const val = target.value;
            const combined = (val.slice(0, start) + digits + val.slice(end)).slice(0, 5);
            target.value = combined;
            const newPos = Math.min(combined.length, start + digits.length);
            target.setSelectionRange(newPos, newPos);
            target.dispatchEvent(new Event('input', { bubbles: true }));
        }
    });

    // 5. Prevent dropping non-numeric text and truncate to 5 digits
    document.addEventListener('drop', (e) => {
        const target = e.target;
        if (!target || !target.classList || !target.classList.contains('rating-input')) return;
        e.preventDefault();
        const text = e.dataTransfer ? e.dataTransfer.getData('text') : '';
        const digits = (text || '').replace(/[^0-9]/g, '').slice(0, 5);
        if (digits) {
            target.value = digits;
            target.dispatchEvent(new Event('input', { bubbles: true }));
        }
    });
})();

console.log('lobby.js fully loaded with Lobby Players & Chat controller');

