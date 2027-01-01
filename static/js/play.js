// === Game Room Panel Navigation (Mobile) ===
// Fixes the "both panels visible simultaneously" split-screen bug.
//
// Root cause: scrollIntoView({behavior:'smooth'}) + scroll-behavior:smooth in CSS
// lets iOS viewport-resize events (e.g. "exit full screen" banner) interrupt the
// scroll animation midway, freezing the .play-grid between two snap points.
//
// Fix: direct scrollLeft assignment + strict snap enforcement on touchend/resize/visibility.
// =============================================================================

var isTournamentPlay = false;
var isPrivateMatchPlay = false;
window.isTournamentPlay = false;
window.isPrivateMatchPlay = false;

function checkIsDesktop() {
    const isMobileUA = /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
    if (isMobileUA || window.innerWidth <= 992) {
        document.body.classList.remove('is-desktop');
        document.body.classList.add('is-mobile');
        return false;
    }
    document.body.classList.add('is-desktop');
    document.body.classList.remove('is-mobile');
    return true;
}

function adjustPlayHeaderForDevice() {
    const pagePlay = document.getElementById('page-play');
    if (!pagePlay) return;
    const header = document.querySelector('.play-header');
    const boardPanel = document.querySelector('.board-panel');
    const timerDisplay = document.querySelector('.timer-display');
    const timerControlsGroup = document.getElementById('timer-controls-group');
    const wordInputSection = document.querySelector('.word-input-section');
    const wordInputRow = document.getElementById('word-input-row');
    const shuffleBtn = document.getElementById('shuffle-board-btn');
    const clearWordBtn = document.getElementById('clear-word-btn');
    const colorBar = document.getElementById('game-color-bar');
    const playersPanel = document.getElementById('play-panel-players');
    const playGrid = document.querySelector('.play-grid');
    
    if (!header || !boardPanel) return;
    
    const isDesktop = checkIsDesktop();
    const isSubanagrams = (window.lastGameState && (window.lastGameState.game_type === 'subanagrams' || (window.lastGameState.room_id && window.lastGameState.room_id.includes('subanagrams')))) ||
        (window.currentRoomId && window.currentRoomId.includes('subanagrams')) ||
        (window.location.hash && window.location.hash.includes('subanagrams')) ||
        document.body.classList.contains('is-subanagrams');
    
    if (isSubanagrams) {
        document.body.classList.add('is-subanagrams');
    }
    
    if (isDesktop) {
        // Desktops and laptops only: Header sits in its own space above Players, Board, and Words panels and below top menu
        if (header.parentElement !== pagePlay) {
            if (playGrid && playGrid.parentElement === pagePlay) {
                playGrid.insertAdjacentElement('beforebegin', header);
            } else {
                pagePlay.prepend(header);
            }
        }
        // Color bar sits above Players panel inside the left panel container
        if (colorBar && playersPanel && colorBar.parentElement !== playersPanel) {
            playersPanel.prepend(colorBar);
        }
        // Timer sits inside boardPanel directly above the board
        const gameBoard = document.getElementById('game-board');
        if (timerDisplay && gameBoard && timerDisplay.nextElementSibling !== gameBoard) {
            gameBoard.insertAdjacentElement('beforebegin', timerDisplay);
        } else if (timerDisplay && boardPanel && timerDisplay.parentElement !== boardPanel) {
            boardPanel.prepend(timerDisplay);
        }
        // Rotate & Transpose buttons sit in wordInputSection on laptops and desktops
        if (timerControlsGroup && wordInputSection && timerControlsGroup.parentElement !== wordInputSection) {
            wordInputSection.appendChild(timerControlsGroup);
        }
        // Shuffle button sits in wordInputRow on laptops and desktops
        if (shuffleBtn && wordInputRow && shuffleBtn.parentElement !== wordInputRow) {
            if (clearWordBtn && clearWordBtn.parentElement === wordInputRow) {
                wordInputRow.insertBefore(shuffleBtn, clearWordBtn);
            } else {
                wordInputRow.appendChild(shuffleBtn);
            }
        }
    } else {
        // Mobile only: Move play-header strictly inside board panel so it ONLY appears in the Board window above the Timer
        if (header.parentElement !== boardPanel) {
            boardPanel.prepend(header);
        }
        // Move Timer inside board panel directly above the board (after play-header)
        const gameBoard = document.getElementById('game-board');
        if (timerDisplay && gameBoard && timerDisplay.nextElementSibling !== gameBoard) {
            gameBoard.insertAdjacentElement('beforebegin', timerDisplay);
        } else if (timerDisplay && boardPanel && timerDisplay.parentElement !== boardPanel) {
            if (header && header.parentElement === boardPanel) {
                header.insertAdjacentElement('afterend', timerDisplay);
            } else {
                boardPanel.prepend(timerDisplay);
            }
        }
        // Move Rotate & Transpose buttons inside timerDisplay on mobile
        if (timerControlsGroup && timerDisplay && timerControlsGroup.parentElement !== timerDisplay) {
            timerDisplay.appendChild(timerControlsGroup);
        }
        // Move Color Chart (Color Bar) strictly inside the left panel (above Players) on mobile
        if (colorBar && playersPanel && colorBar.parentElement !== playersPanel) {
            playersPanel.prepend(colorBar);
        }

        // On mobile in Multiplayer Subanagrams: Move Shuffle button to timerDisplay (right side)
        if (isSubanagrams) {
            if (shuffleBtn && timerDisplay && shuffleBtn.parentElement !== timerDisplay) {
                timerDisplay.appendChild(shuffleBtn);
            }
        } else {
            // Normal game rooms on mobile: shuffleBtn belongs in wordInputRow
            if (shuffleBtn && wordInputRow && shuffleBtn.parentElement !== wordInputRow) {
                if (clearWordBtn && clearWordBtn.parentElement === wordInputRow) {
                    wordInputRow.insertBefore(shuffleBtn, clearWordBtn);
                } else {
                    wordInputRow.appendChild(shuffleBtn);
                }
            }
        }
    }

    const isTournament = Boolean(window.isTournamentPlay || (typeof isTournamentPlay !== 'undefined' && isTournamentPlay) || localStorage.getItem('tournament_play_active') || document.body.classList.contains('is-tournament-round'));
    if (colorBar && (isTournament || isSubanagrams)) {
        colorBar.style.setProperty('display', 'none', 'important');
    }
    const headingEl = document.getElementById('players-heading');
    if (headingEl && isTournament) {
        headingEl.style.setProperty('display', 'none', 'important');
    }
    const isChatDisabled = document.body.classList.contains('game-chat-disabled') || (window.userSettings && (window.userSettings.game_room_chat === false || window.userSettings.game_room_chat === 'false')) || (localStorage.getItem('morpheme_game_room_chat') === 'false');
    const chatPanel = document.querySelector('.chat-panel');
    if (chatPanel) {
        if (isTournament || isChatDisabled) {
            chatPanel.style.setProperty('display', 'none', 'important');
        } else if (!isTournament && !document.body.classList.contains('is-tournament-round')) {
            chatPanel.style.removeProperty('display');
        }
    }

    if (timerControlsGroup) {
        timerControlsGroup.style.display = isSubanagrams ? 'none' : '';
    }
    if (shuffleBtn) {
        if (!isSubanagrams) {
            shuffleBtn.style.display = 'none';
        } else {
            shuffleBtn.style.display = 'inline-flex';
        }
    }
}
window.checkIsDesktop = checkIsDesktop;
window.adjustPlayHeaderForDevice = adjustPlayHeaderForDevice;

// Run device adjustment immediately
adjustPlayHeaderForDevice();

const _PLAY_PANELS = ['players', 'board', 'words'];
window._currentPlayPanel = 'board'; // tracks which panel is currently in view

window.switchPlayPanel = function(panelId, smooth = true) {
    window._currentPlayPanel = panelId || 'board';
    const playGrid = document.querySelector('.play-grid');
    if (!playGrid) return;
    const idx = _PLAY_PANELS.indexOf(window._currentPlayPanel);
    if (idx === -1) return;
    const targetLeft = idx * playGrid.clientWidth;
    if (smooth && typeof playGrid.scrollTo === 'function') {
        playGrid.scrollTo({ left: targetLeft, behavior: 'smooth' });
    } else {
        playGrid.scrollLeft = targetLeft;
    }
};

window._restorePlayPanel = function() {
    window.switchPlayPanel(window._currentPlayPanel || 'board', false);
};

// Track which panel the user swiped to so window._currentPlayPanel stays in sync.
(function _setupPlayGridScrollTracker() {
    function updateActivePanelTrack() {
        const playGrid = document.querySelector('.play-grid');
        if (!playGrid) return;
        const panelWidth = playGrid.clientWidth;
        if (!panelWidth || panelWidth <= 0) return;
        
        const idx = Math.round(playGrid.scrollLeft / panelWidth);
        const targetIdx = Math.max(0, Math.min(idx, _PLAY_PANELS.length - 1));
        window._currentPlayPanel = _PLAY_PANELS[targetIdx] || 'board';
    }

    function _attachTracker() {
        const playGrid = document.querySelector('.play-grid');
        if (!playGrid) return;
        
        playGrid.addEventListener('scroll', updateActivePanelTrack, { passive: true });
        if ('onscrollend' in window) {
            playGrid.addEventListener('scrollend', updateActivePanelTrack, { passive: true });
        }
    }
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', _attachTracker);
    } else {
        _attachTracker();
    }
})();

// Mobile Bottom Grey Navigator: allow clicking entire left or right half to slide when applicable
(function _setupMobileNavIndicatorHalves() {
    document.addEventListener('click', (e) => {
        const navBar = e.target.closest('.mobile-nav-indicators');
        if (!navBar) return;
        // If the click directly hit a button or an element inside a button, let the button execute
        if (e.target.closest('.nav-arrow')) return;

        const rect = navBar.getBoundingClientRect();
        if (!rect.width) return;

        const isLeftHalf = (e.clientX - rect.left) < (rect.width / 2);
        if (isLeftHalf) {
            const leftBtn = navBar.querySelector('.nav-left');
            if (leftBtn) leftBtn.click();
        } else {
            const rightBtn = navBar.querySelector('.nav-right');
            if (rightBtn) rightBtn.click();
        }
    });
})();

// Mobile Carousel Swipe Protection:
// Prevents text inputs (#word-input, #chat-input) from accidentally stealing focus and opening
// the virtual keyboard (which causes Android 2s blackouts) when the user is simply swiping across windows.
(function _setupMobilePlayGridSwipeProtection() {
    let startX = 0;
    let startY = 0;
    let isHorizontalSwipe = false;
    let isTouchActive = false;

    document.addEventListener('touchstart', (e) => {
        const playGrid = document.querySelector('.play-grid');
        if (!playGrid || !playGrid.contains(e.target)) return;

        if (e.touches && e.touches.length === 1) {
            startX = e.touches[0].clientX;
            startY = e.touches[0].clientY;
            isHorizontalSwipe = false;
            isTouchActive = true;

            // If an input is currently focused, blur it when the user touches the carousel to slide
            if (document.activeElement && (document.activeElement.tagName === 'INPUT' || document.activeElement.tagName === 'TEXTAREA')) {
                if (document.activeElement !== e.target) {
                    document.activeElement.blur();
                }
            }

            // Android Chrome virtual keyboard black screen prevention:
            // If touching any input or input section, cleanly exit fullscreen before keyboard opens
            if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.closest('.word-input-section, .chat-input-section, .score-sum-controls'))) {
                if (typeof window.exitFullscreenForKeyboard === 'function') {
                    window.exitFullscreenForKeyboard();
                }
            }
        }
    }, { passive: true, capture: true });

    document.addEventListener('touchmove', (e) => {
        if (!isTouchActive || !e.touches || e.touches.length !== 1) return;
        const playGrid = document.querySelector('.play-grid');
        if (!playGrid || !playGrid.contains(e.target)) return;

        const currentX = e.touches[0].clientX;
        const currentY = e.touches[0].clientY;
        const dx = Math.abs(currentX - startX);
        const dy = Math.abs(currentY - startY);

        if (dx > 8 && dx > dy) {
            isHorizontalSwipe = true;
            // The user is swiping horizontally across panels!
            // Ensure no input retains focus or opens keyboard during the swipe gesture
            if (document.activeElement && (document.activeElement.tagName === 'INPUT' || document.activeElement.tagName === 'TEXTAREA')) {
                document.activeElement.blur();
            }
        }
    }, { passive: true, capture: true });

    const finishTouch = (e) => {
        if (!isTouchActive) return;
        if (isHorizontalSwipe) {
            // If this was a horizontal swipe gesture across the panels, prevent accidental tap/focus on inputs
            if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.closest('.word-input-section, .chat-input-section'))) {
                if (e.cancelable && e.type === 'touchend') {
                    e.preventDefault();
                }
                if (e.target.blur) e.target.blur();
            }
        }
        isTouchActive = false;
        // Keep isHorizontalSwipe flag for 120ms to catch any subsequent click event
        setTimeout(() => { isHorizontalSwipe = false; }, 120);
    };

    document.addEventListener('touchend', finishTouch, { passive: false, capture: true });
    document.addEventListener('touchcancel', () => { isTouchActive = false; isHorizontalSwipe = false; }, { passive: true, capture: true });

    // Suppress click event on inputs if it resulted from a horizontal swipe
    document.addEventListener('click', (e) => {
        if (isHorizontalSwipe && e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) {
            e.preventDefault();
            e.stopPropagation();
            if (e.target.blur) e.target.blur();
        }
    }, { capture: true });
})();

// Re-snap the game panels when the viewport changes (Android/iOS "exit full screen" banner or orientation change).
window.addEventListener('resize', () => {
    if (typeof adjustPlayHeaderForDevice === 'function') adjustPlayHeaderForDevice();
    const isMobile = window.innerWidth <= 900 || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    if (!isMobile) {
        return;
    }
    if (typeof window.scheduleMobileViewportRecovery === 'function') {
        window.scheduleMobileViewportRecovery();
    } else if (typeof window._restorePlayPanel === 'function') {
        window._restorePlayPanel();
    }
});

// Mobile Game Room: Top Menu (Logo & Nav Tabs) Management
function getTopHeaderHeight() {
    const playPage = document.getElementById('page-play');
    if (playPage && playPage.offsetTop > 0) {
        return playPage.offsetTop;
    }
    const header = document.querySelector('.header');
    const sep = document.querySelector('.separator');
    return (header ? header.offsetHeight : 0) + (sep ? sep.offsetHeight : 0);
}

window.scrollGameRoomToBottomDesktop = function(immediate = true) {
    const isMobileDevice = (window.innerWidth <= 992) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    if (isMobileDevice) return;
    const playPage = document.getElementById('page-play');
    if (!playPage || !playPage.classList.contains('active')) return;
    const topBar = document.getElementById('top-menu-bar') || document.querySelector('.header');
    const headerH = topBar ? topBar.offsetHeight : (playPage.offsetTop || 0);
    const docScrollH = Math.max(
        document.documentElement ? document.documentElement.scrollHeight : 0,
        document.body ? document.body.scrollHeight : 0
    );
    const targetScroll = Math.max(
        headerH,
        docScrollH - window.innerHeight,
        headerH
    );
    const scrollLeft = window.pageXOffset || (document.documentElement ? document.documentElement.scrollLeft : 0) || 0;
    if (immediate) {
        window.scrollTo(scrollLeft, targetScroll);
        if (document.documentElement) document.documentElement.scrollTop = targetScroll;
        if (document.body) document.body.scrollTop = targetScroll;
    } else {
        window.scrollTo({ top: targetScroll, left: scrollLeft, behavior: 'smooth' });
    }
};

window.hideGameRoomTopMenu = function(immediate = true) {
    if (window.innerWidth > 992) return;
    const playPage = document.getElementById('page-play');
    if (!playPage || !playPage.classList.contains('active')) return;
    const headerH = getTopHeaderHeight();
    if (headerH > 0) {
        if (immediate) {
            window.scrollTo(0, headerH);
        } else {
            window.scrollTo({ top: headerH, behavior: 'smooth' });
        }
    }
};

window.showGameRoomTopMenu = function(immediate = false) {
    if (window.innerWidth > 992) return;
    const playPage = document.getElementById('page-play');
    if (!playPage || !playPage.classList.contains('active')) return;
    if (immediate) {
        window.scrollTo(0, 0);
    } else {
        window.scrollTo({ top: 0, behavior: 'smooth' });
    }
};

window.toggleGameRoomTopMenu = function() {
    if (window.innerWidth > 992) return;
    const playPage = document.getElementById('page-play');
    if (!playPage || !playPage.classList.contains('active')) return;
    const headerH = getTopHeaderHeight();
    if (window.scrollY < headerH - 5) {
        window.hideGameRoomTopMenu(false);
    } else {
        window.showGameRoomTopMenu(false);
    }
};

(function _setupMobileGameRoomHeaderReveal() {
    let touchStartY = 0;
    let touchStartX = 0;
    let isTracking = false;

    document.addEventListener('touchstart', (e) => {
        if (window.innerWidth > 992) return;
        const playPage = document.getElementById('page-play');
        if (!playPage || !playPage.classList.contains('active')) return;

        // Strict Exclusion: Never track touches that start on the game board, cells, controls, inputs, or chat
        if (e.target.closest('#game-board, .board-cell, .game-board, input, textarea, button, select, .timer-controls-group, .chat-panel, #chat-history')) {
            isTracking = false;
            // If the top header was temporarily visible and user taps the board to play, hide it
            const headerH = getTopHeaderHeight();
            if (window.scrollY < headerH - 5 && e.target.closest('#game-board, .board-cell, .game-board')) {
                window.hideGameRoomTopMenu(true);
            }
            return;
        }

        if (e.touches && e.touches.length === 1) {
            touchStartY = e.touches[0].clientY;
            touchStartX = e.touches[0].clientX;

            // Only start tracking a reveal gesture if the touch starts near the top of the mobile screen (or on play-header / spinner set)
            // when the panel is at the top of its scroll container
            const panel = e.target.closest('.left-panel-container, .board-panel, .words-panel, #page-play');
            const panelAtTop = !panel || panel.scrollTop <= 5;

            // Top menu is currently hidden (window.scrollY >= headerH - 10)
            const headerH = getTopHeaderHeight();
            const headerHidden = window.scrollY >= Math.max(10, headerH - 10);

            if (headerHidden) {
                // To reveal: swipe down from the top region (touchStartY <= 140 or inside .play-header or .spinner-set-label)
                if (panelAtTop && (touchStartY <= 140 || e.target.closest('.play-header, .spinner-set-label, .game-params'))) {
                    isTracking = true;
                }
            }
        }
    }, { passive: true });

    document.addEventListener('touchmove', (e) => {
        if (!isTracking || window.innerWidth > 992) return;
        const playPage = document.getElementById('page-play');
        if (!playPage || !playPage.classList.contains('active')) return;
        if (!e.touches || e.touches.length !== 1) return;

        // Safety guard: If board selection or mouseState is down, immediately cancel tracking
        if ((typeof mouseState !== 'undefined' && mouseState.isDown) || (window.activeTouchIdentifier !== undefined)) {
            isTracking = false;
            return;
        }

        const currentY = e.touches[0].clientY;
        const currentX = e.touches[0].clientX;
        const diffY = currentY - touchStartY;
        const diffX = Math.abs(currentX - touchStartX);

        // Swiping down over Spinner Set to REVEAL top menu (diffY > 20, dominant vertical movement)
        if (diffY > 20 && diffY > diffX * 1.2) {
            if (window.scrollY > 0) {
                isTracking = false;
                window.showGameRoomTopMenu(false);
            }
        }
    }, { passive: true });

    document.addEventListener('touchend', () => {
        isTracking = false;
    }, { passive: true });
})();

// =============================================================================

isTournamentPlay = false;
window.isTournamentPlay = false;

isPrivateMatchPlay = false;
window.isPrivateMatchPlay = false;
let wrongGuessesOnBoardCount = 0;
window.isPopupVisible = false;
let privateMatchWords = [];
let privateMatchScore = 0;
let privateMatchParams = null;
let tournamentWords = [];
let pollInterval = null;
let timerInterval = null;
let lastServerUpdate = Date.now();  // Track last server response for freeze detection
let selectedPlayerUsername = null; // Track selected player for filtering/highlighting
let cachedTimerValueEl = null;    // Cache for high-frequency updates
let cachedBoardPanelEl = null;
let lastPlayersHtml = null;       // Cache for renderPlayers
let lastSubmittedWordsHtml = null; // Cache for active submitted words list
let lastFcfsWordsHtml = null;      // Cache for FCFS live feed
let lastRemainingWordsHtml = null; // Cache for remaining words list
let lastCluesWordsHtml = null;     // Cache for clues words list
let lastPreviousWordsHtml = null;  // Cache for previous words list
let lastScoreSumHtml = null;       // Cache for score sum list
const playerRatingCache = new Map(); // Cache for Chat Colors
window._lastRoundPlacements = new Map(); // Cache for Chat Placement Numbers
/* --- Distributed Board Generation (DBG) --- */
const DICE_CONFIG_4x4 = [
    "AAEEGN", "ABBJOO", "ACHOPS", "AFFKPS",
    "AOOTTW", "CIMOTU", "DEILRX", "DELRVY",
    "DISTTY", "EEGHNW", "EEINSU", "EHRTVW",
    "EIOSST", "ELRTTY", "HIMNQU", "HLNNRZ"
];
let lastProbeTime = 0;
const PROBE_INTERVAL = 4000; // 4 seconds between probes
let tournamentScore = 0;
let tournamentStartTime = 0;
let localEndTime = 0;
let stableServerTimeOffset = null; // Persistent offset to prevent jitter
let bestServerTimeRTT = Infinity; // Track the best RTT seen so far
let timerFormatIs24h = false;     // Cached format to prevent flashing between HH:MM:SS and M:SS

// Global audio object to bypass mobile autoplay restrictions
window.intermissionBellAudio = new Audio();

window.updateIntermissionBellSource = function() {
    if (window.intermissionBellAudio) {
        const bellType = (window.userSettings && window.userSettings.next_round_bell_type) || 'bell1';
        window.intermissionBellAudio.src = `/static/audio/${bellType}.wav?v=1790990000`;
        try {
            window.intermissionBellAudio.load();
        } catch (e) {
            console.warn('[play.js] Failed to load intermission bell audio:', e);
        }
    }
};

const unlockAudio = () => {
    const activePage = window.currentPageId || (document.querySelector('.page.active')?.id);
    if (activePage === 'page-loading' && !window._gatewayPassed) return;
    if (typeof window.updateIntermissionBellSource === 'function') {
        window.updateIntermissionBellSource();
    }
    if (window.intermissionBellAudio) {
        try {
            const bellType = (window.userSettings && window.userSettings.next_round_bell_type) || 'bell1';
            const expectedSrc = `/static/audio/${bellType}.wav`;
            if (!window.intermissionBellAudio.src || !window.intermissionBellAudio.src.includes(bellType)) {
                window.intermissionBellAudio.src = expectedSrc;
                try { window.intermissionBellAudio.load(); } catch (_) {}
            }
        } catch (_) {}
    }
    if (typeof BoardAudio !== 'undefined') {
        BoardAudio.init();
        if (BoardAudio.ctx && BoardAudio.ctx.state === 'suspended') {
            BoardAudio.ctx.resume().catch(() => {});
        }
        const bellType = (window.userSettings && window.userSettings.next_round_bell_type) || 'bell1';
        if (typeof BoardAudio.preloadBell === 'function') {
            BoardAudio.preloadBell(bellType);
        }
    }
    const tripleMusic = document.getElementById('triple-music');
    if (tripleMusic) {
        try {
            if (!tripleMusic.src || !tripleMusic.src.includes('/music/triple.mp3')) {
                tripleMusic.src = tripleMusic.getAttribute('data-src') || '/music/triple.mp3';
            }
            if (tripleMusic.paused && tripleMusic.currentTime === 0) {
                tripleMusic.load();
            }
        } catch (e) {}
    }
    ['click', 'touchstart', 'pointerdown', 'keydown'].forEach(evt => {
        document.removeEventListener(evt, unlockAudio, true);
    });
};

['click', 'touchstart', 'pointerdown', 'keydown'].forEach(evt => {
    document.addEventListener(evt, unlockAudio, { capture: true, passive: true });
});

// Sound effects system using Web Audio API (Optimized for ultra-low latency & Bluetooth earpieces)
const BoardAudio = {
    ctx: null,
    masterGain: null,
    keepAliveNode: null,
    keepAliveGain: null,
    tileBuffers: [],
    successBuffer: null,
    failureBuffer: null,
    bellBuffers: {},

    preloadBell(bellType) {
        if (!this.ctx) this.init();
        if (!this.ctx) return;
        bellType = bellType || (window.userSettings && window.userSettings.next_round_bell_type) || 'bell1';
        if (this.bellBuffers[bellType]) return;
        const url = `/static/audio/${bellType}.wav?v=1794143000`;
        fetch(url)
            .then(res => {
                if (!res.ok) throw new Error(`HTTP ${res.status}`);
                return res.arrayBuffer();
            })
            .then(arrayBuffer => {
                if (!this.ctx) return null;
                return this.ctx.decodeAudioData(arrayBuffer);
            })
            .then(audioBuffer => {
                if (audioBuffer) {
                    this.bellBuffers[bellType] = audioBuffer;
                }
            })
            .catch(err => {
                console.warn('[BoardAudio] Failed to preload bell:', bellType, err);
            });
    },

    playBellBuffer(bellType) {
        if (!this.ctx) this.init();
        if (!this.ctx) return false;
        if (this.ctx.state === 'suspended') {
            try { this.ctx.resume(); } catch (_) {}
        }
        bellType = bellType || (window.userSettings && window.userSettings.next_round_bell_type) || 'bell1';
        const buffer = this.bellBuffers[bellType];
        if (buffer) {
            try {
                const source = this.ctx.createBufferSource();
                source.buffer = buffer;
                source.connect(this.masterGain || this.ctx.destination);
                source.start(0);
                return true;
            } catch (e) {
                console.warn('[BoardAudio] playBellBuffer source error:', e);
            }
        } else {
            this.preloadBell(bellType);
        }
        return false;
    },
    
    init() {
        if (this.ctx) return;
        const AudioContextClass = window.AudioContext || window.webkitAudioContext;
        if (AudioContextClass) {
            try {
                this.ctx = new AudioContextClass({ latencyHint: 'interactive' });
            } catch (e) {
                this.ctx = new AudioContextClass();
            }
            try {
                this.masterGain = this.ctx.createGain();
                this.masterGain.gain.value = 1.0;
                this.masterGain.connect(this.ctx.destination);
            } catch (_) {}
            
            this.preRenderBuffers();
            const activePage = window.currentPageId || (document.querySelector('.page.active')?.id);
            if (activePage === 'page-play') {
                this.startKeepAlive();
            } else {
                this.suspend();
            }
        }
    },

    preRenderBuffers() {
        if (!this.ctx) return;
        const sampleRate = this.ctx.sampleRate || 44100;

        // 1. Pre-render 16 pitch levels of tile selection sounds (Original pure sine blip)
        this.tileBuffers = [];
        const baseFreq = 400;
        const step = 50;
        const duration = 0.05;
        const numSamples = Math.floor(sampleRate * duration);
        for (let pathLen = 1; pathLen <= 16; pathLen++) {
            const freq = Math.min(1200, baseFreq + (pathLen * step));
            const buffer = this.ctx.createBuffer(1, numSamples, sampleRate);
            const data = buffer.getChannelData(0);

            for (let i = 0; i < numSamples; i++) {
                const t = i / sampleRate;
                const env = Math.exp(-t * (Math.log(0.08 / 0.001) / duration));
                const sample = Math.sin(2 * Math.PI * freq * t);
                data[i] = sample * env * 0.08;
            }
            this.tileBuffers.push(buffer);
        }

        // 2. Pre-render Success Chord (C5: 523.25Hz + G5: 783.99Hz)
        {
            const duration = 0.25;
            const numSamples = Math.floor(sampleRate * duration);
            const buffer = this.ctx.createBuffer(1, numSamples, sampleRate);
            const data = buffer.getChannelData(0);

            for (let i = 0; i < numSamples; i++) {
                const t = i / sampleRate;
                let sample = 0;
                // Tone 1: C5
                const env1 = Math.exp(-t * (Math.log(0.15 / 0.001) / 0.08));
                const t1 = (2 / Math.PI) * Math.asin(Math.sin(2 * Math.PI * 523.25 * t));
                sample += t1 * env1 * 0.15;

                // Tone 2: G5 (starts at 0.06s)
                if (t >= 0.06) {
                    const t2_time = t - 0.06;
                    const env2 = Math.exp(-t2_time * (Math.log(0.15 / 0.001) / 0.15));
                    const t2 = (2 / Math.PI) * Math.asin(Math.sin(2 * Math.PI * 783.99 * t2_time));
                    sample += t2 * env2 * 0.15;
                }
                data[i] = Math.max(-1, Math.min(1, sample));
            }
            this.successBuffer = buffer;
        }

        // 3. Pre-render Failure Buzz (Sawtooth downward chirp)
        {
            const duration = 0.20;
            const numSamples = Math.floor(sampleRate * duration);
            const buffer = this.ctx.createBuffer(1, numSamples, sampleRate);
            const data = buffer.getChannelData(0);

            for (let i = 0; i < numSamples; i++) {
                const t = i / sampleRate;
                const env = Math.exp(-t * (Math.log(0.18 / 0.001) / 0.18));
                const freq = 150 - (50 * (t / duration)); // Linear sweep from 150Hz to 100Hz
                const period = 1 / freq;
                const saw = 2 * ((t % period) / period) - 1;
                data[i] = saw * env * 0.18;
            }
            this.failureBuffer = buffer;
        }
    },

    startKeepAlive() {
        if (!this.ctx || this.keepAliveNode) return;
        const activePage = window.currentPageId || (document.querySelector('.page.active')?.id);
        if (activePage !== 'page-play') return;
        try {
            // Continuous inaudible silent audio carrier:
            // Prevents Bluetooth wireless earpieces & mobile OS audio stacks (CoreAudio/AudioTrack)
            // from entering low-power standby mode between letter selections and word validations.
            const sampleRate = this.ctx.sampleRate || 44100;
            const buffer = this.ctx.createBuffer(1, sampleRate, sampleRate);
            const source = this.ctx.createBufferSource();
            source.buffer = buffer;
            source.loop = true;

            const gain = this.ctx.createGain();
            gain.gain.value = 0.00001; // Inaudible non-zero carrier stream to keep hardware pipeline active

            source.connect(gain);
            gain.connect(this.ctx.destination);
            source.start();

            this.keepAliveNode = source;
            this.keepAliveGain = gain;
        } catch (e) {
            console.warn('[BoardAudio] Keep-alive stream setup warning:', e);
        }
    },

    stopKeepAlive() {
        if (this.keepAliveNode) {
            try { this.keepAliveNode.stop(); } catch(e) {}
            try { this.keepAliveNode.disconnect(); } catch(e) {}
            this.keepAliveNode = null;
        }
        if (this.keepAliveGain) {
            try { this.keepAliveGain.disconnect(); } catch(e) {}
            this.keepAliveGain = null;
        }
    },

    suspend() {
        this.stopKeepAlive();
        if (this.ctx && typeof this.ctx.suspend === 'function' && this.ctx.state === 'running') {
            try { this.ctx.suspend().catch(() => {}); } catch(e) {}
        }
    },

    resume() {
        if (this.ctx && typeof this.ctx.resume === 'function' && this.ctx.state === 'suspended') {
            try { this.ctx.resume().catch(() => {}); } catch(e) {}
        }
        const activePage = window.currentPageId || (document.querySelector('.page.active')?.id);
        if (activePage === 'page-play') {
            this.startKeepAlive();
        }
    },
    
    playTileSound(pathLen = 1) {
        if (window.userSettings && window.userSettings.board_sounds === false) return;
        if (typeof MorphemeAudioBridge !== 'undefined') {
            try {
                MorphemeAudioBridge.postMessage(JSON.stringify({ sound: 'tile', pathLen: pathLen }));
            } catch (e) {
                console.error("MorphemeAudioBridge error:", e);
            }
            return;
        }
        
        // Instant micro-haptic feedback (0ms physical tactile sensation)
        try {
            if (navigator.vibrate) navigator.vibrate(6);
        } catch (_) {}

        this.init();
        if (!this.ctx) return;
        
        if (this.ctx.state === 'suspended') {
            this.ctx.resume();
        }
        
        try {
            const idx = Math.max(0, Math.min(this.tileBuffers.length - 1, (pathLen || 1) - 1));
            const buffer = this.tileBuffers[idx];
            if (buffer) {
                const source = this.ctx.createBufferSource();
                source.buffer = buffer;
                source.connect(this.masterGain || this.ctx.destination);
                source.start(0);
            }
        } catch (e) {
            console.warn('Failed to play tile sound:', e);
        }
    },
    
    playSuccessSound() {
        if (window.userSettings && window.userSettings.board_sounds === false) return;
        if (typeof MorphemeAudioBridge !== 'undefined') {
            try {
                MorphemeAudioBridge.postMessage(JSON.stringify({ sound: 'success' }));
            } catch (e) {
                console.error("MorphemeAudioBridge error:", e);
            }
            return;
        }

        // Distinctive success micro-haptic pattern
        try {
            if (navigator.vibrate) navigator.vibrate([8, 30, 12]);
        } catch (_) {}

        this.init();
        if (!this.ctx) return;
        
        if (this.ctx.state === 'suspended') {
            this.ctx.resume();
        }
        
        try {
            if (this.successBuffer) {
                const source = this.ctx.createBufferSource();
                source.buffer = this.successBuffer;
                source.connect(this.masterGain || this.ctx.destination);
                source.start(0);
            }
        } catch (e) {
            console.warn('Failed to play success sound:', e);
        }
    },
    
    playFailureSound() {
        if (window.userSettings && window.userSettings.board_sounds === false) return;
        if (typeof MorphemeAudioBridge !== 'undefined') {
            try {
                MorphemeAudioBridge.postMessage(JSON.stringify({ sound: 'failure' }));
            } catch (e) {
                console.error("MorphemeAudioBridge error:", e);
            }
            return;
        }

        // Invalid buzz micro-haptic
        try {
            if (navigator.vibrate) navigator.vibrate(22);
        } catch (_) {}

        this.init();
        if (!this.ctx) return;
        
        if (this.ctx.state === 'suspended') {
            this.ctx.resume();
        }
        
        try {
            if (this.failureBuffer) {
                const source = this.ctx.createBufferSource();
                source.buffer = this.failureBuffer;
                source.connect(this.masterGain || this.ctx.destination);
                source.start(0);
            }
        } catch (e) {
            console.warn('Failed to play failure sound:', e);
        }
    }
};
window.BoardAudio = BoardAudio;

// Warm up and resume AudioContext on user interaction ONLY when in page-play
const initAudioOnUserInteraction = () => {
    const activePage = window.currentPageId || (document.querySelector('.page.active')?.id);
    if (activePage !== 'page-play') {
        if (BoardAudio.ctx && BoardAudio.ctx.state === 'running') {
            BoardAudio.suspend();
        }
        return;
    }
    BoardAudio.init();
    if (BoardAudio.ctx && BoardAudio.ctx.state === 'suspended') {
        BoardAudio.ctx.resume();
    }
    BoardAudio.startKeepAlive();
    // Prime vibration API and iOS haptic element on user gesture
    if (typeof getOrCreateIosHapticSwitch === 'function') {
        getOrCreateIosHapticSwitch();
    }
    if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
        try { navigator.vibrate(0); } catch (_) {}
    }
    const bellType = (window.userSettings && window.userSettings.next_round_bell_type) || 'bell1';
    if (typeof BoardAudio.preloadBell === 'function') {
        BoardAudio.preloadBell(bellType);
    }
    const tripleMusic = document.getElementById('triple-music');
    if (tripleMusic && (!tripleMusic.src || !tripleMusic.src.includes('/music/triple.mp3'))) {
        tripleMusic.src = tripleMusic.getAttribute('data-src') || '/music/triple.mp3';
        try { tripleMusic.load(); } catch (e) {}
    }
};
document.addEventListener('click', initAudioOnUserInteraction);
document.addEventListener('touchstart', initAudioOnUserInteraction, { passive: true });
document.addEventListener('pointerdown', initAudioOnUserInteraction, { passive: true });
document.addEventListener('keydown', initAudioOnUserInteraction, { passive: true });

// Mouse selection state
let mouseState = {
    isDown: false,
    selectedPath: [],       // Array of {row, col, letter}
    visitedCells: new Set() // Set of "row,col" strings
};

// Split Points UI State
let splitNotepadState = {}; // { username: 'unique' | 'split' | 'invalid' }
let showBoardInSplitIntermission = false;

// Board Rotation State
let isBoardRotated = false;
// Board Transposition: true = 90° portrait rotation for mobile (swaps display cols/rows + iterates [c][r])
let isBoardTransposed = false;
Object.defineProperty(window, 'isBoardTransposed', {
    get: () => isBoardTransposed,
    set: (v) => { isBoardTransposed = v; },
    configurable: true
});

function safelyTransposeState(state) {
    if (!state) return;
    if (state._isAlreadyTransposed) {
        window.isBoardTransposed = !!state._isBoardTransposedValue;
        return;
    }
    
    window.isBoardTransposed = false;
    // Transpose whenever the display is in portrait mode (height > width) — regardless of device type.
    // This ensures the longest board dimension always runs vertically on any portrait screen.
    const isPortraitMode = window.innerHeight > window.innerWidth;
    
    try {
        if (isPortraitMode && state.board && state.board.length > 0 && Array.isArray(state.board[0])) {
            const isBoard3D = state.board_dimensions === '3x3x3' || (state.board.length === 6 && Array.isArray(state.board[0]) && Array.isArray(state.board[0][0]));
            const isSubanagrams = (state.game_type === 'subanagrams') ||
                                  (state.room_id && String(state.room_id).toLowerCase().includes('subanagrams')) ||
                                  (state.board_dimensions === 'subanagrams') ||
                                  (document.body && document.body.classList.contains('is-subanagrams'));
            if (!isBoard3D && !isSubanagrams) {
                const rows = state.board.length;
                const cols = state.board[0].length;
                if (rows < cols) {
                    window.isBoardTransposed = true;
                    // Transpose Board letters array safely
                    const transposedBoard = [];
                    for (let c = 0; c < cols; c++) {
                        transposedBoard[c] = [];
                        for (let r = 0; r < rows; r++) {
                            transposedBoard[c][r] = (state.board[r] && state.board[r][c] !== undefined) ? state.board[r][c] : '';
                        }
                    }
                    state.board = transposedBoard;

                    // Transpose previous_board too — during intermission renderBoard is called with
                    // state.previous_board directly, so it must be transposed alongside state.board.
                    // Without this, the board snaps to landscape orientation when the round ends.
                    if (state.previous_board && state.previous_board.length > 0 && Array.isArray(state.previous_board[0])) {
                        const pRows = state.previous_board.length;
                        const pCols = state.previous_board[0].length;
                        if (pRows < pCols) {
                            const transposedPrev = [];
                            for (let c = 0; c < pCols; c++) {
                                transposedPrev[c] = [];
                                for (let r = 0; r < pRows; r++) {
                                    transposedPrev[c][r] = (state.previous_board[r] && state.previous_board[r][c] !== undefined) ? state.previous_board[r][c] : '';
                                }
                            }
                            state.previous_board = transposedPrev;
                        }
                    }

                    // Transpose Cell Density grid array safely
                    if (state.cell_density && state.cell_density.length > 0 && Array.isArray(state.cell_density[0])) {
                        const transposedDensity = [];
                        for (let c = 0; c < cols; c++) {
                            transposedDensity[c] = [];
                            for (let r = 0; r < rows; r++) {
                                if (state.cell_density[r] && state.cell_density[r][c] !== undefined) {
                                    transposedDensity[c][r] = state.cell_density[r][c];
                                } else {
                                    transposedDensity[c][r] = 0;
                                }
                            }
                        }
                        state.cell_density = transposedDensity;
                    }

                    // Transpose Bonus Cell coordinate safely
                    if (state.bonus_cell) {
                        if (Array.isArray(state.bonus_cell) && state.bonus_cell.length === 2) {
                            state.bonus_cell = [state.bonus_cell[1], state.bonus_cell[0]];
                        } else if (typeof state.bonus_cell === 'object') {
                            if (state.bonus_cell.r !== undefined && state.bonus_cell.c !== undefined) {
                                state.bonus_cell = { r: state.bonus_cell.c, c: state.bonus_cell.r };
                            }
                        }
                    }

                    // Transpose all_words_paths safely
                    if (state.all_words_paths && typeof state.all_words_paths === 'object') {
                        const transposedPaths = {};
                        for (const [w, pList] of Object.entries(state.all_words_paths)) {
                            if (Array.isArray(pList)) {
                                transposedPaths[w] = pList.map(coord => {
                                    if (Array.isArray(coord) && coord.length === 2) return [coord[1], coord[0]];
                                    if (coord && typeof coord === 'object' && coord.r !== undefined && coord.c !== undefined && coord.f === undefined) {
                                        return { r: coord.c, c: coord.r };
                                    }
                                    return coord;
                                });
                            }
                        }
                        state.all_words_paths = transposedPaths;
                    }
                    if (state.previous_all_words_paths && typeof state.previous_all_words_paths === 'object') {
                        const transposedPrevPaths = {};
                        for (const [w, pList] of Object.entries(state.previous_all_words_paths)) {
                            if (Array.isArray(pList)) {
                                transposedPrevPaths[w] = pList.map(coord => {
                                    if (Array.isArray(coord) && coord.length === 2) return [coord[1], coord[0]];
                                    if (coord && typeof coord === 'object' && coord.r !== undefined && coord.c !== undefined && coord.f === undefined) {
                                        return { r: coord.c, c: coord.r };
                                    }
                                    return coord;
                                });
                            }
                        }
                        state.previous_all_words_paths = transposedPrevPaths;
                    }
                }
            }
        }
    } catch (transpositionError) {
        console.error("[Mobile] Transposition failed safely:", transpositionError);
    }
    state._isAlreadyTransposed = true;
    state._isBoardTransposedValue = window.isBoardTransposed;
}


let activeWordsTab = 'found'; // 'found' or 'remaining'
window._cluesShowRemaining = false;
window._cluesLengthFilter = 'ALL';
let validationTimeout = null;
let highlightedSplitWord = null; // Track word for shared highlighting in Split Points
let highlightedFoundWord = null; // Track word from All Words list to highlight finders
window.intermissionTileFilter = null;
let lastRenderedBoardJSON = null;
let lastRenderedGrayed = null;
let lastRenderedRotation = null;
let lastRenderedUserTranspose = null;
let lastRenderedDensityJSON = null;
let hasPlayedIntermissionBell = false; // Flag for next round notification
let hasPlayedIntermissionVibration = false; // Flag for next round vibration alert
let playersFilterMode = 'everyone'; // 'everyone', 'friends', 'me'
let userFriendsCache = [];
let lastSpinnerDataJSON = null; // Detect if parameters have actually changed

// Input Method Tracking
let currentInputMethod = 'mouse';
function updateInputMethod(method) {
    // STRICT GUARD: Only apply/track input method changes DURING an active round
    if (!window.lastGameState || window.lastGameState.state !== 'active') return;
    if (typeof window.lastGameState.time_remaining === 'number' && window.lastGameState.time_remaining <= 0) return;

    if (currentInputMethod === method) return;
    currentInputMethod = method;
    const roomId = getCurrentRoomId();
    if (roomId) {
        fetch(`/room/${roomId}/update_input_method`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ input_method: method })
        }).catch(err => console.error('Failed to update input method:', err));
    }
}

// --- IDLE TRACKING ---
// Reset only on play-page interactions. mousemove excluded. Other tabs do not count.
let lastGameInteractionTime = Date.now();

function resetIdleTimer() {
    lastGameInteractionTime = Date.now();
    try {
        const now = Date.now().toString();
        localStorage.setItem('morpheme_last_active_time', now);
        localStorage.setItem('morpheme_last_active_timestamp', now);
    } catch(e) {}
    // Always clear any stale suppress-notice flags so Session Expired popup is
    // never silenced for an actively playing user.
    if (isOnPlayPage() && window.currentPageId === 'page-play') {
        window._suppressInactivityNotice = false;
        try { sessionStorage.removeItem('morpheme_suppress_inactivity_notice'); } catch(e) {}
    }
}
window.resetIdleTimer = resetIdleTimer;

function isOnPlayPage() {
    const playPage = document.getElementById('page-play');
    if (!playPage) return false;
    if (playPage.classList.contains('active') || window.currentPageId === 'page-play') return true;
    const style = window.getComputedStyle(playPage);
    return style.display !== 'none' && !playPage.classList.contains('hidden');
}
window.isOnPlayPage = isOnPlayPage;

async function ejectToLobby(reason = "inactivity") {
    window.ejectToLobby = ejectToLobby;
    if (window._isEjectingToLobby) {
        console.log(`[play.js] Ejection already in progress (reason: ${reason}). Skipping duplicate call.`);
        return;
    }
    window._isEjectingToLobby = true;
    window._currentLobbyPanel = 'main';
    console.warn(`[play.js] EVICTING USER. Reason: ${reason}`);

    // Capture targetRoomId BEFORE clearing local variables
    const targetRoomId = window.currentRoomId || (typeof getCurrentRoomId === 'function' ? getCurrentRoomId() : null) || localStorage.getItem('last_joined_room');

    // Stop all polling and timer intervals immediately to prevent cascading polls
    stopPolling();
    if (typeof stopDefinitionFireworks === 'function') {
        stopDefinitionFireworks();
    }
    if (timerInterval) {
        clearInterval(timerInterval);
        timerInterval = null;
    }
    if (window._transitionPollTimer) {
        clearInterval(window._transitionPollTimer);
        window._transitionPollTimer = null;
    }
    if (window._intermissionVibrationTimer) {
        clearTimeout(window._intermissionVibrationTimer);
        window._intermissionVibrationTimer = null;
    }
    window.currentRoomId = null;
    window._entryChatRoomId = null;
    window._hiddenEntryChatKeys = null;
    window.lastGameState = null;
    window._predictedRatingChanges = null;
    window._lastGameStateFetchedTime = 0;
    lastGameInteractionTime = Date.now();
    window._wasEverInRoster = false;
    timerFormatIs24h = false;
    window._emptyPlayersPollCount = 0;
    try {
        localStorage.removeItem('last_joined_room');
    } catch(e) {}

    // 1. Notify server immediately so lobby counts decrease and player is removed from room
    if (targetRoomId) {
        try {
            const leavePromise = fetch(`/api/room/${targetRoomId}/leave`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({}),
                keepalive: true
            });
            if (navigator.sendBeacon) {
                try {
                    const blob = new Blob(['{}'], { type: 'application/json' });
                    navigator.sendBeacon(`/api/room/${targetRoomId}/leave`, blob);
                } catch (bErr) {}
            }
            await leavePromise;
        } catch (e) {
            console.error('[play.js] Failed to notify server of leave during ejection:', e);
            if (navigator.sendBeacon) {
                try {
                    const blob = new Blob(['{}'], { type: 'application/json' });
                    navigator.sendBeacon(`/api/room/${targetRoomId}/leave`, blob);
                } catch (bErr) {}
            }
        }
    }

    // Proactively refresh lobby stats so all buttons in Lobby update their counts
    if (typeof window.fetchLobbyStats === 'function') {
        window.fetchLobbyStats('all').catch(() => {});
    }

    // Check if inactivity notice should be suppressed (e.g. deduplication or initial launch)
    let shouldSuppressNotice = false;
    if (reason === "inactivity") {
        try {
            const now = Date.now();

            // 1. Deduplication: Never repeat inactivity notice within 5 minutes
            if (window._lastInactivityNoticeTime && (now - window._lastInactivityNoticeTime < 300000)) {
                shouldSuppressNotice = true;
            }

            // 2. Suppress ONLY if explicitly silenced on cold start launch (not for in-game ejections)
            if (window._initialLaunchSilenced === true) {
                shouldSuppressNotice = true;
            }

            // 3. Deduplication if priority modal is already visible
            if (window._hasPriorityModal && window._lastInactivityNoticeTime && (now - window._lastInactivityNoticeTime < 60000)) {
                shouldSuppressNotice = true;
            }

            if (!shouldSuppressNotice) {
                window._lastInactivityNoticeTime = now;
                window._suppressInactivityNotice = false;
                try { sessionStorage.removeItem('morpheme_suppress_inactivity_notice'); } catch(e) {}
            }
        } catch(e) {}
    }

    if (shouldSuppressNotice) {
        console.log('[play.js] Session Expired notice suppressed.');
        if (window.navigateToPage) window.navigateToPage('lobby');
        else if (window.showPage) window.showPage('page-lobby');
        else window.location.href = '#page-lobby';
        setTimeout(() => { window._isEjectingToLobby = false; }, 500);
        return;
    }

    // 2. Clear ANY other overlays that might block the explanation
    document.querySelectorAll('.modal-overlay, .board-overlay, .results-overlay').forEach(ov => {
        ov.classList.add('hidden');
        ov.style.display = 'none';
    });

    // 3. Build message
    let title = "Session Expired";
    let message = `
        You have been returned to the lobby due to 10 minutes of inactivity. 
        <br><br>
        To keep room slots open for active players, matches are automatically cleared after prolonged idle periods. 
        Feel free to join a new match when you're ready!
    `;

    if (reason === "mobile-cube-restriction") {
        title = "Unsupported Device";
        message = `
            3D Cube mode is not supported on mobile devices. 
            <br><br>
            Please play on a desktop or laptop to enjoy Cube rooms! 
            Feel free to join any other 2D match on your current device.
        `;
    }

    if (reason === "daily_reset") {
        const now = Date.now();
        // DEDUPLICATION: Ensure ONLY ONE NOTICE is shown for the 12:00 AM daily reset (never repeat multiple times)
        const todayKey = new Date().toDateString();
        let alreadyShownToday = (window._shownDailyResetDate === todayKey);
        try {
            if (sessionStorage.getItem('morpheme_shown_daily_reset_date') === todayKey) {
                alreadyShownToday = true;
            }
        } catch(e) {}

        if (alreadyShownToday || (window._lastDailyResetNoticeTime && (now - window._lastDailyResetNoticeTime < 300000))) {
            console.log('[play.js] Daily reset notice suppressed because it was already shown once today.');
            if (window.navigateToPage) window.navigateToPage('lobby');
            else if (window.showPage) window.showPage('page-lobby');
            else window.location.href = '#page-lobby';
            setTimeout(() => { window._isEjectingToLobby = false; }, 500);
            return;
        }
        window._shownDailyResetDate = todayKey;
        window._lastDailyResetNoticeTime = now;
        try {
            sessionStorage.setItem('morpheme_shown_daily_reset_date', todayKey);
        } catch(e) {}

        title = "24-Hour Room Reset (12:00 AM)";
        message = `
            Please wait a minute before returning to the room you were in to see the next round. The 24-hour round has concluded at 12:00 AM midnight. You have been returned to the Lobby while the room resets for the new day.
            <br><br>
            Entering the room again will show you the new round!
        `;
    }

    if (reason === "timeout" || reason.startsWith("timeout:") || reason.startsWith("timeout")) {
        let durationText = "10 minutes";
        let reasonText = "Moderator timeout";
        if (reason.startsWith("timeout:")) {
            const raw = reason.substring(8).trim();
            if (raw.includes('|')) {
                const parts = raw.split('|');
                durationText = parts[0].trim();
                reasonText = parts[1].trim();
            } else {
                durationText = raw;
            }
        }
        title = "Account Timed Out";
        message = `
            You have been returned to the lobby because your account is temporarily timed out from all game rooms.
            <br><br>
            <strong>Reason:</strong> <span style="color: var(--text-primary); font-weight: 600;">${reasonText}</span>
            <br><br>
            <strong>Time Remaining:</strong> <span style="color: #f59e0b; font-size: 1.15rem; font-weight: 700;">${durationText}</span>
            <br><br>
            To keep matches fair and respectful for all players, room access is temporarily restricted during a timeout period.
            <br><br>
            Please wait until your timeout expires before joining another match!
        `;
        if (typeof window.lockAllGameRoomsUI === 'function') {
            window.lockAllGameRoomsUI({
                timed_out: true,
                remaining: durationText,
                reason: reasonText
            });
        }
    }

    // 4. SHOW MODAL FIRST — over whatever page the user is currently on
    console.warn('[eject] Step 4: showing modal. showAlertModal defined?', typeof window.showAlertModal);
    if (window.showAlertModal) {
        window.showAlertModal(title, message, true);
        const modal = document.getElementById('generic-info-modal');
        console.warn('[eject] After showAlertModal: modal.style.display=', modal ? modal.style.display : 'NO MODAL', '_hasPriorityModal=', window._hasPriorityModal);
    } else {
        const modal = document.getElementById('generic-info-modal');
        const titleEl = document.getElementById('generic-modal-title');
        const bodyEl = document.getElementById('generic-modal-body');
        if (modal && titleEl && bodyEl) {
            titleEl.textContent = title;
            bodyEl.innerHTML = `<p style="padding: 30px; text-align: center; color: var(--text-primary);">${message}</p>`;
            modal.classList.remove('hidden');
            modal.style.display = 'flex';
            modal.style.zIndex = '100001';
            console.warn('[eject] Fallback modal shown. display=', modal.style.display);
        } else {
            console.error('[eject] CRITICAL: Neither showAlertModal nor generic-info-modal found!');
        }
    }

    // 5. Navigate to lobby — use 100ms delay to give the browser time to paint the modal
    //    before the page transition. The modal is position:fixed z-index:100001 so it
    //    overlays the lobby page, but we need at least one paint frame first.
    setTimeout(() => {
        console.warn('[eject] Step 5: navigating to lobby');
        const modalCheck = document.getElementById('generic-info-modal');
        console.warn('[eject] Pre-navigation modal state: display=', modalCheck ? modalCheck.style.display : 'NO MODAL', 'hidden?', modalCheck ? modalCheck.classList.contains('hidden') : 'N/A');
        if (window.navigateToPage) window.navigateToPage('lobby');
        else if (window.showPage) window.showPage('page-lobby');
        else window.location.href = '#page-lobby';
        const modalAfter = document.getElementById('generic-info-modal');
        console.warn('[eject] Post-navigation modal state: display=', modalAfter ? modalAfter.style.display : 'NO MODAL', 'hidden?', modalAfter ? modalAfter.classList.contains('hidden') : 'N/A');
        if (typeof window.fetchLobbyStats === 'function') {
            window.fetchLobbyStats('all').catch(() => {});
        }
        window._isEjectingToLobby = false;
    }, 100);
}

// Reset idle timer only on interactions that happen WHILE on the Play page.
// Nav button clicks and interactions on other tabs (Tools, Profile, etc.) do NOT count.
// mousemove intentionally excluded — fires constantly on desktop, masking true idle.
let lastTouchTime = 0;

document.addEventListener('mousedown', (e) => {
    if (Date.now() - lastTouchTime < 1500) return; // ignore ghost mouse from touch
    // Only switch input method to mouse if clicking on an actual board cell during an active round
    const isBoardCell = e.target && (e.target.classList.contains('board-cell') || (typeof e.target.closest === 'function' && e.target.closest('.board-cell')));
    if (isBoardCell) {
        updateInputMethod('mouse');
    }
    if (isOnPlayPage() && window.currentPageId === 'page-play') resetIdleTimer();
    else lastGameInteractionTime = Date.now();
}, true);

document.addEventListener('touchstart', (e) => {
    lastTouchTime = Date.now();
    // Only switch input method to touch if touching an actual board cell during an active round
    const isBoardCell = e.target && (e.target.classList.contains('board-cell') || (typeof e.target.closest === 'function' && e.target.closest('.board-cell')));
    if (isBoardCell) {
        updateInputMethod('touch');
    }
    if (isOnPlayPage() && window.currentPageId === 'page-play') resetIdleTimer();
    else lastGameInteractionTime = Date.now();
}, true);

document.addEventListener('keydown', (e) => {
    if (window.isPopupVisible) {
        e.preventDefault();
        e.stopPropagation();
        return;
    }
    // If the event target is an INPUT or TEXTAREA, only toggle to keyboard if it's the game word-input!
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) {
        if (e.target.id !== 'word-input') {
            return;
        }
    }
    updateInputMethod('keyboard');
    if (isOnPlayPage() && window.currentPageId === 'page-play') resetIdleTimer();
    else lastGameInteractionTime = Date.now();
}, true);

// Check for idle logout every 5 seconds.
// Applies when the user is on the Play page and has been idle for 10 minutes.
setInterval(() => {
    if (!isOnPlayPage()) {
        return;
    }
    const roomId = typeof getCurrentRoomId === 'function' ? getCurrentRoomId() : window.currentRoomId;
    if (!roomId) return;

    // EXEMPTION: No idle limit for 24h rooms or spectators
    const rStr = String(roomId || (window.lastGameState && window.lastGameState.room_id) || '');
    const is24h = rStr.includes('24h') || rStr.includes('86400') || (window.lastGameState && ((window.lastGameState.time_limit >= 7200) || window.lastGameState.game_type === '24h'));
    if (is24h || window.isSpectatorMode) return;

    const idleMs = Date.now() - lastGameInteractionTime;
    if (idleMs >= 10 * 60 * 1000) { // 10 minutes
        console.warn('[play.js] 10m idle from Play page (' + Math.round(idleMs/1000) + 's). EVICTING.');
        ejectToLobby("inactivity");
    }
}, 5000);

function getCurrentRoomId() {
    let rid = window.currentRoomId;
    if (!rid && window.lastGameState && window.lastGameState.room_id) {
        rid = window.lastGameState.room_id;
    }
    if (!rid) {
        // Fallback 1: URL path /room/xyz
        const m = window.location.pathname.match(/\/room\/([^\/]+)/);
        if (m) rid = m[1];
    }
    if (!rid) {
        // Fallback 2: localStorage
        rid = localStorage.getItem('last_joined_room');
    }
    return rid || null;
}

// Expose for lobby.js to call
window.startGamePolling = function () {
    console.log('[play.js] window.startGamePolling called');
    
    const isTournamentActive = !!localStorage.getItem('tournament_play_active');
    const isPrivateActive = !!localStorage.getItem('private_match_active');
    
    if (isTournamentActive) {
        if (!isTournamentPlay || !window.lastGameState) {
            initTournamentPlay();
        } else {
            console.log('[play.js] Returning to active tournament round. Preserving board and state.');
            setTimeout(checkBoardOverflow, 50);
        }
        return;
    }
    
    if (isPrivateActive) {
        if (!isPrivateMatchPlay || !window.lastGameState) {
            initPrivateMatchPlay();
        } else {
            console.log('[play.js] Returning to active private match. Preserving board and state.');
            setTimeout(checkBoardOverflow, 50);
        }
        return;
    }
    
    isTournamentPlay = false;
    isPrivateMatchPlay = false;
    startPolling();
};

let joinAttemptCount = 0; // Track initial join attempts to avoid race-condition kickouts

window.stopGamePolling = function () {
    stopPolling();
};

/**
 * ensureLoadingCardStyles() — all styles are now in play.css as static rules.
 * Kept as a no-op stub so existing call sites don't break.
 */
function ensureLoadingCardStyles() {
    const boardEl = document.getElementById('game-board');
    const isMobile = (window.innerWidth <= 992) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent || '') || document.body.classList.contains('is-mobile');
    if (boardEl) {
        boardEl.className = 'game-board-loading';
        boardEl.style.removeProperty('--board-cols');
        boardEl.style.removeProperty('--board-rows');
        boardEl.style.setProperty('display', 'flex', 'important');
        boardEl.style.setProperty('flex-direction', 'column', 'important');
        boardEl.style.setProperty('align-items', 'center', 'important');
        boardEl.style.setProperty('justify-content', 'flex-start', 'important');
        boardEl.style.setProperty('grid-template-columns', 'none', 'important');
        boardEl.style.setProperty('grid-template-rows', 'none', 'important');
        boardEl.style.setProperty('grid-column', 'auto', 'important');
        boardEl.style.setProperty('grid-row', 'auto', 'important');
        boardEl.style.setProperty('width', isMobile ? 'calc(100% - 24px)' : '100%', 'important');
        boardEl.style.setProperty('max-width', isMobile ? '480px' : '640px', 'important');
        boardEl.style.setProperty('height', 'auto', 'important');
        boardEl.style.setProperty('min-height', '0', 'important');
        boardEl.style.setProperty('flex-shrink', '0', 'important');
        boardEl.style.setProperty('position', 'relative', 'important');
        boardEl.style.setProperty('z-index', '1', 'important');
        boardEl.style.setProperty('overflow', 'hidden', 'important');
        boardEl.style.setProperty('margin', isMobile ? '8px auto 12px auto' : '12px auto', 'important');
        boardEl.style.setProperty('padding', '0', 'important');
        boardEl.style.setProperty('background', 'transparent', 'important');
        boardEl.style.setProperty('border', 'none', 'important');
        boardEl.style.setProperty('box-sizing', 'border-box', 'important');
    }
    const boardPanel = boardEl ? boardEl.closest('.board-panel') : null;
    if (boardPanel) {
        boardPanel.classList.remove('full-bleed-mobile');
    }
}

window.fetchInstantBoard = async function() {
    const rId = window.currentRoomId || (typeof getCurrentRoomId === 'function' ? getCurrentRoomId() : null) || localStorage.getItem('last_joined_room');
    if (!rId) return;
    try {
        const btn = document.getElementById('btn-instant-board');
        if (btn) btn.textContent = '⚡ Loading Instant Board...';
        const res = await fetch(`/api/room/${rId}/instant-board`, { method: 'POST', cache: 'no-store' });
        if (res.ok) {
            if (typeof window.pollRoomState === 'function') {
                window.pollRoomState();
            }
        }
    } catch(e) {
        console.error('[play.js] fetchInstantBoard error:', e);
    }
};

window.bailoutToLobby = function() {
    if (window.boardLoadingInterval) {
        clearInterval(window.boardLoadingInterval);
        window.boardLoadingInterval = null;
    }
    window._boardLoadingStartTime = null;
    window._autoInstantTriggered = null;
    window._currentLobbyPanel = 'main';
    if (typeof window.leaveCurrentRoom === 'function') {
        window.leaveCurrentRoom().catch(() => {});
    }
    if (typeof window.showPage === 'function') {
        window.showPage('page-lobby');
    } else if (typeof window.navigateToPage === 'function') {
        window.navigateToPage('lobby');
    }
};

function clearGameUIAndCache() {
    console.log('[play.js] Clearing Game UI and Caches from previous match');
    resetIdleTimer();
    
    const tripleMusic = document.getElementById('triple-music');
    if (tripleMusic && !tripleMusic.paused) {
        tripleMusic.pause();
    }
    window._tripleMusicActiveRound = false;
    window._tripleMusicSessionActive = false;
    if (typeof BoardAudio !== 'undefined' && typeof BoardAudio.suspend === 'function') {
        BoardAudio.suspend();
    }
    window.lastGameState = null;
    window._predictedRatingChanges = null;
    window.lastDisplayAllWordsArgs = null;
    window.lastRenderedStateJSON = null;
    window.lastRenderedBoardJSON = null;
    window.lastPlayersHtml = null;
    lastPlayersHtml = null;
    window.lastSubmittedWordsHtml = null;
    lastSubmittedWordsHtml = null;
    window.lastFcfsWordsHtml = null;
    lastFcfsWordsHtml = null;
    window.lastRemainingWordsHtml = null;
    lastRemainingWordsHtml = null;
    window.lastCluesWordsHtml = null;
    lastCluesWordsHtml = null;
    window.lastPreviousWordsHtml = null;
    lastPreviousWordsHtml = null;
    window.lastScoreSumHtml = null;
    lastScoreSumHtml = null;
    window._wasEverInRoster = false;
    window.selectedAllWordsDict = 'all';
    window.selectedAllWordsLength = 'all';
    window.selectedAllWordsOrder = 'alphabetical';
    window.allWordsSortMode = 'alphabetical';
    window.lastIntermissionRoundId = null;
    if (window._intermissionRandomOrderMap) {
        window._intermissionRandomOrderMap.clear();
    }
    if (typeof cleanupGuessingPopup === 'function') cleanupGuessingPopup();
    wrongGuessesOnBoardCount = 0;
    stopBounceFormat();
    stopRotatingLetters();
    
    if (typeof mouseState !== 'undefined' && mouseState) {
        mouseState.isDown = false;
        mouseState.selectedPath = [];
        mouseState.visitedCells = new Set();
    }
    window._pendingBoardRender = null;
    
    // Reset local module render caches to force re-render on next entry
    lastRenderedBoardJSON = null;
    lastRenderedGrayed = null;
    lastRenderedRotation = null;
    lastRenderedUserTranspose = null;
    lastRenderedDensityJSON = null;
    
    // Reset all round-specific and mode-specific word/score lists
    privateMatchWords = [];
    privateMatchScore = 0;
    tournamentWords = [];
    tournamentScore = 0;
    selectedPlayerUsername = null;
    playersFilterMode = 'everyone';
    document.body.classList.remove('hide-player-filter-buttons');

    const timerVal = document.getElementById('timer-value');
    if (timerVal) {
        timerVal.classList.remove('low-time-warning');
        timerVal.style.removeProperty('color');
        timerVal.style.color = '';
    }
    const boardPanelEl = document.getElementById('play-panel-board') || document.querySelector('.board-panel');
    if (boardPanelEl) boardPanelEl.classList.remove('low-time-warning');
    const headerEl = document.querySelector('.play-header');
    if (headerEl) headerEl.classList.remove('low-time-warning');
    
    // 2. Reset DOM elements to clean placeholders
    document.querySelectorAll('.tab-content').forEach(tc => {
        tc.style.removeProperty('display');
    });

    const tabsContainer = document.getElementById('words-tabs-container');
    if (tabsContainer) {
        tabsContainer.style.display = 'flex';
    }

    const wordsList = document.getElementById('submitted-words-list');
    if (wordsList) {
        wordsList.innerHTML = '<p class="placeholder">Game active - Waiting for words...</p>';
    }
    
    const wordsStats = document.getElementById('words-stats');
    if (wordsStats) {
        wordsStats.textContent = '';
    }
    
    const wordInput = document.getElementById('word-input');
    if (wordInput) {
        wordInput.value = '';
        wordInput.disabled = false;
        wordInput.style.backgroundColor = '';
    }
    
    if (typeof clearDefinitionPanel === 'function') {
        clearDefinitionPanel();
    } else {
        const defContent = document.getElementById('definition-content');
        if (defContent) {
            defContent.innerHTML = '<p class="placeholder">Select a word to see its definition.</p>';
        }
    }
    
    const boardEl = document.getElementById('game-board');
    if (boardEl) {
        ensureLoadingCardStyles();
        boardEl.innerHTML = `
            <div class="loading-container">
                <div class="glow-spinner"></div>
                <div class="glow-title">Establishing Server Connection…</div>
                <div class="status-ticker">[PROCESSING] Connecting to Morpheme server…</div>
                <div class="why-text">Preparing your game room</div>
            </div>
        `;
    }
    
    const chatBox = document.getElementById('chat-messages');
    if (chatBox) {
        chatBox.innerHTML = '';
    }
}
window.clearGameUIAndCache = clearGameUIAndCache;

function startPolling() {
    console.log('[play.js] Starting Game Polling - Resetting Join Counter');
    joinAttemptCount = 0; // Reset counter for new room entry
    window._wasEverInRoster = false; // Reset roster flag to prevent instantaneous eviction on re-entry
    hasPlayedIntermissionBell = false;
    hasPlayedIntermissionVibration = false;
    if (typeof window.closeNotepadPopup === 'function') {
        window.closeNotepadPopup();
    }
    resetIdleTimer();
    
    if (pollInterval) {
        clearInterval(pollInterval);
    }

    // ONLY clear UI and cache if we are actually switching rooms or if we don't have a lastGameState!
    const activeRoomId = getCurrentRoomId();
    const isSameRoom = window.lastGameState && (window.lastGameState.room_id === activeRoomId);

    if (!isSameRoom) {
        clearGameUIAndCache();
        if (activeRoomId && activeRoomId.startsWith('practice_')) {
            window.isSpectatorMode = false;
        }
    } else {
        console.log('[play.js] Returning to same active room. Preserving board and state.');
        if (window.lastGameState) {
            updateGameState(window.lastGameState);
        }
    }
    
    isPrivateMatchPlay = false;
    isTournamentPlay = false;
    
    // Initial fetch to ensure we have state immediately
    updateGameState();
    
    // Setup pulse for subsequent polls (Dynamic based on visibility)
    refreshPollInterval();
}

function refreshPollInterval() {
    if (pollInterval) {
        clearInterval(pollInterval);
        pollInterval = null;
    }
    
    // Do not poll while page is hidden to avoid creating dead TCP sockets in mobile Safari
    if (document.hidden) {
        return;
    }
    
    let delay = 1000;
    // Speed up polling significantly when transitioning or when intermission is about to end
    if (window.lastGameState && window.lastGameState.state === 'waiting') {
        delay = 500;
    }

    pollInterval = setInterval(() => { _rl('poll'); updateGameState(); }, delay);
}

function setTimerWaitingState(isWaiting) {
    const timerVal = document.getElementById('timer-value');
    const timerLabel = document.querySelector('.timer-label');
    const timerDisp = timerVal ? timerVal.closest('.timer-display') : document.querySelector('.timer-display');
    if (timerDisp) {
        timerDisp.classList.toggle('timer-waiting', !!isWaiting);
    }
    if (isWaiting) {
        if (timerVal) {
            timerVal.classList.remove('low-time-warning');
            timerVal.style.removeProperty('color');
            timerVal.style.color = '';
            if (!timerVal.innerHTML.includes('WAIT')) {
                timerVal.innerHTML = 'WAIT<span class="wait-dot">.</span><span class="wait-dot">.</span><span class="wait-dot">.</span>';
                
                // Force animation restart on next frame to ensure it runs on mobile wake-up
                requestAnimationFrame(() => {
                    timerVal.querySelectorAll('.wait-dot').forEach((el, index) => {
                        el.style.animation = 'none';
                        void el.offsetHeight; // trigger reflow
                        el.style.animation = `wait-bounce 1.4s infinite ease-in-out`;
                        el.style.animationDelay = `${index * 0.2}s`;
                    });
                });
            }
        }
        if (timerLabel) {
            const currentState = (window.lastGameState && window.lastGameState.state) || 'active';
            const expectedLabel = (currentState === 'intermission' || currentState === 'waiting') ? "Next Round:" : "Time:";
            if (timerLabel.textContent !== expectedLabel) {
                timerLabel.textContent = expectedLabel;
            }
        }
    } else {
        if (window._waitGraceTimeout) {
            clearTimeout(window._waitGraceTimeout);
            window._waitGraceTimeout = null;
        }
        const currentState = (window.lastGameState && window.lastGameState.state) || 'active';
        const expectedLabel = (currentState === 'intermission' || currentState === 'waiting') ? "Next Round:" : "Time:";
        if (timerLabel && timerLabel.textContent !== expectedLabel) {
            timerLabel.textContent = expectedLabel;
        }
        if (timerVal && (timerVal.innerHTML.includes('WAIT') || timerVal.textContent.includes('WAIT') || timerVal.textContent === '...')) {
            let fallbackDisp = window._lastTimerDisplay;
            if (!fallbackDisp && window.lastGameState && typeof window.lastGameState.time_remaining === 'number' && window.lastGameState.time_remaining > 0) {
                const sRem = Math.ceil(window.lastGameState.time_remaining);
                const m = Math.floor(sRem / 60);
                const s = sRem % 60;
                fallbackDisp = `${m}:${s.toString().padStart(2, '0')}`;
            }
            timerVal.textContent = fallbackDisp || "0:00";
            timerVal.style.fontVariantNumeric = 'tabular-nums';
        }
    }
}

// Global Visibility Listener to handle battery management
// Unified Mobile/Desktop Wake-Up Handler
let _lastResumeWakeUpTime = 0;
function handleResumeWakeUp(source) {
    if (document.hidden) return;
    if (!isOnPlayPage()) return;
    const now = Date.now();
    // Debounce rapid successive events (visibilitychange + focus + pageshow often fire within 50ms on mobile)
    if (now - _lastResumeWakeUpTime < 300) {
        console.log(`[play.js] Ignoring duplicate wake-up event from ${source} (${now - _lastResumeWakeUpTime}ms since last wake-up).`);
        return;
    }
    _lastResumeWakeUpTime = now;
    window._resumeT0 = now;
    window._hiddenFor = window._hiddenAtMs ? (now - window._hiddenAtMs) : '?';
    window._resumeLogPending = true;
    _rl('resume:' + source);
    setTimeout(() => _flushResumeLog('timeout45s'), 45000);
    console.log(`[play.js] Processing resume wake-up from ${source}.`);

    const lastActiveStored = parseInt(localStorage.getItem('morpheme_last_active_time') || localStorage.getItem('morpheme_last_active_timestamp') || '0', 10);
    const idleGap = Math.max(now - lastGameInteractionTime, lastActiveStored > 0 ? (now - lastActiveStored) : 0);

    if (isOnPlayPage()) {
        const activeRoomId = typeof getCurrentRoomId === 'function' ? getCurrentRoomId() : window.currentRoomId;
        const rStr = String(activeRoomId || (window.lastGameState && window.lastGameState.room_id) || '');
        const is24h = rStr.includes('24h') || rStr.includes('86400') || (window.lastGameState && ((window.lastGameState.time_limit >= 7200) || window.lastGameState.game_type === '24h'));

        // IDLE EVICTION ON RETURN: If idle for >= 10m while in a non-24h game room (and not a spectator), eject immediately to lobby!
        if (activeRoomId && !is24h && !window.isSpectatorMode && idleGap >= 10 * 60 * 1000) {
            console.warn('[play.js] Wake-up after ' + Math.round(idleGap / 1000) + 's (>= 10m). Ejecting to lobby for inactivity.');
            ejectToLobby("inactivity");
            return;
        }
    }

    lastGameInteractionTime = now;
    try {
        const nowStr = now.toString();
        localStorage.setItem('morpheme_last_active_time', nowStr);
        localStorage.setItem('morpheme_last_active_timestamp', nowStr);
    } catch(e) {}

    if (!isOnPlayPage()) {
        return;
    }

    // Force-abort any stale/stuck in-flight fetch and release lock to prevent queue clogging
    if (window._activeStateFetchController) {
        console.log('[play.js] Wake-up: Aborting stale in-flight state fetch.');
        try { window._activeStateFetchController.abort(); } catch(e) {}
        window._activeStateFetchController = null;
    }
    _activeUpdateGameStatePromise = null;
    window._activeUpdateGameStatePromise = null;
    isFetchingState = false;
    lastStateFetchTime = 0;
    window.lastRenderedStateJSON = null; // Force full DOM re-render on wake-up
    window._lastLocalTimerTickTime = now; // Reset timer tick anchor to avoid false thaw gap trigger

    if (typeof window.triggerMobileFullscreen === 'function') {
        window.triggerMobileFullscreen(true);
    }
    if (typeof window.syncThemeColorMeta === 'function') {
        window.syncThemeColorMeta();
    }

    // TOURNAMENT MODE: Handle resume separately
    if (isTournamentPlay) {
        const nowSec = Date.now() / 1000;
        if (localEndTime && localEndTime > nowSec) {
            if (timerInterval) clearInterval(timerInterval);
            timerInterval = setInterval(() => {
                const diff = Math.max(0, Math.ceil(localEndTime - (Date.now() / 1000)));
                updateSpecialMatchTimer(diff);
                if (diff <= 0) {
                    clearInterval(timerInterval);
                    finishTournamentTurn();
                }
            }, 1000);
            const initialDiff = Math.max(0, Math.ceil(localEndTime - nowSec));
            updateSpecialMatchTimer(initialDiff);
        } else if (localEndTime) {
            console.log('[play.js] Tournament timer expired while hidden. Finishing turn.');
            if (timerInterval) clearInterval(timerInterval);
            finishTournamentTurn();
        } else {
            setTimerWaitingState(true);
        }
        return;
    }

    // PRIVATE MATCH MODE: Handle resume separately
    if (isPrivateMatchPlay) {
        const activeMatch = JSON.parse(localStorage.getItem('private_match_active'));
        const endTime = activeMatch ? activeMatch.end_time : null;
        const nowSec = Date.now() / 1000;
        if (endTime && endTime > nowSec) {
            startPrivateMatchTimer(endTime);
        } else if (endTime) {
            console.log('[play.js] Private match timer expired while hidden. Finishing turn.');
            if (timerInterval) clearInterval(timerInterval);
            finishPrivateMatchTurn();
        } else {
            setTimerWaitingState(true);
        }
        return;
    }

    // Instant Feedback:
    // If the timer is still active, tick it immediately.
    // If expired while away, show smooth waiting indicator without jarring freeze
    const nowSec = Date.now() / 1000;
    if (localEndTime && localEndTime > nowSec) {
        if (!timerInterval) {
            timerInterval = setInterval(updateLocalTimer, 100);
        }
        updateLocalTimer();
    } else {
        if (timerInterval) {
            clearInterval(timerInterval);
            timerInterval = null;
        }
        if (window._waitGraceTimeout) {
            clearTimeout(window._waitGraceTimeout);
            window._waitGraceTimeout = null;
        }
        setTimerWaitingState(true);
    }

    // Flag wake-up fetch to enable fast socket-thaw detection
    window._isWakeUpFetch = true;
    window._wakeRetryCount = 0;
    updateGameState();
    refreshPollInterval();
}

// Global Visibility Listener to handle battery management
document.addEventListener('visibilitychange', () => {
    if (!document.hidden) {
        if (isOnPlayPage()) {
            handleResumeWakeUp('visibilitychange');
        }
    } else {
        if (!isOnPlayPage()) return;
        // Tab hidden: Enter battery-saving mode
        console.log('[play.js] Tab hidden: Entering battery-saving mode.');
        _rl('hidden');
        window._hiddenAtMs = Date.now();
        refreshPollInterval();

        // Pause the high-frequency timer interval while hidden
        if (timerInterval) {
            clearInterval(timerInterval);
            timerInterval = null;
        }
    }
});

// Window Focus Listener: Provides robust mobile wake-up when focus is gained
window.addEventListener('focus', () => {
    if (!document.hidden && isOnPlayPage()) {
        handleResumeWakeUp('focus');
    }
});

// Window Pageshow Listener: Mobile bfcache & tab thaw
window.addEventListener('pageshow', () => {
    if (!document.hidden && isOnPlayPage()) {
        handleResumeWakeUp('pageshow');
    }
});

// Pointerdown Listener: Instant wake-up on first user touch if returning from idle/freeze
window.addEventListener('pointerdown', () => {
    if (document.hidden || !isOnPlayPage()) return;
    const now = Date.now();
    if (now - _lastResumeWakeUpTime > 1500 && (now - lastStateFetchTime > 3000 || !timerInterval)) {
        handleResumeWakeUp('pointerdown');
    }
}, { passive: true });

function stopPolling() {
    if (window._activeStateFetchController) {
        try { window._activeStateFetchController.abort(); } catch (e) {}
        window._activeStateFetchController = null;
    }
    if (pollInterval) {
        clearInterval(pollInterval);
        pollInterval = null;
    }
    if (timerInterval) {
        clearInterval(timerInterval);
        timerInterval = null;
    }
    if (window._transitionPollTimer) {
        clearInterval(window._transitionPollTimer);
        window._transitionPollTimer = null;
    }
    if (window.boardLoadingInterval) {
        clearInterval(window.boardLoadingInterval);
        window.boardLoadingInterval = null;
    }
    if (window.rotatingLettersInterval) {
        clearInterval(window.rotatingLettersInterval);
        window.rotatingLettersInterval = null;
    }
    if (window._intermissionVibrationTimer) {
        clearTimeout(window._intermissionVibrationTimer);
        window._intermissionVibrationTimer = null;
    }
    timerFormatIs24h = false;
}

// --- Resume diagnostics (ring buffer, flushed to server via beacon after a wake-up) ---
window._evLog = window._evLog || [];
function _rl(msg) {
    try {
        window._evLog.push([Date.now(), msg]);
        if (window._evLog.length > 60) window._evLog.shift();
    } catch (e) {}
}
function _flushResumeLog(reason) {
    if (!window._resumeLogPending) return;
    window._resumeLogPending = false;
    try {
        const t0 = window._resumeT0 || Date.now();
        const lines = window._evLog.filter(e => e[0] >= t0 - 20000).map(e => `${e[1]}@${e[0] - t0}`);
        const payload = `[Client-Diag] reason=${reason} hiddenFor=${window._hiddenFor || '?'}ms ${lines.join(' | ')}`;
        if (navigator.sendBeacon) navigator.sendBeacon('/api/client-diag', payload);
    } catch (e) {}
}

// Hedged fetch: on wake-up, launch staggered parallel requests so that if one socket/stream hangs,
// a fresh parallel request answers immediately. Whichever request resolves first wins.
function hedgedFetchRoomState(urlBuilder, staggerMs = 400, maxParallel = 3, overallMs = 8000, perAttemptMs = 4000) {
    return new Promise((resolve, reject) => {
        const controllers = [];
        let done = false, launched = 0, failures = 0, timer = null, overall = null;
        const finish = (fn, val, winner) => {
            if (done) return;
            done = true;
            if (timer) clearInterval(timer);
            if (overall) clearTimeout(overall);
            controllers.forEach(c => { if (c !== winner) { try { c.abort(); } catch (e) {} } });
            fn(val);
        };
        const check = () => {
            if (!done && launched >= maxParallel && failures >= launched) finish(reject, new Error('all hedged requests failed'));
        };
        const launch = () => {
            if (done || launched >= maxParallel) return;
            launched++;
            const c = new AbortController();
            controllers.push(c);
            const t0 = Date.now() / 1000;
            const idx = launched;
            _rl('launch' + idx);

            const attemptTimer = setTimeout(() => {
                if (!done) {
                    _rl('to' + idx);
                    try { c.abort(); } catch (e) {}
                }
            }, perAttemptMs);

            // Attempts 2+ go to an alternate origin (port 8443) so the browser opens a FRESH connection
            // instead of queueing behind a silently-dead HTTP/2 connection after a mobile wake-up.
            let _u = urlBuilder();
            let _opts = { cache: 'no-store', signal: c.signal };
            if (idx >= 2 && location.hostname === 'morpheme.games') {
                _u = 'https://morpheme.games:8443' + _u;
                _opts.credentials = 'include';
                _opts.mode = 'cors';
            }
            fetch(_u, _opts).then(r => {
                clearTimeout(attemptTimer);
                _rl('resp' + idx + ':' + (r ? r.status : '?'));
                if (r && (r.ok || r.status === 401 || r.status === 403 || r.status === 404)) {
                    r._tBefore = t0;
                    finish(resolve, r, c);
                } else {
                    failures++;
                    check();
                }
            }).catch((e) => {
                clearTimeout(attemptTimer);
                _rl('err' + idx + ':' + (e && e.name));
                failures++;
                check();
            });
        };
        timer = setInterval(launch, staggerMs);
        overall = setTimeout(() => finish(reject, new Error('hedged fetch timed out')), overallMs);
        launch();
    });
}

// Dedicated helper to fetch room state with timeout, allowing rapid recovery from dead socket connections
async function fetchRoomStateWithTimeout(url, options = {}, timeoutMs = 4000) {
    if (window._activeStateFetchController) {
        try {
            window._activeStateFetchController.abort();
        } catch (e) {}
    }
    const controller = new AbortController();
    window._activeStateFetchController = controller;
    const id = setTimeout(() => {
        try {
            controller.abort();
        } catch (e) {}
    }, timeoutMs);
    try {
        const response = await fetch(url, { ...options, signal: controller.signal });
        clearTimeout(id);
        if (window._activeStateFetchController === controller) {
            window._activeStateFetchController = null;
        }
        return response;
    } catch (error) {
        clearTimeout(id);
        if (window._activeStateFetchController === controller) {
            window._activeStateFetchController = null;
        }
        throw error;
    }
}

let lastStateFetchTime = 0;
let isFetchingState = false;
window._activeStateFetchController = null;
let _activeUpdateGameStatePromise = null;

async function updateGameState(incomingState = null) {
    if (incomingState) {
        return _doUpdateGameState(incomingState);
    }
    if (_activeUpdateGameStatePromise) {
        return _activeUpdateGameStatePromise;
    }
    _activeUpdateGameStatePromise = (async () => {
        try {
            return await _doUpdateGameState(null);
        } finally {
            _activeUpdateGameStatePromise = null;
        }
    })();
    return _activeUpdateGameStatePromise;
}

async function _doUpdateGameState(incomingState = null) {
    if (!isOnPlayPage()) {
        stopPolling();
        return;
    }

    if (isTournamentPlay || localStorage.getItem('tournament_play_active') || isPrivateMatchPlay || localStorage.getItem('private_match_active')) {
        console.log('[play.js] updateGameState: Discarding poll update because a match session is active');
        return;
    }

    const roomId = (incomingState && incomingState.room_id) || getCurrentRoomId();
    if (!roomId) {
        return;
    }

    // Micro-debounce to prevent duplicate parallel fetches
    const now = Date.now();
    const minDebounce = window._rapidTransitionPolling ? 40 : 150;
    if (!incomingState && now - lastStateFetchTime < minDebounce) {
        console.log('[play.js] updateGameState: Suppressing duplicate concurrent state fetch.');
        return;
    }
    if (!incomingState) {
        if (isFetchingState) {
            console.log('[play.js] updateGameState: Fetch already in progress. Skipping.');
            return;
        }
        isFetchingState = true;
        lastStateFetchTime = now;
    }

    let didRenderRoomView = false;
    try {
        let state;
        let tBefore = null;
        let tAfter = null;
        if (incomingState) {
            if (incomingState.room_id && incomingState.room_id !== roomId) {
                console.log(`[play.js] updateGameState: Discarding incomingState for wrong room (${incomingState.room_id} vs current ${roomId})`);
                return;
            }
            state = incomingState;
            window._lastGameStateFetchedTime = Date.now();
        } else {
            // Fetch authoritative room state with mobile socket-thaw retry
            let response;
            const isWakeUpThaw = !!window._isWakeUpFetch;
            const idleSec = Math.max(0, Math.floor((Date.now() - (lastGameInteractionTime || Date.now())) / 1000));
            const wakeParam = (window._isWakeUpFetch ? '&wake_up=1' : '') + ((document.hidden && !window._isWakeUpFetch) ? '&bg=1' : '') + `&idle=${idleSec}`;
            window._isWakeUpFetch = false;
            if (isWakeUpThaw) {
                try {
                    response = await hedgedFetchRoomState(() => `/api/room/${roomId}/state?_t=${Date.now()}${wakeParam}`);
                    window._wakeRetryCount = 0;
                    _rl('won wake=' + (wakeParam.includes('wake_up') ? 1 : 0));
                    _flushResumeLog('ok');
                    tBefore = response._tBefore || (Date.now() / 1000);
                } catch (err) {
                    console.log(`[play.js] Hedged wake-up state fetch failed (${err.message}). Retrying immediately.`);
                    _rl('wake-retry');
                    window._wakeRetryCount = (window._wakeRetryCount || 0) + 1;
                    if (window._wakeRetryCount <= 3) {
                        setTimeout(() => {
                            if (document.hidden || !isOnPlayPage()) return;
                            if (window._activeStateFetchController) {
                                try { window._activeStateFetchController.abort(); } catch (e) {}
                                window._activeStateFetchController = null;
                            }
                            _activeUpdateGameStatePromise = null;
                            isFetchingState = false;
                            window._isWakeUpFetch = true;
                            lastStateFetchTime = 0;
                            updateGameState();
                        }, 1500);
                    }
                    return;
                }
            } else {
            for (let attempt = 0; attempt < 2; attempt++) {
                try {
                    tBefore = Date.now() / 1000;
                    const timeoutLimit = 4000;
                    response = await fetchRoomStateWithTimeout(`/api/room/${roomId}/state?_t=${Date.now()}${wakeParam}`, { cache: 'no-store' }, timeoutLimit);
                    if (response && response.ok) break;
                } catch (err) {
                    if (attempt === 0) {
                        console.warn(`[play.js] Initial state fetch failed (${err.message}), retrying in 50ms for socket thaw...`);
                        await new Promise(r => setTimeout(r, 50));
                        continue;
                    }
                    console.log(`[play.js] State fetch timed out or failed (${err.message}). Retrying on next poll tick.`);
                    return;
                }
            }
            }
            
            // Check if user left or switched rooms while the network fetch was in-flight
            let activeRoomId = getCurrentRoomId();
            if (activeRoomId !== roomId) {
                console.log(`[play.js] updateGameState: User left or switched rooms (current: ${activeRoomId}, target: ${roomId}) while fetch was in-flight. Ignoring response.`);
                return;
            }

            if (!response.ok) {
                if (response.status === 404 || response.status === 403 || response.status === 401) {
                    let errorMsg = "";
                    let errData = {};
                    try {
                        errData = await response.json();
                        errorMsg = errData.error || "";
                    } catch(e) {}

                    if (errData && (errData.banned || errData.is_banned || errorMsg.toLowerCase().includes('banned'))) {
                        stopPolling();
                        window.currentRoomId = null;
    window._entryChatRoomId = null;
    window._hiddenEntryChatKeys = null;
                        try { localStorage.removeItem('last_joined_room'); } catch(e) {}
                        const banMsg = errData.error || 'Your account has been permanently banned from Morpheme.';
                        if (typeof window.showAlertModal === 'function') {
                            window.showAlertModal('Account Banned', banMsg);
                        } else {
                            alert(banMsg);
                        }
                        setTimeout(() => {
                            window.location.href = '/';
                        }, 2000);
                        return;
                    }

                    if (errData && (errData.reason === 'daily_reset' || errorMsg.toLowerCase().includes('daily room reset') || errorMsg.toLowerCase().includes('daily_reset'))) {
                        ejectToLobby("daily_reset");
                        return;
                    }

                    if (errData && (errData.timed_out || (errData.reason && errData.reason.startsWith('timeout')) || errorMsg.toLowerCase().includes('timed out'))) {
                        const reason = errData.reason || (errorMsg ? 'timeout:' + errorMsg : 'timeout');
                        ejectToLobby(reason);
                        return;
                    }

                    const isDescriptiveInactivity = errorMsg.toLowerCase().includes('inactivity') || 
                                                    errorMsg.toLowerCase().includes('removed') || 
                                                    errorMsg.toLowerCase().includes('idle') ||
                                                    errorMsg.toLowerCase().includes('expired');

                    if (window._wasEverInRoster || isDescriptiveInactivity) {
                        ejectToLobby("inactivity");
                    } else {
                        // RACE CONDITION PROTECTION: If we just joined, wait a few polls for server to sync
                        if (!window.lastGameState && joinAttemptCount < 5) {
                            joinAttemptCount++;
                            console.log(`[play.js] Poll failed (403/404) during join sequence. Attempt ${joinAttemptCount}/5. Silently retrying...`);
                            return; 
                        }
                        
                        // Generic failure (only if we are established or exhausted retries)
                        stopPolling();
                        window.currentRoomId = null;
    window._entryChatRoomId = null;
    window._hiddenEntryChatKeys = null;
                        if (window.showPage) window.showPage('page-lobby');
                    }
                }
                return;
            }
            state = await response.json();
            tAfter = Date.now() / 1000;
            window._lastGameStateFetchedTime = Date.now();

            // Check again after parsing the json response
            activeRoomId = getCurrentRoomId();
            if (activeRoomId !== roomId) {
                console.log(`[play.js] updateGameState: User left or switched rooms during JSON parsing. Ignoring state update.`);
                return;
            }
        }

        if (!state) return;

        if (state.board_gen_failed) {
            console.warn('[play.js] Board generation failed for room. Ejecting to lobby with notice.');
            stopPolling();
            window.currentRoomId = null;
    window._entryChatRoomId = null;
    window._hiddenEntryChatKeys = null;
            localStorage.removeItem('last_joined_room');
            window._isEnteringRoom = false;
            window._isCreatingRoom = false;
            window._isStartingSoloMatch = false;
            if (typeof window.hideLoadingOverlay === 'function') {
                window.hideLoadingOverlay(true);
            }
            if (window.showAlertModal) {
                window.showAlertModal('Board Not Found', state.board_gen_error || 'Unable to find a board matching these parameters. Please modify the board configurations to more-commonly found parameters and try again.');
            }
            if (window.showPage) {
                window.showPage('page-lobby');
            } else if (window.navigateToPage) {
                window.navigateToPage('lobby');
            }
            return;
        }

        if (window._waitGraceTimeout) {
            clearTimeout(window._waitGraceTimeout);
            window._waitGraceTimeout = null;
        }

        if (state.state === 'active' || (state.state === 'intermission' && state.time_remaining > 0)) {
            window._rapidTransitionPolling = false;
            setTimerWaitingState(false);
            if (window._transitionPollTimer && (state.time_remaining > 0 || state.state === 'active')) {
                clearTimeout(window._transitionPollTimer);
                clearInterval(window._transitionPollTimer);
                window._transitionPollTimer = null;
            }
        }

        // Store raw state BEFORE transposition so orientation changes can re-evaluate correctly.
        // window.lastGameState is mutated in-place by safelyTransposeState; if we cloned from it
        // on orientation change, a portrait→landscape rotation would leave the board transposed.
        window.lastRawGameState = JSON.parse(JSON.stringify(state));

        safelyTransposeState(state);

        // Capture previous state for transition logic BEFORE updating window.lastGameState
        const previousState = window.lastGameState;
        window.lastGameState = state;  // Store immediately so timer/music updates see current state!
        if (state.state === 'active' || (state.state === 'intermission' && state.players && state.players.some(p => p.rating_change !== undefined && p.rating_change !== 0))) {
            window._predictedRatingChanges = null;
        }

        // Immediate Timer Synchronization:
        // Sync and tick local timer immediately upon receiving authoritative state from server.
        // Guarantees zero-latency countdown resumption and clears any lingering "WAIT..." state
        // before heavy DOM manipulation (board, players, chat, scores) takes place.
        window._lastLocalTimerTickTime = Date.now();
        if (state && state.your_user_id) {
            window.currentUserId = state.your_user_id;
        }
        syncTimerWithServer(state, tBefore, tAfter);
        updateLocalTimer();

        // Mobile Device Restriction: Cube is not allowed on mobile!
        const isMobile = (window.innerWidth <= 992) || /Mobi|Android|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
        const is3D = state.board_dimensions === '3x3x3' || (state.board && state.board.length === 6 && Array.isArray(state.board[0]) && Array.isArray(state.board[0][0]));
        if (isMobile && is3D) {
            console.log('[Mobile] Cube rooms are not permitted on mobile devices. Kicking player to lobby.');
            ejectToLobby("mobile-cube-restriction");
            return;
        }

        // --- BATTERY OPTIMIZATION: STATE CHANGE CHECK ---
        // If the state hasn't changed (excluding jittery fields like server_time/time_remaining), skip rendering
        const stateToCompare = { ...state };
        delete stateToCompare.server_time;
        delete stateToCompare.time_remaining;
        
        const stateJSON = JSON.stringify(stateToCompare);
        if (window.lastRenderedStateJSON === stateJSON && window.lastRenderedTab === activeWordsTab && !incomingState) {
            // Optimization: Update server heartbeat timestamp even if state is identical
            lastServerUpdate = Date.now();
            
            // If the tab is hidden, we definitely don't need to do anything else
            if (document.hidden) return;
            
            // If visible, we still need to sync the timer reference, but we can skip heavy DOM re-renders
            syncTimerWithServer(state, tBefore, tAfter);
            updateLocalTimer(); // Instantly update the timer display on identical-state resume!
            return;
        }
        window.lastRenderedStateJSON = stateJSON;
        window.lastRenderedTab = activeWordsTab;
        
        // --- Distributed Board Generation (DBG) ---
        // If the server is searching, we help by probing random boards.
        // Lead-Time Optimization: Use next_spinner_params if they exist (Proactive search)
        const canProbe = state.board_search_started && !state.solving_complete && !isTournamentPlay;
        if (canProbe && (state.spinner_params_revealed || state.next_spinner_params)) {
            runBoardProbe();
        }

        // previousState was already captured before updating window.lastGameState above
        
        // RESILIENCE FIX: If heartbeat response is missing density/counts (common during round start
        // or server-side lag), preserve the previous values to prevent UI flickering/0-point states.
        if (previousState) {
            if (!state.cell_density && previousState.cell_density) {
                state.cell_density = previousState.cell_density;
                state.max_cell_density = previousState.max_cell_density;
            }
            if (state.total_points_count === 0 && previousState.total_points_count > 0) {
                state.total_points_count = previousState.total_points_count;
                state.total_words_count = previousState.total_words_count;
            }
        }
        
        // INTERMISSION BOARD NORMALIZATION:
        // During intermission, renderBoard() uses state.previous_board to display the completed
        // round's board, while reapplyBoardHighlights() uses window.lastGameState.board for DFS
        // path searching. If these two differ even briefly, word highlight clicks will silently
        // fail (path found on wrong board → no cells match). Normalize here so they are identical.
        if ((state.state === 'intermission' || state.state === 'waiting') && state.previous_board && state.previous_board.length > 0) {
            state.board = state.previous_board;
        }

        // Ensure lobby music is strictly killed and interaction listeners detached in game room
        if ((window.currentPageId || (document.querySelector('.page.active')?.id)) === 'page-play') {
            if (window.lobbyMusicEngine && (window.lobbyMusicEngine.isPlaying || window.lobbyMusicEngine._pendingPlay)) {
                window.lobbyMusicEngine.pause();
            }
            if (typeof removeInteractionListeners === 'function') {
                removeInteractionListeners();
            }
        }

        window.lastGameState = state;  // Store for optimistic updates
        const isSub = state.game_type === 'subanagrams';
        document.body.classList.toggle('is-subanagrams', isSub);
        if (typeof adjustPlayHeaderForDevice === 'function') {
            adjustPlayHeaderForDevice();
        }

        // Subanagrams: prefetch definitions for current/intermission words and player submits so definitions load instantly
        if (isSub && typeof prefetchDefinitions === 'function') {
            const wordsToPrefetch = [];
            if (Array.isArray(state.all_words)) wordsToPrefetch.push(...state.all_words);
            if (Array.isArray(state.previous_all_words)) wordsToPrefetch.push(...state.previous_all_words);
            if (Array.isArray(state.players)) {
                for (const p of state.players) {
                    if (Array.isArray(p.submitted_words)) {
                        for (const sw of p.submitted_words) {
                            const w = (typeof sw === 'object' && sw !== null ? sw.word : sw);
                            if (w) wordsToPrefetch.push(w);
                        }
                    }
                }
            }
            if (wordsToPrefetch.length > 0) {
                prefetchDefinitions(wordsToPrefetch);
            }
        }

        const gt = (state && state.game_type) ? String(state.game_type).toLowerCase() : '';
        const dims = (state && state.board_dimensions) ? String(state.board_dimensions).toLowerCase() : '';
        const isFCFS = gt === 'fcfs' || gt === 'solo_fcfs';
        const isSplit = gt === 'split' || gt === 'solo_split';
        const isCube = gt === '3d' || gt === 'cube' || gt === 'solo_3d' || gt === '3d_cube' || dims === '3x3x3';
        document.body.classList.toggle('hide-player-filter-buttons', isFCFS || isSplit || isCube);
        const submitBtn = document.getElementById('submit-word-btn');
        if (submitBtn) {
            submitBtn.textContent = 'Enter';
        }
        const colorBar = document.getElementById('game-color-bar');
        if (colorBar) {
            if (isSub || window.isTournamentPlay) {
                colorBar.style.setProperty('display', 'none', 'important');
            } else {
                colorBar.style.removeProperty('display');
                colorBar.style.display = 'flex';
            }
        }

        
        // LOADING STATE: Room was just created and board is being generated async
        if (state.state === 'loading') {
            console.log('[play.js] Room is in loading state. Showing loading indicator and fast-polling...');
            window._isEnteringRoom = false;
            if (typeof window.hideLoadingOverlay === 'function') {
                window.hideLoadingOverlay(true);
            }
            const timerLabel = document.querySelector('.timer-label');
            if (timerLabel && timerLabel.textContent !== "Next Round:") timerLabel.textContent = 'Next Round:';
            setTimerWaitingState(true);

            const boardEl = document.getElementById('game-board');
            if (boardEl) {
                const is24H = !!((state && ((state.time_limit >= 7200) || (state.room_id && (state.room_id.includes('24h') || state.room_id.includes('86400'))) || (state.game_type === '24h'))));
                let fmt = state.current_board_format;
                if (is24H && (!fmt || fmt.toLowerCase() === 'normal')) {
                    fmt = 'Valued Letters';
                }
                let loadingMsg = fmt ? `GENERATING ${fmt.toUpperCase()}…` : "GENERATING NEXT BOARD…";
                ensureLoadingCardStyles();
                boardEl.innerHTML = `
                    <div class="loading-container">
                        <div class="glow-spinner"></div>
                        <div class="glow-title">${loadingMsg}</div>
                        <div class="status-ticker">[PROCESSING] Building grid layout and solver trie…</div>
                        <div class="why-text">Preparing Morpheme game board</div>
                    </div>
                `;
            }
            // Fast-poll until board is ready
            if (pollInterval) clearInterval(pollInterval);
            pollInterval = setInterval(updateGameState, 500);
            return;
        }
        
        // Clear rapid transition polling if state changed
        if (previousState && previousState.state !== state.state) {
            window._rapidTransitionPolling = false;
            refreshPollInterval();
        } else if (state.state === 'intermission') {
            refreshPollInterval();
        }

        // Detect transition to intermission (round end)
        if (previousState && previousState.state !== 'intermission' && state.state === 'intermission') {
            if (typeof cleanupGuessingPopup === 'function') cleanupGuessingPopup();
            wrongGuessesOnBoardCount = 0;
            window.subanagramsCustomBoard = null;
            window.subanagramsBoardKey = null;
            stopRotatingLetters();
            if (typeof stopDefinitionFireworks === 'function') {
                stopDefinitionFireworks();
            }
            const wordInput = document.getElementById('word-input');
            const chatInput = document.getElementById('chat-input');
            const isMobile = window.innerWidth <= 992;
            
            // User Request: If the user is typing in chat textbox during the round and did not play the round,
            // allow them to continue typing without having the textbox for the chat disabled for 2 seconds at the end of the round.
            const currentUsername = (state && state.your_username) || window.currentUser || localStorage.getItem('morpheme_username') || '';
            const prevPlayer = (previousState && Array.isArray(previousState.players)) ? previousState.players.find(p => p && p.username && p.username.toLowerCase() === currentUsername.toLowerCase()) : null;
            const currPlayer = (state && Array.isArray(state.players)) ? state.players.find(p => p && p.username && p.username.toLowerCase() === currentUsername.toLowerCase()) : null;

            const hasSubmittedWords = (prevPlayer && ((prevPlayer.submitted_words && prevPlayer.submitted_words.length > 0) || (prevPlayer.words_count > 0))) ||
                                     (currPlayer && ((currPlayer.submitted_words && currPlayer.submitted_words.length > 0) || (currPlayer.words_count > 0)));
            const hasScore = (prevPlayer && prevPlayer.score > 0) || (currPlayer && currPlayer.score > 0);
            const playedRound = !!window._playedCurrentRound || !!hasSubmittedWords || !!hasScore;

            const isTypingInChat = chatInput && (
                document.activeElement === chatInput ||
                (chatInput.value && chatInput.value.trim().length > 0) ||
                (window._lastChatTypingTime && (Date.now() - window._lastChatTypingTime < 10000))
            );

            const exemptFromDisabled = isTypingInChat && !playedRound;

            if (chatInput) {
                if (exemptFromDisabled) {
                    // User was typing in chat and did not play the round: allow uninterrupted typing
                    chatInput.disabled = false;
                    if (window.chatFocusTimeout) {
                        clearTimeout(window.chatFocusTimeout);
                        window.chatFocusTimeout = null;
                    }
                } else {
                    if (!chatInput.hasAttribute('data-original-placeholder') || (chatInput.placeholder && !chatInput.placeholder.startsWith('Chat disabled'))) {
                        chatInput.setAttribute('data-original-placeholder', (chatInput.placeholder && !chatInput.placeholder.startsWith('Chat disabled')) ? chatInput.placeholder : 'Say something...');
                    }
                    const defaultPlaceholder = chatInput.getAttribute('data-original-placeholder') || 'Say Something...';

                    chatInput.disabled = true;
                    chatInput.placeholder = "Chat Disabled For 2 Seconds...";
                    if (chatInput.value && chatInput.value.startsWith('Chat disabled')) {
                        chatInput.value = '';
                    }

                    if (window.chatFocusTimeout) clearTimeout(window.chatFocusTimeout);
                    window.chatFocusTimeout = setTimeout(() => {
                        chatInput.disabled = false;
                        chatInput.placeholder = defaultPlaceholder;
                        window.chatFocusTimeout = null;
                        // Ensure we are still in intermission before stealing focus from potentially new round input
                        if (window.lastGameState && window.lastGameState.state === 'intermission') {
                            if (!isMobile) {
                                chatInput.focus();
                            }
                        }
                    }, 2000);
                }
            }
            
            // Clear word input immediately so they see it's over
            if (wordInput) {
                wordInput.value = '';
                wordInput.disabled = true;
                wordInput.placeholder = "Waiting For Next Round...";
                wordInput.blur();
            }

            // Reset mouse selection state if it was active
            if (typeof mouseState !== 'undefined') {
                mouseState.isDown = false;
                mouseState.selectedPath = [];
                if (mouseState.visitedCells) mouseState.visitedCells.clear();
            }

            // Clear word validation status text under board immediately so no swiped letters remain visible
            const statusEl = document.getElementById('word-validation-status');
            if (statusEl) {
                statusEl.textContent = '';
                statusEl.className = 'validation-status';
                statusEl.style.color = '';
            }
            if (validationTimeout) {
                clearTimeout(validationTimeout);
                validationTimeout = null;
            }


            // AUTO-SCROLL TO BOTTOM ON INTERMISSION START (Only if currently on play page)
            const playPage = document.getElementById('page-play');
            // FIX: Use classList.contains('active') because visibility is controlled by class in style.css
            const isShowingPlay = playPage && playPage.classList.contains('active') && window.location.hash === '#page-play';
            
            if (isShowingPlay) {
                requestAnimationFrame(() => {
                    const scrollLeft = window.pageXOffset || document.documentElement.scrollLeft;
                    window.scrollTo({ top: document.body.scrollHeight, left: scrollLeft, behavior: 'smooth' });
                });
            }

            // FORCE TAB TO 'WORDS' ON INTERMISSION START
            if (isSub || (activeWordsTab !== 'history' && activeWordsTab !== 'remaining')) {
                activeWordsTab = 'found';
            }
            window.wordPressedDuringIntermission = false;
            window.userViewingDefinitionIntermission = false;
            
            // CLEAR STALE DEFINITIONS (Ensure "Select a word to see its definition" appears at start of intermission)
            // But don't overwrite if Personal Timer has expired — timer-flash takes priority
            const defPanelCheck = document.querySelector('.definitions-panel');
            const timerExpiredAtTransition = defPanelCheck && defPanelCheck.classList.contains('timer-flash');
            if (!timerExpiredAtTransition) {
                if (typeof clearDefinitionPanel === 'function') {
                    clearDefinitionPanel();
                } else {
                    const defContent = document.getElementById('definition-content');
                    if (defContent) {
                        defContent.innerHTML = '<p class="placeholder">Select a word to see its definition</p>';
                    }
                    const defHeader = document.getElementById('definition-header');
                    if (defHeader) {
                        defHeader.classList.add('hidden');
                        defHeader.style.display = 'none';
                    }
                    const defWord = document.getElementById('definition-word');
                    if (defWord) defWord.textContent = '';
                    const defPron = document.getElementById('definition-pronunciation');
                    if (defPron) {
                        defPron.textContent = '';
                        defPron.style.display = 'none';
                    }
                }
            }

            // User Request: In game rooms, change to the "VIEW ALL" state of the Players list immediately at the start and end of a round.
            resetPlayersToViewAll();

            console.log('[play.js] Transition to Intermission: Forcing Words tab and resetting view state.');
        }

        // INTERMISSION & WINNER ANNOUNCEMENT LOGIC
        const defContent = document.getElementById('definition-content');
        const defPanel = document.querySelector('.definitions-panel');
        const defHeader = document.getElementById('definition-header');
        const isViewingDefinition = (window.userViewingDefinitionIntermission === true || window.wordPressedDuringIntermission === true);
        const isTimerExpired = defPanel ? defPanel.classList.contains('timer-flash') : false;
        let hasActualWinner = false;

        if (state.state === 'intermission') {
            // Stop any leftover celebration overlay/fireworks on intermission
            if (typeof stopDefinitionFireworks === 'function') {
                stopDefinitionFireworks();
            }

            if (state.winners_history && state.winners_history.length > 0) {
                const latest = state.winners_history[0];

                // 1. Freshness check: Intermission is 60s (or 5s in 24h).
                // If the record timestamp was generated > 180 seconds ago, it is from a previous round/session hours ago.
                const recordAge = latest && latest.timestamp ? (Date.now() - latest.timestamp) : 0;
                const isFresh = recordAge >= 0 && recordAge < 180000;

                // 2. Active gameplay check: Did any player in the room actually score or enter words in the round that just concluded?
                // If no one entered words in this round, there CANNOT be a winner for this round.
                const anyoneEnteredWords = Array.isArray(state.players) && state.players.some(p => {
                    const score = (p && typeof p.score === 'number') ? p.score : 0;
                    const wordsCount = (p && typeof p.words_count === 'number') ? p.words_count : 0;
                    const subWords = (p && Array.isArray(p.submitted_words)) ? p.submitted_words.length : 0;
                    return score > 0 || wordsCount > 0 || subWords > 0;
                });

                // 3. Server flag: if server explicitly reported last_round_had_winner === false, trust it
                const serverSaysHadWinner = (state.last_round_had_winner !== undefined) ? !!state.last_round_had_winner : true;

                // MANDATE: Only track if the record is for the round that JUST finished AND someone scored
                const isForCurrentRound = latest && latest.round === state.current_round && isFresh && anyoneEnteredWords && serverSaysHadWinner;
                hasActualWinner = isForCurrentRound && (latest.score || 0) > 0;
            }

            if (hasActualWinner && !isViewingDefinition && !isTimerExpired) {
                if (defPanel) {
                    const is24H = (state.time_limit >= 7200);
                    if (!is24H) {
                        defPanel.classList.add('winner-flash');
                    }
                }
            } else {
                if (defPanel && defPanel.classList.contains('winner-flash')) {
                    defPanel.classList.remove('winner-flash');
                }
            }

            if (defContent && !isViewingDefinition && !isTimerExpired) {
                if (hasActualWinner) {
                    const latest = state.winners_history[0];
                    const winnerTextIdentifier = `WINNER_R${latest.round}`;
                    if (!defContent.innerHTML.includes(winnerTextIdentifier)) {
                        const winnersList = latest.winners.map(w => w.username).join(' & ');
                        const bonusText = (state.bonus_word && String(state.bonus_word).toUpperCase() !== 'NONE') ? state.bonus_word : '';
                        const bonusHtml = bonusText ? ` <span class="winner-bullet" style="opacity: 0.5;">•</span> Bonus: <span class="winner-bonus-word">${bonusText.toUpperCase()}</span>` : '';

                        defContent.innerHTML = `
                            <div id="${winnerTextIdentifier}" class="intermission-winner-card">
                                <div class="winner-title">
                                    🏆 ${winnersList.toUpperCase()}
                                </div>
                                <div class="winner-subtext">
                                    Congratulations! 1st Place with ${latest.score || 0} pts${bonusHtml}
                                </div>
                                <div class="intermission-divider"></div>
                                <p class="placeholder intermission-prompt">Select a word to see its definition</p>
                            </div>
                        `;
                        if (defHeader) {
                            defHeader.classList.add('hidden');
                            defHeader.style.display = 'none';
                        }
                        const defActions = document.getElementById('definition-actions');
                        if (defActions) defActions.style.display = 'none';
                        const defLenBadge = document.getElementById('definition-len-badge');
                        if (defLenBadge) defLenBadge.style.display = 'none';
                    }
                } else {
                    if (!defContent.innerHTML.includes('placeholder') || defContent.innerHTML.includes('intermission-winner-card') || defContent.innerHTML.includes('def-congrats-overlay') || defContent.innerHTML.includes('Congratulations')) {
                        defContent.innerHTML = '<p class="placeholder">Select a word to see its definition</p>';
                        if (defHeader) {
                            defHeader.classList.add('hidden');
                            defHeader.style.display = 'none';
                        }
                        const defActions = document.getElementById('definition-actions');
                        if (defActions) defActions.style.display = 'none';
                        const defLenBadge = document.getElementById('definition-len-badge');
                        if (defLenBadge) defLenBadge.style.display = 'none';
                    }
                }
            }
        }

        // update global room id if needed
        window.currentRoomId = state.room_id || roomId;

        const boardPanel = document.querySelector('.board-panel');
        const wordInputSection = document.querySelector('.word-input-section');
                const currentUsername = state.your_username || window.currentUser || localStorage.getItem('morpheme_username');
        window.currentUser = currentUsername ? currentUsername.trim() : null;

        // Cache for recovery after reset
        if (currentUsername) {
            localStorage.setItem('last_morpheme_user', currentUsername);
        }
        applyGameRoomChatSetting();

        const amIPlayer = state.players.some(p => {
            const match = p.username.toLowerCase() === (currentUsername ? currentUsername.toLowerCase().trim() : '');
            return match;
        });

        const amISpectator = (state.spectators || []).some(p => {
            const match = p.username.toLowerCase() === (currentUsername ? currentUsername.toLowerCase().trim() : '');
            return match;
        });

        if (amIPlayer || amISpectator) {
            window._wasEverInRoster = true;
        }

        const is24H = (state.time_limit >= 7200) || (state.room_id && (state.room_id.includes('24h') || state.room_id.includes('86400'))) || (state.game_type === '24h');

        // 24H MIDNIGHT RESET EVICTION: If we were actively established in the room and midnight reset occurred, eject user to lobby with clear modal!
        if (is24H && window._wasEverInRoster && (state.midnight_reset_occurred || (state.state === 'active' && state.time_remaining !== undefined && state.time_remaining <= 0) || state.state === 'intermission')) {
            console.warn(`[play.js] 24H daily midnight reset detected (midnightReset: ${state.midnight_reset_occurred}, state: ${state.state}, TR: ${state.time_remaining}). Ejecting to lobby.`);
            ejectToLobby("daily_reset");
            return;
        }

        // COMBINED EVICTION LOGIC
        if (!amIPlayer && !amISpectator && currentUsername) {
            const wasInBefore = previousState && (
                previousState.players.some(p => p.username.toLowerCase() === currentUsername.toLowerCase()) ||
                (previousState.spectators || []).some(s => s.username.toLowerCase() === currentUsername.toLowerCase())
            );

            // If this is a 24H room and we are no longer in the roster, it was due to midnight reset!
            if (is24H && window._wasEverInRoster) {
                console.warn('[play.js] 24H room player roster reset at midnight. Triggering daily_reset ejection.');
                ejectToLobby("daily_reset");
                return;
            }

            // INSTANTANEOUS EVICTION: If we were previously established in the roster in a non-24h room, kick immediately
            if (window._wasEverInRoster) {
                console.warn('[play.js] Authoritative eviction detected: User missing from roster. Checking timeout...');
                try {
                    const toResp = await fetch('/api/user/my_timeout_status');
                    const toData = await toResp.json();
                    if (toData && toData.timed_out) {
                        const durText = toData.remaining || 'your timeout expires';
                        const rText = toData.reason || 'Moderator timeout';
                        ejectToLobby(`timeout:${durText}|${rText}`);
                        return;
                    }
                } catch(e) {}
                ejectToLobby("inactivity");
                return;
            }

            // SILENT AUTO-REJOIN HANDSHAKE: Before counting an eviction, try to rejoin ONLY if we haven't been successfully established in the room roster before
            if (!window._wasEverInRoster) {
                const roomId = window.currentRoomId || state.room_id;
                if (roomId && !window._isRejoiningRoom) {
                    window._isRejoiningRoom = true;
                    console.warn(`[play.js] Silent auto-rejoin triggered for room ${roomId}`);
                    fetch(`/api/room/${roomId}/join`, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ as_spectator: !!window.isSpectatorMode })
                    })
                    .then(resp => resp.json())
                    .then(data => {
                        window._isRejoiningRoom = false;
                        if (data.success) {
                            console.log(`[play.js] Silent auto-rejoin successful! Role: ${data.role}`);
                            // Force a state update to immediately fetch updated roster
                            setTimeout(updateGameState, 100);
                        } else {
                            console.error(`[play.js] Silent auto-rejoin failed: ${data.error}`);
                            if (data.timed_out) {
                                const durText = data.remaining || 'your timeout expires';
                                const rText = data.timeout_reason || 'Moderator timeout';
                                ejectToLobby(`timeout:${durText}|${rText}`);
                            }
                        }
                    })
                    .catch(err => {
                        window._isRejoiningRoom = false;
                        console.error('[play.js] Silent auto-rejoin error:', err);
                    });
                }
            }

            window._emptyPlayersPollCount = (window._emptyPlayersPollCount || 0) + 1;
            console.warn(`[play.js] EVICTION WARNING: User not found in state.players or state.spectators! Count: ${window._emptyPlayersPollCount}/10`);
            
            if (window._emptyPlayersPollCount >= 10) {
                try {
                    const toResp = await fetch('/api/user/my_timeout_status');
                    const toData = await toResp.json();
                    if (toData && toData.timed_out) {
                        const durText = toData.remaining || 'your timeout expires';
                        const rText = toData.reason || 'Moderator timeout';
                        ejectToLobby(`timeout:${durText}|${rText}`);
                        return;
                    }
                } catch(e) {}
                // Normal Eviction
                ejectToLobby("inactivity");
                return;
            }
        } else {
            // Reset counter if player is found
            window._emptyPlayersPollCount = 0;
        }

        if (window.isSpectatorMode !== !amIPlayer) {
            console.log(`[play.js] Role Sync: amIPlayer=${amIPlayer}, currentUsername=${currentUsername}`);
            window.isSpectatorMode = !amIPlayer;
        }

        if (typeof updateStandUpButtonVisibility === 'function') {
            updateStandUpButtonVisibility(state, currentUsername, amIPlayer);
        }

        if (!amIPlayer) {
            // I am a spectator
            if (wordInputSection) wordInputSection.style.display = 'none';

            // Ensure spectator panel exists
            let spectatorPanel = document.getElementById('spectator-status-panel');
            if (!spectatorPanel) {
                spectatorPanel = createSpectatorPanel();
            }

            // Show winner announcement to spectators during intermission, otherwise show normal spectator panel
            const showWinnerAnnouncement = (state.state === 'intermission' && hasActualWinner);
            const defPanel = document.querySelector('.definitions-panel');

            if (showWinnerAnnouncement) {
                if (defPanel) defPanel.classList.remove('spectating-active');
                if (defContent) defContent.style.display = '';
                if (defHeader) defHeader.style.display = 'none';
                if (spectatorPanel) spectatorPanel.style.display = 'none';
            } else {
                if (defPanel) defPanel.classList.add('spectating-active');
                if (defContent) defContent.style.setProperty('display', 'none', 'important');
                if (defHeader) defHeader.style.setProperty('display', 'none', 'important');
                if (spectatorPanel) spectatorPanel.style.display = 'flex';
            }

            // Check if there is space to join
            const playerCount = (state.players && Array.isArray(state.players)) ? state.players.length : 0;
            const maxPlayers = state.max_players || 8;
            const isAccumulative = state.game_type === 'accumulative';
            const canJoin = isAccumulative || (playerCount < maxPlayers);

            // Determine spectator rating limits
            const currentUsername = state.your_username || window.currentUser || localStorage.getItem('morpheme_username');
            let myRating = (state.your_rating !== undefined && state.your_rating !== null) ? Number(state.your_rating) : 1200;
            if (state.spectators && Array.isArray(state.spectators) && currentUsername) {
                const meSpec = state.spectators.find(s => s.username && s.username.toLowerCase() === currentUsername.toLowerCase());
                if (meSpec && meSpec.rating !== undefined && meSpec.rating !== null) {
                    myRating = Number(meSpec.rating);
                }
            } else if (typeof window.getUserConfigRating === 'function' && state.game_type && state.board_dimensions && state.time_limit) {
                myRating = window.getUserConfigRating(state.game_type, state.board_dimensions, state.time_limit);
            } else if (window.currentUserRating) {
                myRating = Number(window.currentUserRating);
            } else if (window.lastPlayerRating !== undefined && window.lastPlayerRating !== null && !isNaN(window.lastPlayerRating)) {
                myRating = Number(window.lastPlayerRating);
            } else if (currentUsername && currentUsername.startsWith('Guest_')) {
                myRating = 0;
            }

            const minRating = Number(state.min_rating) || 0;
            const maxRating = Number(state.max_rating) || 9999;
            const hasLimits = (minRating > 0 || maxRating < 9999);
            const isWithinLimits = !hasLimits || (myRating >= minRating && myRating <= maxRating);
            const isSpecGuest = !currentUsername || String(currentUsername).startsWith('Guest_') || Boolean(window.currentUserIsGuest);
            const specGameType = String(state.game_type || '').toLowerCase();
            const isGuestRestrictedRoom = isSpecGuest && (specGameType === 'fcfs' || specGameType === 'split' || specGameType === 'split_points');

            // Render Content
            if (spectatorPanel) {
                if (isWithinLimits && !isGuestRestrictedRoom) {
                    const slotOpen = playerCount < maxPlayers;
                    spectatorPanel.innerHTML = `
                        <div class="spectator-title">SPECTATING</div>
                        <div class="spectator-actions" style="flex-direction: column; align-items: center; gap: 8px;">
                            ${slotOpen ?
                            `<button id="spec-join-btn" class="spectator-join-btn premium-btn" style="cursor: pointer; padding: 10px 24px; font-size: 0.95rem; font-weight: 700; border-radius: 8px;">Join Room</button>
                             <div class="spectator-slot-open" style="font-size: 0.8rem; color: #10b981; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; display: flex; align-items: center; gap: 4px; animation: pulse 2s infinite;">
                                <span style="display: inline-block; width: 6px; height: 6px; background-color: #10b981; border-radius: 50%;"></span>
                                Slot Open - Join When Ready
                             </div>` :
                            `<div class="spectator-full-badge" style="color: #ef4444; font-weight: 700; font-size: 0.9rem;">Full Room (${playerCount}/${maxPlayers})</div>`
                        }
                        </div>
                    `;
                } else {
                    spectatorPanel.innerHTML = `
                        <div class="spectator-title">SPECTATING</div>
                    `;
                }

                // Re-attach event listener
                setTimeout(() => {
                    const joinBtn = document.getElementById('spec-join-btn');
                    if (joinBtn) {
                        joinBtn.onclick = async () => {
                            console.log('[SpecJoin] Join Room clicked');
                            joinBtn.textContent = 'Joining...';
                            joinBtn.disabled = true;

                            try {
                                const resp = await fetch(`/api/room/${window.currentRoomId}/join`, {
                                    method: 'POST',
                                    headers: { 'Content-Type': 'application/json' },
                                    body: JSON.stringify({ as_spectator: false })
                                });
                                const data = await resp.json();

                                if (data.success) {
                                    window.isSpectatorMode = false;
                                    const playBtn = document.getElementById('play-btn');
                                    if (playBtn) {
                                        playBtn.disabled = false;
                                        playBtn.title = "";
                                    }
                                    if (window.updateManualToolState) window.updateManualToolState();
                                    setTimeout(updateGameState, 100);
                                } else {
                                    alert(data.error);
                                    joinBtn.textContent = 'Join Room';
                                    joinBtn.disabled = false;
                                }
                            } catch (e) {
                                console.error('Spec Join Error:', e);
                                joinBtn.textContent = 'Error';
                                joinBtn.disabled = false;
                            }
                        };
                    }
                }, 50);
            }
        } else {
            // I am a player
            if (wordInputSection) wordInputSection.style.display = ''; // Restore flex/block
            const defPanel = document.querySelector('.definitions-panel');
            if (defPanel) defPanel.classList.remove('spectating-active');
            const specPanel = document.getElementById('spectator-status-panel');
            if (specPanel) specPanel.style.display = 'none';
            const defContent = document.getElementById('definition-content');
            if (defContent) defContent.style.display = '';

            // If currently defining a word, ensure defHeader and defActions remain visible
            if (window._currentDefWord) {
                const defHeader = document.getElementById('definition-header');
                if (defHeader) {
                    defHeader.classList.remove('hidden');
                    defHeader.style.setProperty('display', 'block', 'important');
                }
                const defWord = document.getElementById('definition-word');
                if (defWord && !defWord.textContent) {
                    defWord.textContent = window._currentDefWord;
                }
                const defLenBadge = document.getElementById('definition-len-badge');
                if (defLenBadge && (!defLenBadge.textContent || defLenBadge.style.display === 'none')) {
                    defLenBadge.textContent = `${window._currentDefWord.length}L`;
                    defLenBadge.style.setProperty('display', 'inline-flex', 'important');
                }
                const defActions = document.getElementById('definition-actions');
                if (defActions) {
                    defActions.style.setProperty('display', 'flex', 'important');
                }
            }
        }

        if (state.error) {
            console.error('Room error:', state.error);
            stopPolling();
            return;
        }

        // Update parameters
        updateParameters(state);

        // [DYNAMIC RATING] Emphasize the user's current rating on the color bar
        if (state.players && typeof window.updateUserRatingHighlight === 'function') {
            const me = state.players.find(p => p.username.toLowerCase().trim() === (currentUsername ? currentUsername.toLowerCase().trim() : ''));
            if (me) {
                window.updateUserRatingHighlight(me.rating);
            }
        }

        // Sync local timer with server
        syncTimerWithServer(state, tBefore, tAfter);
        updateLocalTimer();

        // Track last successful server update
        lastServerUpdate = Date.now();

        // Render board
        // Render board
        const isSplitIntermission = (state.game_type === 'split' && state.state === 'intermission');
        const isFCFSIntermission = ((state.game_type === 'fcfs' || state.game_type === '3d') && state.state === 'intermission');

        // Cleanup split/FCFS/Cube board toggle button when not in intermission
        if (!(isSplitIntermission || isFCFSIntermission)) {
            const existingBtn = document.getElementById('toggle-board-btn');
            if (existingBtn) {
                existingBtn.remove();
            }
        }

        if (isSplitIntermission && !showBoardInSplitIntermission) {
            renderSplitNotepads(state.players, state);
            didRenderRoomView = true;
        } else if (isFCFSIntermission && !showBoardInSplitIntermission) {
            renderFCFSNotepads(state.players, state);
            didRenderRoomView = true;
        } else {
            let grayed = state.state === 'intermission' || state.state === 'waiting';
            let boardToRender = state.board;
            if ((state.state === 'intermission' || state.state === 'waiting') && state.previous_board && state.previous_board.length > 0) {
                boardToRender = state.previous_board;
            }
            if ((!boardToRender || boardToRender.length === 0) && window.lastGameState && window.lastGameState.board) {
                boardToRender = window.lastGameState.board;
            }
            // IMMUTABLE ACTIVE BOARD SHIELD: Never allow active board to swap mid-round
            if (previousState &&
                previousState.state === 'active' &&
                state.state === 'active' &&
                previousState.current_round === state.current_round &&
                previousState.board &&
                previousState.board.length > 0 &&
                JSON.stringify(previousState.board) !== JSON.stringify(boardToRender)) {
                console.warn('[play.js] Rejected mid-round board swap! Retaining active board for round', state.current_round);
                boardToRender = previousState.board;
                state.board = previousState.board;
                if (previousState.all_words) state.all_words = previousState.all_words;
                if (previousState.all_words_paths) state.all_words_paths = previousState.all_words_paths;
            }
            const is3D = state.game_type === '3d' || (boardToRender && boardToRender.length === 6 && Array.isArray(boardToRender[0]) && Array.isArray(boardToRender[0][0]));
            let boardHasLetters = false;
            if (is3D) {
                if (Array.isArray(boardToRender) && boardToRender.length > 0) {
                    boardHasLetters = boardToRender.some(f => Array.isArray(f) && f.some(r => Array.isArray(r) && r.some(c => c && typeof c === 'string' && c.trim() !== '')));
                }
            } else {
                if (Array.isArray(boardToRender) && boardToRender.length > 0) {
                    boardHasLetters = boardToRender.some(row => Array.isArray(row) && row.some(cell => cell && typeof cell === 'string' && cell.trim() !== ''));
                }
            }
            try {
                renderBoard(boardToRender, grayed, is3D, state);
                if (boardHasLetters || state.state === 'intermission' || state.state === 'loading' || state.state === 'active') {
                    didRenderRoomView = true;
                }
            } catch (bErr) {
                console.error('[play.js] Error in renderBoard:', bErr);
            }
        }

        // Update players (pass full state for context if needed)
        try {
            renderPlayers(state.players, currentUsername, state);
        } catch (pErr) {
            console.error('[play.js] Error in renderPlayers:', pErr);
        }

        // Update placements map for chatbox
        try {
            if (typeof updateRoundPlacementsMap === 'function') {
                updateRoundPlacementsMap(state);
            }
        } catch (plErr) {
            console.error('[play.js] Error in updateRoundPlacementsMap:', plErr);
        }

        // Update chat
        if (state.chat_messages) {
            try {
                renderChat(state.chat_messages);
            } catch (cErr) {
                console.error('[play.js] Error in renderChat:', cErr);
            }
        }

        // Enable/disable input and buttons
        const isActive = state.state === 'active';
        if (isActive && typeof window.closeNotepadPopup === 'function') {
            window.closeNotepadPopup();
        }
        const inputEl = document.getElementById('word-input');
        const submitBtnEl = document.getElementById('submit-word-btn');
        const rotateBtn = document.getElementById('rotate-board-btn');

        if ((isSplitIntermission || isFCFSIntermission) && !showBoardInSplitIntermission) {
            // Hide controls when board is hidden (Split/FCFS intermission)
            if (inputEl) inputEl.style.display = 'none';
            if (submitBtnEl) submitBtnEl.style.display = 'none';
            if (rotateBtn) rotateBtn.style.display = 'none';
            const transposeBtnEl = document.getElementById('transpose-board-btn');
            if (transposeBtnEl) transposeBtnEl.style.display = 'none';
        } else {
            // Show otherwise
            if (inputEl) inputEl.style.display = '';
            if (submitBtnEl) submitBtnEl.style.display = '';
            if (rotateBtn) {
                if (isSplitIntermission || isFCFSIntermission || state.game_type === 'subanagrams' || state.game_type === '3d') {
                    rotateBtn.style.display = 'none';
                } else {
                    rotateBtn.style.display = '';
                }
            }
            const transposeBtnEl = document.getElementById('transpose-board-btn');
            if (transposeBtnEl) {
                if (state.game_type === 'subanagrams' || state.game_type === '3d') {
                    transposeBtnEl.style.display = 'none';
                } else {
                    transposeBtnEl.style.display = '';
                }
            }
            const shuffleBtnEl = document.getElementById('shuffle-board-btn');
            if (shuffleBtnEl) {
                if (state.game_type === 'subanagrams') {
                    shuffleBtnEl.style.display = '';
                    shuffleBtnEl.disabled = !isActive;
                } else {
                    shuffleBtnEl.style.display = 'none';
                }
            }
            const clearBtnEl = document.getElementById('clear-word-btn');
            if (clearBtnEl && state.game_type === 'subanagrams') {
                clearBtnEl.style.display = 'none';
            }
            if (inputEl) {
                if (inputEl.disabled !== !isActive) {
                    inputEl.disabled = !isActive;
                }
                const expectedPlaceholder = isActive ? "Enter word" : ((state.state === 'intermission' || state.state === 'waiting') ? "Waiting for next round..." : "Enter word");
                if (inputEl.placeholder !== expectedPlaceholder) {
                    inputEl.placeholder = expectedPlaceholder;
                }
            }
            if (submitBtnEl && submitBtnEl.disabled !== !isActive) {
                submitBtnEl.disabled = !isActive;
            }
        }

        const lastStateStr = previousState ? previousState.state : null;
        
        // --- POST-ROUND RESULTS RENDERING (Heartbeat Sync) ---
        if (state.state === 'intermission') {
            const currentRoundId = `${state.room_id}_${state.current_round}`;
            window.lastRenderedIntermissionWords = currentRoundId;
            window.lastSolvingComplete = state.solving_complete;
            // Ensure no swiped/validation text lingers below the board during intermission
            const statusEl = document.getElementById('word-validation-status');
            if (statusEl && (statusEl.textContent || statusEl.classList.contains('status-swiping'))) {
                statusEl.textContent = '';
                statusEl.className = 'validation-status';
                statusEl.style.color = '';
            }
        } else if (state.state !== 'intermission') {
            window.lastRenderedIntermissionWords = null;
            window.lastRenderedIntermissionKey = null; // Clear render cache key outside intermission
            window.selectedAllWordsDict = 'all';
            window.selectedAllWordsLength = 'all';
            window.selectedAllWordsOrder = 'alphabetical';
            window.allWordsSortMode = 'alphabetical';
            window.lastIntermissionRoundId = null;
            if (window._intermissionRandomOrderMap) {
                window._intermissionRandomOrderMap.clear();
            }
            const filterContainer = document.getElementById('length-filter-container');
            if (filterContainer) filterContainer.style.display = 'none';
            const findersContainer = document.getElementById('finders-button-container');
            if (findersContainer) findersContainer.style.display = 'none';
            const workOnGameContainer = document.getElementById('work-on-game-btn-container');
            if (workOnGameContainer) workOnGameContainer.style.display = 'none';
        }


        
        // Check for state transitions (Cleanup/Misc)
        const roomChanged = previousState && state.room_id !== previousState.room_id;
        if (roomChanged && typeof stopDefinitionFireworks === 'function') {
            stopDefinitionFireworks();
        }

        // Issue 8: Detect rejoin (previousState is null but we have a stored round from sessionStorage)
        // If round changed since we last played this room, wipe local submitted words
        const _sessionKey = `morpheme_last_round_${state.room_id}`;
        const _storedRound = parseInt(sessionStorage.getItem(_sessionKey) || '0', 10);
        const _isRejoin = !previousState && state.state === 'active';
        if (_isRejoin && _storedRound > 0 && state.current_round !== _storedRound) {
            console.log(`[play.js] Rejoin round mismatch: was ${_storedRound}, now ${state.current_round}. Clearing local submitted words.`);
            window._localSubmittedWords = new Set();
            window._localSubmittedWordsList = [];
            window.lastDisplayAllWordsArgs = null;
        }
        if (state.state === 'active') {
            sessionStorage.setItem(_sessionKey, state.current_round);
        }

        const isNewRound = (state.state === 'active' && (lastStateStr !== 'active' || roomChanged || (previousState && state.current_round !== previousState.current_round)));
        if (lastStateStr !== state.state || isNewRound) {
            if (isNewRound) {
                const isMobileDeviceStart = (window.innerWidth <= 992) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
                if (!isMobileDeviceStart && typeof window.scrollGameRoomToBottomDesktop === 'function') {
                    window.scrollGameRoomToBottomDesktop(true);
                    requestAnimationFrame(() => window.scrollGameRoomToBottomDesktop(true));
                }
                window.subanagramsCustomBoard = null;
                window.subanagramsBoardKey = null;
                wrongGuessesOnBoardCount = 0;
                window._localSubmittedWords = new Set();
                window._localSubmittedWordsList = [];
                // Clear word panel render cache for new round to prevent stale pre-validation
                window.lastDisplayAllWordsArgs = null;

                // Handle Rotation format
                const bFormat = state.current_board_format || '';
                if (bFormat.toLowerCase().includes('rotat')) {
                    startRotatingLetters();
                } else {
                    stopRotatingLetters();
                }
                
                // Handle Bounce format
                const is3D = state.board_dimensions && state.board_dimensions.includes('3x3x3');
                if (bFormat.toLowerCase().includes('bounce') && !is3D) {
                    startBounceFormat();
                } else {
                    stopBounceFormat();
                }

                // Clear any winner announcement from Definitions Panel
                const defContent = document.getElementById('definition-content');
                const defHeader = document.getElementById('definition-header');
                const defPanel = document.querySelector('.definitions-panel');
                const timerStillExpired = defPanel && defPanel.classList.contains('timer-flash');
                // Only reset definition content if Personal Timer is NOT in expired state AND no word was pressed during intermission
                if (!timerStillExpired) {
                    if (!window.wordPressedDuringIntermission) {
                        if (typeof clearDefinitionPanel === 'function') {
                            clearDefinitionPanel();
                        } else {
                            if (defContent) defContent.innerHTML = '<p class="placeholder">Select a word to see its definition</p>';
                            if (defHeader) {
                                defHeader.classList.add('hidden');
                                defHeader.style.display = 'none';
                            }
                            const defWord = document.getElementById('definition-word');
                            if (defWord) defWord.textContent = '';
                            const defPron = document.getElementById('definition-pronunciation');
                            if (defPron) {
                                defPron.textContent = '';
                                defPron.style.display = 'none';
                            }
                        }
                    } else {
                        console.log('[play.js] Preserving definition in panel because word was pressed during intermission.');
                    }
                }
                if (defPanel) {
                    // Keep timer-flash alive across rounds — Personal Timer expiry persists until user stops it
                    defPanel.classList.remove('winner-flash');
                }
                if (typeof stopDefinitionFireworks === 'function') {
                    stopDefinitionFireworks();
                }
                window.userViewingDefinitionIntermission = false;

                // Reset mouse selection state on new round to prevent stale swipes
                if (typeof mouseState !== 'undefined') {
                    mouseState.isDown = false;
                    mouseState.selectedPath = [];
                    if (mouseState.visitedCells) mouseState.visitedCells.clear();
                }

                const wordsList = document.getElementById('submitted-words-list');
                if (wordsList) {
                    wordsList.innerHTML = '<p class="placeholder">Game active - Waiting for words...</p>';
                }
                lastSubmittedWordsHtml = null;
                lastFcfsWordsHtml = null;
                lastRemainingWordsHtml = null;
                lastCluesWordsHtml = null;
                lastPreviousWordsHtml = null;
                lastScoreSumHtml = null;

                // Reset/clear player submission caches during transition to avoid frame leaks
                if (state.players && Array.isArray(state.players)) {
                    state.players.forEach(p => {
                        p.submitted_words = [];
                        p.score = 0;
                    });
                }
                state.fcfs_found_words = [];

                // Reset Highlighting
                highlightedSplitWord = null;
                highlightedFoundWord = null;
                window._lastAnimatedReviewWord = null;
                selectedPlayerUsername = null; // Reset player selection

                // DATA SYNC FIX: Explicitly clear Remaining list to prevent crossover
                const remainingList = document.getElementById('remaining-words-list');
                if (remainingList) remainingList.innerHTML = '';

                // Immediately reset and render Word Length Radar for the new round
                if (typeof updateWordLengthRadar === 'function') {
                    updateWordLengthRadar(state);
                }

                // User Request: In game rooms, change to the "VIEW ALL" state of the Players list immediately at the start and end of a round.
                resetPlayersToViewAll();

                window.intermissionTileFilter = null;
                document.querySelectorAll('.board-cell.intermission-highlight, .board-cell.review-highlight, .board-cell.selected, .board-cell.current, .board-cell.typing-highlight').forEach(el => {
                    el.classList.remove('intermission-highlight', 'review-highlight', 'selected', 'current', 'typing-highlight');
                });
                document.querySelectorAll('.low-time-warning').forEach(el => el.classList.remove('low-time-warning'));
                const existingFilterBtn = document.getElementById('intermission-filter-btn-container');
                if (existingFilterBtn) {
                    existingFilterBtn.remove();
                }

                // Reset played round and chat typing tracking flags on round start
                window._playedCurrentRound = false;
                window._lastChatTypingTime = null;

                // Clear and Focus Word Input on Game Start
                if (window.chatFocusTimeout) {
                    clearTimeout(window.chatFocusTimeout);
                    window.chatFocusTimeout = null;
                }
                const chatInput = document.getElementById('chat-input');
                if (chatInput) {
                    chatInput.disabled = false;
                    const defaultPlaceholder = chatInput.getAttribute('data-original-placeholder') || 'Say Something...';
                    chatInput.placeholder = defaultPlaceholder;
                    if (chatInput.value && chatInput.value.startsWith('Chat disabled')) {
                        chatInput.value = '';
                    }
                }
                
                setTimeout(() => {
                    const wordInput = document.getElementById('word-input');
                    if (wordInput) {
                        wordInput.value = '';
                    }

                    const isMobile = (window.innerWidth <= 992) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
                    if (!isMobile) {
                        if (wordInput) {
                            try { wordInput.focus({ preventScroll: true }); } catch (e) { wordInput.focus(); }
                        }
                        if (typeof window.scrollGameRoomToBottomDesktop === 'function') {
                            window.scrollGameRoomToBottomDesktop(true);
                            requestAnimationFrame(() => window.scrollGameRoomToBottomDesktop(true));
                            setTimeout(() => window.scrollGameRoomToBottomDesktop(true), 60);
                            setTimeout(() => window.scrollGameRoomToBottomDesktop(true), 200);
                            setTimeout(() => window.scrollGameRoomToBottomDesktop(true), 400);
                        }
                    } else {
                        // Mobile Device: Do NOT auto-focus the textbox (prevents keyboard from popping up).
                        // Slide the user to the Board window and slide the top menu up and out of view if visible.
                        if (typeof window.switchPlayPanel === 'function') {
                            window.switchPlayPanel('board', true);
                        }
                        if (typeof window.hideGameRoomTopMenu === 'function') {
                            window.hideGameRoomTopMenu(false);
                        }
                        setTimeout(() => {
                            const boardPanel = document.querySelector('.board-panel');
                            if (boardPanel) boardPanel.scrollTop = 0;
                            if (typeof window.switchPlayPanel === 'function') {
                                window.switchPlayPanel('board', true);
                            }
                            if (typeof window.hideGameRoomTopMenu === 'function') {
                                window.hideGameRoomTopMenu(false);
                            }
                        }, 100); // Small delay to let board rendering settle
                    }
                }, 150);
            }
            // NO assignment to previousState constant. window.lastGameState update at top handles tracking.
        }

        // Update words panel based on state
        const wordsPanelHeader = document.getElementById('words-panel-title');
        const wordsStats = document.getElementById('words-stats');
        const tabsContainer = document.getElementById('words-tabs-container');

        // Show tabs in standard rooms and subanagrams, but hide in tournament play
        if (tabsContainer) {
            if (window.isTournamentPlay || isTournamentPlay) {
                tabsContainer.style.display = 'none';
            } else {
                tabsContainer.style.display = 'flex';
            }
        }

        let currentUser = null;
        try {
            currentUser = state.your_username || window.currentUser || localStorage.getItem('morpheme_username') || null;
            if (currentUser) currentUser = currentUser.trim();
        } catch (e) { console.warn('No currentUser', e); }

        // words-panel-title (Found/Words tab header)
        if (wordsPanelHeader) {
            let headerText = is24H ? 'Your Words' : 'Words';
            if (state.game_type === 'fcfs') headerText = 'Live Feed';
            if (state.state === 'intermission') {
                const isOtherSelected = Boolean(selectedPlayerUsername && (!currentUser || selectedPlayerUsername.toLowerCase().trim() !== currentUser.toLowerCase().trim()));
                headerText = isOtherSelected ? `All Words (${selectedPlayerUsername})` : 'All Words';
            }
            wordsPanelHeader.textContent = headerText;
        }

        // Update Tab Text dynamically
        const foundTabBtn = document.querySelector('.word-tab[data-tab="found"]');
        if (foundTabBtn) {
            foundTabBtn.textContent = (state.game_type === 'fcfs') ? 'Live Feed' : 'Words';
        }



        // 1. Configure Tab Buttons Visibility & Labels
        // const is24H = ... (already declared above)
        const tabBtns = document.querySelectorAll('.word-tab');
        const isSubanagramsRoom = (state.game_type === 'subanagrams') ||
            (state.room_id && state.room_id.includes('subanagrams')) ||
            document.body.classList.contains('is-subanagrams');

        tabBtns.forEach(btn => {
            const tab = btn.dataset.tab;
            if (isSubanagramsRoom) {
                if (tab === 'found') {
                    btn.textContent = 'Words';
                    btn.style.display = 'block';
                } else if (tab === 'remaining') {
                    btn.textContent = 'Remaining';
                    btn.style.display = 'block';
                } else {
                    btn.style.display = 'none';
                }
            } else if (is24H) {
                // 24H: Found, Clues, Previous, Score Sum
                if (tab === 'found') {
                    btn.textContent = 'Found';
                    btn.style.display = 'block';
                } else if (tab === 'clues' || tab === 'previous' || tab === 'score-sum') {
                    btn.style.display = 'block';
                } else {
                    btn.style.display = 'none'; // Hide Remaining, History
                }
            } else {
                // Standard/FCFS: Words, Remaining, History
                if (tab === 'found') {
                    btn.textContent = 'Words';
                    btn.style.display = 'block';
                } else if (tab === 'remaining' || tab === 'history') {
                    btn.style.display = 'block';
                } else {
                    btn.style.display = 'none'; // Hide Clues/Previous
                }
            }
        });

        // Ensure activeWordsTab is valid for current room type
        if (isSubanagramsRoom) {
            if (state.state === 'intermission') {
                activeWordsTab = 'found';
            } else if (activeWordsTab !== 'remaining') {
                activeWordsTab = 'found';
            }
        } else if (is24H && (activeWordsTab === 'remaining' || activeWordsTab === 'history')) {
            activeWordsTab = 'found';
        } else if (!is24H && (activeWordsTab === 'clues' || activeWordsTab === 'previous' || activeWordsTab === 'score-sum')) {
            activeWordsTab = 'found';
        }

        // Apply Tab Visibility logic (Only update DOM when active tab actually changes to prevent layout jitter in Safari)
        if (window._lastActiveWordsTabApplied !== activeWordsTab) {
            window._lastActiveWordsTabApplied = activeWordsTab;
            const tabContents = document.querySelectorAll('.tab-content');
            tabContents.forEach(content => {
                const tabId = content.id.replace('tab-content-', '');
                content.classList.toggle('active', activeWordsTab === tabId);
                content.style.removeProperty('display');
            });

            tabBtns.forEach(btn => {
                btn.classList.toggle('active', btn.dataset.tab === activeWordsTab);
            });
        }

        // Toggle Stats Visibility (Only in Found/Words tab)
        if (wordsStats) {
            const expectedDisplay = activeWordsTab === 'found' ? 'block' : 'none';
            if (wordsStats.style.display !== expectedDisplay) {
                wordsStats.style.display = expectedDisplay;
            }
        }

        // Toggle Definitions Panel Visibility (Found/Words and Previous Day tabs on all devices)
        const defPanelEl = document.querySelector('.definitions-panel');
        if (defPanelEl) {
            const expectedDisplay = (activeWordsTab === 'found' || activeWordsTab === 'previous') ? '' : 'none';
            if (defPanelEl.style.display !== expectedDisplay) {
                defPanelEl.style.display = expectedDisplay;
            }
        }

        // 2. Render Tab Contents

        // --- Shared Found Words strings (for counting and highlighting) ---
        let allPlayerFoundStrs = [];
        if (state.players && Array.isArray(state.players)) {
            state.players.forEach(p => {
                const pWords = (p && p.submitted_words && Array.isArray(p.submitted_words) && p.submitted_words.length > 0)
                    ? p.submitted_words
                    : (state.state === 'intermission' && p && p.previous_submitted_words && Array.isArray(p.previous_submitted_words) ? p.previous_submitted_words : []);
                pWords.forEach(w => {
                    const str = (typeof w === 'string' ? w : (w && w.word)) || '';
                    if (str && !str.includes('?')) allPlayerFoundStrs.push(str.toUpperCase());
                });
            });
        }
        if (state.previous_players && Array.isArray(state.previous_players)) {
            state.previous_players.forEach(p => {
                const pWords = (p && p.submitted_words && Array.isArray(p.submitted_words) && p.submitted_words.length > 0)
                    ? p.submitted_words
                    : (p && p.previous_submitted_words && Array.isArray(p.previous_submitted_words) ? p.previous_submitted_words : []);
                pWords.forEach(w => {
                    const str = (typeof w === 'string' ? w : (w && w.word)) || '';
                    if (str && !str.includes('?')) allPlayerFoundStrs.push(str.toUpperCase());
                });
            });
        }
        if (state.global_found_words && Array.isArray(state.global_found_words)) {
            state.global_found_words.forEach(w => {
                const str = (typeof w === 'string' ? w : (w && w.word)) || '';
                if (str) allPlayerFoundStrs.push(str.toUpperCase());
            });
        }

        const rawAllWords = state.state === 'intermission' ? ((state.previous_all_words && (Array.isArray(state.previous_all_words) ? state.previous_all_words.length > 0 : Object.keys(state.previous_all_words).length > 0)) ? state.previous_all_words : (state.all_words || [])) : (state.all_words || []);
        const allWords = Array.isArray(rawAllWords) ? rawAllWords : Object.keys(rawAllWords || {});
        const cswForList = state.state === 'intermission' ? ((state.previous_csw_only_words && state.previous_csw_only_words.length > 0) ? state.previous_csw_only_words : state.csw_only_words) : state.csw_only_words;
        const addedForList = state.state === 'intermission' ? ((state.previous_added_words && state.previous_added_words.length > 0) ? state.previous_added_words : state.added_words) : state.added_words;

        // --- SUBMITTED WORDS LIST (Standard/Found tab) ---
        const listEl = document.getElementById('submitted-words-list');
        if (listEl && activeWordsTab === 'found') {
            if (state.state === 'intermission') {
                // INTERMISSION: Show ALL words

                // 1. Calculate Global Stats (All players)
                const totalWords = state.initial_total_words || state.total_words_count || allWords.length;
                const globalUnique = new Set(allPlayerFoundStrs).size;
                const globalPercentage = totalWords > 0 ? Math.round((globalUnique / totalWords) * 100) : 0;

                // 2. Identify Target Player (Selected player or logged-in user)
                let targetPlayer = null;
                if (selectedPlayerUsername) {
                    const selLower = selectedPlayerUsername.toLowerCase().trim();
                    targetPlayer = (state.players && Array.isArray(state.players) && state.players.find(p => p && p.username && p.username.toLowerCase().trim() === selLower)) ||
                                   (state.previous_players && Array.isArray(state.previous_players) && state.previous_players.find(p => p && p.username && p.username.toLowerCase().trim() === selLower)) ||
                                   null;
                } else {
                    const curLower = (currentUser || '').toLowerCase().trim();
                    const curUid = String(window.currentUserId || '');
                    targetPlayer = (state.players && Array.isArray(state.players) && state.players.find(p => 
                        (p && p.username && p.username.toLowerCase().trim() === curLower) ||
                        (curUid && p && p.user_id && String(p.user_id) === curUid)
                    )) || (state.previous_players && Array.isArray(state.previous_players) && state.previous_players.find(p => 
                        (p && p.username && p.username.toLowerCase().trim() === curLower) ||
                        (curUid && p && p.user_id && String(p.user_id) === curUid)
                    )) || null;
                }

                let rawTargetWords = [];
                if (targetPlayer) {
                    rawTargetWords = (targetPlayer.submitted_words && Array.isArray(targetPlayer.submitted_words) && targetPlayer.submitted_words.length > 0)
                        ? targetPlayer.submitted_words
                        : (targetPlayer.previous_submitted_words && Array.isArray(targetPlayer.previous_submitted_words) ? targetPlayer.previous_submitted_words : []);
                }
                let targetWords = rawTargetWords.map(w => ((typeof w === 'string' ? w : (w && w.word)) || '').toUpperCase().trim()).filter(w => w && !w.includes('?'));

                const isMeSelected = selectedPlayerUsername && currentUser && (selectedPlayerUsername.toLowerCase().trim() === currentUser.toLowerCase().trim());
                if ((!selectedPlayerUsername || isMeSelected) && window._localSubmittedWords) {
                    const existingSet = new Set(targetWords);
                    for (const lw of window._localSubmittedWords) {
                        if (!lw) continue;
                        const lwUpper = lw.toUpperCase().trim();
                        if (!existingSet.has(lwUpper)) {
                            targetWords.push(lwUpper);
                            existingSet.add(lwUpper);
                        }
                    }
                }

                const targetUnique = new Set(targetWords).size;
                const targetPercentage = totalWords > 0 ? Math.round((targetUnique / totalWords) * 100) : 0;

                // Display Both
                let finderButtonHtml = '';
                // Old finders button removed per user request

                let totalPointsValue = state.total_points_count || 0;
                // Cache from all_word_scores during intermission (populated server-side)
                const scoresObj = (state.state === 'intermission' ? (state.previous_all_word_scores || state.all_word_scores) : state.all_word_scores) || null;
                if (totalPointsValue === 0 && scoresObj) {
                    const computed = Object.values(scoresObj).reduce((s, v) =>
                        s + (typeof v === 'number' ? v : (v && v.total) || 0), 0);
                    if (computed > 0) totalPointsValue = computed;
                }
                if (totalPointsValue === 0 && window.lastValidTotalPoints) {
                    totalPointsValue = window.lastValidTotalPoints;
                }
                if (totalPointsValue > 0) window.lastValidTotalPoints = totalPointsValue;

                if (wordsStats) {
                    const statsPrefix = (selectedPlayerUsername && !isMeSelected)
                        ? `<span style="color: #409cff; font-weight: 700;">${selectedPlayerUsername}:</span> `
                        : '';
                    wordsStats.innerHTML = `
                        <div style="line-height: 1.2;" class="stats-text-primary">
                            ${statsPrefix}${targetUnique}/${totalWords} - ${targetPercentage}% (${totalPointsValue} total pts)
                            <div class="stats-text-secondary" style="font-size: 0.75em; margin-top: 2px;">
                                Collective Percentage: ${globalPercentage}%
                            </div>
                            ${finderButtonHtml}
                        </div>`;
                }

                // Ensure all target words (found by player) and local submitted words are in uniqueGlobalFound
                const uniqueGlobalFoundSet = new Set(allPlayerFoundStrs);
                for (const tw of targetWords) {
                    if (tw) uniqueGlobalFoundSet.add(tw);
                }
                if (window._localSubmittedWords) {
                    for (const lw of window._localSubmittedWords) {
                        if (lw) uniqueGlobalFoundSet.add(lw.toUpperCase());
                    }
                }
                const uniqueGlobalFound = [...uniqueGlobalFoundSet];
                const bonusForList = state.previous_bonus_word || state.bonus_word;


                const roundId = `${state.room_id}_${state.current_round}`;
                if (window.lastIntermissionRoundId !== roundId) {
                    window.selectedAllWordsDict = 'all';
                    window.selectedAllWordsLength = 'all';
                    window.selectedAllWordsOrder = 'alphabetical';
                    window.allWordsSortMode = 'alphabetical';
                    window.lastIntermissionRoundId = roundId;
                    if (window._intermissionRandomOrderMap) {
                        window._intermissionRandomOrderMap.clear();
                    }
                }
                const filterJSON = JSON.stringify(window.intermissionTileFilter || null);
                const selectedLen = window.selectedAllWordsLength || 'all';
                const selectedDict = window.selectedAllWordsDict || 'all';
                const selectedOrder = window.selectedAllWordsOrder || 'alphabetical';
                const sortMode = window.allWordsSortMode || 'alphabetical';
                const wordsLen = allWords ? allWords.length : 0;
                const cswLen = cswForList ? cswForList.length : 0;
                const addedLen = addedForList ? addedForList.length : 0;
                const targetCount = targetWords ? targetWords.length : 0;
                const currentRenderKey = `${roundId}_${activeWordsTab}_${state.solving_complete}_${filterJSON}_${selectedLen}_${selectedDict}_${selectedOrder}_${sortMode}_${selectedPlayerUsername || ''}_${targetCount}_${wordsLen}_${cswLen}_${addedLen}`;

                if (window.lastRenderedIntermissionKey !== currentRenderKey) {
                    try {
                        const scoresForList = (state.state === 'intermission' ? (state.previous_all_word_scores || state.all_word_scores) : state.all_word_scores) || {};
                        displayAllWords(allWords, bonusForList, targetWords, uniqueGlobalFound, scoresForList, cswForList, addedForList);
                        window.lastRenderedIntermissionKey = currentRenderKey;
                    } catch (renderErr) {
                        console.error('[Intermission Words Render Error]', renderErr);
                        window.lastRenderedIntermissionKey = currentRenderKey;
                    }
                }
                if (state.game_type === 'split' || state.game_type === 'fcfs' || state.game_type === '3d') addSplitViewBoardToggle();

            } else if (state.game_type !== 'fcfs') {
                // ACTIVE STATE (Not Intermission) & Not FCFS
                // Personal List for Standard, Split, AND Accumulative
                const currentUserIdStr = String(window.currentUserId || currentUser || '');
                const myPlayer = state.players.find(p => 
                    (p.username && p.username.toLowerCase().trim() === (currentUser || "").toLowerCase().trim()) ||
                    (p.user_id && String(p.user_id) === currentUserIdStr)
                );
                
                let myWords = myPlayer ? [...(myPlayer.submitted_words || [])] : [];
                
                // SAFEGUARD: Preserve locally submitted words to prevent polls from wiping active words
                if (window._localSubmittedWordsList && window._localSubmittedWordsList.length > 0) {
                    const serverWordSet = new Set();
                    myWords.forEach(w => {
                        const str = (typeof w === 'string' ? w : (w && w.word) || '').toUpperCase().trim();
                        if (str) serverWordSet.add(str);
                    });
                    
                    for (const localObj of window._localSubmittedWordsList) {
                        const lWord = (typeof localObj === 'string' ? localObj : (localObj && localObj.word) || '').toUpperCase().trim();
                        if (lWord && !serverWordSet.has(lWord)) {
                            myWords.push(localObj);
                            serverWordSet.add(lWord);
                        }
                    }
                }


                // 2. Personal Stats Only (Active)
                const totalWords = state.initial_total_words || state.total_words_count || allWords.length;
                const uniqueFound = new Set(myWords.map(w => (typeof w === 'string' ? w : w.word).toUpperCase())).size;
                const percentage = totalWords > 0 ? Math.round((uniqueFound / totalWords) * 100) : 0;

                // Total points — use server value, fall back to last known good
                let totalPoints = state.total_points_count || 0;
                if (totalPoints === 0 && window.lastValidTotalPoints) totalPoints = window.lastValidTotalPoints;
                if (totalPoints === 0 && state.all_word_scores) {
                    totalPoints = Object.values(state.all_word_scores).reduce((s, v) =>
                        s + (typeof v === 'number' ? v : (v && v.total) || 0), 0);
                }
                if (totalPoints > 0) window.lastValidTotalPoints = totalPoints;

                const safeWordsStats = document.getElementById('words-stats') || wordsStats;
                if (safeWordsStats) {
                    const statsText = `${uniqueFound}/${totalWords} - ${percentage}% (${totalPoints} total pts)`;
                    if (safeWordsStats.textContent !== statsText) {
                        safeWordsStats.textContent = statsText;
                    }
                    if (safeWordsStats.style.display !== 'block') {
                        safeWordsStats.style.display = 'block';
                    }
                }

                // 24H Room Fireworks: Check if all words on the board have been found (Active rounds only)
                if (is24H && totalWords > 0 && uniqueFound >= totalWords && state.state === 'active') {
                    if (!defFireworksActive) startDefinitionFireworks();
                } else if (is24H && (state.state !== 'active' || (totalWords > 0 && uniqueFound < totalWords)) && defFireworksActive) {
                    stopDefinitionFireworks();
                }

                const sortedWords = [...myWords].sort((a, b) => 
                    (b.time || 0) - (a.time || 0) || 
                    (typeof a === 'string' ? a : (a && a.word) || '').localeCompare(typeof b === 'string' ? b : (b && b.word) || '')
                );
                if (sortedWords.length === 0) {
                    const emptyHtml = '<p class="placeholder">Find words on the board!</p>';
                    if (lastSubmittedWordsHtml !== emptyHtml) {
                        lastSubmittedWordsHtml = emptyHtml;
                        listEl.innerHTML = emptyHtml;
                    }
                } else {
                    const newHtml = sortedWords.map(w => {
                        const word = typeof w === 'string' ? w : w.word;
                        const wordUpper = word.toUpperCase();
                        const pointsObj = (typeof w === 'object' && w !== null && w.score_details)
                            ? w.score_details
                            : (state.all_word_scores && state.all_word_scores[wordUpper]);
                        
                        let ptsNum = typeof w === 'string' ? 0 : (w.points || 0);
                        if (typeof pointsObj === 'object' && pointsObj !== null && pointsObj.total !== undefined) {
                            ptsNum = pointsObj.total;
                        } else if (state.all_word_scores && typeof state.all_word_scores[wordUpper] === 'number') {
                            ptsNum = state.all_word_scores[wordUpper];
                        }
                        
                        let ptsDisplay = ptsNum;

                        const bwUpper = (state.bonus_word || '').trim().toUpperCase();
                        const isBonus = Boolean(bwUpper ? (wordUpper === bwUpper) : (w && typeof w === 'object' && w.is_bonus));

                        if (typeof pointsObj === 'object' && pointsObj !== null) {
                            const bonusWordPts = isBonus ? (pointsObj.bonus_word_points || 0) : 0;
                            const bonusLetterPts = pointsObj.bonus_letter_points || 0;
                            const eoPts = pointsObj.either_or_points || 0;
                            if (!isBonus && pointsObj.bonus_word_points) {
                                ptsNum = Math.max(0, ptsNum - Number(pointsObj.bonus_word_points));
                            }
                            const basePts = pointsObj.base !== undefined ? pointsObj.base : (ptsNum - bonusWordPts - bonusLetterPts - eoPts);

                            let parts = [basePts];
                            if (bonusWordPts > 0) parts.push(bonusWordPts);
                            if (bonusLetterPts > 0) parts.push(bonusLetterPts);
                            if (eoPts > 0) parts.push(eoPts);

                            if (parts.length > 1) {
                                ptsDisplay = `${parts.join(' + ')} = ${ptsNum}`;
                            } else {
                                ptsDisplay = ptsNum;
                            }
                        }
                        const isCSWOnly = cswForList && cswForList.some(csw => csw.toUpperCase() === wordUpper);
                        const isAddedWord = addedForList && addedForList.some(aw => aw.toUpperCase() === wordUpper);

                        let className = 'word-item player-word';
                        if (isBonus) {
                            className += ' bonus-word';
                        } else if (isAddedWord) {
                            className += ' added-word';
                        } else if (isCSWOnly) {
                            className += ' csw-only';
                        }
                        if (ptsNum < 0) className += ' penalty-word';
                        if (highlightedFoundWord === wordUpper) className += ' finder-active';

                        // All words in this list ARE found by user
                        const indicator = '<span class="found-indicator present">✓</span>';

                        return `<div class="${className}" data-word="${word}" style="display:flex; justify-content:space-between; cursor:pointer;">
                            <span>${indicator}${word}</span>
                            <span class="word-item-pts">${ptsDisplay}</span>
                        </div>`;
                    }).join('');

                    if (newHtml !== lastSubmittedWordsHtml) {
                        const prevScrollTop = listEl.scrollTop;
                        lastSubmittedWordsHtml = newHtml;
                        listEl.innerHTML = newHtml;

                        // Preserve scroll position
                        if (prevScrollTop > 0) {
                            listEl.scrollTop = prevScrollTop;
                        }

                        // Add click listeners
                        listEl.querySelectorAll('.word-item').forEach(item => {
                            item.onclick = (e) => {
                                if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
                                const word = item.dataset.word;
                                if (word && typeof window.toggleWordSelection === 'function') {
                                    window.toggleWordSelection(word, item);
                                }
                            };
                        });
                    }
                }
            } else {
                // FCFS: Shared Live Feed
                // Use dedicated shared list from server (The Authoritative Source)
                let allFoundWords = [...(state.fcfs_found_words || [])];
                
                // If the server list is missing entirely (undefined) but we have player words, use those as fallback
                if (state.fcfs_found_words === undefined && state.players && Array.isArray(state.players)) {
                    state.players.forEach(p => {
                        const words = p.submitted_words || [];
                        words.forEach(w => {
                            const wordStr = (typeof w === 'string' ? w : w.word) || '';
                            const wordUpper = wordStr.toUpperCase();
                            if (!wordUpper) return;

                            const alreadyIn = allFoundWords.some(afw => (afw.word || '').toUpperCase() === wordUpper);
                            if (!alreadyIn) {
                                let wObj = (typeof w === 'string') ? { word: w, points: '?', time: 0 } : { ...w };
                                wObj.finder = p.username;
                                wObj.is_ai = p.is_ai || (p.username && p.username.toLowerCase().includes('bot'));
                                allFoundWords.push(wObj);
                            }
                        });
                    });
                }

                const totalWords = state.initial_total_words || state.total_words_count || allWords.length;
                const uniqueFound = new Set(allFoundWords.map(w => (typeof w === 'string' ? w : w.word).toUpperCase())).size;
                const percentage = totalWords > 0 ? Math.round((uniqueFound / totalWords) * 100) : 0;
                let totalPoints = state.total_points_count || 0;
                if (state.state === 'intermission' && totalPoints === 0 && window.lastValidTotalPoints) {
                    totalPoints = window.lastValidTotalPoints;
                }
                if (totalPoints > 0) window.lastValidTotalPoints = totalPoints;

                const safeWordsStats = document.getElementById('words-stats');
                if (safeWordsStats) safeWordsStats.textContent = `${uniqueFound}/${totalWords} - ${percentage}% (${totalPoints} total pts)`;

                // 24H Room Fireworks: Check if all words on the board have been found (FCFS, Active rounds only)
                if (is24H && totalWords > 0 && uniqueFound >= totalWords && state.state === 'active') {
                    startDefinitionFireworks();
                } else if (is24H && (state.state !== 'active' || (totalWords > 0 && uniqueFound < totalWords)) && defFireworksActive) {
                    stopDefinitionFireworks();
                }

                const sortedWords = allFoundWords.sort((a, b) => (b.time || 0) - (a.time || 0));
                const threshold = 150;
                const isAtBottom = (listEl.scrollTop + listEl.clientHeight >= listEl.scrollHeight - threshold);
                const wasEmpty = listEl.innerHTML.includes('placeholder') || listEl.children.length === 0;

                if (sortedWords.length === 0) {
                    listEl.innerHTML = '<p class="placeholder">Find words!</p>';
                } else {
                    const html = sortedWords.map(wObj => {
                        const word = wObj.word;
                        const wordUpper = word.toUpperCase();
                        const points = wObj.points;
                        const finder = wObj.finder || (wObj.is_ai ? 'AI' : 'Someone');
                        const isMe = finder && currentUser && finder.toLowerCase().trim() === currentUser.toLowerCase().trim();
                        const indicator = isMe ? '<span class="found-indicator present">✓</span>' : (wObj.is_ai ? '<span>🤖</span>' : '<span>🔸</span>');

                        const bwUpper = (state.bonus_word || '').trim().toUpperCase();
                        const isBonus = Boolean(bwUpper ? (wordUpper === bwUpper) : (wObj && typeof wObj === 'object' && wObj.is_bonus));
                        const isAddedWord = addedForList && addedForList.some(aw => aw.toUpperCase() === wordUpper);
                        const isCSWOnly = cswForList && cswForList.some(csw => csw.toUpperCase() === wordUpper);

                        let className = 'word-item';
                        if (isMe) className += ' player-word';
                        else className += ' opponent-word';

                        if (isBonus) className += ' bonus-word';
                        else if (isAddedWord) className += ' added-word';
                        else if (isCSWOnly) className += ' csw-only';
                        
                        if (highlightedFoundWord === wordUpper) className += ' finder-active';

                        return `<div class="${className}" data-word="${word}" style="display:flex; justify-content:space-between; align-items:center; cursor:pointer;">
                            <div>${indicator}<span style="font-weight:bold;">${word}</span><span style="font-size:0.8em; opacity:0.7; margin-left:6px;">(${finder})</span></div>
                            <span style="opacity:0.8">${points}</span>
                        </div>`;
                    }).join('');

                    if (html !== lastFcfsWordsHtml) {
                        const prevScrollTop = listEl.scrollTop;
                        lastFcfsWordsHtml = html;
                        listEl.innerHTML = html;

                        if (prevScrollTop > 0 && !wasEmpty) {
                            listEl.scrollTop = prevScrollTop;
                        }

                        // Add click listeners
                        listEl.querySelectorAll('.word-item').forEach(item => {
                            item.onclick = (e) => {
                                if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
                                const word = item.dataset.word;
                                if (word && typeof window.toggleWordSelection === 'function') {
                                    window.toggleWordSelection(word, item);
                                }
                            };
                        });

                        // For FCFS Feed (Newest at top), we don't automatically scroll to bottom.
                        // If it was empty, ensure we are at top.
                        if (wasEmpty) {
                            requestAnimationFrame(() => { listEl.scrollTop = 0; });
                        }
                    }
                }
            }
        }

        // --- REMAINING TAB ---
        const cluesListEl = document.getElementById('clues-list');
        const remainingListEl = document.getElementById('remaining-words-list');
        const showRemainingInClues = is24H && activeWordsTab === 'clues' && window._cluesShowRemaining;
        if ((remainingListEl && activeWordsTab === 'remaining') || showRemainingInClues) {
            let myFoundStrs = [];
            const isIntermission = state.state === 'intermission';
            if (state.game_type === 'fcfs') {
                myFoundStrs = allPlayerFoundStrs;
            } else {
                const me = state.players && Array.isArray(state.players) ? state.players.find(p => 
                    (currentUser && p.username && p.username.toLowerCase().trim() === currentUser.toLowerCase().trim()) ||
                    (window.currentUserId && p.user_id && String(p.user_id) === String(window.currentUserId)) ||
                    (state.your_user_id && p.user_id && String(p.user_id) === String(state.your_user_id))
                ) : null;
                if (me) {
                    const pWords = (me.submitted_words && Array.isArray(me.submitted_words) && me.submitted_words.length > 0)
                        ? me.submitted_words
                        : (me.previous_submitted_words || []);
                    myFoundStrs = pWords.map(w => (typeof w === 'string' ? w : (w && w.word) || '').toUpperCase()).filter(w => w && !w.includes('?'));
                }
                if (!isIntermission && window._localSubmittedWords && window._localSubmittedWords.size > 0) {
                    window._localSubmittedWords.forEach(w => {
                        const wUpper = (w || '').toUpperCase().trim();
                        if (wUpper && !myFoundStrs.includes(wUpper)) {
                            myFoundStrs.push(wUpper);
                        }
                    });
                }
            }

            // User Request Fix: Persistence - Keep showing the previous round's remaining words 
            // for the ENTIRE intermission. We only switch to the new round data when state is 'active'.
            const showRealtimeCounts = !isIntermission && state.total_counts_by_len;
            
            let countsByLen = {};
            let totalByLenMap = {};
            let foundByLenMap = {};

            if (showRealtimeCounts) {
                // Real-time mode: calculate remaining from server totals minus found words
                const totalByLen = state.total_counts_by_len || {};
                
                // ROUND SYNC: If the server provided a round tag, verify it matches the current round.
                // Allow ±1 tolerance: at the exact transition moment the tag may lag by 1 poll cycle.
                const expectedRound = state.current_round;
                const roundDiff = totalByLen._round !== undefined ? Math.abs(totalByLen._round - expectedRound) : 0;
                
                if (totalByLen._round !== undefined && roundDiff > 1) {
                    console.warn(`[Remaining-Sync] Mismatch (Counts Round: ${totalByLen._round}, Expected: ${expectedRound}).`);
                    const targetEl = showRemainingInClues ? cluesListEl : remainingListEl;
                    if (targetEl) {
                        targetEl.innerHTML = '<p class="placeholder" style="opacity: 0.6; font-style: italic;">Syncing word counts...</p>';
                    }
                    return; 
                }
                
                const foundByLen = {};
                
                const isFCFS = state.game_type === 'fcfs';
                const sourceWords = isFCFS ? (state.fcfs_found_words || []) : myFoundStrs;
                
                // CRITICAL SYNC: Only subtract VALID words from the board totals.
                // Subtracting penalties or duplicates makes the Remaining tab inaccurate.
                const validFound = sourceWords.filter(w => {
                    if (typeof w === 'string') return true; // Standard word
                    return (w.points > 0 || (w.score_details && w.score_details.total > 0));
                });
                
                validFound.forEach(w => {
                    const wordStr = (typeof w === 'string' ? w : (w && w.word) || '');
                    const l = wordStr ? wordStr.length : 0;
                    if (l > 0) foundByLen[l] = (foundByLen[l] || 0) + 1;
                });
                
                let useWordsFallback = false;
                const wordsByLenFromList = {};
                if (allWords && allWords.length > 0) {
                    let serverSum = 0;
                    for (let i = 1; i <= 30; i++) {
                        serverSum += (totalByLen[i] !== undefined ? totalByLen[i] : (totalByLen[String(i)] !== undefined ? totalByLen[String(i)] : 0));
                    }
                    allWords.forEach(w => {
                        const str = (typeof w === 'string' ? w : (w && w.word) || '');
                        const len = str.length;
                        if (len >= 1 && len <= 30) wordsByLenFromList[len] = (wordsByLenFromList[len] || 0) + 1;
                    });
                    const curMin = state.current_min_length || 3;
                    const serverMinCnt = (totalByLen[curMin] !== undefined ? totalByLen[curMin] : (totalByLen[String(curMin)] || 0));
                    if (serverSum !== allWords.length || (wordsByLenFromList[curMin] > 0 && serverMinCnt === 0)) {
                        useWordsFallback = true;
                    }
                }

                for (let i = 1; i <= 30; i++) {
                    const serverTotalForLen = useWordsFallback
                        ? (wordsByLenFromList[i] || 0)
                        : (totalByLen[i] !== undefined ? totalByLen[i] : (totalByLen[String(i)] !== undefined ? totalByLen[String(i)] : 0));
                    totalByLenMap[i] = serverTotalForLen;
                    foundByLenMap[i] = foundByLen[i] || 0;
                    countsByLen[i] = Math.max(0, serverTotalForLen - (foundByLen[i] || 0));
                }

                // HEADER SYNC is handled by updateGameStatsHeader to avoid fighting/duplicate labels
            } else {
                // Intermission/Clues fallback: calculate from explicit list or previous_total_counts_by_len
                const prevTotals = state.previous_total_counts_by_len || state.total_counts_by_len || {};
                for (let i = 1; i <= 30; i++) {
                    totalByLenMap[i] = (prevTotals[i] !== undefined ? prevTotals[i] : (prevTotals[String(i)] !== undefined ? prevTotals[String(i)] : 0));
                    foundByLenMap[i] = 0;
                    countsByLen[i] = 0;
                }

                if (allWords && allWords.length > 0) {
                    for (let i = 1; i <= 30; i++) totalByLenMap[i] = 0;
                    allWords.forEach(w => {
                        const str = (typeof w === 'string' ? w : (w && w.word) || '');
                        const len = str.length;
                        if (len >= 1 && len <= 30) totalByLenMap[len] = (totalByLenMap[len] || 0) + 1;
                    });
                }

                if (myFoundStrs && myFoundStrs.length > 0) {
                    myFoundStrs.forEach(w => {
                        const str = (typeof w === 'string' ? w : (w && w.word) || '');
                        const len = str.length;
                        if (len >= 1 && len <= 30) foundByLenMap[len] = (foundByLenMap[len] || 0) + 1;
                    });
                }

                for (let i = 1; i <= 30; i++) {
                    const tot = totalByLenMap[i] || 0;
                    const fnd = foundByLenMap[i] || 0;
                    countsByLen[i] = Math.max(0, tot - fnd);
                }
            }

            let html = '<table id="remaining-words-table">';
            let minLen = state.current_min_length || 3;
            const wordList = state.all_words || state.previous_all_words;
            if (wordList) {
                const wordsArr = Array.isArray(wordList) ? wordList : Object.keys(wordList);
                if (wordsArr.length > 0) {
                    let actualShortest = 999;
                    for (let idx = 0; idx < wordsArr.length; idx++) {
                        const w = wordsArr[idx];
                        if (w && w.length < actualShortest) actualShortest = w.length;
                    }
                    if (actualShortest < 999 && actualShortest > minLen) {
                        minLen = actualShortest;
                    }
                }
            }
            let maxLen = 30;
            // Highest letter length findable on the board across all game rooms
            let highestFindableLen = 0;
            for (let i = 30; i >= 1; i--) {
                if ((totalByLenMap[i] || 0) > 0) {
                    highestFindableLen = i;
                    break;
                }
            }
            const wordListForMax = isIntermission ? (state.previous_all_words || state.all_words) : (state.all_words || state.previous_all_words);
            if (wordListForMax && (Array.isArray(wordListForMax) ? wordListForMax.length > 0 : Object.keys(wordListForMax).length > 0)) {
                const wordsArr = Array.isArray(wordListForMax) ? wordListForMax : Object.keys(wordListForMax);
                for (let wIdx = 0; wIdx < wordsArr.length; wIdx++) {
                    const w = wordsArr[wIdx];
                    const len = typeof w === 'string' ? w.length : ((w && w.word) ? w.word.length : 0);
                    if (len > highestFindableLen) highestFindableLen = len;
                }
            }
            if (highestFindableLen > 0) {
                maxLen = Math.max(minLen, highestFindableLen);
            } else {
                if (isSubanagramsRoom || state.game_type === 'subanagrams') {
                    if (state.sequence_length) {
                        maxLen = state.sequence_length;
                    } else if (state.board && state.board.length > 0) {
                        maxLen = Array.isArray(state.board[0]) ? Math.max(state.board.length, state.board[0].length) : state.board.length;
                    }
                } else if (state.board && state.board.length > 0) {
                    const rows = state.board.length;
                    const cols = Array.isArray(state.board[0]) ? state.board[0].length : 1;
                    maxLen = Math.min(16, rows * cols);
                } else {
                    maxLen = minLen;
                }
            }
            for (let i = minLen; i <= maxLen; i++) {
                const total = totalByLenMap[i] || 0;
                const found = foundByLenMap[i] || 0;
                const missed = countsByLen[i] || 0;
                const pct = total > 0 ? Math.round((found / total) * 100) : 0;
                html += `<tr><td class="len-cell">${i}LW</td><td class="count-cell">${found} + ${missed} = ${total}&nbsp;&nbsp;(${pct}%)</td></tr>`;
            }
            html += '</table>';
            
            const targetEl = showRemainingInClues ? cluesListEl : remainingListEl;
            const modeChanged = targetEl && targetEl.dataset.viewMode !== 'remaining';
            if (targetEl && (html !== lastRemainingWordsHtml || modeChanged)) {
                const prevScrollTop = targetEl.scrollTop;
                lastRemainingWordsHtml = html;
                targetEl.dataset.viewMode = 'remaining';
                targetEl.innerHTML = html;
                if (prevScrollTop > 0) {
                    targetEl.scrollTop = prevScrollTop;
                }
                if (showRemainingInClues) {
                    targetEl.style.display = 'block';
                    targetEl.style.width = '100%';
                }
            }
        }

        // --- CLUES TAB (24H Only) ---
        const cluesToggleBtn = document.getElementById('clues-toggle-remaining-btn');
        if (cluesToggleBtn) {
            cluesToggleBtn.style.display = is24H ? 'block' : 'none';
            cluesToggleBtn.textContent = window._cluesShowRemaining ? 'Return to Clues' : 'Remaining';
        }

        const cluesTabTitle = document.getElementById('clues-tab-title');
        if (cluesTabTitle) {
            cluesTabTitle.textContent = (is24H && window._cluesShowRemaining) ? 'Remaining' : 'Clues';
        }
        const cluesLegend = document.getElementById('clues-remaining-legend');
        if (cluesLegend) {
            cluesLegend.style.display = (is24H && window._cluesShowRemaining) ? 'block' : 'none';
        }

        const cluesTabsEl = document.getElementById('clues-length-tabs');
        if (cluesTabsEl) {
            const showTabs = is24H && !window._cluesShowRemaining;
            cluesTabsEl.style.display = showTabs ? 'flex' : 'none';
            if (showTabs) {
                const boardLengths = new Set();
                (allWords || []).forEach(w => {
                    const wStr = (typeof w === 'string' ? w : (w.word || ''));
                    if (wStr && wStr.length >= 3) boardLengths.add(wStr.length);
                });
                if (boardLengths.size === 0 && state.total_counts_by_len) {
                    for (const [k, v] of Object.entries(state.total_counts_by_len)) {
                        if (!k.startsWith('_')) {
                            const num = parseInt(k, 10);
                            if (!isNaN(num) && num >= 3 && v > 0) boardLengths.add(num);
                        }
                    }
                }
                const sortedLengths = Array.from(boardLengths).sort((a, b) => a - b);
                
                let currentFilter = window._cluesLengthFilter || 'ALL';
                if (currentFilter !== 'ALL' && !boardLengths.has(parseInt(currentFilter, 10))) {
                    currentFilter = 'ALL';
                    window._cluesLengthFilter = 'ALL';
                }

                let tabsHtml = `<button type="button" class="clues-len-tab ${currentFilter === 'ALL' ? 'active' : ''}" data-length="ALL">ALL</button>`;
                sortedLengths.forEach(len => {
                    const isActive = (currentFilter === String(len) || currentFilter === len);
                    tabsHtml += `<button type="button" class="clues-len-tab ${isActive ? 'active' : ''}" data-length="${len}">${len}LW</button>`;
                });
                if (cluesTabsEl.innerHTML !== tabsHtml) {
                    cluesTabsEl.innerHTML = tabsHtml;
                }
            }
        }

        if (cluesListEl && activeWordsTab === 'clues') {
            if (!window._cluesShowRemaining) {
                cluesListEl.style.display = '';
                cluesListEl.style.width = '';
                const oldScrollTop = cluesListEl.scrollTop;
                
                const myPlayer = state.players.find(p => p.username.toLowerCase() === (currentUser || "").toLowerCase());
                const myWords = myPlayer ? myPlayer.submitted_words : [];
                const foundSet = new Set(myWords.map(w => (typeof w === 'string' ? w : w.word).toUpperCase()));
                const unfoundWords = allWords.filter(w => !foundSet.has((typeof w === 'string' ? w : (w.word || '')).toUpperCase()));
                console.log('[CluesDebug] allWords:', allWords.length, 'foundSet:', foundSet.size, 'unfound:', unfoundWords.length);

                let filteredUnfoundWords = unfoundWords;
                const currentFilter = window._cluesLengthFilter || 'ALL';
                if (currentFilter !== 'ALL') {
                    const targetLen = parseInt(currentFilter, 10);
                    filteredUnfoundWords = unfoundWords.filter(w => (typeof w === 'string' ? w : (w.word || '')).length === targetLen);
                }

                if (filteredUnfoundWords.length === 0) {
                    if (currentFilter !== 'ALL') {
                        cluesListEl.innerHTML = `<p class="placeholder">All ${currentFilter}LW clues found!</p>`;
                    } else {
                        cluesListEl.innerHTML = '<p class="placeholder">All words found!</p>';
                    }
                } else {
                    // Sort Clues Alpha for better searching
                    filteredUnfoundWords.sort((a, b) => {
                        const aStr = typeof a === 'string' ? a : (a.word || '');
                        const bStr = typeof b === 'string' ? b : (b.word || '');
                        return aStr.length - bStr.length || aStr.localeCompare(bStr);
                    });
                    const clueListHtml = filteredUnfoundWords.map(w => {
                        const wordStr = typeof w === 'string' ? w : (w.word || '');
                        const prefix = wordStr.substring(0, 2);
                        let sum = 0;
                        for (let char of wordStr.toUpperCase()) {
                            sum += (window.LETTER_VALUES || LETTER_VALUES)[char] || 1;
                        }
                        return `
                            <div class="clue-item">
                                <span class="clue-prefix">${prefix}..</span>
                                <div class="clue-divider"></div>
                                <span class="clue-stats">${wordStr.length} Letters &bull; ${sum} pts</span>
                            </div>
                        `;
                    }).join('');
                    
                    const cluesModeChanged = cluesListEl.dataset.viewMode !== 'clues';
                    if (clueListHtml !== lastCluesWordsHtml || cluesModeChanged) {
                        lastCluesWordsHtml = clueListHtml;
                        cluesListEl.dataset.viewMode = 'clues';
                        cluesListEl.innerHTML = clueListHtml;
                        if (oldScrollTop > 0) {
                            cluesListEl.scrollTop = oldScrollTop;
                        }
                    }
                }
            }
        }

        // --- PREVIOUS DAY TAB (24H Only) ---
        const prevListEl = document.getElementById('previous-words-list');
        if (prevListEl && activeWordsTab === 'previous') {
            const oldScrollTop = prevListEl.scrollTop;
            
            let prevAll = [];
            if (state.previous_all_words) {
                if (Array.isArray(state.previous_all_words)) {
                    prevAll = state.previous_all_words;
                } else {
                    prevAll = Object.keys(state.previous_all_words);
                }
            }

            if (prevAll.length === 0) {
                prevListEl.innerHTML = '<p class="placeholder">No previous data.</p>';
            } else {
                // PERSONAL HISTORY: Use my restored player's previous words OR persisted history
                // Note: state.players might be empty if wiped by 24h reset!
                const myPlayer = (state.players || []).find(p => p.username.toLowerCase() === (currentUser || "").toLowerCase());
                let myPrevWords = myPlayer ? (myPlayer.previous_submitted_words || []) : [];

                // BACKUP: If player was wiped (24h daily reset), check history
                console.log('[PreviousTab] Checking history. MyPrev:', myPrevWords.length, 'Hist:', !!state.previous_day_history);
                if (myPrevWords.length === 0 && state.previous_day_history) {
                    const normalizedCurrent = currentUser ? currentUser.trim().toLowerCase() : '';
                    // retrieve locally saved username as fallback (for Guests who get reset)
                    const localUser = localStorage.getItem('last_morpheme_user');
                    const normalizedLocal = localUser ? localUser.trim().toLowerCase() : '';

                    console.log('[PreviousTab] Searching for:', normalizedCurrent, 'or Local:', normalizedLocal);

                    Object.values(state.previous_day_history).forEach(record => {
                        if (record.username) {
                            const recName = record.username.trim().toLowerCase();
                            // Match either current session name OR locally saved name
                            if ((normalizedCurrent && recName === normalizedCurrent) ||
                                (normalizedLocal && recName === normalizedLocal)) {
                                myPrevWords = record.found_words || [];
                                console.log('[PreviousTab] Restored from HISTORY (Match found for:', record.username, ') Words:', myPrevWords.length);
                            }
                        }
                    });
                }

                console.log('[PreviousTab] Rendering. PrevAll:', prevAll.length, 'MyPrev:', myPrevWords.length);

                const foundSet = new Set(myPrevWords.map(w => (typeof w === 'string' ? w : w.word).toUpperCase()));

                const foundList = [];
                const missedList = [];

                prevAll.forEach(w => {
                    if (foundSet.has(w.toUpperCase())) {
                        foundList.push(w);
                    } else {
                        missedList.push(w);
                    }
                });

                // Sort function: Length desc, then Alpha
                const sortFn = (a, b) => {
                    if (a.length !== b.length) return b.length - a.length;
                    return a.toUpperCase().localeCompare(b.toUpperCase());
                };

                foundList.sort(sortFn);
                missedList.sort(sortFn);

                const prevCSWOnly = (state.previous_csw_only_words || []).map(w => w.toUpperCase());

                // Render Helper
                const renderRow = (w, isFound) => {
                    const isCSWOnly = prevCSWOnly.includes(w.toUpperCase());
                    let statusClass = isFound ? 'player-word' : 'missed';
                    if (!isFound && isCSWOnly) statusClass += ' csw-only';
                    const icon = isFound ? '✓' : '✗';
                    
                    const wUpper = w.toUpperCase();
                    const playerWordObj = myPrevWords.find(pw => (typeof pw === 'string' ? pw : pw.word).toUpperCase() === wUpper);
                    const rawDetails = (playerWordObj && playerWordObj.score_details)
                        ? playerWordObj.score_details
                        : (state.previous_all_word_scores && (state.previous_all_word_scores[w] || state.previous_all_word_scores[wUpper]));
                    const details = (typeof rawDetails === 'object' && rawDetails !== null) ? rawDetails : null;
                    const totalPoints = (playerWordObj && playerWordObj.points !== undefined)
                        ? playerWordObj.points
                        : (details ? (details.total || 0) : (typeof rawDetails === 'number' ? rawDetails : 0));

                    const bwTarget = ((state.previous_bonus_word || state.bonus_word || '').toUpperCase().trim());
                    const isBW = Boolean(bwTarget ? (bwTarget === wUpper) : (details && (details.bonus_word_points || 0) > 0));
                    const bwPts = isBW ? ((details && details.bonus_word_points !== undefined) ? details.bonus_word_points : w.length) : 0;
                    const blPts = details ? (details.bonus_letter_points || 0) : 0;
                    const eoPts = details ? (details.either_or_points || 0) : 0;
                    const totalBonus = bwPts + blPts + eoPts;

                    let ptsDisplay = totalPoints;
                    if (totalBonus > 0) {
                        const base = details && details.base !== undefined ? details.base : Math.max(0, totalPoints - totalBonus);
                        ptsDisplay = `${base} + ${totalBonus} = ${totalPoints}`;
                    }

                    return `<div class="word-item ${statusClass}" data-word="${w}" style="display:flex; justify-content:space-between; cursor:pointer;">
                        <span>${w}</span>
                        <span class="word-item-pts">${ptsDisplay} ${icon}</span>
                    </div>`;
                };

                // Render Sections
                let html = '';

                // BOARD DISPLAY
                const boardHtml = state.previous_board ? `<div id="prev-board-container"></div>` : '';
                html += boardHtml;

                const isDaily = state.time_limit >= 7200;

                if (!isDaily) {
                    // Found Section (only in standard/tournament non-24h rooms)
                    html += `<div style="padding:10px; background:rgba(0,0,0,0.1); font-weight:bold; color:#4a90e2;">FOUND (${foundList.length})</div>`;
                    if (foundList.length > 0) {
                        html += foundList.map(w => renderRow(w, true)).join('');
                    } else {
                        html += `<div style="padding:15px; text-align:center; font-style:italic; opacity:0.6;">None</div>`;
                    }
                }

                // Missed Section
                const missedMargin = isDaily ? '' : ' margin-top:10px;';
                html += `<div style="padding:10px; background:rgba(0,0,0,0.1); font-weight:bold;${missedMargin} color:#888;">MISSED (${missedList.length})</div>`;
                if (missedList.length > 0) {
                    html += missedList.map(w => renderRow(w, false)).join('');
                } else {
                    html += `<div style="padding:15px; text-align:center; font-style:italic; opacity:0.6;">None</div>`;
                }

                if (html !== lastPreviousWordsHtml) {
                    lastPreviousWordsHtml = html;
                    prevListEl.innerHTML = html;
                    if (oldScrollTop > 0) {
                        prevListEl.scrollTop = oldScrollTop;
                    }

                    // Render the board after HTML is injected
                    if (state.previous_board) {
                        const boardCont = document.getElementById('prev-board-container');
                        renderPreviousBoard(state.previous_board, boardCont);
                    }

                    // Add click listeners for definitions
                    prevListEl.querySelectorAll('.word-item').forEach(item => {
                        item.addEventListener('click', (e) => {
                            if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
                            const word = item.dataset.word;
                            if (word && typeof window.toggleWordSelection === 'function') {
                                window.toggleWordSelection(word, item);
                            }
                        });
                    });
                }
            }
        }

        // --- ROOM HISTORY TAB ---
        const historyListEl = document.getElementById('winners-list');
        if (historyListEl && activeWordsTab === 'history') {
            const rawHistory = state.winners_history || [];
            // Deduplicate by round number so each round has exactly one distinct winner entry
            const seenRounds = new Set();
            const history = [];
            for (const h of rawHistory) {
                const rNum = h.round;
                if (!seenRounds.has(rNum)) {
                    seenRounds.add(rNum);
                    history.push(h);
                }
            }

            if (history.length === 0) {
                historyListEl.innerHTML = '<p class="placeholder" style="text-align:center; margin-top:20px;">No winners recorded yet.</p>';
            } else {
                historyListEl.innerHTML = history.map(h => {
                    const winnersHtml = h.winners.map(w => {
                        const name = typeof w === 'string' ? w : w.username;
                        const rating = typeof w === 'string' ? 0 : (w.rating || 0);
                        const rColor = window.getRatingColor ? window.getRatingColor(rating) : '#f1f1f1';
                        const shineClass = window.getRatingShineClass ? window.getRatingShineClass(rating) : '';

                        return `
                            <div style="display: flex; align-items: center; gap: 8px;">
                                <div class="rating-square${shineClass ? ` ${shineClass}` : ''}" onclick="if (window.showMiniProfile) window.showMiniProfile('${name}'); event.stopPropagation();" style="width: 12px; height: 12px; background: ${rColor}; border-radius: 2px; box-shadow: 0 0 5px ${rColor}44; cursor: pointer;" title="View Mini-Profile"></div>
                                <span style="font-weight: 700; color: var(--text-primary); font-size: 0.95rem; cursor: pointer;" onclick="if (window.showMiniProfile) window.showMiniProfile('${name}'); event.stopPropagation();" title="View Mini-Profile">${name}</span>
                                <span style="font-size: 0.8rem; opacity: 0.5; font-weight: 600;">(${rating})</span>
                            </div>
                        `;
                    }).join('');

                    const tStamp = h.timestamp || 0;
                    return `
                        <div class="history-item" style="padding: 12px 15px; border-bottom: 1px solid rgba(255,255,255,0.05); display: flex; justify-content: space-between; align-items: center; transition: background 0.2s;">
                            <div style="display: flex; flex-direction: column; gap: 4px;">
                                ${winnersHtml}
                                <span style="font-size: 0.7rem; opacity: 0.4; font-weight: 700; letter-spacing: 0.5px; text-transform: uppercase;">Round ${h.round}</span>
                            </div>
                            <div style="background: rgba(255,215, 0, 0.1); border: 1px solid rgba(255,215, 0, 0.2); padding: 5px 10px; border-radius: 8px; font-weight: 900; color: #ffd700; font-size: 1rem; box-shadow: 0 2px 10px rgba(0,0,0,0.2); display: flex; align-items: center; gap: 10px;">
                                <span>${h.score}<span style="font-size: 0.65rem; opacity: 0.8; font-weight: 800; margin-left: 3px;">PTS</span></span>
                                <button title="Watch Replay" onclick="event.stopPropagation(); watchRoundHistory('${state.room_id}', ${h.round}, false, null, ${tStamp})" style="background:none; border:none; color:#ffd700; cursor:pointer; font-size:1.3rem; padding:0; display:flex; align-items:center;">▶</button>
                            </div>
                        </div>
                    `;
                }).join('');
            }
        }

        // --- SCORE SUM TAB (24H Only) ---
        const scoreSumListEl = document.getElementById('score-sum-list');
        if (scoreSumListEl && is24H) {
            if (state.daily_score_sums && Array.isArray(state.daily_score_sums)) {
                window._dailyScoreSumsData = state.daily_score_sums.filter(p => (typeof p.score_sum === 'number' ? p.score_sum : parseInt(p.score_sum, 10)) > 0);
                window._dailyScoreSumsRoomId = state.room_id;
                window._dailyScoreSumsLoadedForRoom = state.room_id;
                window._lastDailyScoreSumsFetchTime = Date.now();
                renderDailyScoreSums();
            } else {
                const now = Date.now();
                const needsFetch = window._dailyScoreSumsRoomId !== state.room_id || 
                                   (now - (window._lastDailyScoreSumsFetchTime || 0) > 30000);
                if (needsFetch && !window._isFetchingDailyScoreSums) {
                    fetchDailyScoreSums(state.room_id);
                } else if (activeWordsTab === 'score-sum') {
                    renderDailyScoreSums();
                }
            }
        }


        // Auto-focus check
        if (isActive && !previousState) {
            const inputField = document.getElementById('word-input');
            const isMobile = window.innerWidth <= 992;
            if (inputField && !isMobile) {
                setTimeout(() => inputField.focus(), 50);
            }
        }

        // Update Desktop Word Length Radar & Board Bottom Drawer
        if (typeof updateWordLengthRadar === 'function') {
            updateWordLengthRadar(state);
        }
        if (typeof updateBoardBottomDrawer === 'function') {
            updateBoardBottomDrawer(state);
        }

        // Rapid retry if server is lagged (stayed in active or intermission state but time is up, or room is waiting)
        if (state && (((state.state === 'active' || state.state === 'intermission') && state.time_remaining <= 0) || state.state === 'waiting')) {
            console.warn(`[play.js] Server state is ${state.state} (tr=${state.time_remaining}). Scheduling rapid state check in 50ms...`);
            if (!window._rapidPollCount || window._rapidPollCount < 30) {
                window._rapidPollCount = (window._rapidPollCount || 0) + 1;
                setTimeout(() => updateGameState(), 50);
            } else {
                window._rapidPollCount = 0;
            }
        } else {
            window._rapidPollCount = 0;
            if (state && (state.state === 'active' || state.state === 'intermission') && state.time_remaining > 0 && state.time_remaining <= 1.5) {
                if (window._exactExpiryTimer) {
                    clearTimeout(window._exactExpiryTimer);
                }
                const expiryDelayMs = Math.max(40, Math.ceil((state.time_remaining + 0.025) * 1000));
                window._exactExpiryTimer = setTimeout(() => {
                    window._exactExpiryTimer = null;
                    if (isOnPlayPage()) {
                        if (isFetchingState) {
                            window._pendingZeroCrossPoll = true;
                        } else {
                            updateGameState();
                        }
                    }
                }, expiryDelayMs);
            }
        }

    } catch (error) {
        console.error('Error updating game state:', error);
    } finally {
        if (!incomingState) {
            isFetchingState = false;
            if (window._pendingZeroCrossPoll) {
                window._pendingZeroCrossPoll = false;
                setTimeout(() => {
                    if (isOnPlayPage() && !isFetchingState) {
                        updateGameState();
                    }
                }, 15);
            }
        }
        const isRetryingInitialJoin = (!window.lastGameState && joinAttemptCount > 0 && joinAttemptCount < 5);
        if (didRenderRoomView && !isRetryingInitialJoin) {
            const wasEnteringRoom = Boolean(window._isEnteringRoom || window._isCreatingRoom || window._isStartingSoloMatch);
            window._isEnteringRoom = false;
            window._isCreatingRoom = false;
            window._isStartingSoloMatch = false;
            if (typeof window.hideLoadingOverlay === 'function') {
                window.hideLoadingOverlay(true);
            }
            if (wasEnteringRoom) {
                const isMobileDevice = (window.innerWidth <= 992) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
                if (!isMobileDevice && typeof window.scrollGameRoomToBottomDesktop === 'function') {
                    window.scrollGameRoomToBottomDesktop(true);
                    requestAnimationFrame(() => window.scrollGameRoomToBottomDesktop(true));
                    setTimeout(() => window.scrollGameRoomToBottomDesktop(true), 60);
                    setTimeout(() => window.scrollGameRoomToBottomDesktop(true), 200);
                }
            }
        }
    }
}

function updateWordLengthRadar(state) {
    const radarEl = document.getElementById('word-length-radar');
    if (!radarEl) return;

    if (!state || (state.state !== 'active' && state.state !== 'intermission')) {
        radarEl.style.display = 'none';
        return;
    }

    const isIntermission = state.state === 'intermission';

    // 1. Calculate Totals By Length for the board
    let totalByLen = {};
    const wordList = isIntermission
        ? ((state.previous_all_words && state.previous_all_words.length > 0) ? state.previous_all_words : (state.all_words || []))
        : (state.all_words || []);

    if (wordList && Array.isArray(wordList) && wordList.length > 0) {
        wordList.forEach(w => {
            const str = (typeof w === 'string' ? w : (w && w.word) || '');
            if (str && str.length > 0) {
                totalByLen[str.length] = (totalByLen[str.length] || 0) + 1;
            }
        });
    }

    const validLengths = Object.keys(totalByLen).filter(k => !k.startsWith('_') && parseInt(totalByLen[k], 10) > 0);
    if (validLengths.length === 0) {
        if (!isIntermission && state.total_counts_by_len && (!state.total_counts_by_len._round || state.total_counts_by_len._round === state.current_round)) {
            totalByLen = { ...state.total_counts_by_len };
        } else if (isIntermission) {
            totalByLen = { ...(state.previous_total_counts_by_len || state.total_counts_by_len || {}) };
        } else if (state.total_counts_by_len) {
            totalByLen = { ...state.total_counts_by_len };
        }
    }

    // 2. Calculate User Found Words By Length
    const currentUser = state.your_username || (window.currentUsername || '');
    const currentUserId = state.your_user_id || window.currentUserId;
    let myFoundStrs = [];

    if (state.game_type === 'fcfs') {
        myFoundStrs = (state.fcfs_found_words || []).map(w => (typeof w === 'string' ? w : (w && w.word) || '').toUpperCase());
    } else {
        const me = state.players && Array.isArray(state.players) ? state.players.find(p => 
            (currentUser && p.username && p.username.toLowerCase().trim() === currentUser.toLowerCase().trim()) ||
            (currentUserId && p.user_id && String(p.user_id) === String(currentUserId))
        ) : null;
        if (me) {
            let pWords = [];
            if (isIntermission) {
                pWords = (me.submitted_words && Array.isArray(me.submitted_words) && me.submitted_words.length > 0)
                    ? me.submitted_words
                    : (me.previous_submitted_words || []);
            } else {
                // When round is active, strictly count words submitted in this active round! Never fall back to previous round!
                pWords = (me.submitted_words && Array.isArray(me.submitted_words)) ? me.submitted_words : [];
            }
            myFoundStrs = pWords.map(w => (typeof w === 'string' ? w : (w && w.word) || '').toUpperCase()).filter(w => w && !w.includes('?'));
        }
    }

    // Merge window._localSubmittedWords during active gameplay
    const myFoundSet = new Set(myFoundStrs);
    if (!isIntermission && window._localSubmittedWords && window._localSubmittedWords.size > 0) {
        window._localSubmittedWords.forEach(w => {
            if (w) myFoundSet.add(w.toUpperCase().trim());
        });
    }

    const foundByLen = {};
    myFoundSet.forEach(word => {
        const l = word.length;
        foundByLen[l] = (foundByLen[l] || 0) + 1;
    });

    // 3. Determine Active Board Lengths (lengths that have > 0 words)
    const availableLengths = [];
    for (let l = 1; l <= 30; l++) {
        const cnt = parseInt(totalByLen[l] !== undefined ? totalByLen[l] : (totalByLen[String(l)] || 0), 10);
        if (cnt > 0) {
            availableLengths.push(l);
        }
    }

    if (availableLengths.length === 0) {
        radarEl.style.display = 'none';
        return;
    }

    // 4. Group lengths if needed (max 5 rows so it fits compactly)
    let displayRows = [];
    if (availableLengths.length <= 5) {
        displayRows = availableLengths.map(l => ({
            label: `${l}L`,
            lengths: [l]
        }));
    } else {
        for (let i = 0; i < 4; i++) {
            displayRows.push({
                label: `${availableLengths[i]}L`,
                lengths: [availableLengths[i]]
            });
        }
        const remainingLens = availableLengths.slice(4);
        displayRows.push({
            label: `${remainingLens[0]}L+`,
            lengths: remainingLens
        });
    }

    // 5. Compute stats per row and overall
    let grandTotal = 0;
    let grandFound = 0;

    const rowData = displayRows.map(row => {
        let rowTotal = 0;
        let rowFound = 0;
        row.lengths.forEach(l => {
            const tot = parseInt(totalByLen[l] !== undefined ? totalByLen[l] : (totalByLen[String(l)] || 0), 10);
            const fnd = Math.min(tot, foundByLen[l] || 0);
            rowTotal += tot;
            rowFound += fnd;
        });
        grandTotal += rowTotal;
        grandFound += rowFound;
        const pct = rowTotal > 0 ? Math.round((rowFound / rowTotal) * 100) : 0;
        return {
            label: row.label,
            found: rowFound,
            total: rowTotal,
            pct: pct,
            isComplete: rowTotal > 0 && rowFound >= rowTotal
        };
    });

    const overallPct = grandTotal > 0 ? Math.round((grandFound / grandTotal) * 100) : 0;

    // Palette gradients matching length brackets
    const colorMap = {
        '3L': 'linear-gradient(90deg, #3b82f6, #60a5fa)',
        '4L': 'linear-gradient(90deg, #10b981, #34d399)',
        '5L': 'linear-gradient(90deg, #f59e0b, #fbbf24)',
        '6L': 'linear-gradient(90deg, #8b5cf6, #a78bfa)',
        '7L': 'linear-gradient(90deg, #ec4899, #f472b6)',
        '7L+': 'linear-gradient(90deg, #ec4899, #f472b6)',
        '8L': 'linear-gradient(90deg, #6366f1, #818cf8)',
        '8L+': 'linear-gradient(90deg, #6366f1, #818cf8)',
        'default': 'linear-gradient(90deg, #6366f1, #a855f7)'
    };

    let rowsHtml = '';
    rowData.forEach(r => {
        const bgGrad = colorMap[r.label] || colorMap['default'];
        const completeClass = r.isComplete ? ' is-complete' : '';
        const countDisplay = r.isComplete ? `${r.found}/${r.total} ✓` : `${r.found}/${r.total}`;
        rowsHtml += `
            <div class="radar-row${completeClass}" data-length="${r.label}">
                <span class="radar-len-badge">${r.label}</span>
                <div class="radar-bar-track">
                    <div class="radar-bar-fill" style="width: ${r.pct}%; background: ${bgGrad};"></div>
                </div>
                <span class="radar-count-label">${countDisplay}</span>
            </div>
        `;
    });

    const titleText = isIntermission ? 'Word Length Breakdown' : 'Word Length Radar';

    radarEl.innerHTML = `
        <div class="radar-header">
            <div class="radar-title-group">
                <span class="radar-title">${titleText}</span>
            </div>
            <div class="radar-overall-stats">
                <span class="radar-overall-count">${grandFound} / ${grandTotal}</span>
                <span class="radar-overall-pct">(${overallPct}%)</span>
            </div>
        </div>
        <div class="radar-bars-container">
            ${rowsHtml}
        </div>
    `;

    radarEl.style.display = 'flex';
}
window.updateWordLengthRadar = updateWordLengthRadar;

// ==========================================================================
// BOARD BOTTOM SLIDING DRAWER (RADAR & INTERMISSION UNSCRAMBLE)
// ==========================================================================
let boardDrawerOpenTab = null;
let boardDrawerUserToggledPhaseKey = null;
let lastAutoRadarPhaseKey = null;
let lastUnscrambleSlotKey = null;
let lastUnscrambleGameState = null;
let unscrambleTickInterval = null;

function isDesktopOrLaptopDevice() {
    const isMobileUA = /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
    return !isMobileUA && window.innerWidth > 992 && document.body.classList.contains('is-desktop');
}

function applyBoardDrawerDOM() {
    const drawer = document.getElementById('board-bottom-drawer');
    const radarTab = document.getElementById('board-tab-radar');
    const unscrTab = document.getElementById('board-tab-unscramble');
    const radarPane = document.getElementById('board-drawer-pane-radar');
    const unscrPane = document.getElementById('board-drawer-pane-unscramble');
    if (!drawer) return;

    const isOpen = !!boardDrawerOpenTab;
    drawer.classList.toggle('open', isOpen);
    if (radarTab) radarTab.classList.toggle('active-tab', boardDrawerOpenTab === 'radar');
    if (unscrTab) unscrTab.classList.toggle('active-tab', boardDrawerOpenTab === 'unscramble');
    if (boardDrawerOpenTab) {
        if (radarPane) radarPane.classList.toggle('active', boardDrawerOpenTab === 'radar');
        if (unscrPane) unscrPane.classList.toggle('active', boardDrawerOpenTab === 'unscramble');
    }
}

function openBoardBottomTab(tabName, isUserAction = true) {
    const isSub = (window.lastGameState && (window.lastGameState.game_type === 'subanagrams' || (window.lastGameState.room_id && String(window.lastGameState.room_id).includes('subanagrams')))) ||
                  document.body.classList.contains('is-subanagrams');
    if (isSub && tabName === 'unscramble') {
        return;
    }
    boardDrawerOpenTab = tabName;
    if (isUserAction && window.lastGameState) {
        boardDrawerUserToggledPhaseKey = `${window.lastGameState.current_round}_${window.lastGameState.state}`;
    }
    applyBoardDrawerDOM();
    if (tabName === 'unscramble') {
        setTimeout(() => {
            const inp = document.getElementById('unscramble-guess-input');
            const form = document.getElementById('unscramble-guess-form');
            if (inp && form && form.style.display !== 'none' && isDesktopOrLaptopDevice()) inp.focus();
        }, 80);
    }
}

function closeBoardBottomDrawer(isUserAction = true) {
    boardDrawerOpenTab = null;
    if (isUserAction && window.lastGameState) {
        boardDrawerUserToggledPhaseKey = `${window.lastGameState.current_round}_${window.lastGameState.state}`;
    }
    const inp = document.getElementById('unscramble-guess-input');
    if (inp && document.activeElement === inp) {
        try { inp.blur(); } catch (e) {}
    }
    document.body.classList.remove('unscramble-keyboard-open');
    const drawer = document.getElementById('board-bottom-drawer');
    if (drawer) {
        drawer.style.position = '';
        drawer.style.left = '';
        drawer.style.right = '';
        drawer.style.bottom = '';
        drawer.style.width = '';
        drawer.style.zIndex = '';
    }
    applyBoardDrawerDOM();
}

function toggleBoardBottomTab(tabName) {
    if (boardDrawerOpenTab === tabName) {
        closeBoardBottomDrawer(true);
    } else {
        openBoardBottomTab(tabName, true);
    }
}
window.toggleBoardBottomTab = toggleBoardBottomTab;

function renderUnscrambleConveyor(solvers) {
    const listEl = document.getElementById('unscramble-conveyor-list');
    if (!listEl) return;
    const allSolvers = Array.isArray(solvers) ? solvers : [];
    const meRaw = (typeof currentUser !== 'undefined' && currentUser && currentUser.username)
        ? currentUser.username
        : (localStorage.getItem('morpheme_username') || '');
    const meLower = String(meRaw).trim().toLowerCase();

    let myEntry = null;
    let myRank = null;
    if (meLower) {
        for (let i = 0; i < allSolvers.length; i++) {
            const entry = allSolvers[i];
            const uname = typeof entry === 'string' ? entry : (entry.username || 'Player');
            if (String(uname).trim().toLowerCase() === meLower) {
                myEntry = entry;
                myRank = (entry && typeof entry.rank === 'number') ? entry.rank : (allSolvers.length - i);
                break;
            }
        }
    }

    const others = myEntry
        ? allSolvers.filter(e => {
            const uname = typeof e === 'string' ? e : (e.username || 'Player');
            return String(uname).trim().toLowerCase() !== meLower;
        }).slice(0, 6)
        : allSolvers.slice(0, 7);

    const nextKey = (myEntry ? `ME:${meLower}#${myRank}|` : '') + others.map((entry, idx) => {
        const uname = typeof entry === 'string' ? entry : (entry.username || 'Player');
        const r = (entry && typeof entry.rank === 'number') ? entry.rank : (idx + 1);
        return `${uname}#${r}`;
    }).join('|');

    if (listEl.dataset.conveyorKey === nextKey) {
        return;
    }
    listEl.dataset.conveyorKey = nextKey;

    if (!myEntry && others.length === 0) {
        listEl.innerHTML = '<div class="unscramble-conveyor-empty">No solvers yet</div>';
        return;
    }

    const esc = (s) => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    let html = '';
    if (myEntry) {
        const myName = typeof myEntry === 'string' ? myEntry : (myEntry.username || meRaw);
        html += `<div class="unscramble-conveyor-row is-me-pinned"><span>#${myRank}&nbsp;&nbsp;&nbsp;${esc(myName)}</span></div>`;
    }
    html += others.map((entry, idx) => {
        const uname = typeof entry === 'string' ? entry : (entry.username || 'Player');
        const r = (entry && typeof entry.rank === 'number') ? entry.rank : (idx + 1);
        const isTop = !myEntry && idx === 0;
        return `<div class="unscramble-conveyor-row${isTop ? ' is-top' : ''}"><span>#${r}&nbsp;&nbsp;&nbsp;${esc(uname)}</span></div>`;
    }).join('');
    listEl.innerHTML = html;
}

function clearUnscrambleUI() {
    const statusEl = document.getElementById('unscramble-status-banner');
    const scramEl = document.getElementById('unscramble-scrambled-word');
    const ansEl = document.getElementById('unscramble-answer-reveal');
    const dictsEl = document.getElementById('unscramble-dict-badges');
    const formEl = document.getElementById('unscramble-guess-form');
    const inpEl = document.getElementById('unscramble-guess-input');
    const fbEl = document.getElementById('unscramble-feedback');
    const lenEl = document.getElementById('unscramble-length-pill');
    const timerEl = document.getElementById('unscramble-timer-badge');
    const badgeEl = document.getElementById('unscramble-tab-badge');
    if (statusEl) statusEl.textContent = 'Available during intermission';
    if (scramEl) { scramEl.textContent = ''; scramEl.style.display = 'none'; }
    if (ansEl) { ansEl.textContent = ''; ansEl.style.display = 'none'; }
    if (dictsEl) { dictsEl.innerHTML = ''; dictsEl.style.display = 'none'; }
    if (formEl) formEl.style.display = 'none';
    if (inpEl) inpEl.value = '';
    if (fbEl) { fbEl.textContent = ''; fbEl.className = 'unscramble-feedback'; }
    if (lenEl) lenEl.textContent = '';
    if (timerEl) timerEl.textContent = '';
    if (badgeEl) { badgeEl.textContent = ''; badgeEl.style.display = 'none'; }
    renderUnscrambleConveyor([]);
    lastUnscrambleSlotKey = null;
}

function updateIntermissionUnscramble(state) {
    const prevState = lastUnscrambleGameState;
    lastUnscrambleGameState = state ? state.state : null;

    const isSub = (state && (state.game_type === 'subanagrams' || (state.room_id && String(state.room_id).includes('subanagrams')))) ||
                  document.body.classList.contains('is-subanagrams');
    if (isSub || !state || state.state !== 'intermission' || !state.unscramble) {
        clearUnscrambleUI();
        if (unscrambleTickInterval) {
            clearInterval(unscrambleTickInterval);
            unscrambleTickInterval = null;
        }
        if (prevState === 'intermission' && state && state.state === 'active' && boardDrawerOpenTab === 'unscramble') {
            boardDrawerOpenTab = null;
            applyBoardDrawerDOM();
        }
        return;
    }

    const u = state.unscramble;
    const statusEl = document.getElementById('unscramble-status-banner');
    const scramEl = document.getElementById('unscramble-scrambled-word');
    const ansEl = document.getElementById('unscramble-answer-reveal');
    const dictsEl = document.getElementById('unscramble-dict-badges');
    const formEl = document.getElementById('unscramble-guess-form');
    const inpEl = document.getElementById('unscramble-guess-input');
    const fbEl = document.getElementById('unscramble-feedback');
    const lenEl = document.getElementById('unscramble-length-pill');
    const timerEl = document.getElementById('unscramble-timer-badge');
    const badgeEl = document.getElementById('unscramble-tab-badge');

    if (u.phase === 'waiting') {
        const waitSec = Math.max(1, Math.ceil(u.wait_remaining || 0));
        if (lenEl) lenEl.textContent = 'Starting Soon';
        if (timerEl) timerEl.textContent = `${waitSec}s`;
        if (badgeEl) { badgeEl.textContent = `${waitSec}s`; badgeEl.style.display = 'inline-block'; }
        if (statusEl) statusEl.textContent = `Unscramble begins in ${waitSec}s...`;
        if (scramEl) scramEl.style.display = 'none';
        if (ansEl) ansEl.style.display = 'none';
        if (dictsEl) { dictsEl.innerHTML = ''; dictsEl.style.display = 'none'; }
        if (formEl) formEl.style.display = 'none';
        renderUnscrambleConveyor([]);
    } else if (u.phase === 'guessing' || u.phase === 'reveal') {
        const slotKey = `${u.round}_${u.slot_index}`;
        const isNewSlot = (lastUnscrambleSlotKey !== slotKey);
        if (isNewSlot) {
            lastUnscrambleSlotKey = slotKey;
            if (inpEl) inpEl.value = '';
            if (fbEl) { fbEl.textContent = ''; fbEl.className = 'unscramble-feedback'; }
        }
        const remSec = Math.max(1, Math.ceil(u.phase_remaining || 0));
        if (lenEl) lenEl.textContent = `${u.target_length}-LETTER`;
        if (timerEl) timerEl.textContent = `${remSec}s`;
        if (badgeEl) { badgeEl.textContent = `${u.target_length}L`; badgeEl.style.display = 'inline-block'; }

        if (!u.scrambled) {
            if (statusEl) statusEl.textContent = `No ${u.target_length}-letter board word outside All Words`;
            if (scramEl) scramEl.style.display = 'none';
            if (ansEl) ansEl.style.display = 'none';
            if (dictsEl) { dictsEl.innerHTML = ''; dictsEl.style.display = 'none'; }
            if (formEl) formEl.style.display = 'none';
        } else if (u.phase === 'guessing') {
            if (statusEl) statusEl.textContent = 'Unscramble the word:';
            if (scramEl) {
                scramEl.textContent = u.scrambled.split('').join(' ');
                scramEl.style.display = 'block';
            }
            if (ansEl) ansEl.style.display = 'none';
            if (dictsEl) { dictsEl.innerHTML = ''; dictsEl.style.display = 'none'; }
            if (u.solved_by_me) {
                if (formEl) formEl.style.display = 'none';
                document.body.classList.remove('unscramble-keyboard-open');
                if (fbEl && !fbEl.textContent) {
                    fbEl.textContent = 'Solved!';
                    fbEl.className = 'unscramble-feedback is-success';
                }
            } else {
                if (formEl) formEl.style.display = 'flex';
                if (isNewSlot && boardDrawerOpenTab === 'unscramble' && inpEl) {
                    setTimeout(() => {
                        if (boardDrawerOpenTab === 'unscramble' && formEl && formEl.style.display !== 'none') {
                            try { inpEl.focus({ preventScroll: true }); } catch (_) { inpEl.focus(); }
                        }
                    }, 30);
                }
            }
        } else {
            // Reveal phase (last 3 seconds, green answer + smaller dictionary badges)
            if (statusEl) statusEl.textContent = 'Answer:';
            if (scramEl) scramEl.style.display = 'none';
            if (formEl) formEl.style.display = 'none';
            if (ansEl) {
                ansEl.textContent = (u.answer || '').split('').join(' ');
                ansEl.style.display = 'block';
            }
            if (dictsEl) {
                const lists = Array.isArray(u.answer_lists) ? u.answer_lists : [];
                const badges = ['NWL', 'CSW', 'AW']
                    .filter(d => lists.includes(d))
                    .map(d => `<span class="work-on-badge work-on-badge-${d.toLowerCase()}">${d}</span>`)
                    .join('');
                dictsEl.innerHTML = badges;
                dictsEl.style.display = badges ? 'flex' : 'none';
            }
        }
        renderUnscrambleConveyor(u.solvers || []);
    } else {
        if (lenEl) lenEl.textContent = 'Complete';
        if (timerEl) timerEl.textContent = '';
        if (badgeEl) badgeEl.style.display = 'none';
        if (statusEl) statusEl.textContent = 'New round starting soon...';
        if (scramEl) scramEl.style.display = 'none';
        if (ansEl) ansEl.style.display = 'none';
        if (dictsEl) { dictsEl.innerHTML = ''; dictsEl.style.display = 'none'; }
        if (formEl) formEl.style.display = 'none';
    }

    if (!unscrambleTickInterval) {
        unscrambleTickInterval = setInterval(() => {
            if (window.lastGameState && window.lastGameState.state === 'intermission') {
                if (typeof updateGameState === 'function') updateGameState();
            } else {
                clearInterval(unscrambleTickInterval);
                unscrambleTickInterval = null;
            }
        }, 1000);
    }
}

function updateBoardBottomDrawer(state) {
    updateIntermissionUnscramble(state);

    if (!state || (state.state !== 'active' && state.state !== 'intermission')) return;
    if (!isDesktopOrLaptopDevice()) {
        return;
    }

    const phaseKey = `${state.current_round}_${state.state}`;
    if (lastAutoRadarPhaseKey === phaseKey || boardDrawerUserToggledPhaseKey === phaseKey) {
        return;
    }
    if (state.state === 'intermission' && boardDrawerOpenTab === 'unscramble') {
        lastAutoRadarPhaseKey = phaseKey;
        return;
    }

    const boardPanel = document.getElementById('play-panel-board');
    const inputSec = document.querySelector('#play-panel-board .word-input-section');
    const radarEl = document.getElementById('word-length-radar');
    if (boardPanel && inputSec) {
        lastAutoRadarPhaseKey = phaseKey;
        requestAnimationFrame(() => {
            if (boardDrawerUserToggledPhaseKey === phaseKey) return;
            const panelRect = boardPanel.getBoundingClientRect();
            const inputRect = inputSec.getBoundingClientRect();
            const availBelow = panelRect.bottom - inputRect.bottom - 32;
            const rowCount = radarEl ? radarEl.querySelectorAll('.radar-row').length : 0;
            const neededHeight = rowCount > 0 ? (58 + rowCount * 25) : 185;
            if (availBelow >= neededHeight) {
                openBoardBottomTab('radar', false);
            } else {
                closeBoardBottomDrawer(false);
            }
        });
    }
}
window.updateBoardBottomDrawer = updateBoardBottomDrawer;

async function handleUnscrambleGuessSubmit(e) {
    if (e) e.preventDefault();
    if (window._unscrambleSubmitting) return;
    const inp = document.getElementById('unscramble-guess-input');
    const fb = document.getElementById('unscramble-feedback');
    if (!inp || !window.currentRoomId) return;
    const guess = inp.value.trim().toUpperCase();
    if (!guess) return;

    window._unscrambleSubmitting = true;
    try {
        const resp = await fetch(`/api/room/${window.currentRoomId}/unscramble/guess`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ guess })
        });
        const data = await resp.json();
        inp.value = '';
        if (data.correct) {
            if (fb) {
                fb.textContent = `${guess} is correct!`;
                fb.className = 'unscramble-feedback is-success';
            }
            const formEl = document.getElementById('unscramble-guess-form');
            if (formEl) formEl.style.display = 'none';
            document.body.classList.remove('unscramble-keyboard-open');
            if (Array.isArray(data.solvers)) {
                renderUnscrambleConveyor(data.solvers);
            }
        } else {
            if (fb) {
                fb.textContent = `${guess} is incorrect.`;
                fb.className = 'unscramble-feedback is-error';
            }
            inp.focus();
        }
    } catch (err) {
        console.error('[Unscramble] submit error:', err);
    } finally {
        window._unscrambleSubmitting = false;
    }
}
window.handleUnscrambleGuessSubmit = handleUnscrambleGuessSubmit;

(function _setupMobileUnscrambleKeyboardDock() {
    let blurTimer = null;
    function syncDrawerBottom() {
        const drawer = document.getElementById('board-bottom-drawer');
        const playGrid = document.querySelector('.play-grid');
        if (!drawer) return;
        if (!document.body.classList.contains('unscramble-keyboard-open')) {
            drawer.style.position = '';
            drawer.style.left = '';
            drawer.style.right = '';
            drawer.style.bottom = '';
            drawer.style.width = '';
            drawer.style.zIndex = '';
            if (playGrid) playGrid.style.transform = '';
            return;
        }
        if (playGrid) playGrid.style.setProperty('transform', 'none', 'important');
        drawer.style.setProperty('position', 'fixed', 'important');
        drawer.style.setProperty('left', '0px', 'important');
        drawer.style.setProperty('right', '0px', 'important');
        drawer.style.setProperty('width', '100%', 'important');
        drawer.style.setProperty('z-index', '9999', 'important');
        const nativeKb = window._nativeKeyboardInset || 0;
        if (nativeKb > 50) {
            drawer.style.setProperty('bottom', nativeKb + 'px', 'important');
        } else if (window.visualViewport) {
            const vv = window.visualViewport;
            const rawDiff = Math.round(window.innerHeight - (vv.height + vv.offsetTop));
            const kbBottom = rawDiff > 100 ? rawDiff : 0;
            drawer.style.setProperty('bottom', kbBottom + 'px', 'important');
        } else {
            drawer.style.setProperty('bottom', '0px', 'important');
        }
    }
    if (window.visualViewport) {
        window.visualViewport.addEventListener('resize', syncDrawerBottom, { passive: true });
        window.visualViewport.addEventListener('scroll', syncDrawerBottom, { passive: true });
    }
    window.addEventListener('nativekeyboardchange', syncDrawerBottom, { passive: true });
    document.addEventListener('focusin', (e) => {
        if (e.target && e.target.id === 'unscramble-guess-input') {
            if (blurTimer) { clearTimeout(blurTimer); blurTimer = null; }
            if (window.innerWidth <= 992 || document.body.classList.contains('is-mobile')) {
                document.body.classList.add('unscramble-keyboard-open');
                requestAnimationFrame(syncDrawerBottom);
            }
        }
    });
    document.addEventListener('focusout', (e) => {
        if (e.target && e.target.id === 'unscramble-guess-input') {
            if (blurTimer) clearTimeout(blurTimer);
            blurTimer = setTimeout(() => {
                if (document.activeElement?.id !== 'unscramble-guess-input') {
                    document.body.classList.remove('unscramble-keyboard-open');
                    syncDrawerBottom();
                }
            }, 120);
        }
    });
})();

function fetchDailyScoreSums(targetRoomId) {
    const roomId = targetRoomId || window.currentRoomId || (window.lastGameState ? window.lastGameState.room_id : '24h_4x4');
    const dims = (window.lastGameState && window.lastGameState.board_dimensions) || '';
    const listEl = document.getElementById('score-sum-list');
    
    // Only show "Loading rankings..." placeholder on initial cold load before data has ever been fetched for this room
    if (listEl && (!window._dailyScoreSumsData || window._dailyScoreSumsData.length === 0)) {
        listEl.innerHTML = '<p class="placeholder">Loading rankings...</p>';
    }
    
    if (window._isFetchingDailyScoreSums) return;
    window._isFetchingDailyScoreSums = true;
    
    fetch(`/api/daily-score-sums?room_id=${encodeURIComponent(roomId)}&board_dimensions=${encodeURIComponent(dims)}`)
        .then(res => res.json())
        .then(data => {
            window._isFetchingDailyScoreSums = false;
            window._dailyScoreSumsData = (data.players || []).filter(p => (typeof p.score_sum === 'number' ? p.score_sum : parseInt(p.score_sum, 10)) > 0);
            window._dailyScoreSumsRoomId = roomId;
            window._dailyScoreSumsLoadedForRoom = roomId;
            window._lastDailyScoreSumsFetchTime = Date.now();
            renderDailyScoreSums();
        })
        .catch(err => {
            window._isFetchingDailyScoreSums = false;
            console.error('Error fetching score sums:', err);
            window._dailyScoreSumsRoomId = roomId;
            window._dailyScoreSumsLoadedForRoom = roomId;
            if (listEl && (!window._dailyScoreSumsData || window._dailyScoreSumsData.length === 0)) {
                listEl.innerHTML = '<p class="placeholder" style="color: var(--theme-danger);">Failed to load rankings</p>';
            }
        });
}

function renderDailyScoreSums() {
    const listEl = document.getElementById('score-sum-list');
    if (!listEl) return;
    
    // Strictly filter players with score >= 1
    const players = (window._dailyScoreSumsData || []).filter(p => (typeof p.score_sum === 'number' ? p.score_sum : parseInt(p.score_sum, 10)) > 0);
    const searchInput = document.getElementById('score-sum-search');
    const query = searchInput ? searchInput.value.toLowerCase().trim() : '';
    
    const filteredPlayers = players.filter(p => p.username.toLowerCase().includes(query));
    
    // Update player count at the top next to "Find Me"
    const countEl = document.getElementById('score-sum-player-count');
    if (countEl) {
        countEl.textContent = `Players: ${players.length}`;
    }
    
    if (filteredPlayers.length === 0) {
        listEl.innerHTML = '<p class="placeholder">No players found</p>';
        return;
    }
    
    const currentUserNameNormalized = window.currentUser ? window.currentUser.toLowerCase().trim() : '';
    
    let html = '<div class="score-sum-table">';
    filteredPlayers.forEach(p => {
        // Find the absolute rank of this player in the main unfiltered list
        const absRank = players.findIndex(orig => orig.username === p.username) + 1;
        const isMe = p.username.toLowerCase().trim() === currentUserNameNormalized;
        const rankClass = (absRank === 1) ? ' rank-1 rank-gold' : (absRank === 2) ? ' rank-2 rank-silver' : (absRank === 3) ? ' rank-bronze rank-3' : ` rank-${absRank} rank-other`;
        const rankStyle = (absRank === 1) ? 'color: #ffd700; opacity: 1;' : (absRank === 2) ? 'color: #e2e8f0; opacity: 1;' : (absRank === 3) ? 'color: #cd7f32; opacity: 1;' : 'color: #60a5fa; opacity: 0.9;';
        
        html += `
            <div class="score-sum-row ${isMe ? 'is-me-row' : ''}" data-username="${p.username.toLowerCase().trim()}" style="display: flex; justify-content: space-between; align-items: center; padding: 6px 8px; border-radius: 6px; margin-bottom: 4px; background: ${isMe ? 'rgba(var(--text-primary-rgb), 0.15)' : 'var(--input-bg)'}; border: 1px solid ${isMe ? 'var(--text-primary)' : 'var(--input-border)'};">
                <span class="player-rank${rankClass}" style="font-weight: bold; width: 45px; ${rankStyle}">#${absRank}</span>
                <span class="player-name" style="flex: 1; text-align: left; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; ${isMe ? 'font-weight: bold;' : ''}">${p.username}</span>
                <span class="player-score" style="font-weight: bold;">${p.score_sum} pts</span>
            </div>
        `;
    });
    html += '</div>';
    
    if (html !== lastScoreSumHtml) {
        const oldScrollTop = listEl.scrollTop;
        lastScoreSumHtml = html;
        listEl.innerHTML = html;
        if (oldScrollTop > 0) {
            listEl.scrollTop = oldScrollTop;
        }
    }
}

function isPlayerDNP(p, st) {
    const s = st || (typeof state !== 'undefined' ? state : null) || window.lastGameState;
    const isIntermission = s && (s.state === 'intermission' || s.intermission === true);
    if (!isIntermission) return false;
    const score = (p && p.score !== undefined && p.score !== null) ? Number(p.score) : 0;
    const wordsCount = Number((p && p.words_count) || (p && p.submitted_words ? p.submitted_words.length : 0) || 0);
    const invalidCount = Number((p && p.invalid_words ? p.invalid_words.length : 0));
    return score === 0 && wordsCount === 0 && invalidCount === 0;
}
window.isPlayerDNP = isPlayerDNP;

function compareGameRoomPlayers(a, b, st) {
    const aDnp = isPlayerDNP(a, st);
    const bDnp = isPlayerDNP(b, st);

    // Place users who have "0 pts" (and all active participants) first ahead of "DNP" users
    if (aDnp !== bDnp) {
        return aDnp ? 1 : -1;
    }

    // Both are non-DNP or both are DNP:
    // 1. Sort by score (Highest First)
    const aScore = (a && a.score !== undefined && a.score !== null) ? Number(a.score) : 0;
    const bScore = (b && b.score !== undefined && b.score !== null) ? Number(b.score) : 0;
    if (bScore !== aScore) {
        return bScore - aScore;
    }

    // 2. Break ties with Rating (Highest First)
    const aRating = (a && a.rating !== undefined && a.rating !== null) ? Number(a.rating) : 1200;
    const bRating = (b && b.rating !== undefined && b.rating !== null) ? Number(b.rating) : 1200;
    return bRating - aRating;
}
window.compareGameRoomPlayers = compareGameRoomPlayers;

function resetPlayersToViewAll() {
    playersFilterMode = 'everyone';
    const showEveryoneBtn = document.getElementById('show-everyone-btn');
    const findMeBtn = document.getElementById('find-me-btn');
    const findFriendsBtn = document.getElementById('find-friends-btn');
    if (showEveryoneBtn) showEveryoneBtn.classList.add('active');
    if (findMeBtn) findMeBtn.classList.remove('active');
    if (findFriendsBtn) findFriendsBtn.classList.remove('active');

    const playersListEl = document.getElementById('players-list');
    if (playersListEl) {
        playersListEl.scrollTop = 0;
    }

    if (window.lastGameState && Array.isArray(window.lastGameState.players)) {
        const currentUsername = window.lastGameState.your_username || window.currentUser || localStorage.getItem('morpheme_username');
        renderPlayers(window.lastGameState.players, currentUsername, window.lastGameState);
    }
}
window.resetPlayersToViewAll = resetPlayersToViewAll;

function computePredictedRatingChanges(players, boardFormat = 'Normal') {
    if (!players || !Array.isArray(players) || players.length === 0) return {};
    const changes = {};
    players.forEach(p => { if (p && p.user_id !== undefined) changes[p.user_id] = 0; });
    const competitiveHumans = players.filter(p =>
        p &&
        !p.is_ai &&
        !(p.username && p.username.toLowerCase().startsWith('guest_')) &&
        !p.is_guest &&
        !p.joined_mid_round &&
        (p.score || 0) >= 1
    );
    const activePool = competitiveHumans.filter(p => !p.is_unrated && (p.score || 0) >= 1);
    if (activePool.length < 2) return changes;
    const scoreSum = activePool.reduce((sum, p) => sum + (Number(p.score) || 0), 0);
    const ratingSum = activePool.reduce((sum, p) => sum + (Number(p.rating) || 1200), 0);
    if (scoreSum <= 0 || ratingSum <= 0) return changes;
    const K = 40;
    activePool.forEach(p => {
        const theRating = Number(p.rating) || 1200;
        const theScore = Number(p.score) || 0;
        const expectedRatio = theRating / ratingSum;
        const actualRatio = theScore / scoreSum;
        const rawChange = K * (actualRatio - expectedRatio);
        let change = Math.round(rawChange);
        change = Math.max(-16, Math.min(16, change));
        const fmtLower = String(boardFormat || '').toLowerCase();
        if (fmtLower.includes('triple')) {
            change = change * 3;
        } else if (fmtLower.includes('double')) {
            change = change * 2;
        }
        changes[p.user_id] = change;
    });
    return changes;
}
window.computePredictedRatingChanges = computePredictedRatingChanges;

function renderPlayers(players, currentUser = null, state = null) {
    try {
        window.renderPlayers = renderPlayers;
        console.log('[RenderPlayers] Players:', players && players.length);
        const listEl = document.getElementById('players-list');
        if (!listEl) return;
        const headingEl = document.getElementById('players-heading');
        const findMeBtn = document.getElementById('find-me-btn');
        const findFriendsBtn = document.getElementById('find-friends-btn');
        const showEveryoneBtn = document.getElementById('show-everyone-btn');

        const isTournament = Boolean(window.isTournamentPlay || (typeof isTournamentPlay !== 'undefined' && isTournamentPlay) || localStorage.getItem('tournament_play_active') || document.body.classList.contains('is-tournament-round'));
        const playerActionsRow = document.querySelector('.player-actions-row');

        if (isTournament) {
            if (headingEl) headingEl.style.setProperty('display', 'none', 'important');
            const standUpBtn = document.getElementById('stand-up-btn');
            if (standUpBtn) standUpBtn.classList.add('hidden');
            if (playerActionsRow) playerActionsRow.style.setProperty('display', 'none', 'important');
            if (findMeBtn) findMeBtn.style.setProperty('display', 'none', 'important');
            if (findFriendsBtn) findFriendsBtn.style.setProperty('display', 'none', 'important');
            if (showEveryoneBtn) showEveryoneBtn.style.setProperty('display', 'none', 'important');
        } else {
            if (headingEl) headingEl.style.removeProperty('display');
            if (state && typeof updateStandUpButtonVisibility === 'function') {
                const cu = currentUser || state.your_username || window.currentUser || localStorage.getItem('morpheme_username');
                const cuLower = cu ? String(cu).toLowerCase().trim() : '';
                const amIPlayerNow = Array.isArray(players) && cuLower ? players.some(p => p.username && p.username.toLowerCase().trim() === cuLower) : false;
                updateStandUpButtonVisibility(state, cu, amIPlayerNow);
            }
            let activePlayerCount = 0;
            if (state && (state.state === 'intermission' || state.intermission === true)) {
                // Intermission: Count only players who actively participated (did not DNP)
                activePlayerCount = players ? players.filter(p => 
                    p.words_count > 0 || p.score > 0 || (p.invalid_words && p.invalid_words.length > 0)
                ).length : 0;
            } else {
                // Active: Count all active players currently in the room (excluding spectators)
                activePlayerCount = players ? players.length : 0;
            }
            if (headingEl) {
                headingEl.textContent = `Players [${activePlayerCount}]`;
                headingEl._activePlayerCount = activePlayerCount;
            }
            const gameState = state || window.lastGameState;
            const gt = (gameState && gameState.game_type) ? String(gameState.game_type).toLowerCase() : '';
            const dims = (gameState && gameState.board_dimensions) ? String(gameState.board_dimensions).toLowerCase() : '';
            const isFCFS = gt === 'fcfs' || gt === 'solo_fcfs';
            const isSplit = gt === 'split' || gt === 'solo_split';
            const isCube = gt === '3d' || gt === 'cube' || gt === 'solo_3d' || gt === '3d_cube' || dims === '3x3x3';
            const hidePlayerActionButtons = isFCFS || isSplit || isCube;

            if (hidePlayerActionButtons) {
                playersFilterMode = 'everyone';
                if (playerActionsRow) playerActionsRow.style.setProperty('display', 'none', 'important');
                if (findMeBtn) findMeBtn.style.setProperty('display', 'none', 'important');
                if (findFriendsBtn) findFriendsBtn.style.setProperty('display', 'none', 'important');
                if (showEveryoneBtn) showEveryoneBtn.style.setProperty('display', 'none', 'important');
            } else {
                if (playerActionsRow) {
                    playerActionsRow.style.removeProperty('display');
                    playerActionsRow.style.display = '';
                }
                if (findMeBtn) {
                    findMeBtn.style.removeProperty('display');
                    findMeBtn.style.display = 'block';
                }
                if (findFriendsBtn) {
                    findFriendsBtn.style.removeProperty('display');
                    findFriendsBtn.style.display = 'block';
                }
                if (showEveryoneBtn) {
                    showEveryoneBtn.style.removeProperty('display');
                    showEveryoneBtn.style.display = 'block';
                }

                // Update active highlight classes dynamically
                if (findMeBtn) findMeBtn.classList.toggle('active', playersFilterMode === 'me');
                if (findFriendsBtn) findFriendsBtn.classList.toggle('active', playersFilterMode === 'friends');
                if (showEveryoneBtn) showEveryoneBtn.classList.toggle('active', playersFilterMode === 'everyone');
            }
        }

        const curGameState = state || window.lastGameState || {};
        const isIntermission = Boolean(curGameState && (curGameState.state === 'intermission' || curGameState.intermission === true));
        if (!isIntermission && selectedPlayerUsername) {
            selectedPlayerUsername = null;
        }

        if (!players || players.length === 0) {
            listEl.innerHTML = '<p class="placeholder">No players</p>';
            return;
        }

        // Deduplicate players list by user_id and username
        const seenUserKeys = new Set();
        const uniquePlayers = [];
        (players || []).forEach(p => {
            const uKey = String(p.user_id || p.username || '').toLowerCase();
            const unameKey = String(p.username || '').toLowerCase();
            if (!seenUserKeys.has(uKey) && !seenUserKeys.has(unameKey)) {
                seenUserKeys.add(uKey);
                seenUserKeys.add(unameKey);
                uniquePlayers.push(p);
            }
        });

        // Sort players by score (Highest First), placing users with "0 pts" first ahead of "DNP" users, break ties with Rating
        const sortedPlayers = [...uniquePlayers].sort((a, b) => compareGameRoomPlayers(a, b, curGameState));

        // Show placement percentage next to player count in Accumulative and Multiplayer Subanagrams
        if (!isTournament && headingEl) {
            const gt = (curGameState && curGameState.game_type) ? String(curGameState.game_type).toLowerCase() : '';
            const isAccumOrMultiSub = (gt === 'accumulative' || gt === 'subanagrams') && !curGameState.is_solo && !gt.startsWith('solo_');
            const totalCount = headingEl._activePlayerCount || 0;
            if (isAccumOrMultiSub && totalCount > 0) {
                const cu = currentUser || curGameState.your_username || window.currentUser || localStorage.getItem('morpheme_username');
                const cuLower = cu ? String(cu).toLowerCase().trim() : '';
                const myIdx = cuLower ? sortedPlayers.findIndex(p => p.username && p.username.toLowerCase().trim() === cuLower) : -1;
                if (myIdx !== -1) {
                    const myP = sortedPlayers[myIdx];
                    const enteredWord = Boolean(
                        (myP.words_count > 0) ||
                        (myP.score > 0) ||
                        (myP.invalid_words && myP.invalid_words.length > 0) ||
                        (myP.submitted_words && myP.submitted_words.length > 0) ||
                        (Array.isArray(curGameState.your_words) && curGameState.your_words.length > 0)
                    );
                    if (enteredWord) {
                        const playedCount = sortedPlayers.filter(pl =>
                            (pl.words_count > 0) ||
                            (pl.score > 0) ||
                            (pl.invalid_words && pl.invalid_words.length > 0) ||
                            (pl.submitted_words && pl.submitted_words.length > 0)
                        ).length || 1;
                        const myRank = Math.min(myIdx + 1, playedCount);
                        const pct = playedCount <= 1 ? 100 : Math.max(0, Math.min(100, Math.round(((playedCount - myRank) / (playedCount - 1)) * 100)));
                        headingEl.textContent = `Players [${totalCount}] ${pct}%`;
                    }
                }
            }
        }

        // Attach click handler via event delegation parent or recreate list
        // Recreating list is fine here

        // Top 3 + Nearby Logic (simplified for brevity: show top 20)
        // For now, render ALL players (scrollable if > 8)
        let itemsToRender = sortedPlayers.map((p, idx) => ({ ...p, originalRank: idx + 1 }));

        if (playersFilterMode === 'friends' && currentUser) {
            itemsToRender = itemsToRender.filter(p =>
                p.username.toLowerCase() === (currentUser || "").toLowerCase() ||
                userFriendsCache.some(f => f.username.toLowerCase() === p.username.toLowerCase())
            );
        } else if (playersFilterMode === 'me' && currentUser) {
            const myIdx = itemsToRender.findIndex(p => p.username.toLowerCase() === (currentUser || "").toLowerCase());
            if (myIdx !== -1) {
                const start = Math.max(0, myIdx - 2);
                const end = Math.min(itemsToRender.length, myIdx + 3);
                itemsToRender = itemsToRender.slice(start, end);
            }
        }

        const html = itemsToRender.map((p) => {
            const index = p.originalRank - 1; // Use original rank for visuals if needed
            const rank = p.originalRank;

            // Override rating for Guest users or Unrated users
            const isGuest = p.username.startsWith('Guest_');
            const isUnrated = Boolean(p.is_unrated);
            let displayRating = isGuest ? 0 : (isUnrated ? 'Unrated' : p.rating);

            let changeTxt = '0';
            let changeClass = 'change-neutral';
            if (!isUnrated) {
                let effChange = p.rating_change || 0;
                // Instant calculation fallback as soon as the round ends
                const isRoundOver = (curGameState && (curGameState.state === 'intermission' || curGameState.intermission === true)) || 
                                    (typeof localEndTime === 'number' && localEndTime > 0 && (localEndTime - (Date.now() / 1000)) <= 0);

                if (effChange === 0 && isRoundOver && !isGuest && (p.score || 0) >= 1) {
                    if (window._predictedRatingChanges && window._predictedRatingChanges[p.user_id] !== undefined) {
                        effChange = window._predictedRatingChanges[p.user_id];
                    }
                }

                if (effChange > 0) {
                    changeTxt = `+${effChange}`;
                    changeClass = 'change-positive';
                } else if (effChange < 0) {
                    changeTxt = `${effChange}`;
                    changeClass = 'change-negative';
                }

                // If using predicted change before server state returned, reflect in displayRating
                if (p.rating_change === 0 && effChange !== 0 && typeof displayRating === 'number') {
                    displayRating = Math.max(400, displayRating + effChange);
                }
            }

            // Final display string (User request: in brackets next to rating)
            const isSubanagrams = (curGameState && curGameState.game_type === 'subanagrams');
            const ratingDisplayStr = `${displayRating} <span class="${changeClass}">(${changeTxt})</span>`;
            let ratingDisplay = ratingDisplayStr;
            if (isSubanagrams || isUnrated) {
                ratingDisplay = 'Unrated';
            } else if (isGuest && displayRating === 0 && (p.rating_change === 0 || !p.rating_change)) {
                ratingDisplay = 'Guest';
            }

            const bonusClass = p.found_bonus_word ? ' bonus-finder' : '';
            const userClass = (p.username.toLowerCase() === (currentUser || "").toLowerCase()) ? ' current-user' : '';

            // Highlight if selected (ONLY during intermission)
            const selectedClass = (isIntermission && p.username === selectedPlayerUsername) ? ' selected-player' : '';
            const intermissionClass = isIntermission ? ' is-intermission' : '';

            // Highlight if found selected word (Golden Highlight)
            let finderClass = '';
            if (highlightedFoundWord && !isSubanagrams) {
                const hasChosenWord = p.submitted_words && p.submitted_words.some(sw => {
                    const w = (typeof sw === 'object' ? sw.word : sw) || '';
                    return w.toUpperCase() === highlightedFoundWord;
                });
                if (hasChosenWord) {
                    finderClass = ' finder-highlight';
                }
            }

            // Calculate rating color
            let ratingColor = window.getRatingColor ? window.getRatingColor(displayRating) : '#fff';
            if (isUnrated) {
                ratingColor = '#ffffff'; // User mandate: square color of white for unrated
            } else if (isSubanagrams) {
                ratingColor = '#777';
            } else if (!isGuest && p.games_played === 0) {
                ratingColor = '#0044ff';
            }
            const shineClass = (isSubanagrams || isUnrated || (!isGuest && p.games_played === 0)) ? '' : (window.getRatingShineClass ? window.getRatingShineClass(displayRating) : '');

            // Chat disabled icon logic (Crossed-out horn: user cannot read chats)
            const myUname = (curGameState && curGameState.your_username) || window.currentUsername;
            const myUid = curGameState && curGameState.your_user_id;
            const isSelf = (p.username === myUname || (myUid && p.user_id === myUid));

            // Input Method Icon: Keep the word-submission method visible all throughout intermission
            let playerMethod = p.input_method;
            if (isSelf && currentInputMethod) {
                playerMethod = currentInputMethod;
            }
            let inputIcon = '🖱️';
            let inputTitle = 'Input Method: Mousing';
            if (playerMethod === 'keyboard') {
                inputIcon = '⌨️';
                inputTitle = 'Input Method: Typing';
            } else if (playerMethod === 'touch') {
                inputIcon = '📱';
                inputTitle = 'Input Method: Swiping';
            }

            // Trophy Logic (Exceptional Performance) - User Directive: Displayed strictly during intermission
            const peVal = (typeof p.performance_efficiency === 'number' && p.performance_efficiency > 0) ? p.performance_efficiency : 0;
            const trophyTitle = peVal > 0 ? `Exceptional Performance (PE: ${peVal.toFixed(2)}x)` : `Exceptional Performance`;
            const trophyHtml = (p.has_exceptional_round && isIntermission && !p.is_ai) ? `<span title="${trophyTitle}" class="trophy-icon">🏆</span>` : '';
            let hasChatDisabled = false;
            if (isSelf) {
                if (window.userSettings && window.userSettings.game_room_chat !== undefined) {
                    hasChatDisabled = (window.userSettings.game_room_chat === false || window.userSettings.game_room_chat === 'false');
                } else {
                    try {
                        const cached = localStorage.getItem('morpheme_game_room_chat');
                        if (cached !== null) {
                            hasChatDisabled = (cached === 'false' || cached === false);
                        } else {
                            hasChatDisabled = (p.game_room_chat === false || p.game_room_chat === 'false');
                        }
                    } catch (e) {
                        hasChatDisabled = (p.game_room_chat === false || p.game_room_chat === 'false');
                    }
                }
            } else {
                hasChatDisabled = (p.game_room_chat === false || p.game_room_chat === 'false');
            }
            const chatDisabledHtml = hasChatDisabled ? `<span title="Chat disabled (cannot read chats)" class="chat-disabled-icon">🔇</span>` : '';

            const rankClass = (rank === 1) ? ' rank-1 rank-gold' : (rank === 2) ? ' rank-2 rank-silver' : (rank === 3) ? ' rank-bronze rank-3' : ` rank-${rank} rank-other`;
            const rankStyle = (rank === 1) ? 'color: #ffd700; opacity: 1;' : (rank === 2) ? 'color: #e2e8f0; opacity: 1;' : (rank === 3) ? 'color: #cd7f32; opacity: 1;' : 'color: #60a5fa; opacity: 0.9;';

            const flagCountryName = (window.getCountryName ? window.getCountryName(p.country_flag) : '') || '';
            const flagTitleAttr = flagCountryName ? ` title="${flagCountryName.replace(/"/g, '&quot;')}"` : '';

            const itemTitle = isIntermission ? 'Click to view notepad' : '';
            const userTitle = 'View Mini-Profile';
            const scoreTitle = isIntermission 
                ? ((p.username === selectedPlayerUsername)
                    ? 'Click to revert to your words'
                    : 'Click to highlight found words in All Words')
                : '';

            return `
            <div class="player-item${bonusClass}${userClass}${selectedClass}${finderClass}${intermissionClass}" data-username="${p.username}"${itemTitle ? ` title="${itemTitle}"` : ''}>
                <div class="player-row-top">
                    <span class="player-rank${rankClass}"${rankStyle ? ` style="${rankStyle}"` : ''}>#${rank}</span>
                    <span class="rating-square${shineClass ? ` ${shineClass}` : ''}" style="background-color: ${ratingColor};"></span>
                    <span class="player-username" style="text-align: left !important;" title="${userTitle}">${p.username}</span>
                    <div style="flex:1;"></div>
                    <span class="player-rating-val">${ratingDisplay}</span>
                </div>
                <div class="player-row-bottom">
                    <span class="player-flag"${flagTitleAttr}>${window.getFlagHtml ? window.getFlagHtml(p.country_flag) : (p.country_flag || '🏳️')}</span>
                    <span class="player-input-icon" title="${inputTitle}">${inputIcon}</span>
                    ${trophyHtml}
                    ${chatDisabledHtml}
                    <div style="flex:1;"></div>
                    <span class="player-words-count">${p.words_count} words</span>
                    <span class="player-score-val"${scoreTitle ? ` title="${scoreTitle}"` : ''}>${isPlayerDNP(p, curGameState) ? 'DNP' : Math.max(0, p.score) + ' pts'}</span>
                </div>
            </div>
            `;
        }).join('');

        if (html === lastPlayersHtml) return;

        // Smooth in-place class toggle: if player cards already exist with the same usernames,
        // toggle .selected-player in place ONLY during intermission when scores and ranks never change.
        const existingItems = listEl.querySelectorAll('.player-item');
        if (isIntermission && existingItems.length === players.length && lastPlayersHtml !== null) {
            let sameStructure = true;
            for (let i = 0; i < players.length; i++) {
                if (existingItems[i].dataset.username !== players[i].username) {
                    sameStructure = false;
                    break;
                }
            }
            if (sameStructure) {
                existingItems.forEach(item => {
                    const uname = item.dataset.username;
                    item.classList.toggle('selected-player', uname === selectedPlayerUsername);
                    item.classList.toggle('is-intermission', true);
                    item.title = 'Click to view notepad';
                    const uEl = item.querySelector('.player-username');
                    if (uEl) {
                        uEl.title = 'View Mini-Profile';
                    }
                    const sEl = item.querySelector('.player-score-val');
                    if (sEl) {
                        sEl.title = (uname === selectedPlayerUsername)
                            ? 'Click to revert to your words'
                            : 'Click to highlight found words in All Words';
                    }
                });
                lastPlayersHtml = html;
                return;
            }
        }
        
        // SAVE SCROLL POSITION
        const oldScrollTop = listEl.scrollTop;
        
        lastPlayersHtml = html;
        listEl.innerHTML = html;

        // RESTORE SCROLL POSITION (Prevents jumping on score updates)
        listEl.scrollTop = oldScrollTop;

        // Unified click event delegation on listEl:
        // 1. Username text -> Open Mini-Profile at ANY time
        // 2. Point value (e.g. 45 pts) -> Highlight user found words under All Words ONLY during intermission
        // 3. Anywhere else on cell (including colored square) -> Notepad appears ONLY during intermission
        if (!listEl.hasPlayerRosterClickListener) {
            listEl.addEventListener('click', (e) => {
                const curState = window.lastGameState;
                const inIntermission = Boolean(curState && (curState.state === 'intermission' || curState.intermission === true));

                const item = e.target.closest('.player-item');
                if (!item || !item.dataset.username) return;
                const uName = item.dataset.username;

                // 1. Username clicked -> Open Mini-Profile at ANY time
                const usernameEl = e.target.closest('.player-username');
                if (usernameEl) {
                    if (window.getSelection) {
                        try { window.getSelection().removeAllRanges(); } catch (err) {}
                    }
                    if (typeof window.closeNotepadPopup === 'function') {
                        window.closeNotepadPopup();
                    }
                    if (typeof window.showMiniProfile === 'function') {
                        window.showMiniProfile(uName);
                    }
                    return;
                }

                // 2. Point value clicked (e.g. 45 pts) -> Highlight what user found under All Words ONLY during intermission
                const scoreEl = e.target.closest('.player-score-val');
                if (scoreEl) {
                    if (!inIntermission) {
                        return; // Do NOT highlight a user during an active round!
                    }

                    // Close notepad if open
                    if (typeof window.closeNotepadPopup === 'function') {
                        window.closeNotepadPopup();
                    }

                    // Toggle selection
                    if (selectedPlayerUsername === uName) {
                        selectedPlayerUsername = null; // Revert back to own words
                    } else {
                        selectedPlayerUsername = uName;
                        // Ensure 'found' (All Words) tab is active
                        if (typeof activeWordsTab !== 'undefined' && activeWordsTab !== 'found') {
                            const foundTabBtn = document.querySelector('.word-tab[data-tab="found"]');
                            if (foundTabBtn) foundTabBtn.click();
                        }
                        // Slide over to Words panel
                        if (typeof window.switchPlayPanel === 'function') {
                            window.switchPlayPanel('words', true);
                        }
                        const wordsScroller = document.getElementById('submitted-words-list');
                        if (wordsScroller) wordsScroller.scrollTop = 0;
                    }

                    // Instantly toggle .selected-player on existing player cards in-place without DOM teardown
                    listEl.querySelectorAll('.player-item').forEach(pItem => {
                        pItem.classList.toggle('selected-player', pItem.dataset.username === selectedPlayerUsername);
                    });

                    window.lastRenderedIntermissionKey = null;
                    if (window.lastGameState) {
                        _doUpdateGameState(window.lastGameState);
                    }
                    return;
                }

                // 3. Anywhere else on cell (including colored square, rank, flag, etc.) -> Notepad appears ONLY during intermission
                if (inIntermission) {
                    if (typeof window.showNotepadPopup === 'function') {
                        window.showNotepadPopup(uName);
                    }
                }
            });
            listEl.hasPlayerRosterClickListener = true;
        }
    } catch (err) {
        console.error('[RenderPlayers Error]', err);
    }
}
window.renderPlayers = renderPlayers;

// Chat Logic
let lastChatTimestamp = 0;

function resetChat() {
    console.log('[play.js] resetting chat state');
    lastChatTimestamp = 0;
    const listEl = document.getElementById('chat-history');
    if (listEl) {
        listEl.innerHTML = '<p class="placeholder">No messages yet</p>';
    }
}

function updateRoundPlacementsMap(state) {
    if (!state) return;
    if (!window._lastRoundPlacements) {
        window._lastRoundPlacements = new Map();
    }
    if (state.last_round_placements && typeof state.last_round_placements === 'object') {
        const entries = Object.entries(state.last_round_placements);
        if (entries.length > 0) {
            window._lastRoundPlacements.clear();
            entries.forEach(([u, p]) => {
                if (u && p) window._lastRoundPlacements.set(u.toLowerCase().trim(), Number(p));
            });
            return;
        }
    }
    // Fallback: derive from players if intermission
    if (state.state === 'intermission' && Array.isArray(state.players)) {
        const played = state.players.filter(p => 
            p && (p.score > 0 || p.words_count > 0 || (p.submitted_words && p.submitted_words.length > 0) || (p.invalid_words && p.invalid_words.length > 0))
        );
        if (played.length > 0) {
            played.sort((a, b) => (b.score - a.score) || ((b.rating || 0) - (a.rating || 0)));
            window._lastRoundPlacements.clear();
            played.forEach((p, idx) => {
                if (p.username) window._lastRoundPlacements.set(p.username.toLowerCase().trim(), idx + 1);
            });
            return;
        }
    }
    // Fallback: derive from winners_history[0]
    if (state.winners_history && state.winners_history.length > 0) {
        const latest = state.winners_history[0];
        if (latest && Array.isArray(latest.all_players) && latest.all_players.length > 0) {
            const played = latest.all_players.filter(p => p && ((p.score !== undefined ? p.score : 0) > 0 || (p.words_count || 0) > 0));
            if (played.length > 0) {
                played.sort((a, b) => ((b.score || 0) - (a.score || 0)) || ((b.rating || 0) - (a.rating || 0)));
                window._lastRoundPlacements.clear();
                played.forEach((p, idx) => {
                    const uname = typeof p === 'string' ? p : p.username;
                    if (uname) window._lastRoundPlacements.set(uname.toLowerCase().trim(), idx + 1);
                });
            }
        }
    }
}
window.updateRoundPlacementsMap = updateRoundPlacementsMap;

function renderChat(messages) {
    const listEl = document.getElementById('chat-history');
    if (!listEl) return;

    const activeRoomId = window.currentRoomId || (window.lastGameState && window.lastGameState.room_id) || '';
    if (activeRoomId && window._entryChatRoomId !== activeRoomId) {
        window._entryChatRoomId = activeRoomId;
        window._hiddenEntryChatKeys = new Set();
        const myUname = (typeof currentUser !== 'undefined' && currentUser && currentUser.username)
            ? String(currentUser.username).trim().toLowerCase()
            : String(localStorage.getItem('morpheme_username') || '').trim().toLowerCase();
        if (Array.isArray(messages)) {
            const lastIdx = messages.length - 1;
            messages.forEach((m, idx) => {
                const txt = String((m && m.message) || '');
                if (m && m.is_system && txt.endsWith('has entered the room.')) {
                    const isMyLatestEntry = (idx === lastIdx) && myUname && txt.toLowerCase() === `${myUname} has entered the room.`;
                    if (!isMyLatestEntry) {
                        window._hiddenEntryChatKeys.add(`${m.time || 0}_${txt}`);
                    }
                }
            });
        }
    }

    const visibleMessages = (Array.isArray(messages) && window._hiddenEntryChatKeys && window._hiddenEntryChatKeys.size > 0)
        ? messages.filter(m => !window._hiddenEntryChatKeys.has(`${(m && m.time) || 0}_${(m && m.message) || ''}`))
        : (messages || []);

    if (visibleMessages.length === 0) {
        if (listEl.innerHTML.trim() === '') {
            listEl.innerHTML = '<p class="placeholder">No messages yet</p>';
        }
        return;
    }

    // Only update if new messages arrived or message list changed
    const latestMsg = visibleMessages[visibleMessages.length - 1];
    const latestTimestamp = latestMsg ? (latestMsg.time || 0) : 0;
    const latestText = latestMsg ? (latestMsg.message || '') : '';
    const latestPlacement = latestMsg ? (latestMsg.placement || '') : '';
    const placementsCount = window._lastRoundPlacements ? window._lastRoundPlacements.size : 0;
    const chatSig = `${visibleMessages.length}_${latestTimestamp}_${latestText}_${latestPlacement}_${placementsCount}`;
    
    if (chatSig === window._lastChatSignature && visibleMessages.length > 0) return;
    window._lastChatSignature = chatSig;
    lastChatTimestamp = latestTimestamp;

    // Remove placeholder
    const placeholder = listEl.querySelector('.placeholder');
    if (placeholder) placeholder.remove();

    // Populate rating cache from current state
    if (window.lastGameState) {
        if (window.lastGameState.players) {
            window.lastGameState.players.forEach(p => {
                if (p.username && p.rating !== undefined) playerRatingCache.set(p.username, p.rating);
            });
        }
        if (window.lastGameState.spectators) {
            window.lastGameState.spectators.forEach(s => {
                if (s.username && s.rating !== undefined) playerRatingCache.set(s.username, s.rating);
            });
        }
    }

    // Render all messages (simple rebuild for now to ensure order)
    const html = visibleMessages.map(msg => {
        const username = msg.username;
        const text = msg.message;
        const isSystem = msg.is_system;

        // Escape HTML to prevent XSS
        const safeText = text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

        if (isSystem || (username && username.toUpperCase() === 'SYSTEM')) {
            const lowerText = safeText.toLowerCase();
            
            // SPECIAL: Apply Premium Golden styling to winner announcement messages
            const isWinner = msg.is_winner || 
                            lowerText.includes('🏆') || 
                            lowerText.includes('winner') || 
                            lowerText.includes('congratulations') || 
                            lowerText.includes('winning the round');

            const isGoldColor = (msg.color && (msg.color.toLowerCase() === '#ffd700' || msg.color.toLowerCase() === 'gold'));

            if (isWinner || isGoldColor) {
                // High-visibility premium styling
                const winnerStyles = `
                    color: #ffd700 !important; 
                    font-weight: 950 !important; 
                    text-shadow: 0 0 10px rgba(255, 215, 0, 0.7), 0 0 2px rgba(0,0,0,0.9) !important;
                    text-transform: uppercase;
                    letter-spacing: 0.5px;
                `;
                const containerStyles = `
                    border-left: 4px solid #ffd700;
                    background: rgba(255, 215, 0, 0.08);
                    padding: 8px 12px;
                    margin: 6px 0;
                    border-radius: 0 8px 8px 0;
                `;
                
                return `
                <div class="chat-message chat-sys" style="${containerStyles}">
                    <span class="chat-text gold-status" style="${winnerStyles}">${safeText}</span>
                </div>`;
            }

            return `
            <div class="chat-message chat-sys">
                <span class="chat-text">${safeText}</span>
            </div>`;
        }

        // Only show placement stored on the message itself (frozen when sent during intermission)
        const placement = msg.placement;
        const placementPrefix = (placement && Number(placement) > 0) ? `#${placement} ` : '';

        // Determine User Color from Rating Cache or message property
        let rating = msg.rating;
        if (rating === undefined || rating === null) {
            rating = playerRatingCache.get(username);
        }

        let userColor = '#a8d5ff'; // Default blue-ish
        if (window.getRatingColor) {
            if (rating !== undefined && rating !== null) {
                userColor = window.getRatingColor(rating);
            }
        }

        const isSubanagrams = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');

        let ratingPart = '';
        if (!isSubanagrams && rating !== undefined && rating !== null) {
            ratingPart = `(${rating}) `;
        }

        return `
        <div class="chat-message">
            <span class="chat-user" data-username="${username}" style="color: ${userColor};">${placementPrefix}${ratingPart}${username}:</span>
            <span class="chat-text">${safeText}</span>
        </div>`;
    }).join('');

    listEl.innerHTML = html;

    // Add click listeners to usernames
    listEl.querySelectorAll('.chat-user').forEach(userEl => {
        userEl.style.cursor = 'pointer';
        userEl.title = "View profile";
        userEl.onclick = () => {
            const username = userEl.getAttribute('data-username');
            if (window.showMiniProfile && username) {
                window.showMiniProfile(username);
            } else {
                const rawName = userEl.innerText.trim();
                const cleanName = rawName.replace(/^#\d+\s+/, '').replace(/\s*\([^)]*\):?$/, '').replace(/:$/, '').trim();
                if (window.showMiniProfile) window.showMiniProfile(cleanName);
            }
        };
    });

    // Scroll to bottom only if user was already near bottom (within 80px) and not actively dragging/reading
    const isAtBottom = (listEl.scrollHeight - listEl.scrollTop - listEl.clientHeight) < 80;
    if (isAtBottom && !window._isChatTouchDragging) {
        listEl.scrollTop = listEl.scrollHeight;
    }
}

function updateRoomChatCounter() {
    const input = document.getElementById('chat-input');
    const counter = document.getElementById('room-chat-counter');
    if (!input || !counter) return;
    const len = (input.value || '').length;
    const remaining = Math.max(0, 1000 - len);
    counter.textContent = remaining;
    counter.style.color = (remaining === 0) ? '#f43f5e' : (remaining <= 100 ? '#fbbf24' : '');
}
window.updateRoomChatCounter = updateRoomChatCounter;

async function sendChatMessage() {
    const input = document.getElementById('chat-input');
    if (!input) return;
    let message = (input.value || '').trim();
    if (!message) return;

    const roomId = getCurrentRoomId();
    if (!roomId) {
        console.warn('[Chat] Aborting sendChatMessage: No room ID found.');
        return;
    }
    if (message.length > 1000) {
        message = message.slice(0, 1000);
    }

    // Immediately clear input and counter synchronously (prevents duplicate sends from Enter events)
    input.value = '';
    updateRoomChatCounter();
    window._lastChatTypingTime = null;

    // Determine current user information for immediate optimistic display
    const myUsername = (window.lastGameState && window.lastGameState.your_username) ||
                       window.currentUser ||
                       localStorage.getItem('morpheme_username') ||
                       'You';

    let myRating = null;
    if (typeof playerRatingCache !== 'undefined' && playerRatingCache && playerRatingCache.has(myUsername)) {
        myRating = playerRatingCache.get(myUsername);
    } else if (window.lastGameState) {
        if (window.lastGameState.players) {
            const p = window.lastGameState.players.find(x => x.username === myUsername);
            if (p && p.rating !== undefined) myRating = p.rating;
        }
        if (myRating === null && window.lastGameState.spectators) {
            const s = window.lastGameState.spectators.find(x => x.username === myUsername);
            if (s && s.rating !== undefined) myRating = s.rating;
        }
    }

    let myPlacement = null;
    if (window.lastGameState && window.lastGameState.state === 'intermission' && window._lastRoundPlacements && myUsername) {
        myPlacement = window._lastRoundPlacements.get(myUsername.toLowerCase().trim()) || null;
    }

    // Create optimistic message object for 0ms visual feedback
    const optimisticMsg = {
        username: myUsername,
        message: message,
        time: Date.now() / 1000,
        rating: myRating,
        placement: myPlacement,
        is_optimistic: true
    };

    // Render immediately in chat history
    if (window.lastGameState) {
        if (!Array.isArray(window.lastGameState.chat_messages)) {
            window.lastGameState.chat_messages = [];
        }
        window.lastGameState.chat_messages.push(optimisticMsg);
        if (window.lastGameState.chat_messages.length > 100) {
            window.lastGameState.chat_messages.shift();
        }
        renderChat(window.lastGameState.chat_messages);
    } else {
        renderChat([optimisticMsg]);
    }

    // Scroll chat history to bottom immediately
    const chatHist = document.getElementById('chat-history');
    if (chatHist) {
        chatHist.scrollTop = chatHist.scrollHeight;
    }

    // Dispatch to server asynchronously without blocking typing of subsequent messages
    fetch(`/api/room/${roomId}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message, placement: myPlacement })
    }).then(async resp => {
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
            console.warn('[Chat] Server returned error sending chat:', resp.status, data);
            // Revert optimistic message if rejected
            if (window.lastGameState && Array.isArray(window.lastGameState.chat_messages)) {
                window.lastGameState.chat_messages = window.lastGameState.chat_messages.filter(m => m !== optimisticMsg);
                renderChat(window.lastGameState.chat_messages);
            }
            if (data && data.timed_out) {
                if (typeof window.handleImmediateTimeout === 'function') {
                    window.handleImmediateTimeout(data);
                } else if (typeof ejectToLobby === 'function') {
                    const dur = data.remaining || data.duration_str || '10 minutes';
                    const r = data.timeout_reason || data.reason || data.error || 'Community rules violation';
                    ejectToLobby(`timeout:${dur}|${r}`);
                }
            } else if (data && data.error && window.showToast) {
                window.showToast(data.error);
            }
        } else {
            // Apply authoritative server chat messages directly if returned
            if (data && Array.isArray(data.chat_messages)) {
                if (window.lastGameState) {
                    window.lastGameState.chat_messages = data.chat_messages;
                }
                renderChat(data.chat_messages);
                const hist = document.getElementById('chat-history');
                if (hist) hist.scrollTop = hist.scrollHeight;
            } else if (typeof updateGameState === 'function') {
                updateGameState();
            }
        }
    }).catch(e => {
        console.error('[Chat] Failed to send chat message:', e);
    });
}
window.sendChatMessage = sendChatMessage;

function applyGameRoomChatSetting() {
    let isEnabled = true;
    if (window.userSettings && window.userSettings.game_room_chat !== undefined) {
        isEnabled = (window.userSettings.game_room_chat === true || window.userSettings.game_room_chat === 'true');
    } else {
        try {
            const cached = localStorage.getItem('morpheme_game_room_chat');
            if (cached !== null) {
                isEnabled = (cached === 'true' || cached === true);
            }
        } catch (e) {}
    }

    const isTournament = Boolean(window.isTournamentPlay || (typeof isTournamentPlay !== 'undefined' && isTournamentPlay) || localStorage.getItem('tournament_play_active') || document.body.classList.contains('is-tournament-round'));
    const chatPanel = document.querySelector('.chat-panel');

    if (!isEnabled) {
        document.body.classList.add('game-chat-disabled');
        if (chatPanel) {
            chatPanel.style.setProperty('display', 'none', 'important');
        }
    } else {
        document.body.classList.remove('game-chat-disabled');
        if (chatPanel && !isTournament) {
            chatPanel.style.removeProperty('display');
        }
    }

    if (typeof lastPlayersHtml !== 'undefined') {
        lastPlayersHtml = '';
    }
    if (window.lastGameState && Array.isArray(window.lastGameState.players) && typeof renderPlayers === 'function') {
        try {
            const currentUsername = window.lastGameState.your_username || window.currentUser || localStorage.getItem('morpheme_username');
            renderPlayers(window.lastGameState.players, currentUsername, window.lastGameState);
        } catch (e) {}
    }
}
window.applyGameRoomChatSetting = applyGameRoomChatSetting;

// Initialize Play DOM elements and listeners
function initPlayDOMElements() {
    applyGameRoomChatSetting();
    const chatInput = document.getElementById('chat-input');
    if (chatInput) {
        if (!chatInput.hasAttribute('data-original-placeholder')) {
            chatInput.setAttribute('data-original-placeholder', (chatInput.placeholder && !chatInput.placeholder.startsWith('Chat disabled')) ? chatInput.placeholder : 'Say something...');
        }
        if (chatInput.placeholder && chatInput.placeholder.startsWith('Chat disabled')) {
            chatInput.disabled = false;
            chatInput.placeholder = chatInput.getAttribute('data-original-placeholder') || 'Say Something...';
        }
        if (chatInput.value && chatInput.value.startsWith('Chat disabled')) {
            chatInput.value = '';
        }
    }
    const chatSend = document.getElementById('chat-send-btn');
    const chatPanel = document.querySelector('.chat-panel');
    const leftPanelContainer = document.querySelector('.left-panel-container');
    const collapseBtn = document.getElementById('chat-collapse-btn');

    let isPlayChatExpanded = false;
    let lastChatCollapseTime = 0;
    let playKeyboardWasShown = false;
    let playBaselineH = 0;

    const curPlayViewportH = () => (typeof window.getEffectiveViewportHeight === 'function' ? window.getEffectiveViewportHeight() : (window.visualViewport ? window.visualViewport.height : window.innerHeight));
    const recordPlayBaseline = () => {
        if (document.activeElement !== chatInput) playBaselineH = Math.max(curPlayViewportH(), window.innerHeight);
    };
    recordPlayBaseline();
    window.addEventListener('resize', recordPlayBaseline);

    function updatePlayChatKeyboardPosition() {
        if (!chatPanel || !isPlayChatExpanded) {
            if (chatPanel) {
                chatPanel.classList.remove('keyboard-open');
                chatPanel.style.bottom = '';
            }
            if (leftPanelContainer) leftPanelContainer.classList.remove('keyboard-active');
            return;
        }
        const isInputFocused = document.activeElement === chatInput;
        const vv = window.visualViewport;
        const shrink = playBaselineH ? Math.max(0, playBaselineH - curPlayViewportH()) : 0;
        const vvKbHeight = vv ? Math.max(0, window.innerHeight - vv.height - (vv.offsetTop || 0)) : 0;
        const kbHeight = Math.max(vvKbHeight, window._nativeKeyboardInset || 0);

        if (isInputFocused && (shrink > 100 || kbHeight > 50)) {
            playKeyboardWasShown = true;
            chatPanel.classList.add('keyboard-open');
            if (leftPanelContainer) leftPanelContainer.classList.add('keyboard-active');
            chatPanel.style.bottom = kbHeight > 50 ? (kbHeight + 4) + 'px' : '';
            setTimeout(() => {
                chatInput.scrollIntoView({ block: 'nearest', inline: 'nearest' });
                const hist = document.getElementById('chat-history');
                if (hist) hist.scrollTop = hist.scrollHeight;
            }, 40);
        } else if (!isInputFocused || (playKeyboardWasShown && shrink <= 100 && kbHeight <= 50)) {
            playKeyboardWasShown = false;
            chatPanel.classList.remove('keyboard-open');
            if (leftPanelContainer) leftPanelContainer.classList.remove('keyboard-active');
            chatPanel.style.bottom = '';
            if (isInputFocused) chatInput.blur();
        }
    }

    if (chatInput) {
        chatInput.addEventListener('keydown', (e) => {
            window._lastChatTypingTime = Date.now();
            if (e.key === 'Enter') {
                e.preventDefault();
                e.stopPropagation();
                sendChatMessage();
            }
        });
        chatInput.addEventListener('input', () => {
            window._lastChatTypingTime = Date.now();
            updateRoomChatCounter();
        });
        chatInput.addEventListener('paste', () => setTimeout(updateRoomChatCounter, 10));
        chatInput.addEventListener('click', (e) => {
            e.stopPropagation();
            const isMobile = (window.innerWidth <= 992) || (document.body && document.body.classList.contains('is-mobile'));
            if (isMobile && !isPlayChatExpanded) {
                expandChat();
            }
        });
        chatInput.addEventListener('focus', () => {
            const isMobile = (window.innerWidth <= 992) || (document.body && document.body.classList.contains('is-mobile'));
            if (isMobile && !isPlayChatExpanded) {
                expandChat();
            }
            if (isPlayChatExpanded) {
                chatPanel.classList.add('keyboard-open');
                if (leftPanelContainer) leftPanelContainer.classList.add('keyboard-active');
                updatePlayChatKeyboardPosition();
                setTimeout(updatePlayChatKeyboardPosition, 50);
                setTimeout(updatePlayChatKeyboardPosition, 150);
                setTimeout(updatePlayChatKeyboardPosition, 300);
            }
            const scrollHist = () => {
                const hist = document.getElementById('chat-history');
                if (hist) hist.scrollTop = hist.scrollHeight;
            };
            setTimeout(scrollHist, 50);
            setTimeout(scrollHist, 150);
            setTimeout(scrollHist, 300);
        });
        chatInput.addEventListener('blur', () => {
            playKeyboardWasShown = false;
            if (chatPanel) {
                chatPanel.classList.remove('keyboard-open');
                chatPanel.style.bottom = '';
            }
            if (leftPanelContainer) {
                leftPanelContainer.classList.remove('keyboard-active');
            }
        });
    }

    if (window.visualViewport) {
        window.visualViewport.addEventListener('resize', updatePlayChatKeyboardPosition);
        window.visualViewport.addEventListener('scroll', updatePlayChatKeyboardPosition);
    }
    window.addEventListener('nativekeyboardchange', updatePlayChatKeyboardPosition);

    if (chatSend) {
        chatSend.addEventListener('pointerdown', (e) => {
            e.preventDefault();
            sendChatMessage();
        });
        chatSend.addEventListener('click', (e) => {
            e.preventDefault();
            sendChatMessage();
        });
    }

    // --- CHAT PANEL EXPAND / COLLAPSE SYSTEM ---
    function collapseChat() {
        if (!chatPanel || (!isPlayChatExpanded && !chatPanel.classList.contains('expanded') && !chatPanel.classList.contains('collapsing'))) return;
        isPlayChatExpanded = false;
        lastChatCollapseTime = Date.now();

        if (typeof window._cancelChatMomentum === 'function') {
            window._cancelChatMomentum();
        }
        
        if (chatInput && document.activeElement === chatInput) {
            chatInput.blur();
        }

        playKeyboardWasShown = false;
        if (chatPanel) {
            chatPanel.style.transform = '';
            chatPanel.style.willChange = '';
            chatPanel.classList.remove('keyboard-open');
            chatPanel.style.bottom = '';
        }
        if (leftPanelContainer) {
            leftPanelContainer.classList.remove('keyboard-active');
        }

        chatPanel.classList.add('collapsing');
        chatPanel.classList.remove('expanded');

        setTimeout(() => {
            chatPanel.classList.remove('collapsing');
            if (leftPanelContainer) {
                leftPanelContainer.classList.remove('chat-expanded');
            }
            const chatHistory = document.getElementById('chat-history');
            if (chatHistory) {
                chatHistory.scrollTop = chatHistory.scrollHeight;
            }
        }, 280);
    }

    function expandChat() {
        if (!chatPanel) return;
        if (Date.now() - lastChatCollapseTime < 450) return;
        if (isPlayChatExpanded && chatPanel.classList.contains('expanded')) return;
        
        isPlayChatExpanded = true;
        if (typeof window._cancelChatMomentum === 'function') {
            window._cancelChatMomentum();
        }
        chatPanel.classList.remove('collapsing');
        chatPanel.classList.add('expanded');
        if (leftPanelContainer) {
            leftPanelContainer.classList.add('chat-expanded');
            leftPanelContainer.scrollTop = 0;
        }
        const chatHistory = document.getElementById('chat-history');
        if (chatHistory) {
            setTimeout(() => {
                chatHistory.scrollTop = chatHistory.scrollHeight;
            }, 50);
        }
        setTimeout(() => {
            if (chatPanel && chatPanel.classList.contains('expanded')) {
                chatPanel.style.transform = 'none';
                chatPanel.style.willChange = 'auto';
            }
            if (chatHistory) {
                chatHistory.scrollTop = chatHistory.scrollHeight;
            }
        }, 290);
    }

    window.collapseChat = collapseChat;
    window.expandChat = expandChat;

    if (chatPanel) {
        // Tap to expand when collapsed; close button collapses
        let touchStartPos = { x: 0, y: 0, time: 0 };
        let isTouchScroll = false;

        chatPanel.addEventListener('touchstart', (e) => {
            if (chatPanel.classList.contains('expanded')) return;
            if (e.target.closest('.chat-input-section')) return;
            if (e.touches.length === 1) {
                touchStartPos = {
                    x: e.touches[0].clientX,
                    y: e.touches[0].clientY,
                    time: Date.now()
                };
                isTouchScroll = false;
            }
        }, { passive: true });

        chatPanel.addEventListener('touchmove', (e) => {
            if (chatPanel.classList.contains('expanded')) return;
            if (e.target.closest('.chat-input-section')) return;
            if (e.touches.length === 1) {
                const moveDist = Math.hypot(e.touches[0].clientX - touchStartPos.x, e.touches[0].clientY - touchStartPos.y);
                if (moveDist > 10) {
                    isTouchScroll = true; // User is scrolling/dragging; do NOT expand or collapse
                }
            }
        }, { passive: true });

        chatPanel.addEventListener('click', (e) => {
            if (Date.now() - lastChatCollapseTime < 450) return;
            if (e.target.closest('#chat-collapse-btn') || e.target.closest('.chat-collapse-btn')) return;
            if (e.target.closest('.chat-input-section') || e.target.closest('.clickable-word-link') || e.target.closest('.chat-user')) {
                return;
            }

            if (isTouchScroll) {
                isTouchScroll = false;
                return;
            }

            if (!isPlayChatExpanded) {
                expandChat();
            }
        });
    }

    if (collapseBtn) {
        const handleCollapse = (e) => {
            e.preventDefault();
            e.stopPropagation();
            collapseChat();
        };
        collapseBtn.addEventListener('pointerdown', handleCollapse);
        collapseBtn.addEventListener('touchstart', handleCollapse, { passive: false });
        collapseBtn.addEventListener('click', handleCollapse);
    }

    // Collapse when clicking outside the chatbox (on desktop only, or when user clicks outside the panel)
    document.addEventListener('click', (e) => {
        if (chatPanel && chatPanel.classList.contains('expanded')) {
            const isMobileViewport = window.innerWidth <= 992 || (document.body && document.body.classList.contains('is-mobile'));
            if (!isMobileViewport && !chatPanel.contains(e.target)) {
                collapseChat();
            }
        }
    });

    // Escape key listener to close chat panel
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && chatPanel && chatPanel.classList.contains('expanded')) {
            collapseChat();
        }
    });

    // Direct Touch Scroll System for Chat History (guarantees smooth dragging on mobile when messages permit)
    const chatHistoryEl = document.getElementById('chat-history');
    if (chatPanel && chatHistoryEl) {
        let isTouchDragging = false;
        let startTouchY = 0;
        let startScrollTop = 0;
        let lastTouchY = 0;
        let lastTouchTime = 0;
        let touchVelocity = 0;
        let hasMovedFar = false;
        let momentumRafId = null;

        function cancelMomentum() {
            if (momentumRafId) {
                cancelAnimationFrame(momentumRafId);
                momentumRafId = null;
            }
        }
        window._cancelChatMomentum = cancelMomentum;

        function handleChatTouchStart(e) {
            // Only active when chat is expanded
            if (!chatPanel.classList.contains('expanded')) return;

            // Never intercept typing or button clicking
            if (e.target.closest('#chat-input, #chat-send-btn, #chat-collapse-btn')) {
                return;
            }

            cancelMomentum();
            if (e.touches && e.touches.length === 1) {
                startTouchY = e.touches[0].clientY;
                lastTouchY = startTouchY;
                startScrollTop = chatHistoryEl.scrollTop;
                lastTouchTime = performance.now();
                touchVelocity = 0;
                isTouchDragging = true;
                window._isChatTouchDragging = true;
                hasMovedFar = false;
                e.stopPropagation();
            }
        }

        function handleChatTouchMove(e) {
            if (!isTouchDragging || !chatPanel.classList.contains('expanded')) return;
            if (!e.touches || e.touches.length !== 1) return;

            const currentY = e.touches[0].clientY;
            const deltaY = currentY - startTouchY;

            if (Math.abs(deltaY) > 6) {
                hasMovedFar = true;
            }

            const now = performance.now();
            const dt = now - lastTouchTime;
            if (dt > 0) {
                const instantVel = (currentY - lastTouchY) / dt;
                touchVelocity = 0.7 * instantVel + 0.3 * touchVelocity;
            }
            lastTouchY = currentY;
            lastTouchTime = now;

            // When enough messages permit scrolling, perform direct smooth scrolling
            const maxScroll = Math.max(0, chatHistoryEl.scrollHeight - chatHistoryEl.clientHeight);
            if (maxScroll > 0) {
                if (e.cancelable !== false) {
                    e.preventDefault();
                }
                e.stopPropagation();
                chatHistoryEl.scrollTop = Math.max(0, Math.min(maxScroll, startScrollTop - deltaY));
            }
        }

        function handleChatTouchEnd() {
            if (!isTouchDragging) return;
            isTouchDragging = false;
            window._isChatTouchDragging = false;

            // If there's flick velocity and content overflows, apply momentum glide
            const maxScroll = Math.max(0, chatHistoryEl.scrollHeight - chatHistoryEl.clientHeight);
            if (hasMovedFar && maxScroll > 0 && Math.abs(touchVelocity) > 0.12) {
                let frameVelocity = touchVelocity * 16;
                frameVelocity = Math.max(-28, Math.min(28, frameVelocity));

                function stepMomentum() {
                    if (Math.abs(frameVelocity) < 0.4) {
                        cancelMomentum();
                        return;
                    }
                    const nextScroll = chatHistoryEl.scrollTop - frameVelocity;
                    const clampedScroll = Math.max(0, Math.min(maxScroll, nextScroll));
                    chatHistoryEl.scrollTop = clampedScroll;

                    if (clampedScroll <= 0 || clampedScroll >= maxScroll) {
                        cancelMomentum();
                        return;
                    }

                    frameVelocity *= 0.92;
                    momentumRafId = requestAnimationFrame(stepMomentum);
                }
                cancelMomentum();
                momentumRafId = requestAnimationFrame(stepMomentum);
            }

            if (hasMovedFar) {
                setTimeout(() => {
                    hasMovedFar = false;
                }, 300);
            }
        }

        function handleChatTouchCancel() {
            isTouchDragging = false;
            window._isChatTouchDragging = false;
            cancelMomentum();
            setTimeout(() => {
                hasMovedFar = false;
            }, 300);
        }

        chatPanel.addEventListener('touchstart', handleChatTouchStart, { passive: false });
        chatPanel.addEventListener('touchmove', handleChatTouchMove, { passive: false });
        chatPanel.addEventListener('touchend', handleChatTouchEnd, { passive: false });
        chatPanel.addEventListener('touchcancel', handleChatTouchCancel, { passive: true });

        // Prevent accidental username profile clicks when the touch was a scroll drag
        chatPanel.addEventListener('click', (e) => {
            if (hasMovedFar) {
                e.stopPropagation();
                e.preventDefault();
            }
        }, true);
    }

    // Find Me button logic
    const findMeBtn = document.getElementById('find-me-btn');
    if (findMeBtn) {
        findMeBtn.addEventListener('click', () => {
            playersFilterMode = 'me';
            
            // Re-render players
            if (window.lastGameState) {
                const currentUsername = window.lastGameState.your_username || window.currentUser || localStorage.getItem('morpheme_username');
                renderPlayers(window.lastGameState.players, currentUsername, window.lastGameState);
            }

            const listEl = document.getElementById('players-list');
            const myCard = listEl.querySelector('.current-user');
            if (myCard) {
                // Precise scroll-to-card in container
                const containerRect = listEl.getBoundingClientRect();
                const cardRect = myCard.getBoundingClientRect();
                const relativeTop = cardRect.top - containerRect.top;
                const scrollTarget = listEl.scrollTop + relativeTop - (containerRect.height / 2) + (cardRect.height / 2);
                
                listEl.scrollTo({ 
                    top: scrollTarget, 
                    behavior: 'instant' 
                });

                // Subtle highlight animation
                myCard.style.transition = 'background 0.3s ease';
                const originalBg = myCard.style.background;
                myCard.style.background = 'rgba(64, 156, 255, 0.6)';
                setTimeout(() => {
                    myCard.style.background = originalBg;
                }, 800);
            }
        });
    }

    const findFriendsBtn = document.getElementById('find-friends-btn');
    if (findFriendsBtn) {
        // Always pull the latest Friends list from the server so adds/removes
        // (mini-profile, profile, other devices) are reflected immediately.
        window.refreshPlayersFriendsCache = async function () {
            try {
                const resp = await fetch('/api/friends/list', { cache: 'no-store' });
                if (resp.ok) {
                    const data = await resp.json();
                    if (Array.isArray(data.friends)) {
                        userFriendsCache = data.friends;
                    }
                }
            } catch (e) {
                console.error('Failed to fetch friends for filtering:', e);
            }
            if (playersFilterMode === 'friends' && window.lastGameState) {
                const currentUsername = window.lastGameState.your_username || window.currentUser || localStorage.getItem('morpheme_username');
                renderPlayers(window.lastGameState.players, currentUsername, window.lastGameState);
            }
        };

        findFriendsBtn.addEventListener('click', async () => {
            playersFilterMode = 'friends';

            // Fetch latest friends list first so accurate status is displayed immediately
            await window.refreshPlayersFriendsCache();
            if (window.lastGameState) {
                const cu = window.lastGameState.your_username || window.currentUser || localStorage.getItem('morpheme_username');
                renderPlayers(window.lastGameState.players, cu, window.lastGameState);
            }
        });
    }

    const showEveryoneBtn = document.getElementById('show-everyone-btn');
    if (showEveryoneBtn) {
        showEveryoneBtn.addEventListener('click', () => {
            resetPlayersToViewAll();
        });
    }
}

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initPlayDOMElements);
} else {
    initPlayDOMElements();
}

// Delegated fallback event listeners for in-game chat to ensure submission works under all conditions
document.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && e.target && e.target.id === 'chat-input') {
        e.preventDefault();
        e.stopPropagation();
        if (typeof sendChatMessage === 'function') {
            sendChatMessage();
        }
    }
});

document.addEventListener('click', (e) => {
    if (e.target && (e.target.id === 'chat-send-btn' || e.target.closest('#chat-send-btn'))) {
        e.preventDefault();
        e.stopPropagation();
        if (typeof sendChatMessage === 'function') {
            sendChatMessage();
        }
    }
});

function rebuildTileToWordsMap() {
    window.tileToWordsMap = {};
    window.tileToWordsMapCacheKey = null;

    if (!window.lastGameState) return;

    const state = window.lastGameState;
    const board = ((state.state === 'intermission' || state.state === 'waiting') && state.previous_board && state.previous_board.length > 0)
        ? state.previous_board
        : state.board;

    if (!board || board.length === 0) return;

    const isTransposed = !!window.isBoardTransposed;
    const is3D = board.length === 6 && Array.isArray(board[0]) && Array.isArray(board[0][0]);
    const isSubanagrams = (state.game_type === 'subanagrams') ||
                          (state.room_id && state.room_id.includes('subanagrams')) ||
                          (board.length === 1 && Array.isArray(board[0]) && !is3D) ||
                          document.body.classList.contains('is-subanagrams');
    const roundId = `${state.room_id}_${state.current_round}`;
    const cacheKey = `${roundId}_${isTransposed}`;

    const paths = state.all_words_paths || {};

    let subLetters = [];
    if (isSubanagrams) {
        if (Array.isArray(board)) {
            if (board.length === 1 && Array.isArray(board[0])) {
                subLetters = board[0];
            } else if (typeof board[0] === 'string' && board.length > 1) {
                subLetters = board;
            } else if (Array.isArray(board[0])) {
                subLetters = board.flat();
            } else {
                subLetters = board;
            }
        }
    }

    // 3D Neighbors Helper matching board_generator.py logic
    function getCubeNeighbors(f, r, c) {
        const res = [];
        for (let dr = -1; dr <= 1; dr++) {
            for (let dc = -1; dc <= 1; dc++) {
                if (dr === 0 && dc === 0) continue;
                const nr = r + dr, nc = c + dc;
                if (nr >= 0 && nr < 3 && nc >= 0 && nc < 3) res.push({ f, r: nr, c: nc });
            }
        }
        if (f === 0) {
            res.push({ f: 4, r: 2, c }, { f: 4, r: 2, c: c - 1 }, { f: 4, r: 2, c: c + 1 });
            res.push({ f: 5, r: 0, c }, { f: 5, r: 0, c: c - 1 }, { f: 5, r: 0, c: c + 1 });
            res.push({ f: 2, r, c: 2 }, { f: 2, r: r - 1, c: 2 }, { f: 2, r: r + 1, c: 2 });
            res.push({ f: 3, r, c: 0 }, { f: 3, r: r - 1, c: 0 }, { f: 3, r: r + 1, c: 0 });
        } else if (f === 1) {
            res.push({ f: 4, r: 0, c: 2 - c }, { f: 4, r: 0, c: 2 - (c - 1) }, { f: 4, r: 0, c: 2 - (c + 1) });
            res.push({ f: 5, r: 2, c: 2 - c }, { f: 5, r: 2, c: 2 - (c - 1) }, { f: 5, r: 2, c: 2 - (c + 1) });
            res.push({ f: 3, r, c: 2 }, { f: 3, r: r - 1, c: 2 }, { f: 3, r: r + 1, c: 2 });
            res.push({ f: 2, r, c: 0 }, { f: 2, r: r - 1, c: 0 }, { f: 2, r: r + 1, c: 0 });
        } else if (f === 2) {
            res.push({ f: 4, r: c, c: 0 }, { f: 4, r: c - 1, c: 0 }, { f: 4, r: c + 1, c: 0 });
            res.push({ f: 5, r: 2 - c, c: 0 }, { f: 5, r: 2 - (c - 1), c: 0 }, { f: 5, r: 2 - (c + 1), c: 0 });
            res.push({ f: 0, r, c: 0 }, { f: 0, r: r - 1, c: 0 }, { f: 0, r: r + 1, c: 0 });
            res.push({ f: 1, r, c: 2 }, { f: 1, r: r - 1, c: 2 }, { f: 1, r: r + 1, c: 2 });
        } else if (f === 3) {
            res.push({ f: 4, r: 2 - c, c: 2 }, { f: 4, r: 2 - (c - 1), c: 2 }, { f: 4, r: 2 - (c + 1), c: 2 });
            res.push({ f: 5, r: c, c: 2 }, { f: 5, r: c - 1, c: 2 }, { f: 5, r: c + 1, c: 2 });
            res.push({ f: 1, r, c: 0 }, { f: 1, r: r - 1, c: 0 }, { f: 1, r: r + 1, c: 0 });
            res.push({ f: 0, r, c: 2 }, { f: 0, r: r - 1, c: 2 }, { f: 0, r: r + 1, c: 2 });
        } else if (f === 4) {
            res.push({ f: 1, r: 0, c: 2 - r }, { f: 1, r: 0, c: 2 - (r - 1) }, { f: 1, r: 0, c: 2 - (r + 1) });
            res.push({ f: 0, r: 0, c }, { f: 0, r: 0, c: c - 1 }, { f: 0, r: 0, c: c + 1 });
            res.push({ f: 2, r: 0, c: r }, { f: 2, r: 0, c: r - 1 }, { f: 2, r: 0, c: r + 1 });
            res.push({ f: 3, r: 0, c: 2 - r }, { f: 3, r: 0, c: 2 - (r - 1) }, { f: 3, r: 0, c: 2 - (r + 1) });
        } else if (f === 5) {
            res.push({ f: 0, r: 2, c }, { f: 0, r: 2, c: c - 1 }, { f: 0, r: 2, c: c + 1 });
            res.push({ f: 1, r: 2, c: 2 - r }, { f: 1, r: 2, c: 2 - (r - 1) }, { f: 1, r: 2, c: 2 - (r + 1) });
            res.push({ f: 2, r: 2, c: 2 - r }, { f: 2, r: 2, c: 2 - (r - 1) }, { f: 2, r: 2, c: 2 - (r + 1) });
            res.push({ f: 3, r: 2, c: r }, { f: 3, r: 2, c: r - 1 }, { f: 3, r: 2, c: r + 1 });
        }
        return res.filter(n => n.f >= 0 && n.f < 6 && n.r >= 0 && n.r < 3 && n.c >= 0 && n.c < 3);
    }

    // High-performance DFS pathfinder to find ALL cells that can form a word
    function getWordCells(word) {
        const upperWord = word.toUpperCase();
        const wordLen = upperWord.length;
        const matchingKeys = new Set(); // Stores "f,r,c" or "r,c" keys

        if (isSubanagrams) {
            for (let c = 0; c < subLetters.length; c++) {
                const rawChar = String(subLetters[c] || '').toUpperCase().trim();
                const options = rawChar.includes('/') ? rawChar.split('/') : [rawChar];
                const matches = options.some(opt => {
                    if (opt === 'Q' || opt === 'QU') {
                        return upperWord.includes('Q');
                    }
                    return upperWord.includes(opt);
                });
                if (matches) {
                    matchingKeys.add(`0,${c}`);
                }
            }
            return matchingKeys;
        }

        if (is3D) {
            function dfs3D(f, r, c, index, visited) {
                const cellValue = board[f][r][c].toUpperCase();
                const letters = cellValue.includes('/') ? cellValue.split('/') : [cellValue];
                const matchOptions = [];
                for (const char of letters) {
                    if (char === 'Q' || char === 'QU') {
                        if (upperWord.substring(index, index + 2) === 'QU') {
                            matchOptions.push(2);
                            matchOptions.push(1);
                        } else if (upperWord[index] === 'Q') {
                            matchOptions.push(1);
                        }
                    } else if (char.length > 1) {
                        if (upperWord.substring(index, index + char.length) === char) {
                            matchOptions.push(char.length);
                        }
                    } else if (upperWord[index] === char) {
                        matchOptions.push(1);
                    }
                }
                if (matchOptions.length === 0) return;

                const visitedKey = `${f},${r},${c}`;
                visited.add(visitedKey);

                const uniqueMatchOptions = matchOptions.length > 1 ? [...new Set(matchOptions)] : matchOptions;
                for (const matchLength of uniqueMatchOptions) {
                    const nextIndex = index + matchLength;
                    if (nextIndex >= wordLen) {
                        for (const k of visited) matchingKeys.add(k);
                        continue;
                    }

                    const neighbors = getCubeNeighbors(f, r, c);
                    for (const n of neighbors) {
                        const nKey = `${n.f},${n.r},${n.c}`;
                        if (!visited.has(nKey)) {
                            dfs3D(n.f, n.r, n.c, nextIndex, visited);
                        }
                    }
                }
                visited.delete(visitedKey);
            }

            for (let f = 0; f < 6; f++) {
                for (let r = 0; r < 3; r++) {
                    for (let c = 0; c < 3; c++) {
                        dfs3D(f, r, c, 0, new Set());
                    }
                }
            }
        } else {
            const rows = board.length;
            const cols = board[0].length;

            function dfs2D(r, c, index, visited) {
                const cellValue = board[r][c].toUpperCase();
                const letters = cellValue.includes('/') ? cellValue.split('/') : [cellValue];
                const matchOptions = [];
                for (const char of letters) {
                    if (char === 'Q' || char === 'QU') {
                        if (upperWord.substring(index, index + 2) === 'QU') {
                            matchOptions.push(2);
                            matchOptions.push(1);
                        } else if (upperWord[index] === 'Q') {
                            matchOptions.push(1);
                        }
                    } else if (char.length > 1) {
                        if (upperWord.substring(index, index + char.length) === char) {
                            matchOptions.push(char.length);
                        }
                    } else if (upperWord[index] === char) {
                        matchOptions.push(1);
                    }
                }
                if (matchOptions.length === 0) return;

                const visitedKey = `${r},${c}`;
                visited.add(visitedKey);

                const uniqueMatchOptions = matchOptions.length > 1 ? [...new Set(matchOptions)] : matchOptions;
                for (const matchLength of uniqueMatchOptions) {
                    const nextIndex = index + matchLength;
                    if (nextIndex >= wordLen) {
                        for (const k of visited) {
                            matchingKeys.add(k);
                        }
                        continue;
                    }

                    for (let dr = -1; dr <= 1; dr++) {
                        for (let dc = -1; dc <= 1; dc++) {
                            if (dr === 0 && dc === 0) continue;
                            const nr = r + dr;
                            const nc = c + dc;
                            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                                const nKey = `${nr},${nc}`;
                                if (!visited.has(nKey)) {
                                    dfs2D(nr, nc, nextIndex, visited);
                                }
                            }
                        }
                    }
                }
                visited.delete(visitedKey);
            }

            for (let r = 0; r < rows; r++) {
                for (let c = 0; c < cols; c++) {
                    dfs2D(r, c, 0, new Set());
                }
            }
        }

        return matchingKeys;
    }

    // Populate tileToWordsMap by finding ALL cells for every word
    const wordsToMap = new Set();
    function addWordsToSet(wordsObj) {
        if (!wordsObj) return;
        if (Array.isArray(wordsObj)) {
            for (const entry of wordsObj) {
                const w = (typeof entry === 'object' && entry !== null) ? (entry.word || '') : (entry || '');
                if (w) wordsToMap.add(String(w).toUpperCase());
            }
        } else if (typeof wordsObj === 'object') {
            for (const w of Object.keys(wordsObj)) {
                if (w) wordsToMap.add(String(w).toUpperCase());
            }
        }
    }
    if (paths) addWordsToSet(paths);
    if (window.lastDisplayAllWordsArgs && window.lastDisplayAllWordsArgs[0]) addWordsToSet(window.lastDisplayAllWordsArgs[0]);
    if (window.lastGameState) {
        addWordsToSet(window.lastGameState.previous_all_words);
        addWordsToSet(window.lastGameState.all_words);
    }

    for (const wordUpper of wordsToMap) {
        const matchingKeys = getWordCells(wordUpper);
        for (const key of matchingKeys) {
            if (!window.tileToWordsMap[key]) {
                window.tileToWordsMap[key] = new Set();
            }
            window.tileToWordsMap[key].add(wordUpper);
        }
    }

    window.tileToWordsMapCacheKey = cacheKey;
    console.log(`[rebuildTileToWordsMap] Pre-mapped ${Object.keys(window.tileToWordsMap).length} tiles for round ${roundId} (exhaustive paths)`);
}


function updateIntermissionRenderKey() {
    if (!window.lastGameState) return;
    const state = window.lastGameState;
    const roundId = `${state.room_id}_${state.current_round}`;
    const filterJSON = JSON.stringify(window.intermissionTileFilter || null);
    const selectedLen = window.selectedAllWordsLength || 'all';
    const selectedDict = window.selectedAllWordsDict || 'all';
    const selectedOrder = window.selectedAllWordsOrder || 'alphabetical';
    const sortMode = window.allWordsSortMode || 'alphabetical';
    const wordsLen = (window.lastDisplayAllWordsArgs && window.lastDisplayAllWordsArgs[0]) ? window.lastDisplayAllWordsArgs[0].length : 0;
    const targetCount = (window.lastDisplayAllWordsArgs && window.lastDisplayAllWordsArgs[2]) ? window.lastDisplayAllWordsArgs[2].length : 0;
    const cswLen = (window.lastDisplayAllWordsArgs && window.lastDisplayAllWordsArgs[5]) ? window.lastDisplayAllWordsArgs[5].length : 0;
    const addedLen = (window.lastDisplayAllWordsArgs && window.lastDisplayAllWordsArgs[6]) ? window.lastDisplayAllWordsArgs[6].length : 0;
    window.lastRenderedIntermissionKey = `${roundId}_${activeWordsTab}_${state.solving_complete}_${filterJSON}_${selectedLen}_${selectedDict}_${selectedOrder}_${sortMode}_${selectedPlayerUsername || ''}_${targetCount}_${wordsLen}_${cswLen}_${addedLen}`;
}

window.LETTER_VALUES = window.LETTER_VALUES || {
    'A': 2, 'B': 4, 'C': 4, 'D': 3, 'E': 1, 'F': 5, 'G': 3, 'H': 5, 'I': 2, 'J': 10,
    'K': 6, 'L': 3, 'M': 4, 'N': 2, 'O': 2, 'P': 4, 'Q': 10, 'R': 2, 'S': 2, 'T': 2,
    'U': 4, 'V': 5, 'W': 5, 'X': 8, 'Y': 5, 'Z': 8
};

function displayAllWords(allWords, bonusWord, targetUserWords = [], allFoundWords = [], allWordScores = {}, cswOnlyWords = [], addedWords = []) {
    console.log(`[displayAllWords] RENDERING. BonusWord: "${bonusWord}" | Words count: ${allWords ? allWords.length : 0}`);
    const listEl = document.getElementById('submitted-words-list');
    const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    const prevScrollTop = listEl ? listEl.scrollTop : 0;
    const titleEl = document.getElementById('words-panel-title');
    if (titleEl && activeWordsTab === 'found') {
        const existingBtn = document.getElementById('toggle-board-btn');
        let currentUsername = (window.lastGameState && window.lastGameState.your_username) || window.currentUser || localStorage.getItem('morpheme_username') || '';
        if (currentUsername) currentUsername = currentUsername.trim();
        const isOtherSelected = Boolean(selectedPlayerUsername && (!currentUsername || selectedPlayerUsername.toLowerCase().trim() !== currentUsername.toLowerCase().trim()));
        titleEl.textContent = isOtherSelected ? `All Words (${selectedPlayerUsername})` : 'All Words';
        if (existingBtn) {
            titleEl.appendChild(existingBtn);
        }
    }

    if (!allWords || allWords.length === 0) {
        listEl.innerHTML = '<p class="placeholder">No words found</p>';
        return;
    }

    // Save arguments for re-rendering on filter change
    if ((!allWordScores || Object.keys(allWordScores).length === 0) && window.lastGameState) {
        const fallbackState = window.lastGameState;
        allWordScores = (fallbackState.state === 'intermission'
            ? (fallbackState.previous_all_word_scores || fallbackState.all_word_scores)
            : fallbackState.all_word_scores) || {};
    }
    window.lastDisplayAllWordsArgs = [allWords, bonusWord, targetUserWords, allFoundWords, allWordScores, cswOnlyWords, addedWords];

    // Normalize input words to avoid type and case transformations inside loops
    const bonusUpper = bonusWord ? String(bonusWord).toUpperCase().trim() : null;
    const cleanWords = (allWords || []).map(entry => {
        const w = (typeof entry === 'object' && entry !== null) ? (entry.word || '') : (entry || '');
        const wordUpper = String(w).toUpperCase();
        return {
            original: entry,
            word: w,
            wordUpper: wordUpper,
            len: w.length,
            isBonus: !!(bonusUpper && (wordUpper.trim() === bonusUpper))
        };
    }).filter(e => e.word.length > 0);

    // Fast-prefetch definitions for all words on the board/rack in the background
    if (typeof prefetchDefinitions === 'function' && cleanWords.length > 0) {
        prefetchDefinitions(cleanWords.map(c => c.wordUpper));
    }

    const targetWordsUpper = (targetUserWords || []).map(w => ((typeof w === 'object' && w !== null) ? (w.word || '') : (w || '')).toString().toUpperCase()).filter(Boolean);
    const allFoundUpper = (allFoundWords || []).map(w => ((typeof w === 'object' && w !== null) ? (w.word || '') : (w || '')).toString().toUpperCase()).filter(Boolean);
    const cswOnlyUpper = (cswOnlyWords || []).map(w => ((typeof w === 'object' && w !== null) ? (w.word || '') : (w || '')).toString().toUpperCase()).filter(Boolean);
    const addedUpper = (addedWords || []).map(w => ((typeof w === 'object' && w !== null) ? (w.word || '') : (w || '')).toString().toUpperCase()).filter(Boolean);

    const targetWordsSet = new Set(targetWordsUpper);
    const allFoundSet = new Set(allFoundUpper);
    const cswOnlySet = new Set(cswOnlyUpper);
    const addedSet = new Set(addedUpper);

    if (bonusWord && allWords) {
        const bonusIdx = allWords.findIndex(w => (typeof w === 'object' ? (w.word || '') : w).toUpperCase() === bonusWord.toUpperCase());
        console.log(`[displayAllWords] BonusWord search: "${bonusWord}" found at index: ${bonusIdx}`);
    }
    console.log(`[displayAllWords] Added words for highlight:`, addedUpper);

    // Filter first (by intermission tile filter)
    let displayWords = cleanWords;
    if (window.intermissionTileFilter && window.lastGameState) {
        const { r, c, f } = window.intermissionTileFilter;
        const roundId = window.lastGameState ? `${window.lastGameState.room_id}_${window.lastGameState.current_round}` : null;
        const isTransposed = !!window.isBoardTransposed;
        const cacheKey = `${roundId}_${isTransposed}`;

        if (!window.tileToWordsMap || window.tileToWordsMapCacheKey !== cacheKey) {
            rebuildTileToWordsMap();
        }

        const filterKey = (f !== null && f !== undefined && f !== -1) ? `${f},${r},${c}` : `${r},${c}`;
        const matchingWords = window.tileToWordsMap[filterKey] || new Set();
        const filterLetter = (window.intermissionTileFilter.letter || '').toUpperCase().trim();
        const isSub = (window.lastGameState && (window.lastGameState.game_type === 'subanagrams' || (window.lastGameState.room_id && window.lastGameState.room_id.includes('subanagrams')))) || document.body.classList.contains('is-subanagrams');

        displayWords = displayWords.filter(entry => {
            if (isSub) {
                if (filterLetter) {
                    const options = filterLetter.includes('/') ? filterLetter.split('/') : [filterLetter];
                    return options.some(opt => {
                        if (opt === 'Q' || opt === 'QU') {
                            return entry.wordUpper.includes('Q');
                        }
                        return entry.wordUpper.includes(opt);
                    });
                }
                return matchingWords.has(entry.wordUpper);
            }
            if (!matchingWords.has(entry.wordUpper)) return false;
            if (filterLetter) {
                const options = filterLetter.includes('/') ? filterLetter.split('/') : [filterLetter];
                const matchesAnyLetter = options.some(opt => {
                    if (opt === 'Q' || opt === 'QU') {
                        return entry.wordUpper.includes('Q');
                    }
                    return entry.wordUpper.includes(opt);
                });
                if (!matchesAnyLetter) return false;
            }
            return true;
        });
    }

    // Determine room/spinner dictionary
    let isCSW = false;
    let useAW = false;
    const s = window.lastGameState;
    if (s) {
        // PREFACE #15: during intermission use ONLY the completed round's dictionary; during play ONLY the live one.
        // Never mix in next-round spinner params or word-set heuristics.
        const inInter = (s.state === 'intermission');
        const dictStr = String((inInter ? (s.previous_dictionary || s.current_dictionary) : s.current_dictionary) || (s.spinner_params && s.spinner_params.dictionary) || 'NWL').toUpperCase();
        useAW = (
            (inInter ? s.previous_use_added_words === true : s.use_added_words === true) ||
            dictStr.includes('+ AW') ||
            dictStr.includes('+AW') ||
            dictStr.includes('ADDED')
        );
        const baseDict = dictStr.replace(/\s*\+\s*AW/i, '').replace(/\s*\+AW/i, '').replace(/ADDED_WORDS/i, '').trim();
        isCSW = (
            baseDict === 'CSW' ||
            baseDict.includes('CSW') ||
            baseDict.includes('COLLINS') ||
            (cswOnlySet && cswOnlySet.size > 0)
        );
        if (addedSet && addedSet.size > 0) useAW = true;
    } else {
        if (cswOnlySet && cswOnlySet.size > 0) isCSW = true;
        if (addedSet && addedSet.size > 0) useAW = true;
    }

    const filterContainer = document.getElementById('length-filter-container');
    const filterDropdown = document.getElementById('length-filter-dropdown');
    const dictDropdown = document.getElementById('dictionary-filter-dropdown');
    const orderDropdown = document.getElementById('order-filter-dropdown') || document.getElementById('all-words-order-dropdown');

    if (filterContainer) {
        filterContainer.style.display = 'flex';
    }

    // Calculate dictionary counts and found counts for all words in the round
    const countTotal = cleanWords.length;
    let countTotalFound = 0;
    let countCsw = 0;
    let countCswFound = 0;
    let countCswOnly = 0;
    let countCswOnlyFound = 0;
    let countNwl = 0;
    let countNwlFound = 0;
    let countAw = 0;
    let countAwFound = 0;

    for (let i = 0; i < cleanWords.length; i++) {
        const wUpper = cleanWords[i].wordUpper;
        const isAW = (addedSet && addedSet.has(wUpper)) || (window.globalAddedWordsSet && window.globalAddedWordsSet.has(wUpper));
        const isCswOnly = !isAW && cswOnlySet && cswOnlySet.has(wUpper);
        const isFound = (targetWordsSet && targetWordsSet.size > 0)
            ? targetWordsSet.has(wUpper)
            : (allFoundSet && allFoundSet.has(wUpper));

        if (isFound) {
            countTotalFound++;
        }

        if (isAW) {
            countAw++;
            if (isFound) countAwFound++;
        } else if (isCswOnly) {
            countCswOnly++;
            countCsw++;
            if (isFound) {
                countCswOnlyFound++;
                countCswFound++;
            }
        } else {
            countNwl++;
            countCsw++;
            if (isFound) {
                countNwlFound++;
                countCswFound++;
            }
        }
    }

    if (countCswOnly > 0) isCSW = true;
    if (countAw > 0) useAW = true;
    if (typeof dictStr !== 'undefined') {
        if (dictStr.includes('CSW')) isCSW = true;
        if (dictStr.includes('+ AW') || dictStr.includes('+AW') || dictStr.includes('ADDED')) useAW = true;
    }

    // Configure and populate dictionary filter dropdown
    const calcPct = (f, t) => t > 0 ? Math.round((f / t) * 100) : 0;

    let dictOptions = [];
    if (isCSW && useAW) {
        dictOptions = [
            { value: 'all', label: `CSW + AW (${countTotalFound}/${countTotal})  ${calcPct(countTotalFound, countTotal)}%` },
            { value: 'CSW', label: `CSW (${countCswFound}/${countCsw})  ${calcPct(countCswFound, countCsw)}%` },
            { value: 'CSW_ONLY', label: `CSW Only (${countCswOnlyFound}/${countCswOnly})  ${calcPct(countCswOnlyFound, countCswOnly)}%` },
            { value: 'NWL', label: `NWL (${countNwlFound}/${countNwl})  ${calcPct(countNwlFound, countNwl)}%` },
            { value: 'AW', label: `AW (${countAwFound}/${countAw})  ${calcPct(countAwFound, countAw)}%` }
        ];
    } else if (isCSW) {
        dictOptions = [
            { value: 'all', label: `CSW (${countTotalFound}/${countTotal})  ${calcPct(countTotalFound, countTotal)}%` },
            { value: 'NWL', label: `NWL (${countNwlFound}/${countNwl})  ${calcPct(countNwlFound, countNwl)}%` },
            { value: 'CSW_ONLY', label: `CSW Only (${countCswOnlyFound}/${countCswOnly})  ${calcPct(countCswOnlyFound, countCswOnly)}%` }
        ];
    } else if (useAW) {
        dictOptions = [
            { value: 'all', label: `NWL + AW (${countTotalFound}/${countTotal})  ${calcPct(countTotalFound, countTotal)}%` },
            { value: 'NWL', label: `NWL (${countNwlFound}/${countNwl})  ${calcPct(countNwlFound, countNwl)}%` },
            { value: 'AW', label: `AW (${countAwFound}/${countAw})  ${calcPct(countAwFound, countAw)}%` }
        ];
    } else {
        dictOptions = [
            { value: 'all', label: `NWL (${countTotalFound}/${countTotal})  ${calcPct(countTotalFound, countTotal)}%` }
        ];
    }

    if (dictDropdown) {
        const dictOptionsKey = dictOptions.map(o => `${o.value}:${o.label}`).join('|');
        if (dictDropdown.dataset.currentOptions !== dictOptionsKey) {
            dictDropdown.innerHTML = dictOptions.map(o => `<option value="${o.value}">${o.label}</option>`).join('');
            dictDropdown.dataset.currentOptions = dictOptionsKey;
        }

        const validValues = dictOptions.map(o => o.value);
        const prevDict = window.selectedAllWordsDict || 'all';
        if (validValues.includes(prevDict)) {
            dictDropdown.value = prevDict;
            window.selectedAllWordsDict = prevDict;
        } else {
            dictDropdown.value = 'all';
            window.selectedAllWordsDict = 'all';
        }

        if (!dictDropdown.dataset.listenerAdded) {
            dictDropdown.addEventListener('change', (e) => {
                window.selectedAllWordsDict = e.target.value;
                updateIntermissionRenderKey();
                if (window.lastDisplayAllWordsArgs) {
                    displayAllWords(...window.lastDisplayAllWordsArgs);
                }
            });
            dictDropdown.dataset.listenerAdded = 'true';
        }
    }

    // Filter words by selected dictionary
    const selectedDict = window.selectedAllWordsDict || 'all';
    let dictFilteredWords = displayWords;
    if (selectedDict === 'CSW') {
        dictFilteredWords = displayWords.filter(e => {
            const wUpper = e.wordUpper;
            const isAW = (addedSet && addedSet.has(wUpper)) || (window.globalAddedWordsSet && window.globalAddedWordsSet.has(wUpper));
            return !isAW;
        });
    } else if (selectedDict === 'CSW_ONLY') {
        dictFilteredWords = displayWords.filter(e => {
            const wUpper = e.wordUpper;
            const isAW = (addedSet && addedSet.has(wUpper)) || (window.globalAddedWordsSet && window.globalAddedWordsSet.has(wUpper));
            return (cswOnlySet && cswOnlySet.has(wUpper)) && !isAW;
        });
    } else if (selectedDict === 'NWL') {
        dictFilteredWords = displayWords.filter(e => {
            const wUpper = e.wordUpper;
            const isAW = (addedSet && addedSet.has(wUpper)) || (window.globalAddedWordsSet && window.globalAddedWordsSet.has(wUpper));
            return (!cswOnlySet || !cswOnlySet.has(wUpper)) && !isAW;
        });
    } else if (selectedDict === 'AW') {
        dictFilteredWords = displayWords.filter(e => {
            const wUpper = e.wordUpper;
            return (addedSet && addedSet.has(wUpper)) || (window.globalAddedWordsSet && window.globalAddedWordsSet.has(wUpper));
        });
    }

    // Calculate available lengths and found counts from dictionary-filtered words
    const lengthStats = {};
    let totalDictWords = dictFilteredWords.length;
    let totalDictFound = 0;

    for (let i = 0; i < dictFilteredWords.length; i++) {
        const item = dictFilteredWords[i];
        const l = item.len;
        if (!lengthStats[l]) {
            lengthStats[l] = { total: 0, found: 0 };
        }
        lengthStats[l].total++;
        const isFound = (targetWordsSet && targetWordsSet.size > 0)
            ? targetWordsSet.has(item.wordUpper)
            : (allFoundSet && allFoundSet.has(item.wordUpper));
        if (isFound) {
            lengthStats[l].found++;
            totalDictFound++;
        }
    }
    const availableLengths = Object.keys(lengthStats).map(Number).sort((a, b) => a - b);

    if (filterDropdown) {
        const prevSelection = window.selectedAllWordsLength || 'all';
        const allPct = calcPct(totalDictFound, totalDictWords);
        const currentOptionsKey = `${selectedDict}:${availableLengths.map(l => `${l}:${lengthStats[l].found}/${lengthStats[l].total}`).join(',')}:${totalDictFound}/${totalDictWords}`;
        if (filterDropdown.dataset.currentOptionsKey !== currentOptionsKey) {
            let optionsHtml = `<option value="all">All (${totalDictFound}/${totalDictWords})  ${allPct}%</option>`;
            availableLengths.forEach(len => {
                const lenPct = calcPct(lengthStats[len].found, lengthStats[len].total);
                optionsHtml += `<option value="${len}">${len}LW (${lengthStats[len].found}/${lengthStats[len].total})  ${lenPct}%</option>`;
            });
            filterDropdown.innerHTML = optionsHtml;
            filterDropdown.dataset.currentOptionsKey = currentOptionsKey;
        }

        if (availableLengths.includes(parseInt(prevSelection)) || prevSelection === 'all') {
            filterDropdown.value = prevSelection;
            window.selectedAllWordsLength = prevSelection;
        } else {
            filterDropdown.value = 'all';
            window.selectedAllWordsLength = 'all';
        }

        if (!filterDropdown.dataset.listenerAdded) {
            filterDropdown.addEventListener('change', (e) => {
                window.selectedAllWordsLength = e.target.value;
                updateIntermissionRenderKey();
                if (window.lastDisplayAllWordsArgs) {
                    displayAllWords(...window.lastDisplayAllWordsArgs);
                }
            });
            filterDropdown.dataset.listenerAdded = 'true';
        }
    }

    if (orderDropdown) {
        const prevOrder = window.selectedAllWordsOrder || 'alphabetical';
        orderDropdown.value = prevOrder;
        window.selectedAllWordsOrder = prevOrder;

        if (!orderDropdown.dataset.listenerAdded) {
            orderDropdown.addEventListener('change', (e) => {
                window.selectedAllWordsOrder = e.target.value;
                if (window.selectedAllWordsOrder === 'random') {
                    if (window._intermissionRandomOrderMap) {
                        window._intermissionRandomOrderMap.clear();
                    }
                }
                updateIntermissionRenderKey();
                if (window.lastDisplayAllWordsArgs) {
                    displayAllWords(...window.lastDisplayAllWordsArgs);
                }
            });
            orderDropdown.dataset.listenerAdded = 'true';
        }
    }

    window.allWordsSortMode = window.selectedAllWordsOrder || 'alphabetical';

    // Filter by length
    const selectedLength = window.selectedAllWordsLength || 'all';
    const filteredWords = selectedLength === 'all' 
        ? dictFilteredWords 
        : dictFilteredWords.filter(entry => entry.len.toString() === selectedLength);

    // Build finder score details lookup from state players to recover accurate bonus breakdowns
    const finderScoreDetailsMap = new Map();
    const curGameState = window.lastGameState;
    if (curGameState) {
        const playerPool = [...(curGameState.players || []), ...(curGameState.previous_players || [])];
        for (const p of playerPool) {
            if (p && Array.isArray(p.submitted_words)) {
                for (const sw of p.submitted_words) {
                    if (sw && sw.score_details) {
                        const swWord = (sw.word || '').toUpperCase().trim();
                        if (swWord && !finderScoreDetailsMap.has(swWord)) {
                            finderScoreDetailsMap.set(swWord, sw.score_details);
                        }
                    }
                }
            }
        }
    }

    const inIntermission = !!(curGameState && curGameState.state === 'intermission');
    const curBoardFormat = curGameState ? ((inIntermission ? (curGameState.previous_board_format || curGameState.current_board_format) : curGameState.current_board_format) || (curGameState.spinner_params && curGameState.spinner_params.board_format) || 'Normal') : 'Normal';
    const curBoardFmtLower = String(curBoardFormat).toLowerCase();
    const isValuedFormat = curBoardFmtLower.includes('valued') || curBoardFmtLower.includes('value');
    const isBonusLetterFormat = curBoardFmtLower.includes('bonus letter') || curBoardFmtLower.trim() === 'bonus';
    const isEitherOrFormat = curBoardFmtLower.includes('either');

    const activeBonusCell = curGameState ? (inIntermission ? (curGameState.previous_bonus_cell || curGameState.bonus_cell) : curGameState.bonus_cell) : null;
    const activePaths = curGameState ? (inIntermission ? (curGameState.previous_all_words_paths || curGameState.all_words_paths || {}) : (curGameState.all_words_paths || {})) : {};
    let bonusCellCoord = null;
    if (isBonusLetterFormat && activeBonusCell) {
        if (typeof activeBonusCell === 'object' && activeBonusCell !== null) {
            const br = activeBonusCell.r !== undefined ? activeBonusCell.r : (Array.isArray(activeBonusCell) ? activeBonusCell[activeBonusCell.length === 3 ? 1 : 0] : -1);
            const bc = activeBonusCell.c !== undefined ? activeBonusCell.c : (Array.isArray(activeBonusCell) ? activeBonusCell[activeBonusCell.length === 3 ? 2 : 1] : -1);
            if (br >= 0 && bc >= 0) bonusCellCoord = { r: br, c: bc };
        }
    }

    const letterValuesLookup = window.LETTER_VALUES || (typeof LETTER_VALUES !== 'undefined' ? LETTER_VALUES : {
        'A': 2, 'B': 4, 'C': 4, 'D': 3, 'E': 1, 'F': 5, 'G': 3, 'H': 5, 'I': 2, 'J': 10,
        'K': 6, 'L': 3, 'M': 4, 'N': 2, 'O': 2, 'P': 4, 'Q': 10, 'R': 2, 'S': 2, 'T': 2,
        'U': 4, 'V': 5, 'W': 5, 'X': 8, 'Y': 5, 'Z': 8
    });

    // Authoritatively pre-calculate scoring breakdowns for each word BEFORE sorting
    for (let i = 0; i < filteredWords.length; i++) {
        const entry = filteredWords[i];
        const word = entry.word;
        const wordUpper = entry.wordUpper;
        const isBonus = entry.isBonus;
        let pointsData = allWordScores[word] || allWordScores[wordUpper] || null;

        const finderDetails = finderScoreDetailsMap.get(wordUpper);
        if (finderDetails && (!pointsData || typeof pointsData !== 'object' || (!pointsData.bonus_letter_points && !pointsData.bonus_word_points && !pointsData.either_or_points))) {
            pointsData = finderDetails;
        }

        // Determine bonus word points (+Length) - STRICTLY only for the true bonus word
        let bonusWordPts = 0;
        if (isBonus) {
            if (typeof pointsData === 'object' && pointsData !== null && pointsData.bonus_word_points !== undefined) {
                bonusWordPts = Number(pointsData.bonus_word_points) || word.length;
            } else {
                bonusWordPts = word.length;
            }
            if (bonusWordPts === 0) {
                bonusWordPts = word.length;
            }
        }

        // Determine bonus letter points (+1) - STRICTLY only when format is Bonus Letter
        let bonusLetterPts = 0;
        if (isBonusLetterFormat) {
            if (typeof pointsData === 'object' && pointsData !== null && pointsData.bonus_letter_points !== undefined) {
                bonusLetterPts = Number(pointsData.bonus_letter_points) || 0;
            }
            if (bonusLetterPts === 0 && bonusCellCoord) {
                const wPath = activePaths[word] || activePaths[wordUpper];
                if (Array.isArray(wPath)) {
                    const hitsBonus = wPath.some(node => {
                        if (!node) return false;
                        const nr = node.r !== undefined ? node.r : (Array.isArray(node) ? node[node.length === 3 ? 1 : 0] : -1);
                        const nc = node.c !== undefined ? node.c : (Array.isArray(node) ? node[node.length === 3 ? 2 : 1] : -1);
                        return nr === bonusCellCoord.r && nc === bonusCellCoord.c;
                    });
                    if (hitsBonus) {
                        bonusLetterPts = 1;
                    }
                }
            }
        }

        // Determine either/or points (+1) - STRICTLY only when format is Either/Or
        let eoPts = 0;
        if (isEitherOrFormat) {
            if (typeof pointsData === 'object' && pointsData !== null && pointsData.either_or_points !== undefined) {
                eoPts = Number(pointsData.either_or_points) || 0;
            }
        }

        // Determine base points
        let basePts = 0;
        if (typeof pointsData === 'object' && pointsData !== null && pointsData.base !== undefined) {
            basePts = Number(pointsData.base) || 0;
        } else if (typeof pointsData === 'number') {
            basePts = Math.max(0, pointsData - bonusWordPts - bonusLetterPts - eoPts);
        } else if (isValuedFormat) {
            let vScore = 0;
            let vi = 0;
            while (vi < wordUpper.length) {
                if (wordUpper[vi] === 'Q' && vi + 1 < wordUpper.length && wordUpper[vi + 1] === 'U') {
                    vScore += (letterValuesLookup['Q'] || 10);
                    vi += 2;
                } else {
                    vScore += (letterValuesLookup[wordUpper[vi]] || 1);
                    vi += 1;
                }
            }
            basePts = vScore;
        } else {
            const l = word.length;
            if (l <= 4) basePts = 1;
            else if (l === 5) basePts = 2;
            else if (l === 6) basePts = 3;
            else if (l === 7) basePts = 5;
            else if (l === 8) basePts = 9;
            else if (l === 9) basePts = 13;
            else if (l === 10) basePts = 17;
            else if (l === 11) basePts = 21;
            else if (l === 12) basePts = 25;
            else if (l === 13) basePts = 29;
            else if (l === 14) basePts = 33;
            else basePts = 37;
        }

        // Derive total points and ensure exact breakdown consistency
        let totalPts = basePts + bonusWordPts + bonusLetterPts + eoPts;
        if (typeof pointsData === 'object' && pointsData !== null && typeof pointsData.total === 'number') {
            let serverTotal = pointsData.total;
            if (!isBonus && pointsData.bonus_word_points) {
                serverTotal = Math.max(0, serverTotal - Number(pointsData.bonus_word_points));
            }
            totalPts = Math.max(totalPts, serverTotal);
            basePts = Math.max(0, totalPts - bonusWordPts - bonusLetterPts - eoPts);
        } else if (typeof pointsData === 'number') {
            totalPts = Math.max(totalPts, pointsData);
            basePts = Math.max(0, totalPts - bonusWordPts - bonusLetterPts - eoPts);
        }

        totalPts = Number(totalPts) || 0;
        basePts = Number(basePts) || 0;

        let pointsText = String(totalPts);
        if (bonusWordPts > 0 || bonusLetterPts > 0 || eoPts > 0) {
            let parts = [basePts];
            if (bonusWordPts > 0) parts.push(bonusWordPts);
            if (bonusLetterPts > 0) parts.push(bonusLetterPts);
            if (eoPts > 0) parts.push(eoPts);

            if (parts.length > 1) {
                pointsText = `${parts.join(' + ')} = ${totalPts}`;
            }
        }

        let bonusIndicator = '';
        if (bonusLetterPts > 0) {
            bonusIndicator = `<span class="list-bonus-tag bl-tag" title="Used Bonus Letter">BL</span>`;
        } else if (isBonus) {
            bonusIndicator = `<span class="list-bonus-tag bonus-word-tag">★</span>`;
        } else if (eoPts > 0) {
            bonusIndicator = `<span class="list-bonus-tag eo-tag">EO</span>`;
        }

        entry.basePts = basePts;
        entry.bonusWordPts = bonusWordPts;
        entry.bonusLetterPts = bonusLetterPts;
        entry.eoPts = eoPts;
        entry.totalPts = totalPts;
        entry.pointsText = pointsText;
        entry.bonusIndicator = bonusIndicator;
    }

    if (!window._intermissionRandomOrderMap) {
        window._intermissionRandomOrderMap = new Map();
    }

    const currentOrder = window.selectedAllWordsOrder || 'alphabetical';

    if (currentOrder === 'random') {
        for (let i = 0; i < filteredWords.length; i++) {
            const wU = filteredWords[i].wordUpper;
            if (!window._intermissionRandomOrderMap.has(wU)) {
                window._intermissionRandomOrderMap.set(wU, Math.random());
            }
        }

        filteredWords.sort((a, b) => {
            // Secret bonus word priority (if present)
            if (a.isBonus && !b.isBonus) return -1;
            if (!a.isBonus && b.isBonus) return 1;

            const rA = window._intermissionRandomOrderMap.get(a.wordUpper) || 0;
            const rB = window._intermissionRandomOrderMap.get(b.wordUpper) || 0;
            return rA - rB;
        });
    } else if (currentOrder === 'point_value') {
        // Point Value sort (Highest total points first, then longer words, then alphabetical)
        filteredWords.sort((a, b) => {
            const ptsA = Number(a.totalPts) || 0;
            const ptsB = Number(b.totalPts) || 0;
            if (ptsB !== ptsA) {
                return ptsB - ptsA;
            }

            const lenA = Number(a.len) || 0;
            const lenB = Number(b.len) || 0;
            if (lenB !== lenA) {
                return lenB - lenA;
            }

            if (a.wordUpper < b.wordUpper) return -1;
            if (a.wordUpper > b.wordUpper) return 1;
            return 0;
        });
    } else {
        // Alphabetical sort (Higher word lengths first, alphabetically within each length)
        filteredWords.sort((a, b) => {
            // Secret bonus word priority (if present)
            if (a.isBonus && !b.isBonus) return -1;
            if (!a.isBonus && b.isBonus) return 1;

            const lenA = Number(a.len) || 0;
            const lenB = Number(b.len) || 0;
            if (lenB !== lenA) {
                return lenB - lenA;
            }

            if (a.wordUpper < b.wordUpper) return -1;
            if (a.wordUpper > b.wordUpper) return 1;
            return 0;
        });
    }

    console.log('[renderWordsList] Rendering words:', filteredWords.length);

    // PERFORMANCE: Use event delegation instead of 2000 individual listeners
    if (listEl && !listEl.hasScoringListener) {
        listEl.addEventListener('click', (e) => {
            const item = e.target.closest('.word-item');
            if (!item || !item.dataset.word) return;
            if (typeof window.toggleWordSelection === 'function') {
                window.toggleWordSelection(item.dataset.word, item);
            }
        });
        listEl.hasScoringListener = true;
    }

    // Filter clear button handling
    const existingFilterBtn = document.getElementById('intermission-filter-btn-container');
    if (existingFilterBtn) {
        existingFilterBtn.remove();
    }

    if (window.intermissionTileFilter) {
        const filterBtnContainer = document.createElement('div');
        filterBtnContainer.id = 'intermission-filter-btn-container';
        filterBtnContainer.style.margin = '5px 0';
        filterBtnContainer.style.width = '100%';
        
        filterBtnContainer.innerHTML = `
            <button id="clear-intermission-filter-btn" style="width: 100%; padding: 8px 10px; font-size: 0.75rem; font-weight: 600; border-radius: 6px; background: rgba(46, 204, 113, 0.15); color: #2ecc71; border: 1px solid rgba(46, 204, 113, 0.3); cursor: pointer; display: flex; justify-content: center; align-items: center; gap: 6px; transition: all 0.2s ease;">
                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                    <line x1="18" y1="6" x2="6" y2="18"></line>
                    <line x1="6" y1="6" x2="18" y2="18"></line>
                </svg>
                Show Full List Again (Filtered by Tile "${window.intermissionTileFilter.letter}")
            </button>
        `;
        
        listEl.parentNode.insertBefore(filterBtnContainer, listEl);
        
        const clearBtn = document.getElementById('clear-intermission-filter-btn');
        clearBtn.addEventListener('click', () => {
            window.intermissionTileFilter = null;
            document.querySelectorAll('.board-cell.intermission-highlight').forEach(el => {
                el.classList.remove('intermission-highlight');
            });
            displayAllWords(...window.lastDisplayAllWordsArgs);
        });
    }

    listEl.innerHTML = filteredWords.map(entry => {
        const word = entry.word;
        const wordUpper = entry.wordUpper;
        const isBonus = entry.isBonus;
        const isCSWOnly = cswOnlySet.has(wordUpper);
        const isAddedWord = addedSet.has(wordUpper) || (window.globalAddedWordsSet && window.globalAddedWordsSet.has(wordUpper));
        const isTargetFound = targetWordsSet.has(wordUpper);
        const isFoundByAny = allFoundSet.has(wordUpper) || isTargetFound;

        const totalPts = entry.totalPts;
        const pointsText = entry.pointsText;
        const bonusIndicator = entry.bonusIndicator;
        const bonusLetterPts = entry.bonusLetterPts;
        const bonusWordPts = entry.bonusWordPts;
        const eoPts = entry.eoPts;

        let className = 'word-item';

        // Highlighting for finder feature
        if (highlightedFoundWord === wordUpper) {
            className += ' finder-active';
        }

        // Priority classes
        // Color priority for FOUND BY PLAYER:
        //   Blue (player-word) ALWAYS takes absolute priority.
        //   Never add a dictionary-tier class when isTargetFound — blue must not be overridden by gold (csw-only).
        // Color priority for other words:
        //   1. NWL words → dark red (nwl-word)
        //   2. CSW-only words (in CSW, not in NWL) → gold (csw-only)
        //   3. AW-only words (not in NWL or CSW) → purple (added-word)
        if (isBonus) {
            className += ' bonus-word';
        } else if (isTargetFound) {
            // FIX: Player's own found words are ALWAYS blue. Never add dictionary-tier colors.
            // csw-only (gold) must NOT override player-word (blue) for words found by the player.
            className += ' player-word';
        } else {
            // For words found by others or unfound: apply found-status + dictionary-tier color
            if (isFoundByAny) {
                className += ' found-by-other';
            } else {
                className += ' unfound';
            }

            let baseDict = 'NWL'; // The base standard dictionary for this round
            let useAW = false;
            const s = window.lastGameState;
            if (s) {
                const dictStr = String(s.previous_dictionary || s.current_dictionary || 'NWL').toUpperCase();
                useAW = (
                    s.previous_use_added_words === true ||
                    s.use_added_words === true ||
                    dictStr.includes('+ AW') ||
                    dictStr.includes('+AW') ||
                    dictStr.includes('ADDED') ||
                    (addedSet && addedSet.size > 0)
                );
                baseDict = dictStr.replace(/\s*\+\s*AW/i, '').replace(/\s*\+AW/i, '').trim();
            }

            const isCSWMode = (
                baseDict === 'CSW' ||
                baseDict.includes('CSW') ||
                baseDict.includes('COLLINS') ||
                (cswOnlySet && cswOnlySet.size > 0)
            );

            if (useAW || (addedSet && addedSet.size > 0)) {
                // NWL+AW or CSW+AW — three tiers
                if (isAddedWord) {
                    className += ' added-word'; // Purple: AW-only (not in NWL or CSW)
                } else if (isCSWOnly) {
                    className += ' csw-only';   // Gold: in CSW but not NWL
                } else {
                    className += ' nwl-word';   // Sleek dark slate: in NWL
                }
            } else if (isCSWMode || isCSWOnly) {
                // Pure CSW round or any CSW-only words present — two tiers
                if (isCSWOnly) {
                    className += ' csw-only';   // Gold: in CSW but not NWL
                } else {
                    className += ' nwl-word';   // Sleek dark slate: in NWL (also in CSW)
                }
            } else {
                // Pure NWL or other fallback
                if (isCSWOnly) {
                    className += ' csw-only';   // Gold: CSW-only word
                } else {
                    className += ' nwl-word';   // Sleek dark slate for standard NWL words
                }
            }
        }

        const indicatorClass = isFoundByAny ? 'found-indicator present' : 'found-indicator empty';
        const indicatorIcon = isFoundByAny ? '✓' : '';
        const indicator = `<span class="${indicatorClass}">${indicatorIcon}</span>`;

        return `<div class="${className}" data-word="${word}">
            <div class="word-left">
                ${indicator}
                ${bonusIndicator}
                <span class="word-text">${wordUpper}</span>
            </div>
            <span class="points-math word-item-pts">${pointsText}</span>
        </div>`;
    }).join('');

    if (listEl && listEl.innerHTML !== allWordsHtml) {
        listEl.innerHTML = allWordsHtml;
        if (prevScrollTop > 0) {
            listEl.scrollTop = prevScrollTop;
        }
    }

    // Synchronize render cache key to prevent redundant heartbeat re-renders
    updateIntermissionRenderKey();
}

// ... existing functions (updateParameters, renderBoard, etc) ...
// Copying existing helper functions to ensure file completion

function updateParameters(state) {
    if (!state) return;
    try {
        // Clear stale local flags if we are receiving a legitimate room state
        if (state.room_id && !state.room_id.includes('tournament')) {
            isTournamentPlay = false;
        }
        
        // Display mappings
    const typeMap = {
        'accumulative': 'Accumulative',
        'fcfs': 'First Come First Serve',
        'split': 'Split Points',
        '3d': 'Cube',
        'private': 'With Friends',
        'tournament': 'Tournament',
        'solo_accumulative': 'Solo',
        'subanagrams': 'Subanagrams'
    };

    const timerVal = document.getElementById('timer-value');
    // Timer display is handled by syncTimerWithServer and updateLocalTimer for smoothness

    // Update Title
    const titleEl = document.getElementById('game-title');
    if (titleEl) {
        titleEl.textContent = typeMap[state.game_type] || 'Morpheme';
    }



    // Update Header Title (legacy, if still present)
    const headerTitle = document.querySelector('.play-header h2');
    if (headerTitle) {
        headerTitle.textContent = typeMap[state.game_type] || 'Game';
    }

    const sp = state.spinner_params || {};
    // --- STICKY PARAMETERS LOGIC ---
    // User Request: Only change labels at the same time as the gold-to-black reveal.
    // We maintain a local cache of what's currently shown.
    if (!window._displayedParams) {
        window._displayedParams = { dims: '', time: '', bonus: '', diff: '', uniq: '' };
        window._lastRevealedRoundCount = -1;
    }

    const currentRound = state.current_round || 0;
    const isIntermission = state.intermission === true || state.state === 'intermission';
    const isRevealed = isIntermission && (state.spinner_params_revealed === true || (state.time_remaining !== undefined && state.time_remaining <= 45) || (state._clientTimeRemaining !== undefined && Math.ceil(state._clientTimeRemaining) <= 45));
    const wasRevealed = !!(window._lastRevealedState);
    const now = Date.now();

    // Determine current fact-checked labels
    // INTERMISSION REVEAL: During intermission, we only use spinner_params (sp) once revealed at 0:45.
    // Otherwise before 0:45, we display the completed round's parameters.
    const useSp = (isRevealed || !isIntermission) && sp && Object.keys(sp).length > 0;

    const isSubanagrams = state.game_type === 'subanagrams';
    const factBoardDims = useSp ? (sp.board_dimensions || state.board_dimensions || '4x4') : (state.board_dimensions || '4x4');
    const factTimeLimit = useSp ? (sp.time_limit || state.time_limit || 60) : (state.time_limit || 60);

    const defaultFmt = isSubanagrams ? 'Totally Random' : 'Normal';
    let factFmt = useSp ? (sp.board_format || state.current_board_format || defaultFmt) : (state.current_board_format || defaultFmt);
    if (isSubanagrams && (!factFmt || factFmt === 'Normal')) {
        factFmt = 'Totally Random';
    }
    const factDiff = useSp ? (sp.difficulty || state.current_difficulty || 'Medium') : (state.current_difficulty || 'Medium');
    const factBonus = (!isIntermission && state.bonus_word) ? state.bonus_word.length : (useSp ? (sp.bonus_word_length || (state.bonus_word ? state.bonus_word.length : state.current_bonus_word_length) || 0) : ((state.bonus_word ? state.bonus_word.length : state.current_bonus_word_length) || 0));
    let factMinLen = (!isIntermission && state.current_min_length) ? state.current_min_length : (useSp ? (sp.min_word_length || state.current_min_length || 3) : (state.current_min_length || 3));
    if (!isIntermission && state.all_words && !isSubanagrams) {
        const wordsArr = Array.isArray(state.all_words) ? state.all_words : Object.keys(state.all_words);
        if (wordsArr.length > 0) {
            let actualShortest = 999;
            for (let idx = 0; idx < wordsArr.length; idx++) {
                const w = wordsArr[idx];
                if (w && w.length < actualShortest) actualShortest = w.length;
            }
            if (actualShortest < 999 && actualShortest > factMinLen) {
                factMinLen = actualShortest;
            }
        }
    }
    const rawDict = (!isIntermission && state.current_dictionary)
        ? state.current_dictionary
        : (useSp ? (sp.dictionary || state.current_dictionary || 'NWL') : (state.current_dictionary || 'NWL'));
    const useAW = (!isIntermission && state.use_added_words !== undefined)
        ? (state.use_added_words === true || /\+\s*AW/i.test(state.current_dictionary || ''))
        : (useSp 
            ? (sp.use_added_words === true || /\+\s*AW/i.test(sp.dictionary || ''))
            : (state.use_added_words === true || /\+\s*AW/i.test(state.current_dictionary || '')));
    const cleanBaseDict = rawDict.replace(/\s*\+\s*AW/i, '').replace(/\s*\+AW/i, '').replace(/ADDED_WORDS/i, '').trim() || 'NWL';
    const factDict = useAW ? `${cleanBaseDict} + AW` : cleanBaseDict;
    let rawWordRange = (!isIntermission && state.current_word_count_range) 
        ? state.current_word_count_range 
        : (useSp ? (sp.word_count_range || state.current_word_count_range || 'Random') : (state.current_word_count_range || 'Random'));
    if (Array.isArray(rawWordRange)) {
        rawWordRange = rawWordRange.join('-');
    } else {
        rawWordRange = String(rawWordRange).replace(',', '-');
    }

    if (useAW && !isSubanagrams) {
        if (!rawWordRange || rawWordRange === 'Random' || rawWordRange === 'random') {
            rawWordRange = '300-400';
        }
    }

    // Truthful Range Guard: If this is an active round and we have an authoritative word count,
    // verify that rawWordRange actually encompasses the board's real word count.
    // If there is a contradiction (e.g., board has 150 words but rawWordRange is '300-400'),
    // align rawWordRange to the true bucket so players never see contradictory headers.
    if (!isIntermission) {
        const boardWordCount = (state.all_words && Array.isArray(state.all_words) && state.all_words.length > 0)
            ? state.all_words.length
            : ((typeof state.total_words_count === 'number' && state.total_words_count > 0) ? state.total_words_count : 0);
        if (boardWordCount > 0) {
            let isContradictory = false;
            if (rawWordRange.includes('-')) {
                const parts = rawWordRange.split('-');
                const minR = parseInt(parts[0], 10);
                const maxR = parseInt(parts[1], 10);
                if (!isNaN(minR) && !isNaN(maxR) && (boardWordCount < minR || boardWordCount > maxR)) {
                    isContradictory = true;
                }
            } else if (rawWordRange.includes('+')) {
                const minR = parseInt(rawWordRange.replace('+', ''), 10);
                if (!isNaN(minR) && boardWordCount < minR) {
                    isContradictory = true;
                }
            }
            if (isContradictory) {
                if (useAW && !isSubanagrams) {
                    if (boardWordCount >= 500) rawWordRange = '500+';
                    else if (boardWordCount >= 400) rawWordRange = '400-500';
                    else rawWordRange = '300-400';
                } else {
                    if (boardWordCount >= 500) rawWordRange = '500+';
                    else if (boardWordCount >= 300) rawWordRange = '300-400';
                    else if (boardWordCount >= 200) rawWordRange = '200-300';
                    else if (boardWordCount >= 100) rawWordRange = '100-200';
                    else rawWordRange = '50-100';
                }
            }
        }
    }
    const factWordRange = rawWordRange;
    
    let factUniq = 0;
    if (useSp && sp.uniqueness !== undefined && sp.uniqueness !== null && sp.uniqueness > 0) {
        factUniq = sp.uniqueness;
    } else if (state.current_uniqueness !== undefined && state.current_uniqueness !== null) {
        factUniq = state.current_uniqueness;
    }
    let factSeqLen = 7;
    if (isSubanagrams) {
        if (useSp && sp && sp.sequence_length && sp.sequence_length >= 6) {
            factSeqLen = sp.sequence_length;
        } else {
            let actualLetters = null;
            const b = (!isIntermission && state.board) ? state.board : (state.previous_board || state.board);
            if (b && Array.isArray(b) && b.length > 0) {
                if (b.length === 1 && Array.isArray(b[0])) {
                    actualLetters = b[0];
                } else if (typeof b[0] === 'string' && b.length > 1) {
                    actualLetters = b;
                } else if (Array.isArray(b[0]) && b.length > 1 && b[0].length === 1) {
                    actualLetters = b.map(r => Array.isArray(r) ? r[0] : r);
                } else if (Array.isArray(b[0])) {
                    actualLetters = b.flat();
                }
            }
            if (actualLetters && actualLetters.length > 1) {
                factSeqLen = actualLetters.length;
            } else if (state.sequence_length && state.sequence_length > 1) {
                factSeqLen = state.sequence_length;
            } else if (sp && sp.sequence_length && sp.sequence_length > 1) {
                factSeqLen = sp.sequence_length;
            } else if (state.board && state.board[0] && Array.isArray(state.board[0]) && state.board[0].length > 1) {
                factSeqLen = state.board[0].length;
            } else if (state.board && Array.isArray(state.board) && state.board.length > 1) {
                factSeqLen = state.board.length;
            }
        }
    } else {
        if (!isIntermission && state.board && state.board[0] && Array.isArray(state.board[0]) && state.board[0].length > 0) {
            factSeqLen = state.board[0].length;
        } else if (isIntermission && !isRevealed && state.previous_board && state.previous_board[0] && Array.isArray(state.previous_board[0])) {
            factSeqLen = state.previous_board[0].length;
        } else if (useSp && sp && sp.sequence_length) {
            factSeqLen = sp.sequence_length;
        } else if (state.sequence_length) {
            factSeqLen = state.sequence_length;
        } else if (state.board && state.board[0]) {
            factSeqLen = state.board[0].length;
        } else if (sp && sp.sequence_length) {
            factSeqLen = sp.sequence_length;
        }
    }

    // UPDATE POLICY:
    // 1. If Active Round: Update immediately to match facts.
    // 2. If Intermission & NOT Revealed: Stay sticky to previous round facts.
    // 3. If Intermission & JUST Revealed / 0:45 reached: Update NOW and trigger gold animation.
    
    let shouldUpdateLabels = false;
    let triggerAnimation = false;

    if (!isIntermission) {
        shouldUpdateLabels = true;
        window._lastRevealedRoundCount = currentRound; 
        window._animTriggeredForRound = -1;
    } else {
        if (isRevealed && (window._animTriggeredForRound !== currentRound)) {
            shouldUpdateLabels = true;
            triggerAnimation = true;
            window._animTriggeredForRound = currentRound;
            console.log("[play.js] REVEAL ANIMATION + LABEL UPDATE at 0:45 for round:", currentRound);
        } else if (isRevealed) {
            shouldUpdateLabels = true;
        } else {
            shouldUpdateLabels = false;
        }
    }

    if (shouldUpdateLabels) {
        const newUniq = factUniq;
        const newDiff = factDiff;
        const stringified = JSON.stringify([factBoardDims, factTimeLimit, factMinLen, factDict, factWordRange, factFmt, newDiff, newUniq, factBonus, isSubanagrams ? factSeqLen : '']);
        
        if (triggerAnimation || window._lastParamString !== stringified) {
            window._lastParamString = stringified;
            
            if (isSubanagrams) {
                window._displayedParams.dims = '';
                window._displayedParams.time = '2m';
            } else {
                window._displayedParams.dims = factBoardDims;
                const tl = parseInt(factTimeLimit, 10);
                if (tl === 86400 || tl >= 7200) {
                    window._displayedParams.time = '24h';
                } else if (tl === 600) {
                    window._displayedParams.time = '10m';
                } else if (tl === 180) {
                    window._displayedParams.time = '3m';
                } else if (tl === 120) {
                    window._displayedParams.time = '2m';
                } else {
                    window._displayedParams.time = (tl || factTimeLimit) + 's';
                }
            }
            window._displayedParams.min = factMinLen + 'L';
            window._displayedParams.dict = factDict;
            window._displayedParams.range = factWordRange;
            window._displayedParams.fmt = factFmt;
            let bonusVal = parseInt(factBonus);
            if (isNaN(bonusVal) || bonusVal <= 0) {
                if (state.bonus_word && typeof state.bonus_word === 'string' && state.bonus_word.length >= 3 && String(state.bonus_word).toUpperCase() !== 'NONE') {
                    bonusVal = state.bonus_word.length;
                } else if (!isSubanagrams) {
                    const dStr = String(factBoardDims || '');
                    bonusVal = dStr.includes('6x8') ? 9 : (dStr.includes('5x7') ? 8 : (dStr.includes('4x6') ? 7 : 8));
                } else {
                    bonusVal = 0;
                }
            }
            window._displayedParams.bonus = (bonusVal > 0) ? (bonusVal + 'L') : '-';
            
            let diffLabel = factDiff;
            if (isSubanagrams) {
                window._displayedParams.diff = String(factSeqLen);
            } else {
                if (newUniq > 0) {
                    const uVal = newUniq > 1 ? newUniq / 100.0 : newUniq;
                    const dStr = String(factBoardDims || '').toLowerCase();
                    let easyMax = 0.15;
                    let medMax = 0.29;
                    if (dStr.includes('4x6')) { easyMax = 0.25; medMax = 0.39; }
                    else if (dStr.includes('5x7')) { easyMax = 0.29; medMax = 0.44; }
                    else if (dStr.includes('6x8') || dStr.includes('cube') || dStr.includes('3x3x3')) { easyMax = 0.34; medMax = 0.49; }
                    else { easyMax = 0.15; medMax = 0.29; }

                    if (uVal <= easyMax) diffLabel = 'Easy';
                    else if (uVal <= medMax) diffLabel = 'Medium';
                    else diffLabel = 'Hard';
                } else {
                    if (diffLabel === 'Varying...') diffLabel = 'Random';
                    else if (diffLabel === 'Normal') diffLabel = 'Medium';
                    else if (diffLabel === 'Expert' || diffLabel === 'Difficult') diffLabel = 'Hard';
                    else if (diffLabel === 'Beginner') diffLabel = 'Easy';
                }
                
                const uniquePct = (newUniq > 0 && !diffLabel.includes('(')) ? ` (${Math.round(newUniq * 100)}%)` : "";
                window._displayedParams.diff = diffLabel + uniquePct;
            }
            
            if (!isSubanagrams && typeof updateColorBarHighlight === 'function') {
                updateColorBarHighlight(diffLabel, newUniq);
            }

            // Apply to DOM
            const headerMetaBoard = document.getElementById('header-meta-board');
            if (headerMetaBoard) {
                headerMetaBoard.style.display = isSubanagrams ? 'none' : '';
            }
            if (document.getElementById('param-board')) document.getElementById('param-board').textContent = window._displayedParams.dims;
            if (document.getElementById('param-time')) {
                if (isSubanagrams) {
                    document.getElementById('param-time').innerHTML = `<span>Practice</span> <span class="header-meta-sep">|</span> <span>${window._displayedParams.time}</span>`;
                } else {
                    document.getElementById('param-time').textContent = window._displayedParams.time;
                }
            }
            
            // Populate the new label above Spinner Set
            if (document.getElementById('label-game-type')) document.getElementById('label-game-type').textContent = document.getElementById('game-title').textContent;
            const labelBoardMeta = document.getElementById('label-board-meta');
            if (labelBoardMeta) {
                labelBoardMeta.style.display = isSubanagrams ? 'none' : '';
            }
            if (document.getElementById('label-board')) document.getElementById('label-board').textContent = window._displayedParams.dims;
            if (document.getElementById('label-time')) document.getElementById('label-time').textContent = window._displayedParams.time;

            const diffLabelEl = document.getElementById('param-diff-label');
            if (diffLabelEl) {
                diffLabelEl.textContent = isSubanagrams ? 'Letters:' : 'Diff:';
            }

            const diffEl = document.getElementById('param-diff');
            if (diffEl) {
                diffEl.textContent = window._displayedParams.diff;
                if (isSubanagrams) {
                    diffEl.style.removeProperty('color');
                    diffEl.style.removeProperty('--diff-color');
                } else {
                    // Dynamically apply color based on difficulty (Easy -> emerald, Medium -> blue, Hard -> red)
                    const lowerDiff = diffLabel.toLowerCase();
                    let targetColor = '';
                    if (lowerDiff.includes('easy') || lowerDiff.includes('beginner')) {
                        targetColor = '#2ecc71'; // Dark green / emerald
                    } else if (lowerDiff.includes('medium') || lowerDiff.includes('normal')) {
                        targetColor = '#60a5fa'; // Blue (same as FAQ)
                    } else if (lowerDiff.includes('hard') || lowerDiff.includes('expert') || lowerDiff.includes('difficult')) {
                        targetColor = '#ff4d4d'; // Red
                    }
                    diffEl.style.removeProperty('color');
                    diffEl.style.setProperty('--diff-color', targetColor);
                }
            }
            if (document.getElementById('param-min')) document.getElementById('param-min').textContent = window._displayedParams.min;
            if (document.getElementById('param-dict')) document.getElementById('param-dict').textContent = window._displayedParams.dict;
            if (document.getElementById('param-range')) document.getElementById('param-range').textContent = window._displayedParams.range;
            if (document.getElementById('param-bonus')) document.getElementById('param-bonus').textContent = window._displayedParams.bonus;
        }
    }

    if (triggerAnimation) {
        const paramContainer = document.querySelector('.game-params');
        if (paramContainer) {
            paramContainer.classList.remove('reveal-new');
            void paramContainer.offsetWidth; // Force reflow
            paramContainer.classList.add('reveal-new');
            setTimeout(() => paramContainer.classList.remove('reveal-new'), 4600);
        }
    }
    
    window._lastRevealedState = isRevealed;

    const format = document.getElementById('param-format');
    if (format && (shouldUpdateLabels || !format.textContent)) {
        format.textContent = window._displayedParams.fmt;
    }
    const pBonus = document.getElementById('param-bonus');
    if (pBonus && (shouldUpdateLabels || !pBonus.textContent)) {
        pBonus.textContent = window._displayedParams.bonus;
    }

    // Dynamic Spinner Set font autoscaler
    if (typeof window.adjustSpinnerSetFontSize === 'function') {
        window.adjustSpinnerSetFontSize();
    }

    } catch (err) {
        console.error('[play.js] Error in updateParameters:', err);
    }
}

window.adjustSpinnerSetFontSize = function() {
    const gameParams = document.querySelector('.game-params');
    if (!gameParams) return;

    if (window.innerWidth > 992) {
        gameParams.style.fontSize = ''; // Reset to default on desktop
        return;
    }

    // Clean up text content for accurate character length comparison
    const txt = gameParams.textContent || "";
    const cleanTxt = txt.replace(/\s+/g, ' ').trim();

    // If the text length is long (80 characters or more), shrink font size
    if (cleanTxt.length >= 80) {
        gameParams.style.fontSize = '0.68rem'; // Slightly smaller font size
    } else {
        gameParams.style.fontSize = '0.74rem'; // Keep default mobile size
    }
};

window.addEventListener('resize', () => {
    if (typeof window.adjustSpinnerSetFontSize === 'function') {
        window.adjustSpinnerSetFontSize();
    }
});

// Orientation change: force board re-transposition when device is rotated.
// Clears the battery-optimization cache so the next heartbeat triggers a full re-render
// with the correct portrait/landscape transposition applied.
(function () {
    let _lastOrientIsPortrait = window.innerHeight > window.innerWidth;
    function _onOrientationChange() {
        const nowPortrait = window.innerHeight > window.innerWidth;
        if (nowPortrait !== _lastOrientIsPortrait) {
            _lastOrientIsPortrait = nowPortrait;
            // Bust the render cache so the next state update re-transposes and re-renders.
            window.lastRenderedStateJSON = null;
            // If we have a current state, immediately re-process it with the new orientation.
            if (window.lastGameState) {
                // Use the raw (pre-transpose) state so we can re-transpose from scratch
                // for the new orientation. Cloning lastGameState (post-transpose) would
                // leave wide boards transposed when rotating to landscape.
                const sourceState = window.lastRawGameState || window.lastGameState;
                const freshState = JSON.parse(JSON.stringify(sourceState));
                // Strip transposition cache so safelyTransposeState re-evaluates.
                delete freshState._isAlreadyTransposed;
                delete freshState._isBoardTransposedValue;
                lastRenderedBoardJSON = null; // Force board re-render even if letters unchanged
                if (typeof updateGameState === 'function') updateGameState(freshState);
            }
        }
    }
    window.addEventListener('orientationchange', () => setTimeout(_onOrientationChange, 200));
    window.addEventListener('resize', _onOrientationChange);
})();

function updateTimer(seconds) {
    // Legacy local timer update (called by interval)
    // see updateLocalTimer
}

function syncTimerWithServer(state, tBefore = null, tAfter = null) {
    const clientTime = Date.now() / 1000;
    const serverTime = state.server_time;
    if (serverTime) {
        let currentOffset;
        let rtt = null;
        if (tBefore !== null && tAfter !== null) {
            rtt = tAfter - tBefore;
            currentOffset = serverTime - (tBefore + tAfter) / 2;
        } else {
            currentOffset = serverTime - clientTime;
        }

        // Reset our tracker if a large step-change (> 3 seconds) occurs, indicating a clock change
        if (stableServerTimeOffset === null || Math.abs(currentOffset - stableServerTimeOffset) > 3) {
            bestServerTimeRTT = Infinity;
        }

        // Update offset if we have a better (lower RTT) sample, or if it is uninitialized
        if (stableServerTimeOffset === null || (rtt !== null && rtt < bestServerTimeRTT)) {
            stableServerTimeOffset = currentOffset;
            if (rtt !== null) {
                bestServerTimeRTT = rtt;
            }
        }
    }

    if (stableServerTimeOffset === null || isNaN(stableServerTimeOffset)) {
        stableServerTimeOffset = (serverTime ? serverTime - clientTime : 0);
    }

    let endTime = 0;
    if (state.state === 'active') {
        endTime = state.round_end_time || (state.server_time + state.time_remaining);
    } else if (state.state === 'intermission') {
        endTime = state.intermission_end_time || (state.server_time + state.time_remaining);
    } else if (state.state === 'waiting') {
        endTime = state.server_time + (state.time_remaining || 0);
    }

    if (endTime) {
        localEndTime = endTime - stableServerTimeOffset;
    }

    // SPECIAL CASE: 24h Rooms align to authoritative server midnight boundary
    timerFormatIs24h = !!(state && ((state.time_limit >= 7200) || (state.room_id && (state.room_id.includes('24h') || state.room_id.includes('86400'))) || (state.game_type === '24h')));

    // Handle waiting state immediately
    if (state.state === 'waiting') {
        const timerLabel = document.querySelector('.timer-label');
        if (timerLabel && timerLabel.textContent !== "Next Round:") {
            timerLabel.textContent = "Next Round:";
        }
        setTimerWaitingState(true);
        if (timerInterval) {
            clearInterval(timerInterval);
            timerInterval = null;
        }
        return;
    }

    // Synchronously update the timer display right now if active or intermission
    if (state.state === 'active' || state.state === 'intermission') {
        const nowSec = Date.now() / 1000;
        let rem = Math.max(0, localEndTime - nowSec);

        // RESILIENCE FIX: If authoritative server reports time_remaining > 0, trust the server!
        // Prevent local clock drift, mobile thaw skew, or offset jitter from zeroing the countdown.
        if (typeof state.time_remaining === 'number' && state.time_remaining > 0) {
            if (rem <= 0 || Math.abs(rem - state.time_remaining) > 2.0) {
                rem = state.time_remaining;
                localEndTime = nowSec + rem;
                stableServerTimeOffset = (serverTime || (endTime - rem)) - clientTime;
            }
        }

        if (state.state === 'active') {
            const limit = state.time_limit || 45;
            if (rem > limit) rem = limit;
        } else if (state.state === 'intermission') {
            const limit = (state.time_limit >= 7200) ? 5 : 60;
            if (rem > limit) rem = limit;
            // Check alerts on server sync to protect against timer interval throttling on mobile
            checkAndTriggerIntermissionAlerts(rem);
        }

        const secs = Math.ceil(rem);
        if (secs <= 0 || (typeof state.time_remaining === 'number' && state.time_remaining <= 0)) {
            if (window._waitGraceTimeout) {
                clearTimeout(window._waitGraceTimeout);
                window._waitGraceTimeout = null;
            }
            setTimerWaitingState(true);
            if (timerInterval) {
                clearInterval(timerInterval);
                timerInterval = null;
            }
            return;
        }

        let disp;
        if (timerFormatIs24h) {
            const h = Math.floor(secs / 3600);
            const m = Math.floor((secs % 3600) / 60);
            const s = secs % 60;
            disp = `${h}:${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
        } else {
            const m = Math.floor(secs / 60);
            const s = secs % 60;
            disp = `${m}:${s.toString().padStart(2, '0')}`;
        }
        window._lastTimerDisplay = disp;
        if (!cachedTimerValueEl || !cachedTimerValueEl.isConnected) cachedTimerValueEl = document.getElementById('timer-value');
        if (cachedTimerValueEl) {
            cachedTimerValueEl.textContent = disp;
            cachedTimerValueEl.style.fontVariantNumeric = 'tabular-nums';
            if (secs <= 10 && secs > 0) {
                cachedTimerValueEl.classList.add('low-time-warning');
                cachedTimerValueEl.style.setProperty('color', '#ef4444', 'important');
            } else {
                cachedTimerValueEl.classList.remove('low-time-warning');
                cachedTimerValueEl.style.removeProperty('color');
                cachedTimerValueEl.style.color = '';
            }
        }
        const timerLabel = document.querySelector('.timer-label');
        if (timerLabel) {
            const expectedLabel = (state.state === 'intermission') ? "Next Round:" : "Time:";
            if (timerLabel.textContent !== expectedLabel) {
                timerLabel.textContent = expectedLabel;
            }
        }
        setTimerWaitingState(false);
    }

    if (!timerInterval && localEndTime > (Date.now() / 1000) && !document.hidden) {
        timerInterval = setInterval(updateLocalTimer, 100); // 100ms for near-instant 0:00 detection
    } else if ((localEndTime <= (Date.now() / 1000) || document.hidden) && timerInterval) {
        clearInterval(timerInterval);
        timerInterval = null;
    }
}

// Helper to lazily create and maintain iOS switch & label elements for native Taptic Engine triggering
function getOrCreateIosHapticSwitch() {
    if (typeof document === 'undefined') return null;
    let sw = document.getElementById('ios-haptic-switch');
    let lbl = document.getElementById('ios-haptic-label');
    if (!sw && document.body) {
        try {
            const container = document.createElement('div');
            container.id = 'ios-haptic-container';
            container.style.cssText = 'position:fixed;top:-9999px;left:-9999px;opacity:0.001;pointer-events:none;width:1px;height:1px;z-index:-9999;';

            sw = document.createElement('input');
            sw.type = 'checkbox';
            sw.setAttribute('switch', '');
            sw.id = 'ios-haptic-switch';
            sw.tabIndex = -1;
            sw.setAttribute('aria-hidden', 'true');

            lbl = document.createElement('label');
            lbl.id = 'ios-haptic-label';
            lbl.htmlFor = 'ios-haptic-switch';
            lbl.textContent = 'haptic';

            container.appendChild(sw);
            container.appendChild(lbl);
            document.body.appendChild(container);
        } catch (_) {}
    }
    return { sw: document.getElementById('ios-haptic-switch'), lbl: document.getElementById('ios-haptic-label') };
}

// Trigger physical Taptic Engine vibration on iOS Safari (iOS 18+) via programmatic switch & label toggles
function triggerIosHapticFeedback(patternCount = 3) {
    try {
        const pair = getOrCreateIosHapticSwitch();
        if (pair && pair.lbl) {
            let count = 0;
            const step = () => {
                try {
                    pair.lbl.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
                    pair.lbl.click();
                    if (pair.sw) pair.sw.click();
                } catch (_) {}
                count++;
                if (count < patternCount) {
                    setTimeout(step, 120);
                }
            };
            step();
        }
    } catch (_) {}
}

function triggerIntermissionVibration() {
    console.log('[play.js] Executing 0:10 intermission vibration alert across all mobile channels...');
    let vibrated = false;

    // 1. Android & Standards Web Vibration API (Proven Dual Pulse: [400ms, 150ms pause, 400ms])
    if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
        try {
            vibrated = navigator.vibrate([400, 150, 400]);
            if (!vibrated) {
                vibrated = navigator.vibrate(500);
            }
        } catch (err) {
            console.warn('[play.js] navigator.vibrate error:', err);
        }
    }

    // 2. iOS Safari / WebKit Taptic Engine (ONLY for iOS devices - never execute on Android)
    const isIosDevice = typeof navigator !== 'undefined' && (
        /iPad|iPhone|iPod/.test(navigator.userAgent || '') ||
        (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1)
    );
    if (isIosDevice) {
        triggerIosHapticFeedback(3);
    }

    // 3. Mobile App Bridge (Flutter WebView / Native Wrappers)
    const bridge = (typeof MorphemeAudioBridge !== 'undefined' ? MorphemeAudioBridge : (typeof window !== 'undefined' && window.MorphemeAudioBridge ? window.MorphemeAudioBridge : null));
    if (bridge && typeof bridge.postMessage === 'function') {
        try {
            bridge.postMessage(JSON.stringify({
                action: 'vibrate',
                sound: 'vibrate',
                type: 'vibrate',
                duration: 500
            }));
            vibrated = true;
        } catch (e) {
            console.error("MorphemeAudioBridge vibration error:", e);
        }
    }

    // 4. WebKit messageHandlers (iOS WKWebView / Native Swift Wrapper)
    try {
        if (window.webkit && window.webkit.messageHandlers) {
            if (window.webkit.messageHandlers.MorphemeAudioBridge) {
                window.webkit.messageHandlers.MorphemeAudioBridge.postMessage(JSON.stringify({
                    action: 'vibrate',
                    sound: 'vibrate',
                    duration: 500
                }));
                vibrated = true;
            }
            if (window.webkit.messageHandlers.vibrate) {
                window.webkit.messageHandlers.vibrate.postMessage({ duration: 500, pattern: [400, 150, 400] });
                vibrated = true;
            }
        }
    } catch (e) {}

    // 5. Android WebView JavascriptInterface (Native Android wrappers)
    try {
        if (window.Android && typeof window.Android.vibrate === 'function') {
            window.Android.vibrate(500);
            vibrated = true;
        }
        if (window.AndroidBridge && typeof window.AndroidBridge.vibrate === 'function') {
            window.AndroidBridge.vibrate(500);
            vibrated = true;
        }
    } catch (e) {}

    // 6. React Native WebView
    try {
        if (window.ReactNativeWebView && typeof window.ReactNativeWebView.postMessage === 'function') {
            window.ReactNativeWebView.postMessage(JSON.stringify({ action: 'vibrate', sound: 'vibrate', duration: 500 }));
            vibrated = true;
        }
    } catch (e) {}

    // 6.5 Vibration Sound Alert (vibrate.wav)
    try {
        const vibAudio = window.vibrationAudio || new Audio('/static/audio/vibrate.wav?v=1794250000');
        vibAudio.currentTime = 0;
        vibAudio.play().catch(() => {});
    } catch (_) {}

    // 7. Visual Tactile Haptic Pulse across mobile viewport
    try {
        const timerVal = document.getElementById('timer-value');
        if (timerVal) {
            timerVal.classList.remove('vibration-pulse');
            void timerVal.offsetWidth;
            timerVal.classList.add('vibration-pulse');
            setTimeout(() => {
                if (timerVal) timerVal.classList.remove('vibration-pulse');
            }, 800);
        }
    } catch (_) {}

    return vibrated;
}
window.triggerIntermissionVibration = triggerIntermissionVibration;

function playIntermissionBell(bellType) {
    if (typeof isOnPlayPage === 'function' && !isOnPlayPage()) return;
    if (window.currentPageId && window.currentPageId !== 'page-play') return;
    bellType = bellType || (window.userSettings && window.userSettings.next_round_bell_type) || 'bell1';

    // 1. Mobile App Bridge (Flutter WebView / Native Wrappers)
    let bridgeHandled = false;
    if (typeof MorphemeAudioBridge !== 'undefined') {
        try {
            MorphemeAudioBridge.postMessage(JSON.stringify({ sound: 'bell', type: bellType }));
            bridgeHandled = true;
        } catch (e) {
            console.error("MorphemeAudioBridge bell error:", e);
        }
    }
    // Prevent double bell echo if already handled natively by Flutter/mobile wrapper
    if (bridgeHandled) return;

    // 2. Web Audio API via BoardAudio (Pre-unlocked AudioContext - primary browser playback)
    let playedViaWebAudio = false;
    try {
        if (typeof BoardAudio !== 'undefined') {
            BoardAudio.init();
            if (BoardAudio.ctx) {
                if (BoardAudio.ctx.state === 'suspended') {
                    BoardAudio.ctx.resume().catch(() => {});
                }
                if (typeof BoardAudio.playBellBuffer === 'function') {
                    playedViaWebAudio = BoardAudio.playBellBuffer(bellType);
                }
            }
        }
    } catch (e) {
        console.warn('[play.js] WebAudio playBellBuffer error:', e);
    }

    // 3. HTML5 Audio Element fallback - ONLY if Web Audio didn't play (prevents double audio echo)
    if (!playedViaWebAudio && !bridgeHandled) {
        try {
            const audio = window.intermissionBellAudio;
            if (audio) {
                const expectedSrc = `/static/audio/${bellType}.wav`;
                if (!audio.src || !audio.src.includes(bellType)) {
                    audio.src = expectedSrc;
                    try { audio.load(); } catch (_) {}
                }
                audio.muted = false;
                audio.volume = 1.0;
                audio.currentTime = 0;
                const playPromise = audio.play();
                if (playPromise !== undefined) {
                    playPromise.catch(err => {
                        console.warn('[play.js] HTMLAudioElement play() error:', err);
                        try {
                            const fallback = new Audio(expectedSrc);
                            fallback.play().catch(() => {});
                        } catch (_) {}
                    });
                }
            }
        } catch (e) {
            console.warn('[play.js] HTML5 audio error:', e);
        }
    }
}

function armIntermissionVibrationSchedule(remaining) {
    if (window._intermissionVibrationTimer) {
        clearTimeout(window._intermissionVibrationTimer);
        window._intermissionVibrationTimer = null;
    }
    if (typeof isOnPlayPage === 'function' && !isOnPlayPage()) return;
    if (window.currentPageId && window.currentPageId !== 'page-play') return;
    if (typeof remaining !== 'number' || remaining <= 10.2) return;
    const delayMs = (remaining - 10.0) * 1000;
    if (delayMs > 0 && delayMs < 65000) {
        window._intermissionVibrationTimer = setTimeout(() => {
            if (typeof isOnPlayPage === 'function' && !isOnPlayPage()) return;
            if (window.currentPageId && window.currentPageId !== 'page-play') return;
            const curState = (window.lastGameState && window.lastGameState.state) || '';
            if (curState === 'intermission' && !hasPlayedIntermissionVibration) {
                const vibrationEnabled = !window.userSettings || (
                    window.userSettings.vibration_alert !== false &&
                    window.userSettings.vibration_alert !== 'false' &&
                    window.userSettings.vibration_alert !== 'False' &&
                    window.userSettings.vibration_alert !== '0' &&
                    window.userSettings.vibration_alert !== 0
                );
                if (vibrationEnabled) {
                    console.log('[play.js] Firing pre-scheduled intermission vibration alert at 0:10');
                    hasPlayedIntermissionVibration = true;
                    triggerIntermissionVibration();
                }
            }
        }, delayMs);
    }
}
window.armIntermissionVibrationSchedule = armIntermissionVibrationSchedule;

// Refresh intermission vibration schedule whenever user interacts with screen during intermission
if (typeof document !== 'undefined') {
    ['pointerdown', 'touchstart', 'mousedown'].forEach(evt => {
        document.addEventListener(evt, () => {
            if (window.lastGameState && window.lastGameState.state === 'intermission' && !hasPlayedIntermissionVibration) {
                if (typeof localEndTime === 'number') {
                    const now = Date.now() / 1000;
                    const rem = Math.max(0, localEndTime - now);
                    if (rem > 10.2) {
                        armIntermissionVibrationSchedule(rem);
                    }
                }
            }
        }, { passive: true });
    });
}

function checkAndTriggerIntermissionAlerts(remaining) {
    if (!window.lastGameState || window.lastGameState.state !== 'intermission') {
        hasPlayedIntermissionVibration = false;
        hasPlayedIntermissionBell = false;
        if (window._intermissionVibrationTimer) {
            clearTimeout(window._intermissionVibrationTimer);
            window._intermissionVibrationTimer = null;
        }
        return;
    }

    // Reset flags whenever countdown is in early/mid intermission (> 10.8s)
    // Guarantees upcoming 0:10 threshold will always fire cleanly without stale state!
    if (remaining > 10.8) {
        hasPlayedIntermissionVibration = false;
        hasPlayedIntermissionBell = false;
        armIntermissionVibrationSchedule(remaining);
        return;
    }

    // Trigger window: when countdown reaches 0:10 (between 10.5 and 0.5 seconds remaining)
    if (remaining <= 10.5 && remaining > 0.5) {
        // 1. Mobile Vibration Alert at 0:10
        const vibrationEnabled = !window.userSettings || (
            window.userSettings.vibration_alert !== false &&
            window.userSettings.vibration_alert !== 'false' &&
            window.userSettings.vibration_alert !== 'False' &&
            window.userSettings.vibration_alert !== '0' &&
            window.userSettings.vibration_alert !== 0
        );
        if (vibrationEnabled && !hasPlayedIntermissionVibration) {
            console.log(`[play.js] 10s Intermission Warning: Triggering mobile vibration alert (remaining: ${remaining.toFixed(2)}s)`);
            hasPlayedIntermissionVibration = true;
            triggerIntermissionVibration();
        }

        // 2. Next Round Bell Alert at 0:10
        const isBellEnabled = !window.userSettings || (
            window.userSettings.next_round_bell_enabled !== false &&
            window.userSettings.next_round_bell_enabled !== 'false' &&
            window.userSettings.next_round_bell_enabled !== 'False' &&
            window.userSettings.next_round_bell_enabled !== '0' &&
            window.userSettings.next_round_bell_enabled !== 0
        );
        const bellType = (window.userSettings && window.userSettings.next_round_bell_type) || 'bell1';
        if (isBellEnabled && !hasPlayedIntermissionBell) {
            console.log(`[play.js] Playing intermission bell at 0:10: ${bellType} (remaining: ${remaining.toFixed(2)}s)`);
            hasPlayedIntermissionBell = true;
            playIntermissionBell(bellType);
        }
    }
}

function updateLocalTimer() {
    if (!isOnPlayPage()) {
        if (timerInterval) {
            clearInterval(timerInterval);
            timerInterval = null;
        }
        return;
    }

    // Thread Freeze Detection: If the JavaScript thread locks/freezes (e.g. mobile lock screen/app minimized)
    // and thaws later without clean visibility events, instantly trigger a state update.
    const tickTime = Date.now();
    if (window._lastLocalTimerTickTime) {
        const gap = tickTime - window._lastLocalTimerTickTime;
        if (gap > 3500) {
            console.log(`[play.js] updateLocalTimer: Thawed after freeze gap of ${gap}ms. Requesting instant wake-up update.`);
            window._lastLocalTimerTickTime = tickTime;
            handleResumeWakeUp('thread_thaw');
            return;
        }
    }
    window._lastLocalTimerTickTime = tickTime;

    if (!localEndTime) return;

    if (!cachedTimerValueEl || !cachedTimerValueEl.isConnected) cachedTimerValueEl = document.getElementById('timer-value');
    if (!cachedBoardPanelEl || !cachedBoardPanelEl.isConnected) cachedBoardPanelEl = document.getElementById('play-panel-board') || document.querySelector('.board-panel');

    const now = Date.now() / 1000;
    let remaining = Math.max(0, localEndTime - now);

    // Clamp remaining time to room or intermission limit to prevent values like 0:47 or 1:02
    if (window.lastGameState) {
        const currentState = window.lastGameState.state;
        if (currentState === 'active') {
            const limit = window.lastGameState.time_limit || 45;
            if (remaining > limit) {
                remaining = limit;
            }
        } else if (currentState === 'intermission') {
            const limit = (window.lastGameState.time_limit >= 7200) ? 5 : 60;
            if (remaining > limit) {
                remaining = limit;
            }
            window.lastGameState._clientTimeRemaining = remaining;
            const secRem = Math.ceil(remaining);
            // Instantly trigger parameter reveal & slow gold flash precisely when timer display reaches 0:45
            if (secRem <= 45 && window.lastGameState) {
                const currentRound = window.lastGameState.current_round || 0;
                if (window._animTriggeredForRound !== currentRound) {
                    window.lastGameState.spinner_params_revealed = true;
                    updateParameters(window.lastGameState);
                }
            }
        }
    }

    const seconds = Math.ceil(remaining);
    if (seconds <= 0 || remaining <= 0) {
        setTimerWaitingState(true);
        // Trigger an immediate state fetch at 0:00 instead of waiting up to 1000ms for pollInterval
        if (window.lastGameState && (window.lastGameState.state === 'active' || window.lastGameState.state === 'intermission')) {
            const zKey = `${window.lastGameState.room_id || ''}:${window.lastGameState.state}:${window.lastGameState.current_round || 0}`;
            if (window._zeroCrossPollKey !== zKey) {
                window._zeroCrossPollKey = zKey;
                setTimeout(() => {
                    if (isOnPlayPage()) {
                        if (isFetchingState) {
                            window._pendingZeroCrossPoll = true;
                        } else {
                            updateGameState();
                        }
                    }
                }, 25);
            }
        }
        // User Request: In game rooms, change to the "VIEW ALL" state of the Players list immediately at the start and end of a round.
        if (typeof resetPlayersToViewAll === 'function') {
            resetPlayersToViewAll();
        }
        // At the very end of the round, clear swiped letters under the board so no text is visible
        const statusEl = document.getElementById('word-validation-status');
        if (statusEl) {
            statusEl.textContent = '';
            statusEl.className = 'validation-status';
            statusEl.style.color = '';
        }
        if (validationTimeout) {
            clearTimeout(validationTimeout);
            validationTimeout = null;
        }
        if (typeof mouseState !== 'undefined' && mouseState) {
            mouseState.isDown = false;
            mouseState.selectedPath = [];
            if (mouseState.visitedCells) mouseState.visitedCells.clear();
        }
        document.querySelectorAll('.board-cell.selected, .board-cell.current, .board-cell.typing-highlight').forEach(c => {
            c.classList.remove('selected', 'current', 'typing-highlight');
            if (typeof applyDensityToCell === 'function') applyDensityToCell(c);
        });
    } else {
        // Format determination: Synchronized with current room's authoritative state
        if (window.lastGameState) {
            timerFormatIs24h = !!((window.lastGameState.time_limit >= 7200) || (window.lastGameState.room_id && (window.lastGameState.room_id.includes('24h') || window.lastGameState.room_id.includes('86400'))) || (window.lastGameState.game_type === '24h'));
        } else {
            timerFormatIs24h = false;
        }

        let display;
        if (timerFormatIs24h) {
            const hours = Math.floor(seconds / 3600);
            const mins = Math.floor((seconds % 3600) / 60);
            const secs = seconds % 60;
            // Use H:MM:SS format as requested (no leading zero on hours if < 10)
            display = `${hours}:${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
        } else {
            const mins = Math.floor(seconds / 60);
            const secs = seconds % 60;
            display = `${mins}:${secs.toString().padStart(2, '0')}`;
        }
        window._lastTimerDisplay = display;

        if (cachedTimerValueEl) {
            if (cachedTimerValueEl.textContent !== display) {
                cachedTimerValueEl.textContent = display;
                cachedTimerValueEl.style.fontVariantNumeric = 'tabular-nums';
            }
            const currentState = (window.lastGameState && window.lastGameState.state) || 'active';
            const timerLabel = document.querySelector('.timer-label');
            if (timerLabel) {
                const expectedLabel = (currentState === 'intermission' || currentState === 'waiting') ? "Next Round:" : "Time:";
                if (timerLabel.textContent !== expectedLabel) {
                    timerLabel.textContent = expectedLabel;
                }
            }
            setTimerWaitingState(false);

            // Low time visual for text (User Request)
            if ((remaining <= 10 || seconds <= 10) && seconds > 0) {
                cachedTimerValueEl.classList.add('low-time-warning');
                cachedTimerValueEl.style.setProperty('color', '#ef4444', 'important');
            } else {
                cachedTimerValueEl.classList.remove('low-time-warning');
                cachedTimerValueEl.style.removeProperty('color');
                cachedTimerValueEl.style.color = '';
            }
        }
    }

    // Low time visual
    const headerEl = document.querySelector('.play-header');
    if (!cachedBoardPanelEl || !cachedBoardPanelEl.isConnected) {
        cachedBoardPanelEl = document.getElementById('play-panel-board') || document.querySelector('.board-panel');
    }
    if (cachedBoardPanelEl) {
        const currentState = (window.lastGameState && window.lastGameState.state) || 'active';
        if ((remaining <= 10 || seconds <= 10) && seconds > 0 && currentState === 'active') {
            cachedBoardPanelEl.classList.add('low-time-warning');
            if (headerEl && (window.innerWidth <= 992 || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent))) {
                headerEl.classList.add('low-time-warning');
            }
        } else {
            cachedBoardPanelEl.classList.remove('low-time-warning');
            if (headerEl) headerEl.classList.remove('low-time-warning');
        }
    }

    if (remaining > 2.0) {
        window._preTransitionFetched = false;
    }

    // Proactive transition pre-fetch: when countdown is almost complete, initiate the transition poll
    // so the server returns the new state BEFORE the local countdown reaches 0:00!
    const activeCurrentState = (window.lastGameState && window.lastGameState.state) || 'active';
    const preFetchLead = (activeCurrentState === 'intermission') ? 1.2 : 0.5;
    if (remaining <= preFetchLead && remaining > 0 && !window._preTransitionFetched && !document.hidden) {
        window._preTransitionFetched = true;
        window._rapidTransitionPolling = true;
        updateGameState();
    }

    if (remaining <= 0 && timerInterval) {
        clearInterval(timerInterval);
        timerInterval = null;
        if (cachedBoardPanelEl) cachedBoardPanelEl.classList.remove('low-time-warning');
        if (headerEl) headerEl.classList.remove('low-time-warning');

        // If state is stale (> 4s since fetch or uninitialized, common on mobile background wake-up), do not prematurely declare 0:00 transition
        if (!window._lastGameStateFetchedTime || (Date.now() - window._lastGameStateFetchedTime > 4000)) {
            console.log('[play.js] updateLocalTimer: localEndTime reached 0:00 but state is stale (>4s). Requesting fresh state update before transition.');
            isFetchingState = false;
            lastStateFetchTime = 0;
            updateGameState();
            return;
        }

        // User Request: Automatic/instant transition at 0:00
        const currentState = (window.lastGameState && window.lastGameState.state) || 'active';
        console.log(`[play.js] Local timer reached 0:00 in ${currentState} state - Scheduling rapid server poll.`);

        // Precompute predicted rating changes immediately at 0:00 so the UI displays (+7) with zero latency
        if (currentState === 'active' && window.lastGameState && Array.isArray(window.lastGameState.players)) {
            const fmt = window.lastGameState.current_board_format || window.lastGameState.previous_board_format || 'Normal';
            window._predictedRatingChanges = computePredictedRatingChanges(window.lastGameState.players, fmt);
        }
        
        // User Request: In game rooms, change to the "VIEW ALL" state of the Players list immediately at the start and end of a round.
        if (typeof resetPlayersToViewAll === 'function') {
            resetPlayersToViewAll();
        }
        
        const is24hRoom = !!(window.lastGameState && ((window.lastGameState.time_limit >= 7200) || (window.lastGameState.room_id && (window.lastGameState.room_id.includes('24h') || window.lastGameState.room_id.includes('86400'))) || (window.lastGameState.game_type === '24h')));
        if (is24hRoom && window._wasEverInRoster) {
            console.warn('[play.js] 24H room local countdown reached 0:00 (12:00 AM midnight). Ejecting to lobby with daily reset notice.');
            ejectToLobby("daily_reset");
            return;
        }
        
        if (window._waitGraceTimeout) {
            clearTimeout(window._waitGraceTimeout);
            window._waitGraceTimeout = null;
        }
        setTimerWaitingState(true);

        if (currentState === 'active') {
            const wordInput = document.getElementById('word-input');
            if (wordInput) {
                wordInput.value = '';
                wordInput.disabled = true;
                wordInput.placeholder = "Waiting For Next Round...";
                wordInput.blur();
            }
            // Reset mouse selection state if it was active
            if (typeof mouseState !== 'undefined') {
                mouseState.isDown = false;
                mouseState.selectedPath = [];
                if (mouseState.visitedCells) mouseState.visitedCells.clear();
            }
        } else if (currentState === 'intermission') {
            // Board comes from cache (instantaneous) — no overlay needed.
            // Just call updateGameState immediately to get the new board.
        }

        // Force immediate single-flight transition fetch
        window._rapidTransitionPolling = true;
        isFetchingState = false;
        lastStateFetchTime = 0;
        updateGameState();

        // Sequential chained polling (prevents waitress task queue flooding)
        let transitionAttempts = 0;
        const startRound = (window.lastGameState && window.lastGameState.current_round) || 0;
        const expectedNextState = (currentState === 'active') ? 'intermission' : 'active';
        if (window._transitionPollTimer) {
            clearTimeout(window._transitionPollTimer);
            window._transitionPollTimer = null;
        }

        function pollTransitionNext() {
            transitionAttempts++;
            const s = window.lastGameState;
            if (s && (s.state === expectedNextState || s.current_round !== startRound)) {
                window._transitionPollTimer = null;
                window._rapidTransitionPolling = false;
                return;
            }
            // PREFACE #5: never give up while stuck at WAIT... (slow to 500ms polling after 2.5s)
            isFetchingState = false;
            lastStateFetchTime = 0;
            updateGameState().finally(() => {
                const s2 = window.lastGameState;
                if (s2 && (s2.state === expectedNextState || s2.current_round !== startRound)) {
                    window._transitionPollTimer = null;
                    window._rapidTransitionPolling = false;
                    return;
                }
                if (window._transitionPollTimer) {
                    window._transitionPollTimer = setTimeout(pollTransitionNext, transitionAttempts >= 25 ? 500 : 80);
                }
            });
        }
        window._transitionPollTimer = setTimeout(pollTransitionNext, 80);
    }

    // -- Update Triple Format Music State --
    updateTripleMusicState(remaining, window.lastGameState);

    // -- Intermission Vibration Alert (Mobile Devices & Apps at 0:10) & Next Round Bell Logic --
    checkAndTriggerIntermissionAlerts(remaining);
}

function isTripleFormat(fmt) {
    if (!fmt) return false;
    const str = fmt.toString().toLowerCase().trim();
    return str === 'triple' || str.includes('triple');
}

function updateTripleMusicState(remaining, incomingState = null) {
    const audio = document.getElementById('triple-music');
    if (!audio) return;

    if (typeof isOnPlayPage === 'function' && !isOnPlayPage()) {
        if (!audio.paused) {
            audio.pause();
        }
        return;
    }

    // Respect user triple music preferences
    const musicEnabled = (!window.userSettings || (window.userSettings.triple_music !== false && window.userSettings.triple_music !== 'false'));
    if (!musicEnabled) {
        if (!audio.paused) {
            audio.pause();
        }
        window._tripleMusicSessionActive = false;
        window._tripleMusicActiveRound = false;
        return;
    }

    const state = incomingState || window.lastGameState;
    if (!state) {
        if (!audio.paused) {
            audio.pause();
        }
        return;
    }

    // Ensure audio element has source set, looping enabled, and is ready
    if (!audio.src || !audio.src.includes('/music/triple.mp3')) {
        audio.src = audio.getAttribute('data-src') || '/music/triple.mp3';
        audio.loop = true;
        try { audio.load(); } catch (e) {}
    } else if (!audio.loop) {
        audio.loop = true;
    }

    const isIntermission = state.state === 'intermission' || state.intermission === true;
    const isActive = state.state === 'active';

    if (isActive) {
        window._lastActiveRoundFormat = state.current_board_format || 'Normal';
    }

    // Previous round was Triple if recorded in memory or passed by state
    const wasTriplePrevious = isTripleFormat(state.previous_board_format || window._lastActiveRoundFormat || (isIntermission ? state.current_board_format : '')) || !!window._tripleMusicActiveRound;

    // Upcoming round format during intermission comes strictly from the revealed spinner/upcoming params
    // (Never from state.current_board_format, which holds previous_board_format during intermission!)
    const sp = state.spinner_params || {};
    const authoritativeUpcomingFormat = (window._displayedParams && window._displayedParams.fmt) || sp.board_format || state.next_round_format || '';
    const isUpcomingTriple = isTripleFormat(authoritativeUpcomingFormat);

    const activeFormat = state.current_board_format || sp.board_format || '';
    const isActiveTriple = isActive && isTripleFormat(activeFormat);

    const safePlay = () => {
        if (!audio.paused) return;
        const p = audio.play();
        if (p !== undefined) {
            p.catch(e => {
                console.warn('[play.js] Triple music play blocked/deferred:', e);
                const retryOnGesture = () => {
                    const st = incomingState || window.lastGameState;
                    if (st && (st.state === 'active' || (st.state === 'intermission' && remaining <= 10.0))) {
                        audio.play().catch(() => {});
                    }
                    ['pointerdown', 'keydown', 'touchstart', 'click'].forEach(evt => {
                        window.removeEventListener(evt, retryOnGesture, true);
                    });
                };
                ['pointerdown', 'keydown', 'touchstart', 'click'].forEach(evt => {
                    window.addEventListener(evt, retryOnGesture, { capture: true, once: true });
                });
            });
        }
    };

    if (isActive) {
        // Active Round: "play it all throughout the round" without hiccups or restarting from 0
        if (isActiveTriple || window._tripleMusicSessionActive) {
            window._tripleMusicActiveRound = true;
            window._tripleMusicSessionActive = true;
            audio.volume = 1.0;
            // Seamlessly keep playing throughout the round; NEVER restart from beginning!
            if (audio.paused) {
                safePlay();
            }
        } else {
            if (!audio.paused) {
                audio.pause();
                audio.currentTime = 0;
            }
            window._tripleMusicActiveRound = false;
            window._tripleMusicSessionActive = false;
        }
    } else if (isIntermission) {
        const remainingSec = (typeof remaining === 'number' && !isNaN(remaining))
            ? remaining
            : (state._clientTimeRemaining !== undefined ? state._clientTimeRemaining : 60);

        if (remainingSec > 50.0) {
            // "as soon as the round ends, fade the music away until 0:50 during the next intermission, at which point it can no longer be heard."
            if (wasTriplePrevious || window._tripleMusicSessionActive) {
                // Linear fade: 1.0 at >=60.0 down to 0.0 at 50.0
                const fadeOutVolume = Math.max(0.0, Math.min(1.0, (remainingSec - 50.0) / 10.0));
                audio.volume = fadeOutVolume;
                if (fadeOutVolume > 0 && audio.paused) {
                    safePlay();
                }
            } else {
                if (!audio.paused) {
                    audio.pause();
                    audio.currentTime = 0;
                }
                window._tripleMusicActiveRound = false;
                window._tripleMusicSessionActive = false;
            }
        } else if (remainingSec <= 50.0 && remainingSec > 10.0) {
            // "until 0:50 during the next intermission, at which point it can no longer be heard."
            if (!audio.paused) {
                audio.pause();
                audio.currentTime = 0;
            }
            audio.volume = 0.0;
            window._tripleMusicActiveRound = false;
            window._tripleMusicSessionActive = false;
            window._lastActiveRoundFormat = null;
        } else if (remainingSec <= 10.0) {
            // "When the Format is Triple, begin playing the music at 0:10 time during intermission"
            if (isUpcomingTriple) {
                window._tripleMusicActiveRound = true;
                audio.volume = 1.0;
                if (!window._tripleMusicSessionActive) {
                    // Only start fresh from beginning when this Triple session begins at 0:10
                    window._tripleMusicSessionActive = true;
                    audio.currentTime = 0;
                    safePlay();
                } else if (audio.paused) {
                    // Seamlessly resume without resetting currentTime
                    safePlay();
                }
            } else {
                if (!audio.paused) {
                    audio.pause();
                    audio.currentTime = 0;
                }
                audio.volume = 0.0;
                window._tripleMusicActiveRound = false;
                window._tripleMusicSessionActive = false;
            }
        }
    } else {
        // Transition or waiting states (e.g. 'waiting', 'loading' between intermission and active round)
        if (window._tripleMusicSessionActive) {
            audio.volume = 1.0;
            if (audio.paused) {
                safePlay();
            }
        } else {
            if (!audio.paused) {
                audio.pause();
                audio.currentTime = 0;
            }
            window._tripleMusicActiveRound = false;
            window._tripleMusicSessionActive = false;
        }
    }
}
window.updateTripleMusicState = updateTripleMusicState;

// Helper for special match timers (Tournament, Private Match)
function updateSpecialMatchTimer(seconds) {
    const timerEl = document.getElementById('timer-value');
    if (timerEl) {
        const mins = Math.floor(seconds / 60);
        const secs = Math.floor(seconds % 60);
        timerEl.textContent = `${mins}:${secs.toString().padStart(2, '0')}`;
        setTimerWaitingState(false);

        // Low time visual for text (red at <= 10s)
        if (seconds <= 10 && seconds > 0) {
            timerEl.classList.add('low-time-warning');
            timerEl.style.setProperty('color', '#ef4444', 'important');
        } else {
            timerEl.classList.remove('low-time-warning');
            timerEl.style.removeProperty('color');
            timerEl.style.color = '';
        }
    }

    // Low time warning flash for board panel and header
    const headerEl = document.querySelector('.play-header');
    const boardPanelEl = document.getElementById('play-panel-board') || document.querySelector('.board-panel');
    if (boardPanelEl) {
        if (seconds <= 10 && seconds > 0) {
            boardPanelEl.classList.add('low-time-warning');
            if (headerEl && (window.innerWidth <= 992 || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent))) {
                headerEl.classList.add('low-time-warning');
            }
        } else {
            boardPanelEl.classList.remove('low-time-warning');
            if (headerEl) headerEl.classList.remove('low-time-warning');
        }
    }
}

function renderBoard(board, grayed = false, is3D = false, state = null) {
    const boardEl = document.getElementById('game-board');
    if (!boardEl) return;

    if (!grayed) {
        window.intermissionTileFilter = null;
        const existingFilterBtn = document.getElementById('intermission-filter-btn-container');
        if (existingFilterBtn) {
            existingFilterBtn.remove();
        }
    }
    const isSubanagrams = (state && state.game_type === 'subanagrams') || (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');

    if (isSubanagrams && board && board.length > 0) {
        let letters = [];
        if (Array.isArray(board)) {
            if (board.length === 1 && Array.isArray(board[0])) {
                letters = board[0];
            } else if (typeof board[0] === 'string' && board.length > 1) {
                letters = board;
            } else if (board.length > 1 && Array.isArray(board[0]) && board[0].length === 1) {
                letters = board.map(r => Array.isArray(r) ? r[0] : r);
            } else if (Array.isArray(board[0])) {
                letters = board.flat();
            } else {
                letters = board;
            }
        }
        const lettersKey = [...letters].sort().join('');
        if (window.subanagramsCustomBoard && window.subanagramsBoardKey === lettersKey) {
            letters = window.subanagramsCustomBoard;
        }
        board = [letters];
    }

    // Handle Empty/Loading State
    // Check if board has any actual letter content
    let hasLetters = false;
    if (is3D) {
        if (Array.isArray(board) && board.length > 0) {
            hasLetters = board.some(f => Array.isArray(f) && f.some(r => Array.isArray(r) && r.some(c => c && typeof c === 'string' && c.trim() !== '')));
        }
    } else {
        if (Array.isArray(board) && board.length > 0) {
            hasLetters = board.some(row => Array.isArray(row) && row.some(cell => cell && typeof cell === 'string' && cell.trim() !== ''));
        }
    }

    if ((hasLetters || (state && (state.state === 'intermission' || state.state === 'loading' || state.state === 'waiting' || state.state === 'active'))) && window.hideLoadingOverlay) {
        window._isEnteringRoom = false;
        window._isCreatingRoom = false;
        window._isStartingSoloMatch = false;
        window.hideLoadingOverlay(true);
    }

    // Determine dimensions early
    let rows = 0;
    let cols = 0;
    if (hasLetters && board && board.length > 0) {
        if (isSubanagrams) {
            rows = 1;
            cols = (Array.isArray(board[0])) ? board[0].length : board.length;
        } else {
            rows = (is3D && Array.isArray(board[0])) ? board[0].length : board.length;
            cols = (is3D && Array.isArray(board[0])) ? board[0][0].length : (board[0] ? board[0].length : 0);
        }
    }

    if (hasLetters && cols > 0 && rows > 0 && !isSubanagrams) {
        boardEl.style.setProperty('--board-cols', cols);
        boardEl.style.setProperty('--board-rows', rows);
    } else {
        boardEl.style.removeProperty('--board-cols');
        boardEl.style.removeProperty('--board-rows');
    }

    const boardPanel = boardEl.closest('.board-panel');
    if (boardPanel) {
        boardPanel.classList.remove('has-split-notepads');
        const playGrid = boardPanel.closest('.play-grid');
        if (playGrid) playGrid.classList.remove('has-split-notepads');
        if (is3D || !board || board.length === 0 || !hasLetters) {
            boardPanel.classList.remove('full-bleed-mobile');
        } else {
            boardPanel.classList.add('full-bleed-mobile');
        }
    }

    // Toggle 3D hint below word input
    const rotateHint = document.getElementById('cube-rotate-hint');
    if (rotateHint) {
        const showHint = is3D && window.lastGameState && window.lastGameState.state === 'active';
        if (showHint) rotateHint.classList.remove('hidden');
        else rotateHint.classList.add('hidden');
    }

    boardEl.classList.toggle('is-subanagrams-board', !!isSubanagrams);

    const submitBtn = document.getElementById('submit-word-btn');
    if (submitBtn) {
        submitBtn.textContent = 'Enter';
    }

    const rotateBtn = document.getElementById('rotate-board-btn');
    const transposeBtn = document.getElementById('transpose-board-btn');
    if (rotateBtn) {
        if (is3D || isSubanagrams) rotateBtn.classList.add('hidden');
        else rotateBtn.classList.remove('hidden');
    }
    if (transposeBtn) {
        if (is3D || isSubanagrams) transposeBtn.classList.add('hidden');
        else transposeBtn.classList.remove('hidden');
    }

    // Clear loading interval if board has content
    if (hasLetters) {
        if (window.boardLoadingInterval) {
            clearInterval(window.boardLoadingInterval);
            window.boardLoadingInterval = null;
        }
        window._boardLoadingStartTime = null;
        window._autoInstantTriggered = null;
    }
    
    // IF board is empty OR has no letters (and NOT in intermission), show loading spinner
    if (!hasLetters && (!state || state.state !== 'intermission')) {
        const is24H = !!((state && ((state.time_limit >= 7200) || (state.room_id && (state.room_id.includes('24h') || state.room_id.includes('86400'))) || (state.game_type === '24h'))) ||
                         (window.lastGameState && ((window.lastGameState.time_limit >= 7200) || (window.lastGameState.room_id && (window.lastGameState.room_id.includes('24h') || window.lastGameState.room_id.includes('86400'))) || (window.lastGameState.game_type === '24h'))));
        let fmt = (state && state.current_board_format) || (window.lastGameState && window.lastGameState.current_board_format);
        if (is24H && (!fmt || fmt.toLowerCase() === 'normal')) {
            fmt = 'Valued Letters';
        }
        let loadingMsg = "GENERATING NEXT BOARD...";
        if (state && state.state === 'loading') {
            loadingMsg = fmt ? `GENERATING ${fmt.toUpperCase()}...` : "GENERATING NEXT BOARD...";
        } else if (fmt) {
            loadingMsg = `GENERATING ${fmt.toUpperCase()}...`;
        }
        
        if (!window._boardLoadingStartTime) {
            window._boardLoadingStartTime = Date.now();
            window._autoInstantTriggered = false;
        }

        // Clear any existing interval to prevent leaks
        if (window.boardLoadingInterval) {
            clearInterval(window.boardLoadingInterval);
        }
        
        const statuses = [
            "Rolling letter frequencies...",
            "Attempting to embed bonus word...",
            "Running DFS solver to find all possible words...",
            "Checking word count against target range...",
            "Validating uniqueness ratio for difficulty...",
            "Enforcing rare letter caps (Max 1 of Q, Z, J, X, K)...",
            "Verifying checkerboard alternation...",
            "Sanitizing layout for playability...",
            "Calibrating board density...",
            "Finalizing ironclad compliance check..."
        ];
        let statusIdx = 0;
        
        // Start the interval to rotate status messages and monitor loading watchdog
        window.boardLoadingInterval = setInterval(() => {
            const el = document.getElementById('board-loading-status');
            if (el) {
                statusIdx = (statusIdx + 1) % statuses.length;
                el.innerText = `[PROCESSING] ${statuses[statusIdx]}`;
            } else {
                clearInterval(window.boardLoadingInterval);
                return;
            }

            const elapsedSec = (Date.now() - (window._boardLoadingStartTime || Date.now())) / 1000;
            if (elapsedSec >= 8) {
                const actionsEl = document.getElementById('board-loading-actions');
                if (actionsEl) actionsEl.style.display = 'flex';
            }
            if (elapsedSec >= 12 && !window._autoInstantTriggered) {
                window._autoInstantTriggered = true;
                if (typeof window.fetchInstantBoard === 'function') {
                    window.fetchInstantBoard();
                }
            }
        }, 1200);
        
        ensureLoadingCardStyles();
        boardEl.innerHTML = `
            <div class="loading-container">
                <div class="glow-spinner"></div>
                <div class="glow-title">${loadingMsg}</div>
                <div id="board-loading-status" class="status-ticker">[PROCESSING] ${statuses[0]}</div>
                <div class="why-text">Preparing your Morpheme game board</div>
                <div id="board-loading-actions" class="loading-watchdog-actions">
                    <button type="button" class="btn-instant-board" id="btn-instant-board" onclick="window.fetchInstantBoard()">⚡ Load Instant Board</button>
                    <button type="button" class="btn-instant-lobby" onclick="window.bailoutToLobby()">← Return to Lobby</button>
                </div>
            </div>
        `;
        return;
    }

    // Optimization: Skip if board hasn't changed
    const densityJSON = JSON.stringify((window.lastGameState && window.lastGameState.cell_density) || []);
    const boardJSON = JSON.stringify(board);
    const isUserTransposed = !!window.isUserBoardTransposed;
    if (boardJSON === lastRenderedBoardJSON && 
        densityJSON === lastRenderedDensityJSON &&
        grayed === lastRenderedGrayed && 
        isBoardRotated === lastRenderedRotation && 
        isUserTransposed === lastRenderedUserTranspose &&
        boardEl.classList.contains('game-board')) {
        reapplyBoardHighlights();
        if (typeof checkBoardOverflow === 'function') checkBoardOverflow();
        return;
    }

    // In-place Density Update: If only cell density changed (letters and board structure unchanged),
    // update tile shading in place without destroying and rebuilding board DOM!
    if (boardJSON === lastRenderedBoardJSON && 
        grayed === lastRenderedGrayed && 
        isBoardRotated === lastRenderedRotation && 
        isUserTransposed === lastRenderedUserTranspose &&
        boardEl.classList.contains('game-board') &&
        boardEl.querySelectorAll('.board-cell').length > 0) {
        lastRenderedDensityJSON = densityJSON;
        boardEl.querySelectorAll('.board-cell').forEach(cell => {
            applyDensityToCell(cell, null, null, null, state);
        });
        reapplyBoardHighlights();
        if (typeof checkBoardOverflow === 'function') checkBoardOverflow();
        return;
    }

    // GESTURE SAFETY: If user is actively holding down/swiping tiles with a path in progress, defer board DOM replacement until touch/mouse release
    if (typeof mouseState !== 'undefined' && mouseState && mouseState.isDown && mouseState.selectedPath && mouseState.selectedPath.length > 0 && lastRenderedBoardJSON !== null) {
        console.log('[play.js] Deferring board re-render while user is actively swiping a word');
        window._pendingBoardRender = { board, grayed, is3D, state };
        return;
    }

    lastRenderedBoardJSON = boardJSON;
    lastRenderedDensityJSON = densityJSON;
    lastRenderedGrayed = grayed;
    lastRenderedRotation = isBoardRotated;
    lastRenderedUserTranspose = isUserTransposed;

    boardEl.className = isSubanagrams ? 'game-board is-subanagrams-board' : 'game-board';
    const activeFmt = (state && state.current_board_format) ? state.current_board_format : ((window.lastGameState && window.lastGameState.current_board_format) ? window.lastGameState.current_board_format : 'Normal');
    const isDensityFmt = activeFmt.toLowerCase().includes('density');
    boardEl.classList.toggle('format-density', isDensityFmt);
    document.body.classList.toggle('format-density', isDensityFmt);
    [
        'display', 'flex-direction', 'align-items', 'justify-content',
        'grid-template-columns', 'grid-template-rows', 'grid-column', 'grid-row',
        'width', 'max-width', 'height', 'min-height', 'flex-shrink',
        'position', 'z-index', 'overflow', 'margin', 'padding', 'background', 'border'
    ].forEach(prop => boardEl.style.removeProperty(prop));
    if (isSubanagrams) {
        boardEl.style.display = 'flex';
        boardEl.style.flexDirection = 'row';
        boardEl.style.flexWrap = 'wrap';
        boardEl.style.justifyContent = 'center';
        boardEl.style.alignItems = 'center';
        boardEl.style.gridTemplateColumns = '';
        boardEl.style.gridTemplateRows = '';
    } else {
        boardEl.style.display = '';
        boardEl.style.removeProperty('width');
        boardEl.style.removeProperty('padding-left');
        boardEl.style.removeProperty('padding-right');
        // FORTE: Enforce grid sizing BEFORE children are added to prevent "vertical column" flickering
        if (!is3D && cols > 0 && rows > 0) {
            boardEl.style.gridTemplateColumns = `repeat(${cols}, var(--cell-size, 60px))`;
            boardEl.style.gridTemplateRows = `repeat(${rows}, var(--cell-size, 60px))`;
        } else {
            boardEl.style.gridTemplateColumns = '';
            boardEl.style.gridTemplateRows = '';
        }
    }
    
    if (is3D) {
        boardEl.classList.add('is-3d-view');
        boardEl.style.display = 'block';
        
        let html = `
            <div class="cube-container">
                <div class="cube" id="game-cube" style="transform: rotateX(${window.cubeRotationX !== undefined ? window.cubeRotationX : -30}deg) rotateY(${window.cubeRotationY !== undefined ? window.cubeRotationY : 45}deg);">
        `;
        const faceClasses = ['face-front', 'face-back', 'face-left', 'face-right', 'face-top', 'face-bottom'];
        board.forEach((face, f) => {
            html += `<div class="cube-face ${faceClasses[f]}">`;
            face.forEach((row, r) => {
                row.forEach((cell, c) => {
                    const char = (cell || "").trim();
                    let tileHtml = "";
                    if (char.includes('/')) {
                        const [top, bottom] = char.split('/');
                        const topDisp = top === 'Q' ? 'QU' : top;
                        const bottomDisp = bottom === 'Q' ? 'QU' : bottom;
                        tileHtml = `
                            <div class="dual-letter-container" style="display:flex; flex-direction:column; justify-content:center; height:100%; width:100%; align-items:center; gap: 2px;">
                                <span style="font-size:0.52em; line-height:0.9; font-weight:900;">${topDisp}</span>
                                <div class="dual-divider" style="width:65%; height:1px; background:rgba(0,0,0,0.3); margin:1px 0;"></div>
                                <span style="font-size:0.52em; line-height:0.9; font-weight:900;">${bottomDisp}</span>
                            </div>
                        `;
                    } else {
                        const displayL = char === 'Q' ? 'QU' : char;
                        tileHtml = displayL;
                    }

                    // 3D Bonus Highlight Detection
                    let bonusClass = "";
                        const bc = (state && state.bonus_cell) ? state.bonus_cell : (window.lastGameState ? window.lastGameState.bonus_cell : null);
                        const _bcFmt = String((state && state.current_board_format) || (window.lastGameState && window.lastGameState.current_board_format) || '').toLowerCase();
                        if (Array.isArray(bc) && bc.length === 3 && (_bcFmt.includes('bonus letter') || _bcFmt.trim() === 'bonus')) {
                            if (Number(bc[0]) === f && Number(bc[1]) === r && Number(bc[2]) === c) {
                                bonusClass = " bonus-highlight";
                                tileHtml += `<span class="bonus-star">★</span>`;
                            }
                        }
                    
                    // Valued Letters support for 3D
                    let tileValue = "";
                    let bFormat = (state && state.current_board_format) ? state.current_board_format : ((window.lastGameState && window.lastGameState.current_board_format) ? window.lastGameState.current_board_format : 'Normal');
                    if (bFormat.toLowerCase().includes('valued') && !char.includes('/')) {
                        const val = LETTER_VALUES[char.toUpperCase()] || 1;
                        tileValue = `<span class="tile-value">${val}</span>`;
                    }

                    // Density Format Support for 3D
                    let densityStyle = "";
                    if (window.lastGameState && window.lastGameState.cell_density && bFormat && bFormat.toLowerCase().includes('density')) {
                         const grid = window.lastGameState.cell_density;
                         let maxD = (state && state.max_cell_density) || (window.lastGameState && window.lastGameState.max_cell_density) || 0;
                         if (!maxD && grid && Array.isArray(grid)) {
                             for (let f_idx of grid) {
                                 if (Array.isArray(f_idx)) {
                                     for (let r_idx of f_idx) {
                                         if (Array.isArray(r_idx)) {
                                             for (let sub_v of r_idx) if (typeof sub_v === 'number' && sub_v > maxD) maxD = sub_v;
                                         }
                                     }
                                 }
                             }
                         }
                         maxD = Math.max(1, maxD);
                         if (grid && grid[f]) {
                             const cur = grid[f][r][c];
                             if (cur === 0) {
                                 densityStyle = "background: #ffffff !important; color: #000000 !important; box-shadow: inset 0 0 10px rgba(0,0,0,0.1) !important;";
                             } else if (cur > 0) {
                                 const ratio = Math.max(0, Math.min(1, cur / maxD));
                                 const grayVal = Math.min(97, Math.max(20, Math.round(100 - (ratio * 80))));
                                 const textColor = (grayVal <= 55) ? '#ffffff' : '#000000';
                                 densityStyle = `background: hsl(0, 0%, ${grayVal}%) !important; color: ${textColor} !important; transition: background 0.4s ease, color 0.4s ease;`;
                             }
                         }
                    }
                    
                    // USER REQUEST: If this is the bonus cell, do NOT apply density shading to the background.
                    if (bonusClass.includes('bonus-highlight')) {
                        densityStyle = '';
                    }

                    html += `<div class="cube-cell board-cell tile-cell${bonusClass}" data-f="${f}" data-r="${r}" data-c="${c}" data-letter="${char}" style="${densityStyle}">${tileHtml}${tileValue}</div>`;
                });
            });
            html += `</div>`;
        });
        html += `
                </div>
            </div>
        `;
        boardEl.innerHTML = html;
        setupCubeRotation();
        reapplyBoardHighlights();
        return;
    }

    // rows and cols are already defined in the scope from lines 2199-2200
    if (cols === 0 || rows === 0) return;

    // OPTIMIZATION: In Density mode, we want SMOOTH transitions.
    // Wiping innerHTML destroys elements and breaks CSS transitions. 
    // We only wipe if the board dimensions have changed.
    // Preserve existing bounce-ball elements, removing only board cells
    const existingCells = boardEl.querySelectorAll('.board-cell');
    existingCells.forEach(el => el.remove());
    Array.from(boardEl.childNodes).forEach(node => {
        if (!node.classList || !node.classList.contains('bounce-ball')) {
            node.remove();
        }
    });

    for (let rOut = 0; rOut < rows; rOut++) {
        for (let cOut = 0; cOut < cols; cOut++) {
            let r1 = isBoardRotated ? (rows - 1 - rOut) : rOut;
            let c1 = isBoardRotated ? (cols - 1 - cOut) : cOut;

            let origR = r1;
            let origC = window.isUserBoardTransposed ? (cols - 1 - c1) : c1;

            const cellChar = (board && board[origR] && board[origR][origC] !== undefined) ? board[origR][origC] : '';
            const cell = createBoardCell(origR, origC, cellChar, grayed, undefined, state);
            boardEl.appendChild(cell);
        }
    }

    // Handle format specific animations (Rotation and Bounce)
    const bFormat = (state && state.current_board_format) ? state.current_board_format : ((window.lastGameState && window.lastGameState.current_board_format) ? window.lastGameState.current_board_format : 'Normal');
    if (bFormat.toLowerCase().includes('bounce') && !is3D) {
        startBounceFormat();
    } else {
        stopBounceFormat();
    }
    if (bFormat.toLowerCase().includes('rotat')) {
        startRotatingLetters();
    } else {
        stopRotatingLetters();
    }

    // Trigger overflow check but don't clear grid styles anymore (to prevent flickering)
    setTimeout(checkBoardOverflow, 50);
    if ((window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams')) {
        fitSubanagramsBoard();
        setTimeout(fitSubanagramsBoard, 60);
    }
    reapplyBoardHighlights();
}

// Fit Multiplayer Subanagrams Board to Letter Sequence for Equal Padding
function fitSubanagramsBoard() {
    const boardEl = document.getElementById('game-board');
    if (!boardEl || !boardEl.classList.contains('is-subanagrams-board')) return;

    if (document.body.classList.contains('is-mobile')) {
        boardEl.style.removeProperty('width');
        return;
    }

    // Allow natural wrapping inside parent container first
    boardEl.style.setProperty('width', '100%', 'important');

    const cells = Array.from(boardEl.querySelectorAll('.board-cell'));
    if (cells.length === 0) {
        boardEl.style.removeProperty('width');
        return;
    }

    const rows = [];
    cells.forEach(cell => {
        const top = cell.getBoundingClientRect().top;
        let row = rows.find(r => Math.abs(r.top - top) < 8);
        if (!row) {
            row = { top: top, cells: [] };
            rows.push(row);
        }
        row.cells.push(cell);
    });

    let maxRowContentWidth = 0;
    rows.forEach(row => {
        if (row.cells.length > 0) {
            const firstRect = row.cells[0].getBoundingClientRect();
            const lastRect = row.cells[row.cells.length - 1].getBoundingClientRect();
            const w = lastRect.right - firstRect.left;
            if (w > maxRowContentWidth) {
                maxRowContentWidth = w;
            }
        }
    });

    if (maxRowContentWidth <= 0) {
        boardEl.style.removeProperty('width');
        return;
    }

    const cs = window.getComputedStyle(boardEl);
    const padTop = parseFloat(cs.paddingTop) || 24;
    const borderLeft = parseFloat(cs.borderLeftWidth) || 1;
    const borderRight = parseFloat(cs.borderRightWidth) || 1;

    boardEl.style.setProperty('padding-left', padTop + 'px', 'important');
    boardEl.style.setProperty('padding-right', padTop + 'px', 'important');

    const totalWidth = Math.ceil(maxRowContentWidth + (padTop * 2) + borderLeft + borderRight);
    boardEl.style.setProperty('width', totalWidth + 'px', 'important');
}
window.fitSubanagramsBoard = fitSubanagramsBoard;

// Helper: Check if board panel needs vertical scrolling
// Continuous Adaptive Layout Engine (Board-First + Capped)
function checkBoardOverflow() {
    const playPage = document.getElementById('page-play');
    if (!playPage || !playPage.classList.contains('active')) return;
    const boardPanel = document.querySelector('.board-panel');
    const boardEl = document.getElementById('game-board');
    if (!boardPanel || !boardEl) return;

    if (boardEl.classList.contains('game-board-loading') || boardEl.querySelector('.loading-container')) {
        return;
    }

    if ((window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams')) {
        boardEl.classList.add('is-subanagrams-board');
        boardEl.style.display = 'flex';
        boardEl.style.flexDirection = 'row';
        boardEl.style.flexWrap = 'wrap';
        boardEl.style.justifyContent = 'center';
        boardEl.style.alignItems = 'center';
        boardEl.style.gridTemplateColumns = '';
        boardEl.style.gridTemplateRows = '';
        fitSubanagramsBoard();
        if (typeof adjustPlayHeaderForDevice === 'function') adjustPlayHeaderForDevice();
        return;
    }

    // 1. Get Board Dimensions (Rows & Cols)
    let cols = 0;
    let rows = 0;
    if (window.lastGameState && window.lastGameState.board && window.lastGameState.board[0]) {
        cols = window.lastGameState.board[0].length;
        rows = window.lastGameState.board.length;
    } else {
        const gridCols = boardEl.style.gridTemplateColumns;
        if (gridCols && gridCols.includes('repeat')) {
            const match = gridCols.match(/repeat\((\d+)/);
            if (match) cols = parseInt(match[1]);
        }
        const gridRows = boardEl.style.gridTemplateRows;
        if (gridRows && gridRows.includes('repeat')) {
            const match = gridRows.match(/repeat\((\d+)/);
            if (match) rows = parseInt(match[1]);
        }
    }
    // FALLBACKS: Try to get from last rendered state OR global state
    if (!cols || !rows) {
        if (window.lastGameState && window.lastGameState.board_dimensions) {
             const parts2 = window.lastGameState.board_dimensions.split('x');
             if (parts2.length >= 2) {
                 // Format is usually [Rows]x[Cols] or [Face]x[Rows]x[Cols]
                 if (parts2.length === 3) {
                     rows = parseInt(parts2[1]);
                     cols = parseInt(parts2[2]);
                 } else {
                     rows = parseInt(parts2[0]);
                     cols = parseInt(parts2[1]);
                 }
             }
        }
    }

    if (cols === 0 || rows === 0) return;
    
    if (!cols) cols = 4;
    if (!rows) rows = 4;

    const isSixByEight = (cols === 6 && rows === 8) || (cols === 8 && rows === 6);
    const displayCols = cols;
    const displayRows = rows;
    console.log(`[LayoutCheck] Raw/Display: ${cols}x${rows}. Transposed: ${isBoardTransposed}`);
    boardEl.style.setProperty('--board-cols', displayCols);
    boardEl.style.setProperty('--board-rows', displayRows);

    // Get Cell Size (Always fetch to ensure sync with User Settings)
    const minDim = Math.min(cols, rows);
    const maxDim = Math.max(cols, rows);
    const currentDim = `${minDim}x${maxDim}`;
    let savedSettingSize = null;
    const storedSettingsObj = window.userSettings || {};

    // Determine the base cell size using a strict precedence:
    // 1. Session override for this specific dimension (dim slider adjusted in this session)
    // 2. Session override for global board size (main slider adjusted in this session)
    // 3. Saved setting for this specific dimension (from user profile / database)
    // 4. Hardcoded default for this specific dimension (dimension-specific defaults take precedence over main slider)
    // 5. Saved setting for global board size (from user profile / database)
    if (!window.cachedCellSizes) window.cachedCellSizes = {};

    const defaultForDim = currentDim === '6x8' ? 54 : (currentDim === '5x7' ? 65 : (currentDim === '4x6' ? 82 : 82));

    if (window.cachedCellSizes[currentDim]) {
        savedSettingSize = parseInt(window.cachedCellSizes[currentDim]);
    } else if (storedSettingsObj.board_sizes && storedSettingsObj.board_sizes[currentDim]) {
        savedSettingSize = parseInt(storedSettingsObj.board_sizes[currentDim]);
    } else {
        savedSettingSize = defaultForDim;
    }

    let cellSize = savedSettingSize;

    // On mobile viewports, clamp cellSize so the entire grid fits cleanly between
    // the top game info/timer bar and the bottom RADAR/UNSCRAMBLE tabs even when
    // mobile browser chrome (URL bar / nav bar) reduces available height.
    const isMobileBoard = window.innerWidth <= 992 || document.body.classList.contains('is-mobile');
    if (isMobileBoard && boardPanel.clientHeight > 0 && boardPanel.clientWidth > 0) {
        const panelRect = boardPanel.getBoundingClientRect();
        const boardRect = boardEl.getBoundingClientRect();
        const topUsed = Math.max(0, boardRect.top - panelRect.top);
        const drawerEl = document.getElementById('board-bottom-drawer');
        const tabsEl = drawerEl ? drawerEl.querySelector('.board-bottom-tabs') : null;
        const bottomReserved = (tabsEl && tabsEl.offsetHeight > 0 ? tabsEl.offsetHeight : 24) + 18;
        const availH = Math.max(120, boardPanel.clientHeight - topUsed - bottomReserved);
        const availW = Math.max(120, boardPanel.clientWidth - 16);
        const gapPx = 3;
        const maxByH = Math.floor((availH - gapPx * (rows - 1)) / rows);
        const maxByW = Math.floor((availW - gapPx * (cols - 1)) / cols);
        cellSize = Math.max(28, Math.min(cellSize, maxByH, maxByW));
    }

    document.documentElement.style.setProperty('--cell-size', `${cellSize}px`);
    playPage.style.setProperty('--cell-size', `${cellSize}px`);
    boardEl.style.setProperty('--cell-size', `${cellSize}px`);
    const previewBoard = document.getElementById('preview-board');
    if (previewBoard) previewBoard.style.setProperty('--cell-size', `${cellSize}px`);

    applyPanelLayout(cellSize, cols);

    // Maintain vertical scroll class
    if (boardPanel.scrollHeight > boardPanel.clientHeight) {
        playPage.classList.add('has-vertical-scroll');
    } else {
        playPage.classList.remove('has-vertical-scroll');
    }
}

// Standalone panel layout calculator — can be called directly from Settings sliders
// cellSize: current tile px size, cols: number of board columns
function applyPanelLayout(cellSize, cols) {
    console.log('[play.js] applyPanelLayout called with cellSize:', cellSize, 'cols:', cols);
    const playPage = document.getElementById('page-play');
    const playGrid = document.querySelector('.play-grid');
    console.log('[play.js] playPage:', !!playPage, 'playGrid:', !!playGrid);
    if (!playPage && !playGrid) return;

    const boardGap = 4 * (cols - 1);
    const boardPadding = 56; // 24px board padding + 32px panel breathing room
    const requiredBoardWidth = (cols * cellSize) + boardGap + boardPadding;

    let gridGap = 12;
    if (window.innerWidth >= 1920) {
        gridGap = 24;
    } else if (window.innerWidth >= 1600) {
        gridGap = 20;
    } else if (window.innerWidth >= 1400) {
        gridGap = 16;
    }

    let gridWidth = window.innerWidth;
    if (playGrid && playGrid.clientWidth > 0) {
        gridWidth = playGrid.clientWidth;
    } else {
        let pagesWidth = window.innerWidth;
        if (window.innerWidth >= 1920) {
            pagesWidth = Math.floor(window.innerWidth * 0.92);
        } else if (window.innerWidth >= 1440) {
            pagesWidth = Math.floor(window.innerWidth * 0.95);
        }
        gridWidth = pagesWidth - 20;
    }

    const availableForPanels = gridWidth - requiredBoardWidth - (gridGap * 2);

    const minSide = 180;
    let newLeft, newRight;

    console.log('[play.js] availableForPanels:', availableForPanels, 'requiredBoardWidth:', requiredBoardWidth, 'gridWidth:', gridWidth);

    const maxSide = window.innerWidth >= 1920 ? 460 : window.innerWidth >= 1600 ? 420 : window.innerWidth >= 1400 ? 380 : 340;
    const totalMax = maxSide * 2;

    if (availableForPanels >= totalMax) {
        newLeft = maxSide;
        newRight = maxSide;
    } else if (availableForPanels <= (minSide * 2)) {
        newLeft = minSide;
        newRight = minSide;
    } else {
        // Distribute space equally between both panels so the center board is mathematically centered
        const half = Math.floor(availableForPanels / 2);
        newLeft = Math.max(minSide, Math.min(maxSide, half));
        newRight = newLeft;
    }

    console.log('[play.js] setting widths: newLeft:', newLeft, 'newRight:', newRight);
    if (playPage) {
        playPage.style.setProperty('--left-panel-w', `${newLeft}px`);
        playPage.style.setProperty('--right-panel-w', `${newRight}px`);
    }
    if (playGrid) {
        playGrid.style.setProperty('--left-panel-w', `${newLeft}px`);
        playGrid.style.setProperty('--right-panel-w', `${newRight}px`);
        const isMobileView = window.innerWidth <= 992;
        if (isMobileView) {
            playGrid.style.gridTemplateColumns = '';
        } else {
            playGrid.style.setProperty('grid-template-columns', `${newLeft}px 1fr ${newRight}px`, 'important');
        }
    }
}
window.applyPanelLayout = applyPanelLayout;

// Deprecated old function (renamed to avoid conflict)
function checkBoardOverflow_OLD() {
    const playPage = document.getElementById('page-play');
    const boardPanel = document.querySelector('.board-panel');
    const boardEl = document.getElementById('game-board');
    if (!playPage || !boardPanel || !boardEl) return;

    // 1. Get Board Dimensions
    let cols = 0;
    if (window.lastGameState && window.lastGameState.board && window.lastGameState.board[0]) {
        cols = window.lastGameState.board[0].length;
    } else {
        const gridCols = boardEl.style.gridTemplateColumns;
        if (gridCols && gridCols.includes('repeat')) {
            const match = gridCols.match(/repeat\((\d+)/);
            if (match) cols = parseInt(match[1]);
        }
    }
    if (!cols) cols = 8;

    // Get Cell Size
    const computedStyle = getComputedStyle(document.documentElement);
    const cellSizeVar = computedStyle.getPropertyValue('--cell-size').trim();
    const cellSize = parseInt(cellSizeVar) || 60;

    // 2. Calculate Required Width
    const boardGap = 4 * (cols - 1);
    const boardPadding = 24;
    let requiredBoardWidth = (cols * cellSize) + boardGap + boardPadding;

    // Add Scrollbar Width if present
    const scrollbarWidth = boardPanel.offsetWidth - boardPanel.clientWidth;
    requiredBoardWidth += scrollbarWidth;

    // 3. Calculate Available Space
    const windowWidth = window.innerWidth;
    // 80px base + 80px safety buffer to prevent scrolling and add breathability
    const layoutGaps = 160;
    const availableForPanels = windowWidth - requiredBoardWidth - layoutGaps;

    // 4. Calculate Panel Widths
    // "Fit the size" -> Fill available space
    // Base proportions
    const baseLeft = 330;
    const baseRight = 310;
    const totalBase = baseLeft + baseRight;

    // Distribute ALL available space proportionally
    // We can cap it if it gets absurdly large, but "no empty space" implies filling.
    // Let's cap strictly to ensure it doesn't break UI internals (e.g. > 600px might be ugly)
    const scale = availableForPanels / totalBase;

    // Allow expansion up to a reasonable limit (e.g. 1.5x) or full fill?
    // User said "horizontal length ... fit the size of the board ... no empty unused space"
    // I will let it fill completely.

    let newLeft = Math.floor(baseLeft * scale);
    let newRight = Math.floor(baseRight * scale);

    // Safety check: don't go below 0
    newLeft = Math.max(0, newLeft);
    newRight = Math.max(0, newRight);

    // 5. Apply
    playPage.style.setProperty('--left-panel-w', `${newLeft}px`);
    playPage.style.setProperty('--right-panel-w', `${newRight}px`);

    const playGrid = document.querySelector('.play-grid');
    if (playGrid) {
        playGrid.style.setProperty('--left-panel-w', `${newLeft}px`);
        playGrid.style.setProperty('--right-panel-w', `${newRight}px`);
    }

    // Maintain vertical scroll class for potential other uses
    if (boardPanel.scrollHeight > boardPanel.clientHeight) {
        playPage.classList.add('has-vertical-scroll');
    } else {
        playPage.classList.remove('has-vertical-scroll');
    }
}

// Expose globally for app.js navigation and resize triggers
window.checkBoardOverflow = checkBoardOverflow;

// Initial Listener for Resize
window.addEventListener('resize', () => {
    if (window.checkBoardOverflow) checkBoardOverflow();
    if (window.fitSubanagramsBoard) window.fitSubanagramsBoard();
});

// Removed ResizeObserver to prevent infinite rendering loops and layout thrashing.
// Window resize listener is sufficient for board overflow checks.

// Letter values for "Valued Letters" format
const LETTER_VALUES = window.LETTER_VALUES;

function updateBoardCell(cell, r, c, letter, grayed, f, state = null) {
    if (!cell) return;
    
    // Update basic classes (preserving active tile-flash-* class so valid/invalid flashes are never stripped mid-flash)
    const activeFlash = ['tile-flash-blue', 'tile-flash-green', 'tile-flash-red', 'tile-flash-purple'].find(cls => cell.classList.contains(cls));
    cell.className = 'board-cell' + (grayed ? ' grayed' : '') + (activeFlash ? ' ' + activeFlash : '');
    
    // Update dataset for identification
    const prevR = cell.dataset.r;
    const prevC = cell.dataset.c;
    cell.dataset.r = r;
    cell.dataset.c = c;
    if (typeof f !== 'undefined') cell.dataset.f = f;

    // Check if letter OR coordinates OR format changed (to ensure point badges are cleared/added correctly)
    const currentLetter = cell.dataset.letter;
    const currentFormat = cell.dataset.renderedFormat;
    const boardFormat = (state && state.current_board_format) ? state.current_board_format : ((window.lastGameState && window.lastGameState.current_board_format) ? window.lastGameState.current_board_format : 'Normal');
    
    if (currentLetter !== letter || prevR !== String(r) || prevC !== String(c) || currentFormat !== boardFormat || cell.children.length <= 1) {
        cell.dataset.letter = letter;
        cell.dataset.renderedFormat = boardFormat;
        cell.innerHTML = ''; // Fresh start
        
        if (letter.includes('/')) {
            cell.classList.add('dual-letter');
            const [top, bottom] = letter.split('/');
            const container = document.createElement('div');
            container.className = 'dual-letter-container';
            const topEl = document.createElement('span');
            topEl.className = 'letter-content';
            topEl.textContent = (top === 'Q' ? 'QU' : top);
            container.appendChild(topEl);
            const divider = document.createElement('div');
            divider.className = 'dual-divider';
            container.appendChild(divider);
            const bottomEl = document.createElement('span');
            bottomEl.className = 'letter-content';
            bottomEl.textContent = (bottom === 'Q' ? 'QU' : bottom);
            container.appendChild(bottomEl);
            cell.appendChild(container);
        } else {
            const letterSpan = document.createElement('span');
            letterSpan.className = 'letter-content';
            letterSpan.textContent = letter === 'Q' ? 'QU' : letter;
            cell.appendChild(letterSpan);
        }
        
        // Valued Letters support (Points in corner)
        if (boardFormat.toLowerCase().includes('valued') && !letter.includes('/')) {
            const valSpan = document.createElement('span');
            valSpan.className = 'tile-value';
            valSpan.textContent = LETTER_VALUES[letter.toUpperCase()] || 1;
            cell.appendChild(valSpan);
        }

        // Re-inject hitbox
        const hitbox = document.createElement('div');
        hitbox.className = 'cell-hitbox';
        cell.appendChild(hitbox);
        
        // USER REQUEST: If this is the bonus cell, add a persistent star icon to make it "Appear"
        const bonusCell = (state && typeof state.bonus_cell !== 'undefined') ? state.bonus_cell : (window.lastGameState ? window.lastGameState.bonus_cell : null);
        let isBonusMatch = false;
        if (bonusCell) {
            if (Array.isArray(bonusCell)) {
                if (bonusCell.length === 3) {
                    if (typeof f !== 'undefined' && Number(bonusCell[0]) === f && Number(bonusCell[1]) === r && Number(bonusCell[2]) === c) isBonusMatch = true;
                } else if (bonusCell.length === 2) {
                    if (Number(bonusCell[0]) === r && Number(bonusCell[1]) === c) isBonusMatch = true;
                }
            } else if (typeof bonusCell === 'object') {
                if (bonusCell.f !== undefined) {
                    if (typeof f !== 'undefined' && Number(bonusCell.f) === f && Number(bonusCell.r) === r && Number(bonusCell.c) === c) isBonusMatch = true;
                } else if (bonusCell.r !== undefined) {
                    if (Number(bonusCell.r) === r && Number(bonusCell.c) === c) isBonusMatch = true;
                }
            }
        }

        // Tooltip suppression fix
        cell.removeAttribute('title');
        hitbox.removeAttribute('title');
    }

    // Update Special Highlights (Bonus Cell)
    const activeBonusCell = (state && typeof state.bonus_cell !== 'undefined') ? state.bonus_cell : (window.lastGameState ? window.lastGameState.bonus_cell : null);
    let isMatch = false;
    
    if (activeBonusCell) {
        if (Array.isArray(activeBonusCell)) {
            if (activeBonusCell.length === 3) {
                if (typeof f !== 'undefined' && Number(activeBonusCell[0]) === f && Number(activeBonusCell[1]) === r && Number(activeBonusCell[2]) === c) {
                    isMatch = true;
                }
            } else if (activeBonusCell.length === 2) {
                const targetR = Number(activeBonusCell[0]);
                const targetC = Number(activeBonusCell[1]);
                if (targetR === r && targetC === c) {
                    isMatch = true;
                }
            }
        } else if (typeof activeBonusCell === 'object') {
            if (activeBonusCell.f !== undefined) {
                if (typeof f !== 'undefined' && Number(activeBonusCell.f) === f && Number(activeBonusCell.r) === r && Number(activeBonusCell.c) === c) isMatch = true;
            } else if (activeBonusCell.r !== undefined) {
                const targetR = Number(activeBonusCell.r);
                const targetC = Number(activeBonusCell.c);
                if (targetR === r && targetC === c) {
                    isMatch = true;
                }
            }
        }
    }

    // STAR MANAGEMENT: Match the server's is_spec_bonus_fmt rule exactly.
    // scoring.py line 87: is_spec_bonus_fmt = ('bonus' in fmt_lower or 'either' in fmt_lower)
    // Only show the bonus star and highlight when the board format actually awards bonus points.
    // Normal format → no star/highlight (no +3 scored server-side either).
    const existingStar = cell.querySelector('.bonus-star');
    const fmtLower = (boardFormat || '').toLowerCase();
    // scoring.py awards BL whenever a bonus_cell exists (except checkerboard), so mirror that here.
    // PREFACE (#4/#6/#17/#18): the bonus star appears ONLY in the "Bonus Letter" format.
    const isBonusLetterFormat = fmtLower.includes('bonus letter') || fmtLower.trim() === 'bonus';
    if (isMatch && isBonusLetterFormat && !existingStar) {
        const star = document.createElement('span');
        star.className = 'bonus-star';
        star.textContent = '★';
        cell.appendChild(star);
    } else if ((!isMatch || !isBonusLetterFormat) && existingStar) {
        existingStar.remove();
    }

    // Apply bonus-highlight background only when the format awards bonus points.
    // Also highlight split-letter cells in "either" format.
    if (isMatch && isBonusLetterFormat) {
        cell.classList.add('bonus-highlight');
    } else if (letter.includes('/')) {
        cell.classList.add('bonus-highlight');
    } else {
        cell.classList.remove('bonus-highlight');
    }

    // Apply Density (This is the DYNAMIC part!)
    applyDensityToCell(cell, r, c, f, state);
}

function applyDensityToCell(cell, r = null, c = null, f = null, state = null) {
    if (r === null || r === undefined) r = parseInt(cell.dataset.r);
    if (c === null || c === undefined) c = parseInt(cell.dataset.c);
    if (f === null || f === undefined) f = cell.dataset.f !== undefined ? parseInt(cell.dataset.f) : undefined;
    const densityData = (state && state.cell_density) ? state.cell_density : (window.lastGameState && window.lastGameState.cell_density);
    const hasDensityData = densityData && Array.isArray(densityData) && densityData.length > 0;
    const boardFormat = (state && state.current_board_format) ? state.current_board_format : (window.lastGameState && window.lastGameState.current_board_format) || 'Normal';
    const isDensityMode = boardFormat.toLowerCase().includes('density');

    // USER REQUEST: If this is the bonus cell or has celebratory flash highlights,
    // do NOT apply density shading to the background.
    // The highlight styles must take absolute precedence.
    const isSpecialHighlight = cell.classList.contains('bonus-highlight') ||
                               cell.classList.contains('tile-flash-blue') ||
                               cell.classList.contains('tile-flash-green') ||
                               cell.classList.contains('tile-flash-red') ||
                               cell.classList.contains('tile-flash-purple');
                               
    if (isSpecialHighlight) {
        cell.style.removeProperty('background');
        cell.style.removeProperty('background-color');
        cell.style.removeProperty('color');
        cell.style.removeProperty('box-shadow');
        cell.style.removeProperty('outline');
        cell.style.removeProperty('transition');
        cell.classList.remove('is-density');
        return;
    }

    if (hasDensityData && isDensityMode) {
         cell.classList.add('is-density');
         const grid = densityData;
         let maxD = (state && state.max_cell_density) || (window.lastGameState && window.lastGameState.max_cell_density) || 0;
         if (!maxD && grid && Array.isArray(grid)) {
             for (let r_idx of grid) {
                 if (Array.isArray(r_idx)) {
                     for (let v_idx of r_idx) {
                         if (Array.isArray(v_idx)) {
                             for (let sub_v of v_idx) if (typeof sub_v === 'number' && sub_v > maxD) maxD = sub_v;
                         } else if (typeof v_idx === 'number' && v_idx > maxD) {
                             maxD = v_idx;
                         }
                     }
                 }
             }
         }
         maxD = Math.max(1, maxD);
         let cur = -1;
         
         if (typeof f !== 'undefined' && grid[f] && grid[f][r]) {
             cur = grid[f][r][c];
         } else if (grid[r]) {
             cur = grid[r][c];
         }
         
         let hslColor, textColor, grayLightness;
         if (cur === 0) {
             grayLightness = 100;
             hslColor = '#ffffff';
             textColor = '#000000';
         } else if (cur > 0) {
             const ratio = Math.max(0, Math.min(1, cur / maxD));
             // Linear range based on remaining words: 20% (darkest) to 97% (almost white until 0 remaining words)
             grayLightness = Math.min(97, Math.max(20, Math.round(100 - (ratio * 80))));
             hslColor = `hsl(0, 0%, ${grayLightness}%)`;
             textColor = (grayLightness <= 55) ? '#ffffff' : '#000000';
         }

         if (cur >= 0) {
             // Trigger animation if density changed
             const lastD = cell.dataset.lastD;
             if (lastD !== undefined && Number(lastD) !== cur) {
                 cell.classList.remove('cell-lightened');
                 void cell.offsetWidth; // Trigger reflow
                 cell.classList.add('cell-lightened');
             }
             cell.dataset.lastD = cur;

             // Keep tile shades on the board firmly in place:
             // The background and text color stay consistent and are never stripped during typing
             cell.style.setProperty('background', hslColor, 'important');
             cell.style.setProperty('background-color', hslColor, 'important');
             cell.style.setProperty('color', textColor, 'important');
             cell.style.setProperty('transition', 'background 0.4s ease, color 0.4s ease', 'important');

             // Selection & typing highlights are shown via crisp outline / ring overlays,
             // leaving the tile shade underneath completely undisturbed
             if (cell.classList.contains('typing-highlight')) {
                 cell.style.setProperty('box-shadow', 'inset 0 0 0 3px #ffcc00, 0 0 14px rgba(255, 204, 0, 0.7)', 'important');
                 cell.style.setProperty('outline', '2px solid #ffffff', 'important');
             } else if (cell.classList.contains('selected') || cell.classList.contains('current')) {
                 cell.style.setProperty('box-shadow', 'inset 0 0 0 3px #3b82f6, 0 0 14px rgba(59, 130, 246, 0.7)', 'important');
                 cell.style.setProperty('outline', '2px solid #ffffff', 'important');
             } else if (cell.classList.contains('review-highlight') || cell.classList.contains('intermission-highlight')) {
                 cell.style.setProperty('box-shadow', 'inset 0 0 0 3px #ffd700, 0 0 16px rgba(255, 215, 0, 0.8)', 'important');
                 cell.style.setProperty('outline', '2px solid #ffffff', 'important');
             } else {
                 cell.style.removeProperty('outline');
                 if (cur === 0) {
                     cell.style.setProperty('box-shadow', 'inset 0 0 10px rgba(0,0,0,0.1)', 'important');
                 } else {
                     cell.style.removeProperty('box-shadow');
                 }
             }
         }
    } else if (isDensityMode) {
        // We have no density data BUT we are in density mode. 
        // Do NOT clear the style yet - wait for a state that has it.
        // This prevents the "brief flickers" during heartbeats.
    } else {
        // Reset ONLY if we are truly no longer in density format
        cell.classList.remove('is-density');
        cell.style.removeProperty('background');
        cell.style.removeProperty('background-color');
        cell.style.removeProperty('color');
        cell.style.removeProperty('box-shadow');
        cell.style.removeProperty('outline');
        cell.style.removeProperty('transition');
        delete cell.dataset.lastD;
    }
}

function createBoardCell(r, c, letter, grayed, f, state = null) {
    const cell = document.createElement('div');
    cell.dataset.letter = letter;
    updateBoardCell(cell, r, c, letter, grayed, f, state);
    return cell;
}

let bounceBalls = [];
let bounceAnimationId = null;

function startBounceFormat() {
    const boardEl = document.getElementById('game-board');
    if (!boardEl) return;
    
    // Ensure boardEl has position: relative
    boardEl.style.position = 'relative';

    // Number of balls based on board parameters: exactly 10 balls per 16 tiles
    const rows = window.lastGameState && window.lastGameState.board ? window.lastGameState.board.length : 4;
    const cols = window.lastGameState && window.lastGameState.board && window.lastGameState.board[0] ? window.lastGameState.board[0].length : 4;
    const count = Math.round((rows * cols * 10) / 16);

    // If bounce balls are ALREADY active on the board, keep them bouncing without reset/removal!
    const existingBallsOnDOM = boardEl.querySelectorAll('.bounce-ball');
    if (bounceBalls.length === count && existingBallsOnDOM.length === count && bounceAnimationId) {
        return;
    }

    stopBounceFormat();
    
    // Determine cell size
    const cell = boardEl.querySelector('.board-cell');
    const cellSize = cell ? cell.offsetWidth : 60;
    
    const colors = [
        'radial-gradient(circle at 30% 30%, #a855f7 0%, #7e22ce 60%, #581c87 100%)', // Glossy Purple
        'radial-gradient(circle at 30% 30%, #22d3ee 0%, #0891b2 60%, #155e75 100%)', // Glossy Cyan
        'radial-gradient(circle at 30% 30%, #f472b6 0%, #db2777 60%, #9d174d 100%)', // Glossy Pink
        'radial-gradient(circle at 30% 30%, #fde047 0%, #ca8a04 60%, #854d0e 100%)', // Glossy Yellow
        'radial-gradient(circle at 30% 30%, #34d399 0%, #059669 60%, #064e3b 100%)', // Glossy Emerald
    ];
    
    // Create balls
    for (let i = 0; i < count; i++) {
        const ball = document.createElement('div');
        ball.className = 'bounce-ball';
        
        // Size with respect to board parameters (cell size)
        // Let's make size random between 1.0x and 1.4x the cell size!
        const sizeMultiplier = 1.0 + Math.random() * 0.4;
        const size = cellSize * sizeMultiplier;
        
        ball.style.cssText = `
            position: absolute;
            top: 0;
            left: 0;
            width: ${size}px;
            height: ${size}px;
            border-radius: 50%;
            background: ${colors[i % colors.length]};
            pointer-events: none;
            z-index: 10;
            will-change: transform;
            filter: drop-shadow(0 6px 12px rgba(0,0,0,0.45));
        `;
        
        boardEl.appendChild(ball);
        
        // Random initial position inside board
        // Use offsetWidth/offsetHeight (intrinsic size) not getBoundingClientRect
        // because getBoundingClientRect returns viewport-relative coords which change with scroll
        const boardW = boardEl.offsetWidth;
        const boardH = boardEl.offsetHeight;
        const maxX = Math.max(20, boardW - size);
        const maxY = Math.max(20, boardH - size);
        const x = Math.random() * maxX;
        const y = Math.random() * maxY;
        
        // Progressive speeds based on Bounce multiplier:
        // 1x: low (1.5 to 3.5), 2x: medium (4.5 to 7.5), 3x: high (8.5 to 13.5)
        const bFormat = (window.lastGameState && window.lastGameState.current_board_format) || 'Bounce 1x';
        let speedMin = 1.5;
        let speedRange = 2.0;
        if (bFormat.toLowerCase().includes('3x')) {
            speedMin = 8.5;
            speedRange = 5.0;
        } else if (bFormat.toLowerCase().includes('2x')) {
            speedMin = 4.5;
            speedRange = 3.0;
        }

        const angle = Math.random() * Math.PI * 2;
        const speed = speedMin + Math.random() * speedRange;
        const vx = Math.cos(angle) * speed;
        const vy = Math.sin(angle) * speed;
        
        bounceBalls.push({ el: ball, x, y, vx, vy, size });
    }
    
    // Animation loop
    function updatePhysics() {
        const boardEl = document.getElementById('game-board');
        if (!boardEl) return;
        
        // Use offsetWidth/offsetHeight — these reflect the element's intrinsic layout size
        // and are unaffected by scroll position, unlike getBoundingClientRect()
        const boardW = boardEl.offsetWidth;
        const boardH = boardEl.offsetHeight;
        if (boardW === 0 || boardH === 0) {
            bounceAnimationId = requestAnimationFrame(updatePhysics);
            return;
        }
        
        bounceBalls.forEach(b => {
            b.x += b.vx;
            b.y += b.vy;
            
            const maxX = boardW - b.size;
            const maxY = boardH - b.size;
            
            // Bounce off left/right
            if (b.x <= 0) {
                b.x = 0;
                b.vx = Math.abs(b.vx);
            } else if (b.x >= maxX) {
                b.x = maxX;
                b.vx = -Math.abs(b.vx);
            }
            
            // Bounce off top/bottom
            if (b.y <= 0) {
                b.y = 0;
                b.vy = Math.abs(b.vy);
            } else if (b.y >= maxY) {
                b.y = maxY;
                b.vy = -Math.abs(b.vy);
            }
            
            // Apply transform for performance
            b.el.style.transform = `translate3d(${b.x}px, ${b.y}px, 0)`;
        });
        
        bounceAnimationId = requestAnimationFrame(updatePhysics);
    }
    
    bounceAnimationId = requestAnimationFrame(updatePhysics);
}

function stopBounceFormat() {
    if (bounceAnimationId) {
        cancelAnimationFrame(bounceAnimationId);
        bounceAnimationId = null;
    }
    
    const existingBalls = document.querySelectorAll('.bounce-ball');
    existingBalls.forEach(el => el.remove());
    bounceBalls = [];
}

function startRotatingLetters() {
    if (window.rotatingLettersInterval) clearInterval(window.rotatingLettersInterval);
    
    // Initial rotation
    rotateLettersRandomly();
    
    window.rotatingLettersInterval = setInterval(() => {
        rotateLettersRandomly();
    }, 4000); // Rotate every 4 seconds
}

function rotateLettersRandomly() {
    const letters = document.querySelectorAll('.board-cell .letter-content');
    letters.forEach(el => {
        const angles = [0, 90, 180, 270];
        const angle = angles[Math.floor(Math.random() * angles.length)];
        el.style.transform = `rotate(${angle}deg)`;
        el.style.transition = 'transform 0.5s ease'; // Smooth rotation
        el.style.display = 'inline-block'; // Ensure transform works on spans!
    });
}

function stopRotatingLetters() {
    if (window.rotatingLettersInterval) {
        clearInterval(window.rotatingLettersInterval);
        window.rotatingLettersInterval = null;
    }
    // Reset rotations
    const letters = document.querySelectorAll('.board-cell .letter-content');
    letters.forEach(el => {
        el.style.transform = '';
        el.style.transition = '';
    });
}

function isSubanagramsActive() {
    const state = window.lastGameState;
    if (state && (state.game_type === 'subanagrams' || (state.room_id && String(state.room_id).includes('subanagrams')))) return true;
    if (document.body && document.body.classList.contains('is-subanagrams')) return true;
    const boardEl = document.getElementById('game-board');
    if (boardEl && boardEl.classList.contains('is-subanagrams-board')) return true;
    if (state && state.board && Array.isArray(state.board) && state.board.length === 1 && Array.isArray(state.board[0]) && state.board[0].length >= 6) return true;
    return false;
}

function highlightSubanagramsInput(typedText) {
    if (!isSubanagramsActive()) return false;

    const boardEl = document.getElementById('game-board');
    if (!boardEl) return false;

    const cells = Array.from(boardEl.querySelectorAll('.board-cell'));
    if (cells.length === 0) return false;

    const isEnabled = !(window.userSettings && window.userSettings.highlight_typing === false);
    if (!isEnabled) {
        cells.forEach(c => {
            c.classList.remove('typing-highlight');
            if (typeof applyDensityToCell === 'function') applyDensityToCell(c);
        });
        return true;
    }

    const text = (typedText !== undefined && typedText !== null) ? String(typedText).trim().toUpperCase() : '';

    // If text is empty, immediately clear all typing highlights and selection
    if (!text) {
        cells.forEach(c => {
            c.classList.remove('typing-highlight', 'selected', 'current');
            if (typeof applyDensityToCell === 'function') applyDensityToCell(c);
        });
        if (typeof mouseState !== 'undefined' && mouseState && !mouseState.isDown) {
            mouseState.selectedPath = [];
            mouseState.visitedCells = new Set();
        }
        return true;
    }

    // Match typed letters against board cells in DOM order (1-to-1 matching without reusing cells)
    const usedIndices = new Set();
    const matchedCells = [];
    let i = 0;
    while (i < text.length) {
        let matchIdx = -1;
        let matchLen = 1;
        
        // Handle QU sequence
        if (text.substring(i, i + 2) === 'QU') {
            for (let c = 0; c < cells.length; c++) {
                if (!usedIndices.has(c)) {
                    const l = (cells[c].dataset.letter || (cells[c].textContent || '')).toUpperCase().trim();
                    if (l === 'Q' || l === 'QU') {
                        matchIdx = c;
                        matchLen = 2;
                        break;
                    }
                }
            }
        }
        
        // Handle single character
        if (matchIdx === -1) {
            const ch = text[i];
            for (let c = 0; c < cells.length; c++) {
                if (!usedIndices.has(c)) {
                    const l = (cells[c].dataset.letter || (cells[c].textContent || '')).toUpperCase().trim();
                    if (l === ch || (ch === 'Q' && l === 'QU')) {
                        matchIdx = c;
                        matchLen = 1;
                        break;
                    }
                }
            }
        }

        if (matchIdx !== -1) {
            usedIndices.add(matchIdx);
            matchedCells.push(cells[matchIdx]);
            i += matchLen;
        } else {
            // Character does not match any unused tile on rack
            i += 1;
        }
    }

    // Apply typing-highlight & selected classes to matched cells, remove from unmatched
    cells.forEach(c => {
        if (matchedCells.includes(c)) {
            c.classList.add('typing-highlight', 'selected');
            c.classList.remove('current');
        } else {
            c.classList.remove('typing-highlight', 'selected', 'current');
        }
        if (typeof applyDensityToCell === 'function') applyDensityToCell(c);
    });

    // Synchronize mouseState so Enter-key submission and Enter button submission know the selected path
    if (typeof mouseState !== 'undefined' && mouseState && !mouseState.isDown) {
        mouseState.selectedPath = matchedCells.map(c => ({
            row: parseInt(c.dataset.r || 0, 10),
            col: parseInt(c.dataset.c || 0, 10),
            letter: c.dataset.letter || '',
            face: null
        }));
        mouseState.visitedCells = new Set(matchedCells.map(c => `${c.dataset.r || 0},${c.dataset.c || 0}`));
        mouseState.isBoardTileSelection = false;
    }

    return true;
}

/**
 * Finds if a word can be formed on the board and returns the path of coordinates.
 * Supports the "Q" tile representing "QU".
 */
function findWordPathOnBoard(word, board, targetCoord = null) {
    if (!word || !board) return null;
    const rows = board.length;
    if (rows === 0) return null;
    const cols = board[0].length;
    const upperWord = word.toUpperCase();

    if (isSubanagramsActive() || (board && board.length === 1 && Array.isArray(board[0]))) {
        const boardEl = document.getElementById('game-board');
        const domCells = boardEl ? Array.from(boardEl.querySelectorAll('.board-cell')) : [];
        const seq = (domCells.length > 0)
            ? domCells.map(c => (c.dataset.letter || (c.textContent || '')).trim())
            : ((board && board[0]) ? board[0] : []);
        const used = new Set();
        const path = [];
        let i = 0;
        let possible = true;
        while (i < upperWord.length) {
            let foundIdx = -1;
            let matchLen = 1;
            if (upperWord.substring(i, i + 2) === 'QU') {
                for (let c = 0; c < seq.length; c++) {
                    if (!used.has(c) && (String(seq[c]).toUpperCase() === 'Q' || String(seq[c]).toUpperCase() === 'QU')) {
                        foundIdx = c;
                        matchLen = 2;
                        break;
                    }
                }
            }
            if (foundIdx === -1) {
                const ch = upperWord[i];
                for (let c = 0; c < seq.length; c++) {
                    if (!used.has(c) && (String(seq[c]).toUpperCase() === ch || (ch === 'Q' && String(seq[c]).toUpperCase() === 'QU'))) {
                        foundIdx = c;
                        matchLen = 1;
                        break;
                    }
                }
            }
            if (foundIdx !== -1) {
                used.add(foundIdx);
                const colCoord = (domCells[foundIdx] && domCells[foundIdx].dataset.c !== undefined)
                    ? parseInt(domCells[foundIdx].dataset.c, 10)
                    : foundIdx;
                path.push({ r: 0, c: colCoord });
                i += matchLen;
            } else {
                possible = false;
                break;
            }
        }
        return possible ? path : null;
    }

    // Identify all potential bonus coordinates
    const specialCoords = new Set();
    
    // 1. Add Either/Or tiles directly from the current board
    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            if (board[r][c] && board[r][c].includes('/')) {
                specialCoords.add(`${r},${c}`);
            }
        }
    }

    // 2. Add transposed/untransposed bonus letter coordinate (only if explicitly targeted or format is Bonus Letter)
    let bc = targetCoord;
    if (!bc) {
        const curFmt = ((window.lastGameState && window.lastGameState.current_board_format) || '').toLowerCase();
        const isBonusLetterFormat = curFmt.includes('bonus letter') || curFmt.trim() === 'bonus';
        if (isBonusLetterFormat) {
            bc = (window.lastGameState && window.lastGameState.bonus_cell) ? window.lastGameState.bonus_cell : null;
        }
    }
    if (bc) {
        if (Array.isArray(bc)) {
            if (bc.length === 2) {
                const targetR = Number(bc[0]);
                const targetC = Number(bc[1]);
                specialCoords.add(`${targetR},${targetC}`);
            }
        } else if (typeof bc === 'object') {
            if (bc.r !== undefined) {
                const targetR = Number(bc.r);
                const targetC = Number(bc.c);
                specialCoords.add(`${targetR},${targetC}`);
            }
        }
    }

    function dfs(r, c, index, currentPath, visited, hasHitTarget) {
        if (r < 0 || r >= rows || c < 0 || c >= cols) return null;
        if (visited.has(`${r},${c}`)) return null;

        const cellValue = board[r][c].toUpperCase();
        const letters = cellValue.includes('/') ? cellValue.split('/') : [cellValue];
        let matchOptions = [];

        for (const char of letters) {
            if (char === 'Q' || char === 'QU') {
                if (upperWord.substring(index, index + 2) === 'QU') {
                    matchOptions.push(2);
                    matchOptions.push(1);
                    break;
                } else if (upperWord[index] === 'Q') {
                    matchOptions.push(1);
                    break;
                }
            } else if (char.length > 1) {
                if (upperWord.substring(index, index + char.length) === char) {
                    matchOptions.push(char.length);
                    break;
                }
            } else if (upperWord[index] === char) {
                matchOptions.push(1);
                break;
            }
        }

        if (matchOptions.length === 0) return null;

        const newVisited = new Set(visited);
        newVisited.add(`${r},${c}`);
        const newPath = [...currentPath, { r, c }];
        
        let nowHit = hasHitTarget || specialCoords.has(`${r},${c}`);

        for (const matchLength of matchOptions) {
            const nextIndex = index + matchLength;
            if (nextIndex >= upperWord.length) {
                if (specialCoords.size > 0 && !nowHit) continue;
                return newPath;
            }

            // Try directions
            for (let dr = -1; dr <= 1; dr++) {
                for (let dc = -1; dc <= 1; dc++) {
                    if (dr === 0 && dc === 0) continue;
                    const result = dfs(r + dr, c + dc, nextIndex, newPath, newVisited, nowHit);
                    if (result) return result;
                }
            }
        }
        return null;
    }

    // Try starting from all possible cells to find a path that hits a special tile
    if (specialCoords.size > 0) {
        for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
                const path = dfs(r, c, 0, [], new Set(), false);
                if (path) return path;
            }
        }
    }
    
    // If no bonus-hitting path found or no special tiles, fallback to finding ANY valid path
    function dfsBasic(r, c, index, currentPath, visited) {
        if (r < 0 || r >= rows || c < 0 || c >= cols) return null;
        if (visited.has(`${r},${c}`)) return null;
        const cellValue = board[r][c].toUpperCase();
        const letters = cellValue.includes('/') ? cellValue.split('/') : [cellValue];
        let matchOptions = [];
        for (const char of letters) {
            if (char === 'Q' || char === 'QU') {
                if (upperWord.substring(index, index + 2) === 'QU') {
                    matchOptions.push(2);
                    matchOptions.push(1);
                    break;
                } else if (upperWord[index] === 'Q') {
                    matchOptions.push(1);
                    break;
                }
            } else if (char.length > 1) {
                if (upperWord.substring(index, index + char.length) === char) {
                    matchOptions.push(char.length);
                    break;
                }
            } else if (upperWord[index] === char) {
                matchOptions.push(1);
                break;
            }
        }
        if (matchOptions.length === 0) return null;
        const newVisited = new Set(visited);
        newVisited.add(`${r},${c}`);
        const newPath = [...currentPath, { r, c }];

        for (const matchLength of matchOptions) {
            const nextIndex = index + matchLength;
            if (nextIndex >= upperWord.length) return newPath;
            for (let dr = -1; dr <= 1; dr++) {
                for (let dc = -1; dc <= 1; dc++) {
                    if (dr === 0 && dc === 0) continue;
                    const result = dfsBasic(r + dr, c + dc, nextIndex, newPath, newVisited);
                    if (result) return result;
                }
            }
        }
        return null;
    }

    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            const result = dfsBasic(r, c, 0, [], new Set());
            if (result) return result;
        }
    }
    return null;
}

window.findWordPathOnCube = function(word, board, targetCoord = null) {
    if (!word || !board || board.length !== 6) return null;
    const upperWord = word.toUpperCase();

    // Identify all potential bonus coordinates on this 3D board
    const specialCoords = new Set();
    
    // 1. Add Either/Or tiles directly from the current board
    for (let f = 0; f < 6; f++) {
        for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
                if (board[f][r][c] && board[f][r][c].includes('/')) {
                    specialCoords.add(`${f},${r},${c}`);
                }
            }
        }
    }

    // 2. Add bonus letter coordinate
    let bc = targetCoord;
    if (!bc) {
        bc = (window.lastGameState && window.lastGameState.bonus_cell) ? window.lastGameState.bonus_cell : null;
    }
    if (bc && Array.isArray(bc) && bc.length === 3) {
        specialCoords.add(`${bc[0]},${bc[1]},${bc[2]}`);
    } else if (bc && typeof bc === 'object' && bc.f !== undefined) {
        specialCoords.add(`${bc.f},${bc.r},${bc.c}`);
    }

    function getCubeNeighbors(f, r, c) {
        const res = [];
        for (let dr = -1; dr <= 1; dr++) {
            for (let dc = -1; dc <= 1; dc++) {
                if (dr === 0 && dc === 0) continue;
                const nr = r + dr, nc = c + dc;
                if (nr >= 0 && nr < 3 && nc >= 0 && nc < 3) res.push({ f, r: nr, c: nc });
            }
        }
        // Simplifiedインターフェース neighbors (matching board_generator.py logic)
        if (f === 0) {
            if (r === 0) res.push({ f: 4, r: 2, c }, { f: 4, r: 2, c: c - 1 }, { f: 4, r: 2, c: c + 1 });
            if (r === 2) res.push({ f: 5, r: 0, c }, { f: 5, r: 0, c: c - 1 }, { f: 5, r: 0, c: c + 1 });
            if (c === 0) res.push({ f: 2, r, c: 2 }, { f: 2, r: r - 1, c: 2 }, { f: 2, r: r + 1, c: 2 });
            if (c === 2) res.push({ f: 3, r, c: 0 }, { f: 3, r: r - 1, c: 0 }, { f: 3, r: r + 1, c: 0 });
        } else if (f === 1) {
            if (r === 0) res.push({ f: 4, r: 0, c: 2 - c }, { f: 4, r: 0, c: 2 - (c - 1) }, { f: 4, r: 0, c: 2 - (c + 1) });
            if (r === 2) res.push({ f: 5, r: 2, c: 2 - c }, { f: 5, r: 2, c: 2 - (c - 1) }, { f: 5, r: 2, c: 2 - (c + 1) });
            if (c === 0) res.push({ f: 3, r, c: 2 }, { f: 3, r: r - 1, c: 2 }, { f: 3, r: r + 1, c: 2 });
            if (c === 2) res.push({ f: 2, r, c: 0 }, { f: 2, r: r - 1, c: 0 }, { f: 2, r: r + 1, c: 0 });
        } else if (f === 2) {
            if (r === 0) res.push({ f: 4, r: c, c: 0 }, { f: 4, r: c - 1, c: 0 }, { f: 4, r: c + 1, c: 0 });
            if (r === 2) res.push({ f: 5, r: 2 - c, c: 0 }, { f: 5, r: 2 - (c - 1), c: 0 }, { f: 5, r: 2 - (c + 1), c: 0 });
            if (c === 0) res.push({ f: 1, r, c: 2 }, { f: 1, r: r - 1, c: 2 }, { f: 1, r: r + 1, c: 2 });
            if (c === 2) res.push({ f: 0, r, c: 0 }, { f: 0, r: r - 1, c: 0 }, { f: 0, r: r + 1, c: 0 });
        } else if (f === 3) {
            if (r === 0) res.push({ f: 4, r: 2 - c, c: 2 }, { f: 4, r: 2 - (c - 1), c: 2 }, { f: 4, r: 2 - (c + 1), c: 2 });
            if (r === 2) res.push({ f: 5, r: c, c: 2 }, { f: 5, r: c - 1, c: 2 }, { f: 5, r: c + 1, c: 2 });
            if (c === 0) res.push({ f: 0, r, c: 2 }, { f: 0, r: r - 1, c: 2 }, { f: 0, r: r + 1, c: 2 });
            if (c === 2) res.push({ f: 1, r, c: 0 }, { f: 1, r: r - 1, c: 0 }, { f: 1, r: r + 1, c: 0 });
        } else if (f === 4) {
            if (r === 0) res.push({ f: 1, r: 0, c: 2 - c }, { f: 1, r: 0, c: 2 - (c - 1) }, { f: 1, r: 0, c: 2 - (c + 1) });
            if (r === 2) res.push({ f: 0, r: 0, c }, { f: 0, r: 0, c: c - 1 }, { f: 0, r: 0, c: c + 1 });
            if (c === 0) res.push({ f: 2, r: 0, c: r }, { f: 2, r: 0, c: r - 1 }, { f: 2, r: 0, c: r + 1 });
            if (c === 2) res.push({ f: 3, r: 0, c: 2 - r }, { f: 3, r: 0, c: 2 - (r - 1) }, { f: 3, r: 0, c: 2 - (r + 1) });
        } else if (f === 5) {
            if (r === 0) res.push({ f: 0, r: 2, c }, { f: 0, r: 2, c: c - 1 }, { f: 0, r: 2, c: c + 1 });
            if (r === 2) res.push({ f: 1, r: 2, c: 2 - c }, { f: 1, r: 2, c: 2 - (c - 1) }, { f: 1, r: 2, c: 2 - (c + 1) });
            if (c === 0) res.push({ f: 2, r: 2, c: 2 - r }, { f: 2, r: 2, c: 2 - (r - 1) }, { f: 2, r: 2, c: 2 - (r + 1) });
            if (c === 2) res.push({ f: 3, r: 2, c: r }, { f: 3, r: 2, c: r - 1 }, { f: 3, r: 2, c: r + 1 });
        }
        return res.filter(n => n.f >= 0 && n.f < 6 && n.r >= 0 && n.r < 3 && n.c >= 0 && n.c < 3);
    }

    function dfs(f, r, c, index, currentPath, visited, hasHitTarget) {
        if (index >= upperWord.length) return currentPath;
        if (visited.has(`${f},${r},${c}`)) return null;

        const cellValue = board[f][r][c].toUpperCase();
        const letters = cellValue.includes('/') ? cellValue.split('/') : [cellValue];
        let matchOptions = [];
        for (const char of letters) {
            if (char === 'Q' || char === 'QU') {
                if (upperWord.substring(index, index + 2) === 'QU') {
                    matchOptions.push(2);
                    matchOptions.push(1);
                    break;
                } else if (upperWord[index] === 'Q') {
                    matchOptions.push(1);
                    break;
                }
            } else if (char.length > 1) {
                if (upperWord.substring(index, index + char.length) === char) {
                    matchOptions.push(char.length);
                    break;
                }
            } else if (upperWord[index] === char) {
                matchOptions.push(1);
                break;
            }
        }

        if (matchOptions.length === 0) return null;

        const newVisited = new Set(visited);
        newVisited.add(`${f},${r},${c}`);
        const newPath = [...currentPath, { f, r, c }];

        let nowHit = hasHitTarget || specialCoords.has(`${f},${r},${c}`);

        for (const matchLength of matchOptions) {
            const nextIndex = index + matchLength;
            if (nextIndex >= upperWord.length) {
                if (specialCoords.size > 0 && !nowHit) continue;
                return newPath;
            }

            for (const n of getCubeNeighbors(f, r, c)) {
                const result = dfs(n.f, n.r, n.c, nextIndex, newPath, newVisited, nowHit);
                if (result) return result;
            }
        }
        return null;
    }

    // Try starting from all possible cells to find a path that hits a special coordinate
    if (specialCoords.size > 0) {
        for (let f = 0; f < 6; f++) {
            for (let r = 0; r < 3; r++) {
                for (let c = 0; c < 3; c++) {
                    const path = dfs(f, r, c, 0, [], new Set(), false);
                    if (path) return path;
                }
            }
        }
    }

    // Fallback to standard DFS
    function dfsBasic(f, r, c, index, currentPath, visited) {
        if (index >= upperWord.length) return currentPath;
        if (visited.has(`${f},${r},${c}`)) return null;

        const cellValue = board[f][r][c].toUpperCase();
        const letters = cellValue.includes('/') ? cellValue.split('/') : [cellValue];
        let matchOptions = [];
        for (const char of letters) {
            if (char === 'Q' || char === 'QU') {
                if (upperWord.substring(index, index + 2) === 'QU') {
                    matchOptions.push(2);
                    matchOptions.push(1);
                    break;
                } else if (upperWord[index] === 'Q') {
                    matchOptions.push(1);
                    break;
                }
            } else if (char.length > 1) {
                if (upperWord.substring(index, index + char.length) === char) {
                    matchOptions.push(char.length);
                    break;
                }
            } else if (upperWord[index] === char) {
                matchOptions.push(1);
                break;
            }
        }

        if (matchOptions.length === 0) return null;

        const newVisited = new Set(visited);
        newVisited.add(`${f},${r},${c}`);
        const newPath = [...currentPath, { f, r, c }];

        for (const matchLength of matchOptions) {
            const nextIndex = index + matchLength;
            if (nextIndex >= upperWord.length) return newPath;

            for (const n of getCubeNeighbors(f, r, c)) {
                const result = dfsBasic(n.f, n.r, n.c, nextIndex, newPath, newVisited);
                if (result) return result;
            }
        }
        return null;
    }

    for (let f = 0; f < 6; f++) {
        for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
                const path = dfsBasic(f, r, c, 0, [], new Set());
                if (path) return path;
            }
        }
    }
    return null;
}

/**
 * Normalizes coordinates from solvers or pre-calculated path dictionaries.
 * Accepts [{r, c}], [{f, r, c}], [[r, c]], or [[f, r, c]].
 */
function normalizePathCoords(rawPath) {
    if (!Array.isArray(rawPath)) return null;
    const res = [];
    for (let i = 0; i < rawPath.length; i++) {
        const coord = rawPath[i];
        let r, c, f = undefined;
        if (Array.isArray(coord)) {
            if (coord.length >= 3) {
                f = coord[0];
                r = coord[1];
                c = coord[2];
            } else if (coord.length === 2) {
                r = coord[0];
                c = coord[1];
            }
        } else if (typeof coord === 'object' && coord !== null) {
            r = coord.r !== undefined ? coord.r : coord.row;
            c = coord.c !== undefined ? coord.c : coord.col;
            if (coord.f !== undefined) f = coord.f;
            else if (coord.face !== undefined) f = coord.face;
        }
        if (r !== undefined && c !== undefined) {
            res.push({
                r: Number(r),
                c: Number(c),
                f: f !== undefined ? Number(f) : undefined
            });
        }
    }
    return res;
}
window.normalizePathCoords = normalizePathCoords;

/**
 * Resolves the path of coordinates for a word during review / intermission.
 * Checks pre-computed solved paths (preserving bonus coordinates) before falling back to DFS.
 */
function getReviewWordPath(word, board, state) {
    if (!word) return null;
    const cleanWord = String(word).trim().toUpperCase();
    const st = state || window.lastGameState;

    // 1. Check pre-solved dictionary paths first (preserves bonus coordinates and exact game paths)
    if (st) {
        const pathsMap = (st.state === 'intermission' || st.state === 'waiting')
            ? (st.previous_all_words_paths || st.all_words_paths || {})
            : (st.all_words_paths || {});
        if (pathsMap && pathsMap[cleanWord]) {
            const normalized = normalizePathCoords(pathsMap[cleanWord]);
            if (normalized && normalized.length > 0) return normalized;
        }
    }

    // 2. Fall back to DFS solver on the board
    const b = board || (st ? (st.previous_board && (st.state === 'intermission' || st.state === 'waiting') ? st.previous_board : st.board) : null);
    if (!b) return null;

    const is3D = b.length === 6 && Array.isArray(b[0]) && Array.isArray(b[0][0]);
    const solved = is3D ? (typeof findWordPathOnCube === 'function' ? findWordPathOnCube(cleanWord, b) : null)
                        : (typeof findWordPathOnBoard === 'function' ? findWordPathOnBoard(cleanWord, b) : null);
    return normalizePathCoords(solved);
}
window.getReviewWordPath = getReviewWordPath;

window._reviewHighlightTimeouts = window._reviewHighlightTimeouts || [];
window._isReviewAnimating = false;
window._activeReviewWord = null;

function clearReviewPathTimeouts() {
    if (Array.isArray(window._reviewHighlightTimeouts)) {
        window._reviewHighlightTimeouts.forEach(id => clearTimeout(id));
        window._reviewHighlightTimeouts = [];
    }
    window._isReviewAnimating = false;
}
window.clearReviewPathTimeouts = clearReviewPathTimeouts;

function animateReviewWordPath(cleanWord) {
    clearReviewPathTimeouts();

    // Clear existing review highlights
    document.querySelectorAll('.board-cell.review-highlight').forEach(cell => {
        cell.classList.remove('review-highlight');
    });

    if (!cleanWord) {
        window._activeReviewWord = null;
        window._lastAnimatedReviewWord = null;
        return;
    }

    const path = getReviewWordPath(cleanWord, null, window.lastGameState);
    if (!path || path.length === 0) {
        window._activeReviewWord = cleanWord;
        window._lastAnimatedReviewWord = cleanWord;
        return;
    }

    window._isReviewAnimating = true;
    window._activeReviewWord = cleanWord;
    window._lastAnimatedReviewWord = cleanWord;

    const stepDelay = 85; // ms per tile for clear, visible sequential tracing

    path.forEach((coord, index) => {
        const tid = setTimeout(() => {
            if (highlightedFoundWord === cleanWord) {
                let selector = `.board-cell[data-r="${coord.r}"][data-c="${coord.c}"]`;
                if (coord.f !== undefined && coord.f !== null) {
                    selector = `.board-cell[data-f="${coord.f}"][data-r="${coord.r}"][data-c="${coord.c}"]`;
                }
                const cell = document.querySelector(selector);
                if (cell) {
                    cell.classList.add('review-highlight');
                }
            }
            if (index === path.length - 1) {
                window._isReviewAnimating = false;
            }
        }, index * stepDelay);
        window._reviewHighlightTimeouts.push(tid);
    });
}
window.animateReviewWordPath = animateReviewWordPath;

function updatePlayerCardFinderHighlights(targetWord) {
    const isSub = (window.lastGameState && window.lastGameState.game_type === 'subanagrams');
    const clean = targetWord ? String(targetWord).trim().toUpperCase() : null;
    const players = (window.lastGameState && window.lastGameState.players) || [];

    document.querySelectorAll('.player-card, .player-item').forEach(card => {
        let username = (card.dataset.username || '').toLowerCase();
        if (!username) {
            const userEl = card.querySelector('.player-username, .username');
            if (userEl) username = userEl.textContent.trim().toLowerCase();
        }
        let isFinder = false;
        if (clean && !isSub && username) {
            const p = players.find(pl => (pl.username || '').toLowerCase() === username);
            if (p && p.submitted_words) {
                isFinder = p.submitted_words.some(sw => {
                    const w = (typeof sw === 'object' ? sw.word : sw) || '';
                    return w.toUpperCase() === clean;
                });
            }
        }
        card.classList.toggle('finder-highlight', isFinder);
    });
}
window.updatePlayerCardFinderHighlights = updatePlayerCardFinderHighlights;

/**
 * Reapplies visual highlights (typing and mouse selection) to the board.
 * Useful after the board DOM has been rebuilt.
 */
function reapplyBoardHighlights() {
    let board = window.lastGameState ? ((window.lastGameState.state === 'intermission' || window.lastGameState.state === 'waiting') && window.lastGameState.previous_board ? window.lastGameState.previous_board : window.lastGameState.board) : null;
    if (!board) return;

    const isCurrentActiveRound = window.lastGameState && window.lastGameState.state === 'active';
    if (isCurrentActiveRound) {
        // Clear stale intermission/review word selection when an active round is running
        clearReviewPathTimeouts();
        highlightedFoundWord = null;
        window._lastAnimatedReviewWord = null;
        window._activeReviewWord = null;
        window.intermissionTileFilter = null;
    }

    // Clear PREVIOUS highlights of ALL types to avoid stale visuals (preserve review-highlight while actively animating)
    document.querySelectorAll('.board-cell').forEach(cell => {
        cell.classList.remove('selected', 'current', 'typing-highlight', 'intermission-highlight');
        if (!window._isReviewAnimating) {
            cell.classList.remove('review-highlight');
        }
    });

    // Multiplayer Subanagrams: Reapply highlights
    if (typeof isSubanagramsActive === 'function' && isSubanagramsActive()) {
        if (mouseState && mouseState.selectedPath && mouseState.selectedPath.length > 0) {
            const isEnabled = !(window.userSettings && window.userSettings.highlight_mouse === false);
            if (isEnabled) {
                mouseState.selectedPath.forEach(p => {
                    let selector = `.board-cell[data-r="${p.row}"][data-c="${p.col}"]`;
                    if (p.face !== undefined && p.face !== null) {
                        selector = `.board-cell[data-f="${p.face}"][data-r="${p.row}"][data-c="${p.col}"]`;
                    }
                    const cell = document.querySelector(selector);
                    if (cell) {
                        cell.classList.add('selected');
                        applyDensityToCell(cell);
                    }
                });
            }
            return;
        }

        const wordInputEl = document.getElementById('word-input');
        if (wordInputEl && wordInputEl.value.trim() && (!mouseState || !mouseState.isDown)) {
            highlightSubanagramsInput(wordInputEl.value);
            return;
        }
    }

    // 1. Reapply mouse selection highlights (drag)
    if (mouseState && mouseState.selectedPath && mouseState.selectedPath.length > 0) {
        const isEnabled = !(window.userSettings && window.userSettings.highlight_mouse === false);
        if (isEnabled) {
            mouseState.selectedPath.forEach((p, index) => {
                const isCurrent = (index === mouseState.selectedPath.length - 1);
                let selector = `.board-cell[data-r="${p.row}"][data-c="${p.col}"]`;
                if (p.face !== undefined && p.face !== null) {
                    selector = `.board-cell[data-f="${p.face}"][data-r="${p.row}"][data-c="${p.col}"]`;
                }
                const cell = document.querySelector(selector);
                if (cell) {
                    cell.classList.add('selected');
                    if (isCurrent) {
                        cell.classList.add('current');
                    }
                }
            });
        }
    }

    // 2. Reapply typing highlights (input box) - SKIP IF MOUSING or if tiles are actively selected via touch/mouse
    const wordInputEl = document.getElementById('word-input');
    const is3D = board.length === 6 && Array.isArray(board[0]) && Array.isArray(board[0][0]);
    const hasActiveBoardSelection = mouseState && (
        mouseState.isDown || 
        (mouseState.selectedPath && mouseState.selectedPath.length > 0)
    );

    if (wordInputEl && wordInputEl.value.trim() && !hasActiveBoardSelection) {
        const isEnabled = window.userSettings && window.userSettings.highlight_typing !== false;
        if (isEnabled) {
            const word = wordInputEl.value.trim();
            const path = is3D ? findWordPathOnCube(word, board) : findWordPathOnBoard(word, board);
            if (path) {
                path.forEach(coord => {
                    let selector = `.board-cell[data-r="${coord.r}"][data-c="${coord.c}"]`;
                    if (coord.f !== undefined) selector = `.board-cell[data-f="${coord.f}"][data-r="${coord.r}"][data-c="${coord.c}"]`;
                    const cell = document.querySelector(selector);
                    if (cell) cell.classList.add('typing-highlight');
                });
            }
        }
    }

    // 3. Reapply review highlights (All Words / Finder list)
    if (!isCurrentActiveRound && typeof highlightedFoundWord !== 'undefined' && highlightedFoundWord) {
        if (window._isReviewAnimating && window._activeReviewWord === highlightedFoundWord) {
            // Sequential animation is actively in progress - let it run smoothly
        } else if (window._lastAnimatedReviewWord !== highlightedFoundWord) {
            // New selection triggered outside toggleWordSelection
            animateReviewWordPath(highlightedFoundWord);
        } else {
            // Animation has completed; ensure all tiles in the path remain highlighted statically
            const path = getReviewWordPath(highlightedFoundWord, board, window.lastGameState);
            if (path) {
                path.forEach(coord => {
                    let selector = `.board-cell[data-r="${coord.r}"][data-c="${coord.c}"]`;
                    if (coord.f !== undefined && coord.f !== null) selector = `.board-cell[data-f="${coord.f}"][data-r="${coord.r}"][data-c="${coord.c}"]`;
                    const cell = document.querySelector(selector);
                    if (cell) cell.classList.add('review-highlight');
                });
            }
        }
    } else {
        clearReviewPathTimeouts();
        window._lastAnimatedReviewWord = null;
        window._activeReviewWord = null;
    }

    // 4. Reapply density shading (Density format) — must run after every highlight pass
    // because density inline styles can be overwritten by class-based highlight rules.
    const densityData = window.lastGameState && window.lastGameState.cell_density;
    const bFormat = (window.lastGameState && window.lastGameState.current_board_format) || '';
    if (densityData && Array.isArray(densityData) && densityData.length > 0 && bFormat.toLowerCase().includes('density')) {
        document.querySelectorAll('.board-cell').forEach(cell => {
            const r = parseInt(cell.dataset.r);
            const c = parseInt(cell.dataset.c);
            const f = cell.dataset.f !== undefined ? parseInt(cell.dataset.f) : undefined;
            applyDensityToCell(cell, r, c, f);
        });
    }

    // 5. Reapply intermission tile click filter indicator
    if (window.lastGameState && window.lastGameState.state === 'intermission' && window.intermissionTileFilter) {
        const { r, c, f } = window.intermissionTileFilter;
        let selector = `.board-cell[data-r="${r}"][data-c="${c}"]`;
        if (f !== undefined && f !== null) {
            selector = `.board-cell[data-f="${f}"][data-r="${r}"][data-c="${c}"]`;
        }
        const cell = document.querySelector(selector);
        if (cell) {
            cell.classList.add('intermission-highlight');
        }
    }
}

function renderSplitNotepads(players, state) {
    window._isEnteringRoom = false;
    window._isCreatingRoom = false;
    window._isStartingSoloMatch = false;
    if (window.hideLoadingOverlay) {
        window.hideLoadingOverlay(true);
    }
    const boardEl = document.getElementById('game-board');
    if (!boardEl) return;

    // Capture scroll positions before clearing
    const scrollMap = {};
    const containerScrollTop = boardEl.scrollTop;
    document.querySelectorAll('.user-notepad').forEach(el => {
        const username = el.dataset.username;
        const list = el.querySelector('.notepad-list');
        if (username && list) {
            scrollMap[username] = list.scrollTop;
        }
    });

    // Use grid layout for notepads? Or flex?
    // User requested: "Each user has its own square, resembling a notepad... scrollable"
    // "highest scoring user listed first"

    // Sort players by score, placing users with "0 pts" first ahead of "DNP" users
    const sortedPlayers = [...players].sort((a, b) => compareGameRoomPlayers(a, b, state));

    // Set container style for notepads
    boardEl.className = 'split-notepads-container';
    const boardPanel = boardEl.closest('.board-panel');
    if (boardPanel) {
        boardPanel.classList.add('has-split-notepads');
        boardPanel.classList.remove('full-bleed-mobile');
        boardPanel.scrollTop = 0;
        const playGrid = boardPanel.closest('.play-grid');
        if (playGrid) playGrid.classList.add('has-split-notepads');
    }
    // Clear inline grid styles from renderBoard
    boardEl.style.gridTemplateColumns = '';
    boardEl.style.gridTemplateRows = '';
    boardEl.innerHTML = '';

    const myUsername = state.your_username || window.currentUser || (typeof globalUser === 'object' && globalUser ? globalUser.username : globalUser) || localStorage.getItem('morpheme_username') || null;
    const allNotepadWords = [];

    sortedPlayers.forEach(p => {
        // Init state if needed
        if (!splitNotepadState[p.username]) {
            splitNotepadState[p.username] = 'unique'; // Default tab
        }
        const currentTab = splitNotepadState[p.username];

        const notepad = document.createElement('div');
        notepad.className = 'user-notepad';
        notepad.dataset.username = p.username; // Store username for scroll tracking

        const isMe = !!(myUsername && p.username && p.username.toLowerCase() === myUsername.toLowerCase());
        if (isMe) {
            notepad.classList.add('is-current-user');
        }

        // highlight selected user
        if (p.username === selectedPlayerUsername) {
            notepad.classList.add('selected');
        }

        // Shared word highlighting logic
        if (highlightedSplitWord) {
            const hWord = highlightedSplitWord.trim().toUpperCase();
            const hasHighlightedWord = p.submitted_words && p.submitted_words.some(sw => {
                const wStr = (typeof sw === 'object' ? sw.word : sw) || '';
                return wStr.trim().toUpperCase() === hWord;
            });

            if (hasHighlightedWord) {
                notepad.classList.add('highlight-shared');
            }
        }

        // Add click to select user (for highlighting words on right panel)
        notepad.onclick = (e) => {
            // Avoid triggering if clicking tabs or items
            if (e.target.classList.contains('notepad-tab') || e.target.closest('.notepad-item')) return;

            if (selectedPlayerUsername === p.username) {
                selectedPlayerUsername = null;
            } else {
                selectedPlayerUsername = p.username;
            }
            updateGameState();
        };

        // Header
        const header = document.createElement('div');
        header.className = 'notepad-header';
        header.innerHTML = `
            <div class="notepad-user-info">
                <strong>${p.username}</strong>
                ${isMe ? '<span class="you-badge">You</span>' : ''}
            </div>
            <span class="notepad-score-badge">${isPlayerDNP(p, state) ? 'DNP' : p.score + ' pts'}</span>
        `;
        notepad.appendChild(header);

        // Tabs
        const tabs = document.createElement('div');
        tabs.className = 'notepad-tabs';

        ['unique', 'split', 'invalid'].forEach(tabName => {
            const btn = document.createElement('button');
            btn.className = `notepad-tab ${currentTab === tabName ? 'active' : ''}`;
            btn.textContent = tabName.charAt(0).toUpperCase() + tabName.slice(1);
            btn.onclick = (e) => {
                e.stopPropagation(); // Prevent notepad selection logic
                splitNotepadState[p.username] = tabName;
                updateGameState(); // Re-render
            };
            btn.ontouchstart = (e) => {
                e.preventDefault();
                e.stopPropagation(); // Prevent notepad selection logic
                splitNotepadState[p.username] = tabName;
                updateGameState(); // Re-render
            };
            tabs.appendChild(btn);
        });
        notepad.appendChild(tabs);

        // Content area with scroll buttons
        const mainContent = document.createElement('div');
        mainContent.className = 'notepad-main-content';

        // List
        const list = document.createElement('div');
        list.className = 'notepad-list';

        // Scroll Controls
        const scrollControls = document.createElement('div');
        scrollControls.className = 'notepad-scroll-controls';

        const btnUp = document.createElement('button');
        btnUp.className = 'notepad-scroll-btn up';
        btnUp.innerHTML = '▲';
        btnUp.onclick = (e) => {
            e.stopPropagation();
            const firstItem = list.querySelector('.notepad-item');
            const rowHeight = firstItem ? firstItem.offsetHeight + 4 : 29; // height + 4px gap
            list.scrollTop -= rowHeight;
        };
        btnUp.ontouchstart = (e) => {
            e.preventDefault();
            e.stopPropagation();
            const firstItem = list.querySelector('.notepad-item');
            const rowHeight = firstItem ? firstItem.offsetHeight + 4 : 29; // height + 4px gap
            list.scrollTop -= rowHeight;
        };

        const btnDown = document.createElement('button');
        btnDown.className = 'notepad-scroll-btn down';
        btnDown.innerHTML = '▼';
        btnDown.onclick = (e) => {
            e.stopPropagation();
            const firstItem = list.querySelector('.notepad-item');
            const rowHeight = firstItem ? firstItem.offsetHeight + 4 : 29; // height + 4px gap
            list.scrollTop += rowHeight;
        };
        btnDown.ontouchstart = (e) => {
            e.preventDefault();
            e.stopPropagation();
            const firstItem = list.querySelector('.notepad-item');
            const rowHeight = firstItem ? firstItem.offsetHeight + 4 : 29; // height + 4px gap
            list.scrollTop += rowHeight;
        };

        scrollControls.appendChild(btnUp);
        scrollControls.appendChild(btnDown);

        // ... wordsToShow loop logic follows ...
        // (I will include the wordsToShow logic in the next chunk or merge)


        // Filter words based on tab
        let wordsToShow = [];
        if (currentTab === 'invalid') {
            // Use invalid_words from backend
            if (p.invalid_words && p.invalid_words.length > 0) {
                p.invalid_words.forEach(w => {
                    wordsToShow.push({ word: w, points: 0, is_invalid: true });
                });
            }
        } else {
            // Process valid words
            if (p.submitted_words) {
                p.submitted_words.forEach(w => {
                    const isUnique = w.is_unique;
                    if (currentTab === 'unique' && isUnique) {
                        wordsToShow.push(w);
                    } else if (currentTab === 'split' && !isUnique) {
                        wordsToShow.push(w);
                    }
                });

                // Sort words: Longest first, then alphabetical
                wordsToShow.sort((a, b) => {
                    const wordA = a.word || '';
                    const wordB = b.word || '';
                    if (wordB.length !== wordA.length) {
                        return wordB.length - wordA.length;
                    }
                    return wordA.localeCompare(wordB);
                });
            }
        }

        // Render words
        if (wordsToShow.length === 0) {
            list.innerHTML = '<div style="color:var(--text-primary);font-style:italic;padding:10px;text-align:center;">None</div>';
        } else {
            wordsToShow.forEach(w => {
                if (w && w.word) allNotepadWords.push(w.word);
                const row = document.createElement('div');
                row.className = 'notepad-item';
                if (w.is_invalid) row.classList.add('invalid');

                // Active highlighting for the word itself
                if (highlightedSplitWord) {
                    if (w.word.trim().toUpperCase() === highlightedSplitWord.trim().toUpperCase()) {
                        row.classList.add('active');
                    }
                }

                // Definition handler
                row.dataset.word = w.word;
                row.style.cursor = 'pointer';
                row.onclick = (e) => {
                    e.stopPropagation();
                    // Split highlighting logic
                    if (currentTab === 'split') {
                        const clickedWord = w.word.trim().toUpperCase();
                        if (highlightedSplitWord && highlightedSplitWord.trim().toUpperCase() === clickedWord) {
                            highlightedSplitWord = null;
                        } else {
                            highlightedSplitWord = clickedWord;
                        }
                        updateGameState();
                    }
                    window.fetchDefinition(w.word);
                };

                let ptsDisplay = w.points;
                if (w.score_details) {
                    const bonusWordPts = w.score_details.bonus_word_points || 0;
                    const bonusLetterPts = w.score_details.bonus_letter_points || 0;
                    
                    if (bonusLetterPts > 0 || (w.score_details.either_or_points || 0) > 0) {
                        const extra = bonusLetterPts + (w.score_details.either_or_points || 0);
                        const originalValue = (w.score_details.base || 0) + bonusWordPts;
                        ptsDisplay = `${originalValue} + ${extra} = ${w.points}`;
                    } else if (bonusWordPts > 0) {
                        ptsDisplay = `${(w.score_details.base || 0)} + ${bonusWordPts} = ${w.points}`;
                    }
                }
                
                // Add split multiplier indicator for shared words
                if (w.shared_count > 1) {
                    ptsDisplay += ` <small style="opacity:0.7;">(${w.shared_count})</small>`;
                }

                const isBonusWord = w.is_bonus || (state.bonus_word && w.word.toUpperCase() === state.bonus_word.toUpperCase());
                if (isBonusWord) row.classList.add('bonus-word');

                row.innerHTML = `<span class="word-text">${w.word}</span> <span class="word-item-pts">${ptsDisplay}</span>`;
                list.appendChild(row);
            });
        }

        mainContent.appendChild(list);
        mainContent.appendChild(scrollControls);
        notepad.appendChild(mainContent);
        boardEl.appendChild(notepad);

        // Restore scroll position
        if (scrollMap[p.username]) {
            list.scrollTop = scrollMap[p.username];
        }
    });

    // Restore container scroll position
    if (containerScrollTop > 0) {
        boardEl.scrollTop = containerScrollTop;
    } else {
        boardEl.scrollTop = 0;
    }
    if (typeof prefetchDefinitions === 'function') {
        prefetchDefinitions(allNotepadWords);
    }
}

function renderFCFSNotepads(players, state) {
    window._isEnteringRoom = false;
    window._isCreatingRoom = false;
    window._isStartingSoloMatch = false;
    if (window.hideLoadingOverlay) {
        window.hideLoadingOverlay(true);
    }
    const boardEl = document.getElementById('game-board');
    if (!boardEl) return;

    // Capture scroll positions
    const scrollMap = {};
    document.querySelectorAll('.user-notepad').forEach(el => {
        const username = el.dataset.username;
        const list = el.querySelector('.notepad-list');
        if (username && list) {
            scrollMap[username] = list.scrollTop;
        }
    });

    // Capture container scroll position before clearing
    const containerScrollTop = boardEl.scrollTop;

    // Sort players by score, placing users with "0 pts" first ahead of "DNP" users
    const sortedPlayers = [...players].sort((a, b) => compareGameRoomPlayers(a, b, state));

    // Reuse Split Points container styles
    boardEl.className = 'split-notepads-container fcfs-mode';
    const boardPanel = boardEl.closest('.board-panel');
    if (boardPanel) {
        boardPanel.classList.add('has-split-notepads');
        boardPanel.classList.remove('full-bleed-mobile');
        boardPanel.scrollTop = 0;
        const playGrid = boardPanel.closest('.play-grid');
        if (playGrid) playGrid.classList.add('has-split-notepads');
    }
    // Clear inline grid styles from renderBoard
    boardEl.style.gridTemplateColumns = '';
    boardEl.style.gridTemplateRows = '';
    boardEl.innerHTML = '';

    const myUsername = state.your_username || window.currentUser || (typeof globalUser === 'object' && globalUser ? globalUser.username : globalUser) || localStorage.getItem('morpheme_username') || null;
    const allNotepadWords = [];

    sortedPlayers.forEach(p => {
        const notepad = document.createElement('div');
        notepad.className = 'user-notepad';
        notepad.dataset.username = p.username;

        const isMe = !!(myUsername && p.username && p.username.toLowerCase() === myUsername.toLowerCase());
        if (isMe) {
            notepad.classList.add('is-current-user');
        }

        if (p.username === selectedPlayerUsername) {
            notepad.classList.add('selected');
        }

        notepad.onclick = (e) => {
            if (selectedPlayerUsername === p.username) {
                selectedPlayerUsername = null;
            } else {
                selectedPlayerUsername = p.username;
            }
            updateGameState();
        };

        // Header
        const header = document.createElement('div');
        header.className = 'notepad-header';
        header.innerHTML = `
            <div class="notepad-user-info">
                <strong>${p.username}</strong>
                ${isMe ? '<span class="you-badge">You</span>' : ''}
            </div>
            <span class="notepad-score-badge">${isPlayerDNP(p, state) ? 'DNP' : p.score + ' pts'}</span>
        `;
        notepad.appendChild(header);

        // No Tabs for FCFS

        // Content area with scroll buttons
        const mainContent = document.createElement('div');
        mainContent.className = 'notepad-main-content';

        // List
        const list = document.createElement('div');
        list.className = 'notepad-list';

        // Scroll Controls
        const scrollControls = document.createElement('div');
        scrollControls.className = 'notepad-scroll-controls';

        const btnUp = document.createElement('button');
        btnUp.className = 'notepad-scroll-btn up';
        btnUp.innerHTML = '▲';
        btnUp.onclick = (e) => {
            e.stopPropagation();
            const firstItem = list.querySelector('.notepad-item');
            const rowHeight = firstItem ? firstItem.offsetHeight + 4 : 29; // height + 4px gap
            list.scrollTop -= rowHeight;
        };
        btnUp.ontouchstart = (e) => {
            e.preventDefault();
            e.stopPropagation();
            const firstItem = list.querySelector('.notepad-item');
            const rowHeight = firstItem ? firstItem.offsetHeight + 4 : 29; // height + 4px gap
            list.scrollTop -= rowHeight;
        };

        const btnDown = document.createElement('button');
        btnDown.className = 'notepad-scroll-btn down';
        btnDown.innerHTML = '▼';
        btnDown.onclick = (e) => {
            e.stopPropagation();
            const firstItem = list.querySelector('.notepad-item');
            const rowHeight = firstItem ? firstItem.offsetHeight + 4 : 29; // height + 4px gap
            list.scrollTop += rowHeight;
        };
        btnDown.ontouchstart = (e) => {
            e.preventDefault();
            e.stopPropagation();
            const firstItem = list.querySelector('.notepad-item');
            const rowHeight = firstItem ? firstItem.offsetHeight + 4 : 29; // height + 4px gap
            list.scrollTop += rowHeight;
        };

        scrollControls.appendChild(btnUp);
        scrollControls.appendChild(btnDown);

        if (!p.submitted_words || p.submitted_words.length === 0) {
            list.innerHTML = '<div style="color:var(--text-primary);font-style:italic;padding:10px;text-align:center;">None</div>';
        } else {
            // Sort words: Longest first, then alphabetical
            const wordsToShow = [...p.submitted_words];
            wordsToShow.sort((a, b) => {
                // Handle objects vs strings
                const wordA = (typeof a === 'string' ? a : a.word) || '';
                const wordB = (typeof b === 'string' ? b : b.word) || '';
                if (wordB.length !== wordA.length) {
                    return wordB.length - wordA.length;
                }
                return wordA.localeCompare(wordB);
            });

            wordsToShow.forEach(wObj => {
                const w = (typeof wObj === 'string' ? wObj : wObj.word);
                if (w) allNotepadWords.push(w);
                let ptsNum = (typeof wObj === 'string' ? 0 : wObj.points);
                let ptsDisplay = (typeof wObj === 'string' ? '?' : wObj.points);

                if (wObj.score_details && (wObj.score_details.bonus_letter_points > 0 || (wObj.score_details.either_or_points || 0) > 0)) {
                    const extra = (wObj.score_details.bonus_letter_points || 0) + (wObj.score_details.either_or_points || 0);
                    const originalValue = (wObj.score_details.base || 0) + (wObj.score_details.bonus_word_points || 0);
                    ptsDisplay = `${originalValue} + ${extra} = ${wObj.points}`;
                } else if (wObj.score_details && (wObj.score_details.bonus_word_points || 0) > 0) {
                    ptsDisplay = `${(wObj.score_details.base || 0)} + ${wObj.score_details.bonus_word_points} = ${wObj.points}`;
                }

                const row = document.createElement('div'); // Define row here
                row.className = 'notepad-item'; // Assign class here
                if (ptsNum < 0) {
                    row.classList.add('penalty-word'); // Use classList.add
                    row.style.color = '#ff3333';
                    row.style.fontWeight = 'bold';
                }
                row.dataset.word = w;
                row.onclick = (e) => {
                    if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
                    if (typeof window.toggleWordSelection === 'function') {
                        window.toggleWordSelection(w, row);
                    }
                };
                row.innerHTML = `<span class="word-text">${w}</span> <span class="word-item-pts">${ptsDisplay}</span>`;
                list.appendChild(row);
            });
        }

        mainContent.appendChild(list);
        mainContent.appendChild(scrollControls);
        notepad.appendChild(mainContent);
        boardEl.appendChild(notepad);


        // Restore scroll
        if (scrollMap[p.username]) {
            list.scrollTop = scrollMap[p.username];
        }
    });

    // Restore container scroll position
    if (containerScrollTop > 0) {
        boardEl.scrollTop = containerScrollTop;
    } else {
        boardEl.scrollTop = 0;
    }
    if (typeof prefetchDefinitions === 'function') {
        prefetchDefinitions(allNotepadWords);
    }
}


function addSplitViewBoardToggle() {
    const titleEl = document.getElementById('words-panel-title') || document.querySelector('.words-panel h3');
    if (!titleEl) return;

    // Check if button already exists
    let btn = document.getElementById('toggle-board-btn');
    if (!btn) {
        btn = document.createElement('button');
        btn.id = 'toggle-board-btn';
        btn.onclick = () => {
            showBoardInSplitIntermission = !showBoardInSplitIntermission;
            updateGameState();
        };
    }

    const isCube = window.lastGameState && window.lastGameState.game_type === '3d';
    btn.textContent = showBoardInSplitIntermission ? 'Show Notepads' : (isCube ? 'Show Cube' : 'Show Board');
    btn.className = 'active-room-btn';
    btn.style.fontSize = '0.75rem';
    btn.style.marginLeft = '10px';
    btn.style.padding = '3px 8px';
    btn.style.cursor = 'pointer';
    btn.style.display = 'inline-block';
    btn.style.verticalAlign = 'middle';
    btn.style.borderRadius = '4px';

    titleEl.style.display = 'flex';
    titleEl.style.justifyContent = 'center';
    titleEl.style.alignItems = 'center';
    titleEl.style.width = '100%';
    titleEl.style.gap = '8px';

    if (btn.parentElement !== titleEl) {
        titleEl.appendChild(btn);
    }
}

// Spinner Logic
// Word Submission
// Initialize Word Submission Listeners
function initWordSubmission() {
    if (window.hasInitWordSubmission) return;
    window.hasInitWordSubmission = true;

    const submitBtn = document.getElementById('submit-word-btn');
    const wordInputEl = document.getElementById('word-input');
    
    if (!wordInputEl) {
        console.warn('[play.js] word-input element not found during initWordSubmission');
        return;
    }

    let lastEnterTapTime = 0;
    window.submitSubanagramsInput = function(e) {
        const now = Date.now();
        if (now - lastEnterTapTime < 250) {
            if (e && typeof e.preventDefault === 'function' && e.cancelable !== false) e.preventDefault();
            return;
        }
        lastEnterTapTime = now;
        if (e) {
            if (typeof e.preventDefault === 'function' && e.cancelable !== false) {
                e.preventDefault();
            }
            if (typeof e.stopPropagation === 'function') {
                e.stopPropagation();
            }
        }
        const isSub = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');
        if (isSub && typeof mouseState !== 'undefined' && mouseState && mouseState.selectedPath && mouseState.selectedPath.length > 0) {
            const path = mouseState.selectedPath;
            const word = path.map((p, i) => getLetterFromPathIndex(path, i, false)).join('');
            const serverPath = path.map(p => {
                if (p.face !== null && p.face !== undefined) {
                    return [p.face, p.row, p.col];
                }
                return [p.row, p.col];
            });
            console.log('[play.js] Subanagrams Enter clicked:', word, serverPath);
            submitWord(word, serverPath);
        } else if (wordInputEl) {
            const val = wordInputEl.value;
            console.log('[play.js] submission triggered via button click:', val);
            submitWord(val);
        }
    };

    if (submitBtn) {
        submitBtn.onclick = (e) => {
            window.submitSubanagramsInput(e);
        };
    }

    const clearBtn = document.getElementById('clear-word-btn');
    if (clearBtn) {
        clearBtn.onclick = (e) => {
            e.preventDefault();
            console.log('[play.js] Clear button pressed');
            if (typeof clearWordInputAndSelection === 'function') {
                clearWordInputAndSelection();
            }
        };
    }

    const shuffleBtn = document.getElementById('shuffle-board-btn');
    if (shuffleBtn) {
        const handleShuffle = (e) => {
            if (e) {
                if (typeof e.preventDefault === 'function' && e.cancelable !== false) {
                    e.preventDefault();
                }
                if (typeof e.stopPropagation === 'function') {
                    e.stopPropagation();
                }
            }
            console.log('[play.js] Shuffle button triggered');
            if (typeof window.shuffleSubanagramsBoard === 'function') {
                window.shuffleSubanagramsBoard(e);
            }
        };
        shuffleBtn.onclick = handleShuffle;
        shuffleBtn.ontouchend = handleShuffle;
    }

// DELEGATED GLOBAL LISTENER for Enter-key submission
// This ensures it works even if the input element is re-created or swapped.
document.addEventListener('keydown', (e) => {
    if (window.isPopupVisible) {
        e.preventDefault();
        e.stopPropagation();
        return;
    }
    if (e.target && e.target.id === 'word-input') {
        if (e.key === 'Enter' || e.key === 'Return') {
            e.preventDefault();
            e.stopPropagation();
            if (e.repeat) return;
            const wordToSubmit = e.target.value;
            console.log('[play.js] delegated submission triggered:', wordToSubmit);
            submitWord(wordToSubmit);
        }
    }
});

    // Real-time highlighting and "word declaration" while typing
    let typingHighlightTimeout = null;

    wordInputEl.addEventListener('input', () => {
        if (window.isUpdatingFromPath) {
            return;
        }
        if (wordInputEl.value && wordInputEl.value.trim().length > 0) {
            window._playedCurrentRound = true;
        }
        const isMobileUA = /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
        const isDesktop = !isMobileUA && (window.innerWidth > 768 || document.body.classList.contains('is-desktop') || (window.matchMedia && window.matchMedia('(pointer: fine)').matches));
        if (isDesktop && wordInputEl.value) {
            const start = wordInputEl.selectionStart;
            const end = wordInputEl.selectionEnd;
            const upper = wordInputEl.value.toUpperCase();
            if (wordInputEl.value !== upper) {
                wordInputEl.value = upper;
                if (start !== null && end !== null) {
                    try { wordInputEl.setSelectionRange(start, end); } catch (err) {}
                }
            }
        }

        const word = wordInputEl.value.trim();
        
        // UX: If round ended and we just cleared the input manually, refocus chat
        if (window.refocusChatPending && word.length === 0 && (!mouseState || !mouseState.isDown)) {
            window.refocusChatPending = false;
            const chatInput = document.getElementById('chat-input');
            const isMobile = window.innerWidth <= 992;
            if (chatInput && !isMobile) setTimeout(() => chatInput.focus(), 150);
        }

        // SUBANAGRAMS REAL-TIME TYPING HIGHLIGHT:
        // Execute instantly with 0ms latency directly matching DOM cells
        if (typeof isSubanagramsActive === 'function' && isSubanagramsActive()) {
            if (mouseState && mouseState.isBoardTileSelection && mouseState.selectedPath && mouseState.selectedPath.length > 0) {
                const currentBoardWord = mouseState.selectedPath.map((p, i) => getLetterFromPathIndex(mouseState.selectedPath, i, true)).join('').toUpperCase();
                if (word.toUpperCase() === currentBoardWord) {
                    return;
                }
            }
            if (mouseState) mouseState.isBoardTileSelection = false;
            highlightSubanagramsInput(word);
            return;
        }

        // Fast path: if empty, clear highlight instantly and cancel any pending search
        if (!word) {
            if (typingHighlightTimeout) {
                clearTimeout(typingHighlightTimeout);
                typingHighlightTimeout = null;
            }
            if (!window.isProgrammaticClear) {
                document.querySelectorAll('.board-cell.typing-highlight').forEach(c => {
                    c.classList.remove('typing-highlight');
                    applyDensityToCell(c);
                });
            }
            return;
        }

        // Debounce pathfinding logic by 30ms so that typing characters renders with zero-latency
        if (typingHighlightTimeout) {
            clearTimeout(typingHighlightTimeout);
        }

        typingHighlightTimeout = setTimeout(() => {
            const board = window.lastGameState ? window.lastGameState.board : null;
            const isEnabled = window.userSettings && window.userSettings.highlight_typing !== false;
            if (!isEnabled) {
                document.querySelectorAll('.board-cell.typing-highlight').forEach(c => {
                    c.classList.remove('typing-highlight');
                    applyDensityToCell(c);
                });
                return;
            }

            const cellsToUpdate = new Set();
            document.querySelectorAll('.board-cell.typing-highlight').forEach(c => {
                c.classList.remove('typing-highlight');
                cellsToUpdate.add(c);
            });
            const is3D = board.length === 6 && Array.isArray(board[0]) && Array.isArray(board[0][0]);
            const isSub = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');
            const hasBoardSelection = mouseState && (
                mouseState.isDown || 
                (mouseState.selectedPath && mouseState.selectedPath.length > 0)
            );
            if (!board || hasBoardSelection) {
                cellsToUpdate.forEach(c => applyDensityToCell(c));
                return;
            }
            const path = is3D ? findWordPathOnCube(word, board) : findWordPathOnBoard(word, board);
            if (path) {
                path.forEach(coord => {
                    let selector = `.board-cell[data-r="${coord.r}"][data-c="${coord.c}"]`;
                    if (coord.f !== undefined) selector = `.board-cell[data-f="${coord.f}"][data-r="${coord.r}"][data-c="${coord.c}"]`;
                    const cell = document.querySelector(selector);
                    if (cell) {
                        cell.classList.add('typing-highlight');
                        if (isSub) cell.classList.add('selected');
                        cellsToUpdate.add(cell);
                    }
                });
                if (isSub && (!mouseState || !mouseState.isDown)) {
                    mouseState.selectedPath = path.map(pt => ({
                        row: pt.r,
                        col: pt.c,
                        letter: (board && board[0] && board[0][pt.c]) || '',
                        face: null
                    }));
                    mouseState.visitedCells = new Set(path.map(pt => `${pt.r},${pt.c}`));
                }
            } else if (isSub && (!mouseState || !mouseState.isDown)) {
                mouseState.selectedPath = [];
                mouseState.visitedCells = new Set();
            }
            cellsToUpdate.forEach(c => applyDensityToCell(c));
        }, 30);
    });

    wordInputEl.addEventListener('keyup', () => {
        if (typeof isSubanagramsActive === 'function' && isSubanagramsActive() && !window.isUpdatingFromPath) {
            if (mouseState && mouseState.isBoardTileSelection && mouseState.selectedPath && mouseState.selectedPath.length > 0) {
                const currentBoardWord = mouseState.selectedPath.map((p, i) => getLetterFromPathIndex(mouseState.selectedPath, i, true)).join('').toUpperCase();
                if (wordInputEl.value.trim().toUpperCase() === currentBoardWord) {
                    return;
                }
            }
            if (mouseState) mouseState.isBoardTileSelection = false;
            highlightSubanagramsInput(wordInputEl.value);
        }
    });
}
initWordSubmission();


function clearSubmissionVisuals() {
    document.querySelectorAll('.board-cell.typing-highlight').forEach(c => {
        c.classList.remove('typing-highlight');
        applyDensityToCell(c);
    });
}

function calculateWordScoreLocally(word, path) {
    if (!word) return 0;
    const preState = window.lastGameState;
    const boardFormat = (preState && preState.current_board_format) ? preState.current_board_format : 'Normal';
    const fmtLower = boardFormat.toLowerCase();
    const isValuedFormat = (fmtLower.includes('valued') || fmtLower.includes('value'));
    const length = word.length;
    let score = 0;

    // 1. Base Score
    if (isValuedFormat) {
        const letterValues = {
            'A': 2, 'B': 4, 'C': 4, 'D': 3, 'E': 1, 'F': 5, 'G': 3, 'H': 5, 'I': 2, 'J': 10,
            'K': 6, 'L': 3, 'M': 4, 'N': 2, 'O': 2, 'P': 4, 'Q': 10, 'R': 2, 'S': 2, 'T': 2,
            'U': 4, 'V': 5, 'W': 5, 'X': 8, 'Y': 5, 'Z': 8
        };
        const chars = word.toUpperCase().split('');
        let i = 0;
        while (i < chars.length) {
            const char = chars[i];
            if (char === 'Q' && i + 1 < chars.length && chars[i + 1] === 'U') {
                score += letterValues['Q'] || 10;
                i += 2;
            } else {
                score += letterValues[char] || 1;
                i += 1;
            }
        }
    } else {
        if (length <= 2) score = 0;
        else if (length <= 4) score = 1;
        else if (length === 5) score = 2;
        else if (length === 6) score = 3;
        else if (length === 7) score = 5;
        else if (length === 8) score = 9;
        else if (length === 9) score = 13;
        else if (length === 10) score = 17;
        else if (length === 11) score = 21;
        else if (length === 12) score = 25;
        else if (length === 13) score = 29;
        else if (length === 14) score = 33;
        else score = 37;
    }

    // 2. Hidden Bonus Word (+Length)
    if (preState && preState.bonus_word && word.toUpperCase() === preState.bonus_word.toUpperCase()) {
        score += length;
    }

    // 3. Format Bonus (+1 point for Either/Or or Bonus Letter tile)
    const isSpecBonusFmt = (fmtLower.includes('bonus letter') || fmtLower.includes('either'));
    if (preState && preState.board && isSpecBonusFmt && !fmtLower.includes('checkerboard')) {
        let usedBonus = false;
        const bonusCell = preState.bonus_cell;
        const board = preState.board;
        const is3D = (board.length === 6 && Array.isArray(board[0]) && Array.isArray(board[0][0]));

        if (path && Array.isArray(path)) {
            for (const node of path) {
                let f = -1, r = -1, c = -1;
                if (Array.isArray(node)) {
                    if (node.length === 3) {
                        f = Number(node[0]);
                        r = Number(node[1]);
                        c = Number(node[2]);
                    } else if (node.length === 2) {
                        r = Number(node[0]);
                        c = Number(node[1]);
                    }
                } else if (node && typeof node === 'object') {
                    f = node.f !== undefined ? Number(node.f) : -1;
                    r = node.r !== undefined ? Number(node.r) : -1;
                    c = node.c !== undefined ? Number(node.c) : -1;
                }

                if (fmtLower.includes('bonus letter') && bonusCell) {
                    let targetF = -1, targetR = -1, targetC = -1;
                    if (Array.isArray(bonusCell)) {
                        if (bonusCell.length === 3) {
                            targetF = Number(bonusCell[0]);
                            targetR = Number(bonusCell[1]);
                            targetC = Number(bonusCell[2]);
                        } else {
                            targetR = Number(bonusCell[0]);
                            targetC = Number(bonusCell[1]);
                        }
                    } else if (typeof bonusCell === 'object') {
                        targetF = bonusCell.f !== undefined ? Number(bonusCell.f) : -1;
                        targetR = bonusCell.r !== undefined ? Number(bonusCell.r) : -1;
                        targetC = bonusCell.c !== undefined ? Number(bonusCell.c) : -1;
                    }

                    if (is3D) {
                        if (f === targetF && r === targetR && c === targetC) {
                            usedBonus = true;
                            break;
                        }
                    } else {
                        if (r === targetR && c === targetC) {
                            usedBonus = true;
                            break;
                        }
                    }
                }

                let cellVal = '';
                if (is3D) {
                    if (f >= 0 && f < board.length && r >= 0 && r < board[f].length && c >= 0 && c < board[f][r].length) {
                        cellVal = String(board[f][r][c]);
                    }
                } else {
                    if (r >= 0 && r < board.length && c >= 0 && c < board[0].length) {
                        cellVal = String(board[r][c]);
                    }
                }

                if (fmtLower.includes('either') && cellVal && cellVal.includes('/')) {
                    usedBonus = true;
                    break;
                }
            }
        }
        if (!usedBonus) {
            const fallbackPath = is3D 
                ? (typeof findWordPathOnCube === 'function' ? findWordPathOnCube(word, board) : null)
                : (typeof findWordPathOnBoard === 'function' ? findWordPathOnBoard(word, board) : null);
            
            if (fallbackPath) {
                let fallbackHitsBonus = false;
                const specialCoords = new Set();
                
                if (fmtLower.includes('either')) {
                    const rows = board.length;
                    const cols = is3D ? 0 : board[0].length;
                    if (is3D) {
                        for (let f = 0; f < 6; f++) {
                            for (let r = 0; r < board[f].length; r++) {
                                for (let c = 0; c < board[f][r].length; c++) {
                                    if (board[f][r][c] && String(board[f][r][c]).includes('/')) {
                                        specialCoords.add(`${f},${r},${c}`);
                                    }
                                }
                            }
                        }
                    } else {
                        for (let r = 0; r < rows; r++) {
                            for (let c = 0; c < cols; c++) {
                                if (board[r][c] && String(board[r][c]).includes('/')) {
                                    specialCoords.add(`${r},${c}`);
                                }
                            }
                        }
                    }
                }
                
                if (fmtLower.includes('bonus letter') && bonusCell) {
                    let targetF = -1, targetR = -1, targetC = -1;
                    if (Array.isArray(bonusCell)) {
                        if (bonusCell.length === 3) {
                            targetF = Number(bonusCell[0]); targetR = Number(bonusCell[1]); targetC = Number(bonusCell[2]);
                            specialCoords.add(`${targetF},${targetR},${targetC}`);
                        } else {
                            targetR = Number(bonusCell[0]); targetC = Number(bonusCell[1]);
                            specialCoords.add(`${targetR},${targetC}`);
                        }
                    } else if (typeof bonusCell === 'object') {
                        targetF = bonusCell.f !== undefined ? Number(bonusCell.f) : -1;
                        targetR = bonusCell.r !== undefined ? Number(bonusCell.r) : -1;
                        targetC = bonusCell.c !== undefined ? Number(bonusCell.c) : -1;
                        if (is3D) specialCoords.add(`${targetF},${targetR},${targetC}`);
                        else specialCoords.add(`${targetR},${targetC}`);
                    }
                }
                
                for (const node of fallbackPath) {
                    let key = '';
                    if (Array.isArray(node)) {
                        if (node.length === 3) key = `${node[0]},${node[1]},${node[2]}`;
                        else key = `${node[0]},${node[1]}`;
                    } else if (node && typeof node === 'object') {
                        if (node.f !== undefined) key = `${node.f},${node.r},${node.c}`;
                        else key = `${node.r},${node.c}`;
                    }
                    if (specialCoords.has(key)) {
                        fallbackHitsBonus = true;
                        break;
                    }
                }
                if (fallbackHitsBonus) {
                    usedBonus = true;
                }
            }
        }
        if (usedBonus) {
            score += 1;
        }
    }

    return score;
}

window._eitherOrWordCache = {};

async function resolveEitherOrCandidate(possibleWords, preferredWord = null, dictionary = null) {
    if (!possibleWords || possibleWords.length === 0) return null;
    if (possibleWords.length === 1) return possibleWords[0];

    const cleanPref = preferredWord ? preferredWord.replace(/\[|\]|\//g, '').toUpperCase().trim() : null;
    const dict = dictionary || (window.lastGameState && (window.lastGameState.current_dictionary || (window.lastGameState.spinner_params && window.lastGameState.spinner_params.dictionary))) || 'NWL';
    const cacheKey = possibleWords.slice().sort().join('|') + `:${dict}`;

    if (window._eitherOrWordCache && window._eitherOrWordCache[cacheKey]) {
        const cached = window._eitherOrWordCache[cacheKey];
        if (cleanPref && cached.includes(cleanPref)) return cleanPref;
        if (cached.length > 0) return cached[0];
    }

    try {
        const useAw = (window.lastGameState && window.lastGameState.use_added_words !== undefined) ? window.lastGameState.use_added_words : true;
        const res = await fetch('/api/resolve_either_or', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                candidates: possibleWords,
                dictionary: dict,
                use_added_words: useAw
            })
        });
        if (res.ok) {
            const data = await res.json();
            if (data && data.valid_words && Array.isArray(data.valid_words)) {
                window._eitherOrWordCache = window._eitherOrWordCache || {};
                window._eitherOrWordCache[cacheKey] = data.valid_words;
                if (cleanPref && data.valid_words.includes(cleanPref)) return cleanPref;
                if (data.valid_words.length > 0) return data.valid_words[0];
            } else if (data && data.valid_word) {
                return data.valid_word;
            }
        }
    } catch (e) {
        console.warn('[play.js] Error resolving Either/Or candidate:', e);
    }
    return cleanPref || possibleWords[0];
}

let _lastSubmitWord = '';
let _lastSubmitTime = 0;

async function submitWord(wordParam = null, pathParam = null, _quFallback = false) {
    window._playedCurrentRound = true;
    try {
        const input = document.getElementById('word-input');
    let word = (wordParam ? wordParam : (input ? input.value : '')).trim().toUpperCase();
    const roomId = getCurrentRoomId();

    const now = Date.now();
    if (!_quFallback && word && word === _lastSubmitWord && (now - _lastSubmitTime) < 500) {
        console.warn(`[play.js] Debouncing rapid duplicate submitWord for "${word}"`);
        return;
    }
    _lastSubmitWord = word;
    _lastSubmitTime = now;
    
    // Clear input immediately (no yellow tint — it's visual noise before validation color)
    if (input) {
        window.isProgrammaticClear = true;
        input.value = '';
        input.dispatchEvent(new Event('input'));
        window.isProgrammaticClear = false;
    }

    // Reset selection path and visual highlights on submission
    if (typeof mouseState !== 'undefined' && mouseState) {
        mouseState.selectedPath = [];
        mouseState.visitedCells = new Set();
        mouseState.isDown = false;
        mouseState.isBoardTileSelection = false;
    }
    document.querySelectorAll('.board-cell.selected, .board-cell.current, .board-cell.typing-highlight').forEach(c => {
        c.classList.remove('selected', 'current', 'typing-highlight');
        if (typeof applyDensityToCell === 'function') applyDensityToCell(c);
    });
    const subTappedEl = document.getElementById('subanagrams-tapped-word');
    if (subTappedEl) {
        subTappedEl.textContent = '';
    }

    console.log('[play.js] submitWord entering:', word, 'Room:', roomId);
    if (!word) {
        console.warn('[play.js] Empty word submission ignored');
        return;
    }



    // 1. PATH RESOLUTION
    let finalPath = pathParam;
    let usesEitherOrTile = false;
    const board = window.lastGameState ? window.lastGameState.board : null;
    if (!finalPath && word && board) {
        const is3D = board.length === 6 && Array.isArray(board[0]) && Array.isArray(board[0][0]);
        finalPath = (is3D && typeof findWordPathOnCube === 'function') 
            ? findWordPathOnCube(word, board) 
            : (typeof findWordPathOnBoard === 'function' ? findWordPathOnBoard(word, board) : null);
        if (finalPath) {
            finalPath = finalPath.map(p => {
                if (typeof p.f !== 'undefined') return [p.f, p.r, p.c];
                return [p.r, p.c];
            });
        }
    }
    
    // --- PATH CANDIDATE RESOLUTION (Either/Or tiles and Q/QU tiles) ---
    const boardFormat = (window.lastGameState && window.lastGameState.current_board_format) ? window.lastGameState.current_board_format : 'Normal';
    const isEO = boardFormat.toLowerCase().includes('either');
    let hasSpecialTileInPath = false;
    if (finalPath && board) {
        for (const node of finalPath) {
            let cellVal = '';
            if (node.length === 3) {
                const [f, r, c] = node;
                if (f >= 0 && f < board.length && r >= 0 && r < board[f].length && c >= 0 && c < board[f][r].length) {
                    cellVal = String(board[f][r][c]);
                }
            } else if (node.length === 2) {
                const [r, c] = node;
                if (r >= 0 && r < board.length && c >= 0 && c < board[0].length) {
                    cellVal = String(board[r][c]);
                }
            }
            const cU = cellVal.toUpperCase();
            if (cellVal.includes('/') || cU === 'Q' || cU === 'QU') {
                hasSpecialTileInPath = true;
                break;
            }
        }
    }

    if (finalPath && (isEO || hasSpecialTileInPath) && board) {
        let possibleWords = [''];
        let validPath = true;

        for (const node of finalPath) {
            let cellVal = '';
            if (node.length === 3) {
                const [f, r, c] = node;
                if (f >= 0 && f < board.length && r >= 0 && r < board[f].length && c >= 0 && c < board[f][r].length) {
                    cellVal = String(board[f][r][c]);
                } else {
                    validPath = false;
                    break;
                }
            } else {
                const [r, c] = node;
                if (r >= 0 && r < board.length && c >= 0 && c < board[0].length) {
                    cellVal = String(board[r][c]);
                } else {
                    validPath = false;
                    break;
                }
            }

            if (cellVal.includes('/')) {
                usesEitherOrTile = true;
                const options = cellVal.split('/');
                let newWords = [];
                for (const prefix of possibleWords) {
                    for (const opt of options) {
                        const optUpper = opt.toUpperCase();
                        if (optUpper === 'Q' || optUpper === 'QU') {
                            newWords.push(prefix + 'QU');
                            newWords.push(prefix + 'Q');
                        } else {
                            newWords.push(prefix + opt);
                        }
                    }
                }
                possibleWords = newWords;
            } else {
                const cellUpper = cellVal.toUpperCase();
                let additions = [cellVal];
                if (cellUpper === 'Q' || cellUpper === 'QU') {
                    additions = ['QU', 'Q'];
                }
                let newWords = [];
                for (const prefix of possibleWords) {
                    for (const add of additions) {
                        newWords.push(prefix + add);
                    }
                }
                possibleWords = newWords;
            }
        }

        if (validPath) {
            let validOptions = [];
            let wordList = [];
            if (window.lastGameState && window.lastGameState.all_words) {
                const allWordsState = window.lastGameState.all_words;
                if (Array.isArray(allWordsState)) {
                    wordList = allWordsState;
                } else if (allWordsState && typeof allWordsState === 'object') {
                    wordList = Object.keys(allWordsState);
                }
            }
            for (const w of possibleWords) {
                const isVal = wordList.some(item => {
                    const wText = (typeof item === 'string' ? item : (item.word || '')) || '';
                    return wText.toUpperCase() === w.toUpperCase();
                });
                if (isVal) {
                    validOptions.push(w.toUpperCase());
                }
            }

            let submittedClean = word.replace(/\[|\]|\//g, '').toUpperCase();
            if (validOptions.includes(submittedClean)) {
                word = submittedClean;
            } else if (validOptions.length >= 1) {
                word = validOptions[0];
            } else if (possibleWords.length > 1) {
                const resolved = await resolveEitherOrCandidate(possibleWords, submittedClean);
                if (resolved) {
                    word = resolved;
                } else if (possibleWords.some(w => w.toUpperCase() === submittedClean)) {
                    word = submittedClean;
                } else if (possibleWords.length > 0) {
                    word = possibleWords[0];
                }
            } else if (possibleWords.some(w => w.toUpperCase() === submittedClean)) {
                word = submittedClean;
            } else if (possibleWords.length > 0) {
                word = possibleWords[0];
            }
        }
    }

    // Define currentUser for consistency in local updates
    let currentUser = window.currentUser || (window.lastGameState && window.lastGameState.your_username) || localStorage.getItem('morpheme_username') || '';
    currentUser = currentUser.trim();

    console.log(`[play.js] Attempting submission: "${word}" (Path: ${finalPath ? 'Yes' : 'No'})`);

        if (isTournamentPlay) {
            handleTournamentWord(word, finalPath);
            return;
        }

        if (isPrivateMatchPlay) {
            await handlePrivateMatchWord(word, finalPath);
            return;
        }

    if (!word) return;
    
    if (!roomId) {
        console.warn('[play.js] Submission failed: No active Room ID found');
        showValidationFeedback('Not in a game room', false);
        return;
    }

    console.log(`[play.js] Submitting word "${word}" to room ${roomId} via ${currentInputMethod}`);

    // --- INSTANT LOCAL VALIDATION (zero hesitation) ---
    let optimisticColor = null; // 'red' | 'blue' | 'green' | 'purple'
    let optimisticIsDefinitive = false;
    const preState = window.lastGameState;
    if (preState) {
        const minLen = preState.current_min_length || (preState.spinner_params ? preState.spinner_params.min_word_length : 3) || 3;
        const effectiveLen = word.replace(/Q(?!U)/g, 'QU').length;

        let alreadyFound = false;
        if (window._localSubmittedWords && window._localSubmittedWords.has(word)) {
            alreadyFound = true;
        } else if (preState.game_type === 'fcfs') {
            alreadyFound = preState.players && preState.players.some(p =>
                p.submitted_words && p.submitted_words.some(w => (typeof w === 'object' ? (w.word || '') : w).toUpperCase() === word)
            );
        } else {
            const myPlayer = preState.players && preState.players.find(p =>
                p.username && currentUser && p.username.toLowerCase() === currentUser.toLowerCase()
            );
            alreadyFound = myPlayer && myPlayer.submitted_words &&
                myPlayer.submitted_words.some(w => (typeof w === 'object' ? (w.word || '') : w).toUpperCase() === word);
        }

        if (alreadyFound) {
            // Definitively already found — flash purple immediately and return
            showValidationFeedback('Already found!', false, false, finalPath);
            clearSubmissionVisuals();
            return;
        } else if (effectiveLen < minLen) {
            // Too short — flash TOO SHORT immediately and return
            showValidationFeedback(`${word.toUpperCase()} IS TOO SHORT (MIN: ${minLen}L)`, false, false, finalPath);
            clearSubmissionVisuals();
            return;
        } else {
            // Check dictionary validity locally using the authoritative all_words list from the game state
            const allWordsState = preState.all_words || [];
            let wordList = [];
            if (Array.isArray(allWordsState)) {
                wordList = allWordsState;
            } else if (allWordsState && typeof allWordsState === 'object') {
                wordList = Object.keys(allWordsState);
            }

            const curFmtLow = String(preState.board_format || '').toLowerCase();
            const isPenaltyMode = curFmtLow.includes('penalty');
            const is24H = !!((preState && ((preState.time_limit >= 7200) || (preState.room_id && (preState.room_id.includes('24h') || preState.room_id.includes('86400'))) || (preState.game_type === '24h'))) ||
                (roomId && (roomId.includes('24h') || roomId.includes('86400'))));

            if (wordList.length > 0) {
                // Word list is populated and trustworthy — check locally for instant flash.
                if (!preState._allWordsSet || preState._allWordsSetSource !== preState.all_words) {
                    preState._allWordsSet = new Set(wordList.map(w => (typeof w === 'string' ? w : (w.word || '')).trim().toUpperCase()));
                    preState._allWordsSetSource = preState.all_words;
                }
                let isInWordList = preState._allWordsSet.has(word);

                // Q/QU Auto-Resolution: If word has QU but only Q variant is in word list (e.g. QUINDAR -> QINDAR),
                // or word has Q and only QU variant is in word list (e.g. QICK -> QUICK):
                if (!isInWordList && /QU/i.test(word) && preState._allWordsSet.has(word.replace(/QU/g, 'Q'))) {
                    const altWord = word.replace(/QU/g, 'Q');
                    word = altWord;
                    isInWordList = true;
                    if (board) {
                        const is3D = board.length === 6 && Array.isArray(board[0]) && Array.isArray(board[0][0]);
                        finalPath = (is3D && typeof findWordPathOnCube === 'function') 
                            ? findWordPathOnCube(word, board) 
                            : (typeof findWordPathOnBoard === 'function' ? findWordPathOnBoard(word, board) : finalPath);
                    }
                } else if (!isInWordList && /Q(?!U)/i.test(word) && preState._allWordsSet.has(word.replace(/Q(?!U)/g, 'QU'))) {
                    const altWord = word.replace(/Q(?!U)/g, 'QU');
                    word = altWord;
                    isInWordList = true;
                    if (board) {
                        const is3D = board.length === 6 && Array.isArray(board[0]) && Array.isArray(board[0][0]);
                        finalPath = (is3D && typeof findWordPathOnCube === 'function') 
                            ? findWordPathOnCube(word, board) 
                            : (typeof findWordPathOnBoard === 'function' ? findWordPathOnBoard(word, board) : finalPath);
                    }
                }

                if (isInWordList) {
                    // Confirmed valid — check if it's Bonus Word OR uses Bonus Letter tile
                    const isBonusWord = preState.bonus_word && word === preState.bonus_word.toUpperCase();
                    let usesBonusLetterTile = false;
                    const _bonusFmtLow = (preState.current_board_format || '').toLowerCase();
                    const _isBonusFmt = _bonusFmtLow.includes('bonus letter') || _bonusFmtLow.trim() === 'bonus';
                    if (_isBonusFmt && preState.bonus_cell && finalPath) {
                        const bc = preState.bonus_cell;
                        let targetF = -1, targetR = -1, targetC = -1;
                        if (Array.isArray(bc)) {
                            if (bc.length === 3) { targetF = Number(bc[0]); targetR = Number(bc[1]); targetC = Number(bc[2]); }
                            else if (bc.length === 2) { targetR = Number(bc[0]); targetC = Number(bc[1]); }
                        } else if (typeof bc === 'object') {
                            targetF = bc.f !== undefined ? Number(bc.f) : -1;
                            targetR = bc.r !== undefined ? Number(bc.r) : -1;
                            targetC = bc.c !== undefined ? Number(bc.c) : -1;
                        }
                        for (const node of finalPath) {
                            let f = -1, r = -1, c = -1;
                            if (Array.isArray(node)) {
                                if (node.length === 3) { f = Number(node[0]); r = Number(node[1]); c = Number(node[2]); }
                                else if (node.length === 2) { r = Number(node[0]); c = Number(node[1]); }
                            } else if (node && typeof node === 'object') {
                                f = node.f !== undefined ? Number(node.f) : -1;
                                r = node.r !== undefined ? Number(node.r) : -1;
                                c = node.c !== undefined ? Number(node.c) : -1;
                            }
                            if (targetF !== -1 ? (f === targetF && r === targetR && c === targetC) : (r === targetR && c === targetC)) {
                                usesBonusLetterTile = true;
                                break;
                            }
                        }
                    }

                    const isBonus = isBonusWord;
                    const showBonusMsg = isBonusWord && !usesEitherOrTile;
                    const localPts = calculateWordScoreLocally(word, finalPath);
                    const msg = showBonusMsg 
                        ? `BONUS WORD! (${localPts} PTS)`
                        : (usesBonusLetterTile ? `${word.toUpperCase()} VALID (+1 BONUS LTR! ${localPts} PTS)` : `${word.toUpperCase()} VALID (${localPts} PTS)`);
                    
                    showValidationFeedback(msg, true, isBonusWord, finalPath, true);
                    optimisticColor = isBonusWord ? 'green' : 'blue';
                    optimisticIsDefinitive = true;

                    // Optimistic Instant UI Update: Add word to local lists immediately during active rounds
                    const isRoundActive = (preState && preState.state === 'active');
                    if (isRoundActive) {
                        window._localSubmittedWords = window._localSubmittedWords || new Set();
                        if (!window._localSubmittedWords.has(word)) {
                            window._localSubmittedWords.add(word);
                            window._localSubmittedWordsList = window._localSubmittedWordsList || [];
                            window._localSubmittedWordsList.push({
                                word: word,
                                points: localPts,
                                score_details: isBonusWord ? { base: Math.max(0, localPts - word.length), bonus_word_points: word.length, total: localPts } : { base: localPts, total: localPts },
                                is_bonus: isBonusWord,
                                time: Date.now() / 1000
                            });

                            const myPlayer = preState.players && preState.players.find(p =>
                                (currentUser && p.username && p.username.toLowerCase().trim() === currentUser.toLowerCase().trim()) ||
                                (window.currentUserId && p.user_id && String(p.user_id) === String(window.currentUserId)) ||
                                (preState.your_user_id && p.user_id && String(p.user_id) === String(preState.your_user_id))
                            );
                            if (myPlayer) {
                                myPlayer.submitted_words = myPlayer.submitted_words || [];
                                const wUpper = word.toUpperCase();
                                if (!myPlayer.submitted_words.some(w => (typeof w === 'string' ? w : (w && w.word) || '').toUpperCase() === wUpper)) {
                                    myPlayer.submitted_words.push({
                                        word: word,
                                        points: localPts,
                                        score_details: isBonusWord ? { base: Math.max(0, localPts - word.length), bonus_word_points: word.length, total: localPts } : { base: localPts, total: localPts },
                                        is_bonus: isBonusWord,
                                        time: Date.now() / 1000
                                    });
                                    myPlayer.score = (myPlayer.score || 0) + localPts;
                                }
                                myPlayer.words_count = myPlayer.submitted_words.length;
                            }

                            if (typeof requestAnimationFrame === 'function') {
                                requestAnimationFrame(() => {
                                    if (typeof updateWordLengthRadar === 'function' && window.lastGameState) {
                                        updateWordLengthRadar(window.lastGameState);
                                    }
                                    if (typeof updateGameState === 'function') {
                                        updateGameState(preState);
                                    }
                                });
                            } else {
                                if (typeof updateWordLengthRadar === 'function' && window.lastGameState) {
                                    updateWordLengthRadar(window.lastGameState);
                                }
                                if (typeof updateGameState === 'function') {
                                    updateGameState(preState);
                                }
                            }
                        }
                    }
                } else {
                    // Confirmed invalid locally — flash red at the exact same instant (0ms) and duration as the blue flash across all rooms (including 24h & penalty)
                    const invMsg = isPenaltyMode
                        ? `${word.toUpperCase()} INVALID (-3 PTS)`
                        : `${word.toUpperCase()} INVALID`;
                    showValidationFeedback(invMsg, false, false, finalPath, true);
                    optimisticColor = 'red';
                    optimisticIsDefinitive = false;
                }
            }
        }
    }

    let serverPath = finalPath;
    if (serverPath && window.isBoardTransposed) {
        serverPath = serverPath.map(node => {
            if (Array.isArray(node) && node.length === 2) {
                return [node[1], node[0]]; // Swapping r and c back to untranspose for server
            }
            return node;
        });
    }

    // Determine submission input method: typed words are keyboard, traced words are mouse/touch
    if (pathParam !== null && pathParam.length > 0) {
        currentInputMethod = (lastTouchTime && Date.now() - lastTouchTime < 3000) ? 'touch' : 'mouse';
    } else {
        currentInputMethod = 'keyboard';
    }

    try {
        // Use a timeout + keepalive to handle mobile network stalls gracefully.
        // keepalive ensures the request completes even if the page visibility changes mid-flight.
        // Timeout is 8s — fast enough to surface real errors, long enough for normal server load.
        const submitBodyJson = JSON.stringify({
            word: word,
            input_method: currentInputMethod,
            path: serverPath
        });

        let response = null;
        let lastError = null;
        for (let attempt = 0; attempt < 3; attempt++) {
            const controller = new AbortController();
            const fetchTimeout = setTimeout(() => controller.abort(), 4500);
            try {
                response = await fetch(`/room/${roomId}/submit_word`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    signal: controller.signal,
                    body: submitBodyJson
                });
            } catch (err) {
                lastError = err;
                console.warn(`[play.js] Submit attempt ${attempt + 1} network error for "${word}":`, err);
                if (attempt < 2) {
                    await new Promise(r => setTimeout(r, 200));
                    continue;
                }
                throw err;
            } finally {
                clearTimeout(fetchTimeout);
            }
            // 503 = server lock busy. Retry up to 2 times after 250ms.
            if (response && response.status === 503 && attempt < 2) {
                console.warn(`[play.js] Submit got 503 (server busy) for "${word}" — retrying in 250ms`);
                await new Promise(r => setTimeout(r, 250));
                continue;
            }
            if (response && response.ok) {
                break;
            }
        }
        if (!response || !response.ok) {
            if (lastError) throw lastError;
            throw new Error(`HTTP ${response ? response.status : 'error'}`);
        }
        const data = await response.json();

        // QU-TILE FALLBACK (mouse/swipe only): If the word failed and it contains QU
        // from a Q tile, strip the U and resubmit. E.g. QUANAT → QANAT.
        // Only fires once (_quFallback guard) and only for mouse/swipe (pathParam non-null).
        if (!data.success && !_quFallback && pathParam !== null && /QU/.test(word)) {
            const strippedWord = word.replace(/QU/g, 'Q');
            if (strippedWord !== word) {
                const wordsList = (window.lastGameState && window.lastGameState.board_all_words) ? window.lastGameState.board_all_words : null;
                if (wordsList && Array.isArray(wordsList) && !wordsList.includes(strippedWord)) {
                    // Not valid even stripped; don't retry, let the invalid response handle it
                } else {
                    console.log(`[play.js] QU-tile fallback: retrying "${word}" as "${strippedWord}"`);
                    submitWord(strippedWord, pathParam, true);
                    return;
                }
            }
        }

        // Determine the server's actual color result.
        const currentState = window.lastGameState;
        const serverIsPenalty = Boolean(data.is_penalty || (data.message && data.message.toUpperCase().includes('PENALTY')) || (data.points !== undefined && data.points < 0));
        const serverIsActuallyValid = data.success && !serverIsPenalty;
        const isBonusWord = serverIsActuallyValid && currentState && currentState.bonus_word && data.word && data.word.toUpperCase() === currentState.bonus_word.toUpperCase();
        const hasBonusLetter = data.score_details ? ((data.score_details.bonus_letter_points || 0) > 0) : false;
        const isBonus = isBonusWord;
        const serverIsAlreadyFound = data.message && data.message.toUpperCase().includes('ALREADY FOUND');
        let serverColor = 'red';
        if (serverIsAlreadyFound) {
            serverColor = 'purple';
        } else if (serverIsActuallyValid) {
            serverColor = isBonusWord ? 'green' : 'blue';
        }

        if (!finalPath && data.path) {
            finalPath = data.path;
        }

        let msg;
        if (serverIsActuallyValid) {
            msg = isBonusWord 
                ? `BONUS WORD! (${data.points} PTS)`
                : (hasBonusLetter ? `${(data.word || word).toUpperCase()} VALID (+1 BONUS LTR! ${data.points} PTS)` : `${(data.word || word).toUpperCase()} VALID (${data.points} PTS)`);
        } else if (serverIsPenalty) {
            msg = data.message || `${word.toUpperCase()} PENALTY (${data.points !== undefined ? data.points : -3})`;
        } else {
            msg = data.message || `${word.toUpperCase()} INVALID`;
        }

        if (optimisticColor !== null && optimisticColor === serverColor) {
            // Local optimistic check ALREADY flashed tiles/input and showed feedback!
            // Skip redundant second flash on server response.
        } else {
            // Local check didn't run or server result differs from local check — trigger feedback flash
            // If optimistic check flashed red but server confirms SUCCESS, ALWAYS play success sound!
            const shouldPlayServerSound = (optimisticColor === null) || (serverIsActuallyValid && optimisticColor === 'red') || serverIsPenalty;
            showValidationFeedback(msg, serverIsActuallyValid, isBonusWord, finalPath, shouldPlayServerSound);
        }



        let isSpecialSkip = false;
        const preState = window.lastGameState;
        if (preState) {
            const minLen = preState.current_min_length || (preState.spinner_params ? preState.spinner_params.min_word_length : 3) || 3;
            const effectiveLen = word.replace(/Q(?!U)/g, 'QU').length;
            
            let alreadyFound = false;
            if (window._localSubmittedWords && window._localSubmittedWords.has(word)) {
                alreadyFound = true;
            } else if (preState.game_type === 'fcfs') {
                alreadyFound = preState.players && preState.players.some(p =>
                    p.submitted_words && p.submitted_words.some(w => (typeof w === 'object' ? (w.word || '') : w).toUpperCase() === word)
                );
            } else {
                const myPlayer = preState.players && preState.players.find(p =>
                    p.username && currentUser && p.username.toLowerCase() === currentUser.toLowerCase()
                );
                alreadyFound = myPlayer && myPlayer.submitted_words &&
                    myPlayer.submitted_words.some(w => (typeof w === 'object' ? (w.word || '') : w).toUpperCase() === word);
            }
            
            if (alreadyFound || effectiveLen < minLen) {
                isSpecialSkip = true;
            }
        }
        if (serverIsAlreadyFound) {
            isSpecialSkip = true;
        }

        if (serverIsActuallyValid) {
            window._localSubmittedWords = window._localSubmittedWords || new Set();
            window._localSubmittedWords.add(word);
            window._localSubmittedWordsList = window._localSubmittedWordsList || [];
            
            const cleanWord = (data.word || word).toUpperCase();
            const bwUpper = (currentState && currentState.bonus_word ? currentState.bonus_word : '').trim().toUpperCase();
            const isServerBonus = Boolean(bwUpper ? (cleanWord === bwUpper) : data.is_bonus);

            const existingLocalIdx = window._localSubmittedWordsList.findIndex(item =>
                (typeof item === 'string' ? item : (item && item.word) || '').toUpperCase() === cleanWord
            );
            if (existingLocalIdx >= 0) {
                window._localSubmittedWordsList[existingLocalIdx] = {
                    word: data.word || word,
                    points: data.points || 0,
                    score_details: data.score_details || {},
                    is_bonus: isServerBonus,
                    time: window._localSubmittedWordsList[existingLocalIdx].time || (Date.now() / 1000)
                };
            } else {
                window._localSubmittedWordsList.push({
                    word: data.word || word,
                    points: data.points || 0,
                    score_details: data.score_details || {},
                    is_bonus: isServerBonus,
                    time: Date.now() / 1000
                });
            }
            recordGuessResult(true, true);
            if (typeof updateWordLengthRadar === 'function' && window.lastGameState) {
                updateWordLengthRadar(window.lastGameState);
            }
        } else if (serverIsPenalty) {
            window._localSubmittedWords = window._localSubmittedWords || new Set();
            window._localSubmittedWords.add(word);
            recordGuessResult(false, finalPath && finalPath.length > 0, false);
        } else {
            // Server rejected the word: roll back optimistic addition
            if (window._localSubmittedWords) {
                window._localSubmittedWords.delete(word);
            }
            if (window._localSubmittedWordsList) {
                window._localSubmittedWordsList = window._localSubmittedWordsList.filter(
                    item => (typeof item === 'string' ? item : (item && item.word) || '').toUpperCase() !== word
                );
            }
            if (typeof updateWordLengthRadar === 'function' && window.lastGameState) {
                updateWordLengthRadar(window.lastGameState);
            }
            if (typeof updateGameState === 'function') {
                updateGameState();
            }
            recordGuessResult(false, finalPath && finalPath.length > 0, isSpecialSkip);
        }

        if (data.success) {
            const currentState = window.lastGameState;
            if (currentState) {
                if (!window.currentUserId && currentState.your_user_id) {
                    window.currentUserId = currentState.your_user_id;
                }

                const me = currentState.players && currentState.players.find(p => 
                    (p.username && p.username.toLowerCase().trim() === (currentUser || "").toLowerCase().trim()) ||
                    (p.user_id && String(p.user_id) === String(window.currentUserId || ''))
                );
                if (me) {
                    me.score = Math.max(0, data.new_score);
                    me.submitted_words = me.submitted_words || [];
                    const wordUpper = (data.word || word).toUpperCase();
                    const existingWordIdx = me.submitted_words.findIndex(w => (typeof w === 'string' ? w : (w && w.word) || '').toUpperCase() === wordUpper);
                    if (existingWordIdx >= 0) {
                        me.submitted_words[existingWordIdx] = {
                            word: data.word || word,
                            points: data.points || 0,
                            score_details: data.score_details || {},
                            time: me.submitted_words[existingWordIdx].time || (Date.now() / 1000)
                        };
                    } else {
                        me.submitted_words.push({
                            word: data.word || word,
                            points: data.points || 0,
                            score_details: data.score_details || {},
                            time: Date.now() / 1000
                        });
                    }
                    me.words_count = me.submitted_words.length;
                    renderPlayers(currentState.players, currentUser, currentState);
                }

                // USER: INSTANT DENSITY UPDATE & SUBANAGRAMS DYNAMIC REMAINING UPDATE
                if (data.cell_density) {
                    currentState.cell_density = data.cell_density;
                    currentState.max_cell_density = data.max_cell_density;
                }
                const isSubanagrams = (currentState.game_type === 'subanagrams') ||
                    (currentState.room_id && currentState.room_id.includes('subanagrams')) ||
                    document.body.classList.contains('is-subanagrams');
                if (isSubanagrams || activeWordsTab === 'remaining' || data.cell_density) {
                    updateGameState(currentState);
                }

                const listEl = document.getElementById('submitted-words-list');
                const wordsStats = document.getElementById('words-stats');

                // Local UI Update: Add word immediately to the list for instant feedback if not already rendered
                const isFcfs = (currentState.game_type === 'fcfs');
                
                if (!isFcfs) {
                    // Standard, Split, Accumulative, 3D, and Solo modes
                    if (listEl) {
                        const placeholder = listEl.querySelector('.placeholder');
                        if (placeholder) placeholder.remove();

                        const cleanWord = (data.word || word).toUpperCase();
                        const bwUpper = (currentState.bonus_word || '').trim().toUpperCase();
                        const isBonus = Boolean(bwUpper ? (cleanWord === bwUpper) : data.is_bonus);

                        // Prevent duplicate row: Check if word is already in DOM (e.g. from optimistic instant render)
                        const existingWordItem = Array.from(listEl.querySelectorAll('.word-item')).find(item => {
                            const raw = (item.dataset.word || item.querySelector('span')?.textContent || '').trim();
                            const w = raw.replace(/^[✓✔\s*]+/, '').toUpperCase().trim();
                            return w === cleanWord;
                        });

                        if (!existingWordItem) {
                            let className = 'word-item player-word' + (isBonus ? ' bonus-word' : '') + (data.points < 0 ? ' penalty-word' : '');
                            const newDiv = document.createElement('div');
                            newDiv.className = className;
                            newDiv.dataset.word = data.word || word;
                            newDiv.style.cssText = 'display:flex; justify-content:space-between; animation: slideIn 0.3s ease; cursor:pointer;';
                            newDiv.innerHTML = `<span><span class="found-indicator present">✓</span>${data.word || word}</span><span style="opacity:0.8">${data.points}</span>`;
                            newDiv.onclick = (e) => {
                                if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
                                const w = newDiv.dataset.word || data.word || word;
                                if (w && typeof window.toggleWordSelection === 'function') {
                                    window.toggleWordSelection(w, newDiv);
                                }
                            };
                            listEl.prepend(newDiv);
                        } else {
                            // Already in DOM: update the points display and ensure bonus-word class is attached if it's the bonus word
                            if (isBonus && !existingWordItem.classList.contains('bonus-word')) {
                                existingWordItem.classList.add('bonus-word');
                            }
                            const ptsSpan = existingWordItem.querySelector('span:last-child');
                            if (ptsSpan && data.points !== undefined) {
                                ptsSpan.textContent = data.points;
                            }
                        }
                        // Guarantee newly submitted word at top is in visible viewport
                        requestAnimationFrame(() => { listEl.scrollTop = 0; });
                    }

                    if (wordsStats && data.points > 0) {
                        // Update the "Found/Total" counter immediately
                        const parts = wordsStats.textContent.match(/(\d+)\/(\d+) - (\d+)% \(([\d,]+) total pts\)/);
                        if (parts) {
                            let found = parseInt(parts[1]) + 1;
                            const total = parseInt(parts[2]);
                            const percent = total > 0 ? Math.round((found / total) * 100) : 0;
                            const totalPoints = parts[4];
                            wordsStats.textContent = `${found}/${total} - ${percent}% (${totalPoints} total pts)`;
                        } else {
                            const partsSimple = wordsStats.textContent.match(/(\d+)\/(\d+) - (\d+)%/);
                            if (partsSimple) {
                                let found = parseInt(partsSimple[1]) + 1;
                                const total = parseInt(partsSimple[2]);
                                const percent = total > 0 ? Math.round((found / total) * 100) : 0;
                                wordsStats.textContent = `${found}/${total} - ${percent}%`;
                            }
                        }
                    }
                } else {
                    // FCFS Mode: Shared Feed update
                    if (listEl) {
                        const placeholder = listEl.querySelector('.placeholder');
                        if (placeholder) placeholder.remove();

                        const itemId = `feed-${currentUser}-${data.word}`.replace(/\s+/g, '');
                        const cleanWord = (data.word || word).toUpperCase();
                        const existingFeedItem = document.getElementById(itemId) || Array.from(listEl.querySelectorAll('.feed-word')).find(span => span.textContent.trim().toUpperCase() === cleanWord);

                        if (!existingFeedItem) {
                            const html = `<div id="${itemId}" class="feed-item myself" style="animation: slideInRight 0.3s ease;">
                                <span class="feed-word">${data.word}</span>
                                <span class="feed-info">${currentUser} • ${data.points}pts</span>
                            </div>`;
                            listEl.insertAdjacentHTML('afterbegin', html);
                            
                            const panelEl = listEl.parentElement;
                            requestAnimationFrame(() => { if (panelEl) panelEl.scrollTop = 0; });
                        }
                    }

                    if (wordsStats) {
                        const parts = wordsStats.textContent.match(/(\d+)\/(\d+) - (\d+)% \(([\d,]+) total pts\)/);
                        if (parts) {
                            let found = parseInt(parts[1]) + 1;
                            const total = parseInt(parts[2]);
                            const percent = total > 0 ? Math.round((found / total) * 100) : 0;
                            const totalPoints = parts[4];
                            wordsStats.textContent = `${found}/${total} - ${percent}% (${totalPoints} total pts)`;
                        } else {
                            const partsSimple = wordsStats.textContent.match(/(\d+)\/(\d+) - (\d+)%/);
                            if (partsSimple) {
                                let found = parseInt(partsSimple[1]) + 1;
                                const total = parseInt(partsSimple[2]);
                                const percent = total > 0 ? Math.round((found / total) * 100) : 0;
                                wordsStats.textContent = `${found}/${total} - ${percent}%`;
                            }
                        }
                    }
                }
            }
        }
    } catch (error) {
        console.error('Error submitting word:', error);
        showValidationFeedback('Submission Error', false, false, finalPath, true);
    }
    } finally {
        clearSubmissionVisuals();
    }
}

function recordGuessResult(isValid, isOnBoard, isSpecialSkip = false) {
    if (isValid) {
        wrongGuessesOnBoardCount = 0;
        return;
    }
    if (isSpecialSkip) return;
    if (isOnBoard) {
        wrongGuessesOnBoardCount = (wrongGuessesOnBoardCount || 0) + 1;
        if (wrongGuessesOnBoardCount >= 4) {
            showGuessingPopup();
        }
    }
}

let activeGuessingScrollPrevent = null;

function cleanupGuessingPopup() {
    if (activeGuessingScrollPrevent) {
        document.removeEventListener('wheel', activeGuessingScrollPrevent, { passive: false });
        document.removeEventListener('touchmove', activeGuessingScrollPrevent, { passive: false });
        activeGuessingScrollPrevent = null;
    }
    const popup = document.getElementById('guessing-popup');
    if (popup) {
        popup.remove();
    }
    document.body.style.overflow = '';
    window.isPopupVisible = false;
    const boardPanel = document.querySelector('.board-panel') || document.getElementById('game-board');
    if (boardPanel) {
        boardPanel.style.pointerEvents = 'auto';
    }
}
window.cleanupGuessingPopup = cleanupGuessingPopup;

function showGuessingPopup() {
    if (window.lastGameState && window.lastGameState.time_limit >= 7200) return;
    if (document.getElementById('guessing-popup')) return;

    // Clean up any stale listeners/popups first
    cleanupGuessingPopup();

    const originalOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    // Global scroll/swipe lock for the entire document
    activeGuessingScrollPrevent = function(e) {
        if (e.cancelable !== false) {
            e.preventDefault();
        }
    };
    document.addEventListener('wheel', activeGuessingScrollPrevent, { passive: false });
    document.addEventListener('touchmove', activeGuessingScrollPrevent, { passive: false });

    const popup = document.createElement('div');
    popup.id = 'guessing-popup';
    popup.innerHTML = `
        <div class="guessing-popup-card">
            <div class="guessing-popup-icon">⚠️</div>
            <div class="guessing-popup-text">You're guessing!</div>
        </div>
    `;

    popup.style.position = 'fixed';
    popup.style.top = '0';
    popup.style.left = '0';
    popup.style.width = '100vw';
    popup.style.height = '100vh';
    popup.style.display = 'flex';
    popup.style.justifyContent = 'center';
    popup.style.alignItems = 'center';
    popup.style.zIndex = '999999';
    popup.style.backdropFilter = 'blur(8px)';
    popup.style.webkitBackdropFilter = 'blur(8px)';
    popup.style.background = 'rgba(0, 0, 0, 0.4)';
    popup.style.opacity = '0';
    popup.style.transition = 'opacity 0.25s ease';

    if (!document.getElementById('guessing-popup-styles')) {
        const style = document.createElement('style');
        style.id = 'guessing-popup-styles';
        style.textContent = `
            .guessing-popup-card {
                background: var(--card-bg, rgba(30, 30, 30, 0.85));
                border: 1px solid rgba(255, 255, 255, 0.1);
                box-shadow: 0 20px 40px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.05);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border-radius: 16px;
                padding: 30px 50px;
                display: flex;
                flex-direction: column;
                align-items: center;
                gap: 15px;
                transform: scale(0.9);
                transition: transform 0.25s cubic-bezier(0.34, 1.56, 0.64, 1);
                color: var(--text-primary, #ffffff);
            }
            .guessing-popup-icon {
                font-size: 3rem;
                animation: popup-wiggle 1s ease infinite alternate;
            }
            .guessing-popup-text {
                font-size: 1.6rem;
                font-weight: 800;
                letter-spacing: 0.5px;
                text-align: center;
                background: linear-gradient(135deg, #ff4e50, #f9d423);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                animation: text-pulse 1.5s ease-in-out infinite alternate;
            }
            @keyframes popup-wiggle {
                0% { transform: rotate(-5deg); }
                100% { transform: rotate(5deg); }
            }
            @keyframes text-pulse {
                0% { opacity: 0.85; filter: drop-shadow(0 0 2px rgba(249, 212, 35, 0.3)); }
                100% { opacity: 1; filter: drop-shadow(0 0 10px rgba(255, 78, 80, 0.5)); }
            }
        `;
        document.head.appendChild(style);
    }

    document.body.appendChild(popup);

    popup.offsetHeight;
    popup.style.opacity = '1';
    popup.querySelector('.guessing-popup-card').style.transform = 'scale(1)';

    window.isPopupVisible = true;

    if (mouseState) {
        mouseState.isDown = false;
        mouseState.selectedPath = [];
        mouseState.visitedCells = new Set();
    }
    document.querySelectorAll('.board-cell.selected, .board-cell.current, .board-cell.typing-highlight').forEach(c => {
        c.classList.remove('selected', 'current', 'typing-highlight');
        applyDensityToCell(c);
    });

    const wordInput = document.getElementById('word-input');
    if (wordInput) {
        wordInput.disabled = true;
        wordInput.blur();
    }
    const boardPanel = document.querySelector('.board-panel') || document.getElementById('game-board');
    if (boardPanel) {
        boardPanel.style.pointerEvents = 'none';
        boardPanel.style.userSelect = 'none';
        boardPanel.style.webkitUserSelect = 'none';
    }

    setTimeout(() => {
        popup.style.opacity = '0';
        const card = popup.querySelector('.guessing-popup-card');
        if (card) card.style.transform = 'scale(0.9)';
        setTimeout(() => {
            cleanupGuessingPopup();
            if (wordInput) {
                wordInput.disabled = false;
                const isMobile = window.innerWidth <= 992;
                if (!isMobile) wordInput.focus();
            }
        }, 250);
    }, 3000);
}

let _lastFeedbackMsg = '';
let _lastFeedbackTime = 0;

function showValidationFeedback(message, isValid, isBonus = false, path = null, playSound = true) {
    const statusEl = document.getElementById('word-validation-status');
    if (!statusEl) return;
    if (window.lastGameState && (window.lastGameState.state === 'intermission' || window.lastGameState.state === 'waiting')) {
        statusEl.textContent = '';
        statusEl.className = 'validation-status';
        statusEl.style.color = '';
        return;
    }

    const now = Date.now();
    // Guard against duplicate rapid invalid flashes (suppress duplicate invalid flash within 450ms)
    if (!isValid && message && message === _lastFeedbackMsg && (now - _lastFeedbackTime) < 450) {
        console.warn(`[play.js] Suppressing duplicate rapid feedback flash for "${message}"`);
        return;
    }
    _lastFeedbackMsg = message;
    _lastFeedbackTime = now;

    // Clear highlights, but keep active highlights if the user has already started a new swipe or typing sequence
    const isSwipingNewWord = mouseState && mouseState.isDown;
    const isMobile = (window.innerWidth <= 992) || (document.body && document.body.classList.contains('is-mobile')) || /Mobi|Android|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
    if (isSwipingNewWord && isMobile) {
        return;
    }
    const inputEl = document.getElementById('word-input');
    const isUserTypingNewWord = inputEl && inputEl.value.trim().length > 0;

    if (!isSwipingNewWord) {
        document.querySelectorAll('.board-cell.selected, .board-cell.current').forEach(c => {
            c.classList.remove('selected', 'current');
            applyDensityToCell(c);
        });
    }
    if (!isUserTypingNewWord) {
        document.querySelectorAll('.board-cell.typing-highlight').forEach(c => {
            c.classList.remove('typing-highlight');
            applyDensityToCell(c);
        });
    }

    // Clear existing timeout
    if (validationTimeout) clearTimeout(validationTimeout);

    const isPenalty = message && message.toUpperCase().includes('PENALTY');
    const isActuallyValid = isValid && !isPenalty;
    const isAlreadyFound = message && (message === 'Already found!' || message.toUpperCase().includes('ALREADY FOUND'));

    // Play validation sound only if requested (prevents double beep when optimistic check already played it)
    if (playSound) {
        if (isActuallyValid) {
            BoardAudio.playSuccessSound();
        } else {
            BoardAudio.playFailureSound();
        }
    }

    // Set text and class
    statusEl.textContent = message;
    if (isAlreadyFound) {
        statusEl.className = 'validation-status status-already-found';
        statusEl.style.color = '#a855f7';
    } else if (isActuallyValid) {
        statusEl.className = 'validation-status status-valid';
        statusEl.style.color = isBonus ? '#22c55e' : '#48bb78';
    } else {
        statusEl.className = 'validation-status status-invalid';
        statusEl.style.color = '#f56565';
    }

    // Flash highlighted tiles that traced the word (instead of full-screen flash)
    const shouldFlash = window.userSettings ? (window.userSettings.word_flash !== false) : true;
    let targetPath = path;
    const isSub = window.lastGameState && (window.lastGameState.game_type === 'subanagrams' || (window.lastGameState.board && window.lastGameState.board.length === 1 && !Array.isArray(window.lastGameState.board[0][0])));
    let matchedWord = null;
    if (message) {
        const wordMatch = message.match(/^([A-Z]+)\s+/i);
        if (wordMatch) {
            matchedWord = wordMatch[1].toUpperCase();
        }
    }
    if ((!targetPath || targetPath.length === 0) && matchedWord) {
        if (isSub && window.lastGameState && window.lastGameState.board) {
            targetPath = typeof findWordPathOnBoard === 'function' ? findWordPathOnBoard(matchedWord, window.lastGameState.board) : null;
        } else if (window.lastGameState && window.lastGameState.all_words_paths && window.lastGameState.all_words_paths[matchedWord]) {
            targetPath = window.lastGameState.all_words_paths[matchedWord];
        } else if (window.lastGameState && window.lastGameState.board) {
            const b = window.lastGameState.board;
            const is3D = b.length === 6 && Array.isArray(b[0]) && Array.isArray(b[0][0]);
            targetPath = (is3D && typeof findWordPathOnCube === 'function')
                ? findWordPathOnCube(matchedWord, b)
                : (typeof findWordPathOnBoard === 'function' ? findWordPathOnBoard(matchedWord, b) : null);
        }
    }
    if (isSub && (!targetPath || targetPath.length === 0) && !isActuallyValid && window.lastGameState && window.lastGameState.board && window.lastGameState.board[0]) {
        targetPath = window.lastGameState.board[0].map((_, cIdx) => ({ r: 0, c: cIdx }));
    }

    if (shouldFlash && targetPath && targetPath.length > 0) {
        let tileFlashClass = 'tile-flash-red';
        if (isAlreadyFound) {
            tileFlashClass = 'tile-flash-purple';
        } else if (isActuallyValid) {
            tileFlashClass = isBonus ? 'tile-flash-green' : 'tile-flash-blue';
        }
        
        targetPath.forEach(coord => {
            let r, c, f;
            if (Array.isArray(coord)) {
                if (coord.length === 3) {
                    f = coord[0];
                    r = coord[1];
                    c = coord[2];
                } else if (coord.length === 2) {
                    r = coord[0];
                    c = coord[1];
                }
            } else if (coord && typeof coord === 'object') {
                r = coord.r;
                c = coord.c;
                f = coord.f;
            }
            
            if (r !== undefined && c !== undefined) {
                let selector = `.board-cell[data-r="${r}"][data-c="${c}"]`;
                if (f !== undefined) {
                    selector = `.board-cell[data-f="${f}"][data-r="${r}"][data-c="${c}"]`;
                }
                const cell = document.querySelector(selector);
                if (cell) {
                    cell.classList.remove('tile-flash-blue', 'tile-flash-green', 'tile-flash-red', 'tile-flash-purple');
                    // Trigger reflow to restart animation if already playing
                    void cell.offsetWidth; 
                    cell.classList.add(tileFlashClass);
                    applyDensityToCell(cell);
                    // Rapid, snappy flash effect: 150ms
                    const flashMs = 150;
                    if (cell._tileFlashTimeout) {
                        clearTimeout(cell._tileFlashTimeout);
                    }
                    cell._tileFlashTimeout = setTimeout(() => {
                        cell.classList.remove(tileFlashClass);
                        applyDensityToCell(cell);
                        cell._tileFlashTimeout = null;
                    }, flashMs);
                }
            }
        });
    }

    // Flash word input background (150ms fast response)
    const input = document.getElementById('word-input');
    if (input) {
        if (input._inputFlashTimeout) {
            clearTimeout(input._inputFlashTimeout);
        }
        let bgColor = 'rgba(239, 68, 68, 0.35)'; // default invalid red
        if (isAlreadyFound) {
            bgColor = 'rgba(168, 85, 247, 0.35)'; // purple
        } else if (isActuallyValid) {
            bgColor = isBonus ? 'rgba(34, 197, 94, 0.35)' : 'rgba(59, 130, 246, 0.35)'; // green or blue
        }
        input.style.backgroundColor = bgColor;
        input.style.transition = 'background-color 0.08s ease-in-out';
        input._inputFlashTimeout = setTimeout(() => {
            if (input) {
                input.style.backgroundColor = '';
            }
            input._inputFlashTimeout = null;
        }, 150);
    }

    // Reset after 3 seconds
    validationTimeout = setTimeout(() => {
        statusEl.textContent = '';
        statusEl.className = 'validation-status';
        statusEl.style.color = '';
        validationTimeout = null;
    }, 3000);
}

async function leaveCurrentRoom() {
    if (!window._isEnteringRoom && !window._isCreatingRoom) {
        window._isEnteringRoom = false;
        window._userLeftRoom = true;
        window._lastLeftRoomTime = Date.now();
    }
    if (window._intermissionVibrationTimer) {
        clearTimeout(window._intermissionVibrationTimer);
        window._intermissionVibrationTimer = null;
    }

    if (isTournamentPlay) {
        // We don't necessarily want to force forfeit on EVERY leave (e.g. browser refresh handles itself better)
        // but for the "Leave" button it is handled in the listener.
        // This is a backup.
        exitTournamentPlay();
        return;
    }
    const roomId = getCurrentRoomId();

    // 1. Clear local state and stop polling immediately (synchronous)
    stopPolling();
    if (typeof window.closeNotepadPopup === 'function') {
        window.closeNotepadPopup();
    }
    hasPlayedIntermissionBell = false;
    hasPlayedIntermissionVibration = false;
    window.currentRoomId = null;
    window._entryChatRoomId = null;
    window._hiddenEntryChatKeys = null;
    timerFormatIs24h = false;
    window._wasEverInRoster = false;
    localStorage.removeItem('last_joined_room');
    window._localSubmittedWords = new Set();
    window._localSubmittedWordsList = [];
    window.lastGameState = null;
    window._predictedRatingChanges = null;
    window.lastRawGameState = null;
    window._lastParamString = null;
    window._displayedParams = null;
    const colorBar = document.getElementById('game-color-bar');
    if (colorBar) {
        colorBar.style.setProperty('display', 'none', 'important');
    }
    window.subanagramsCustomBoard = null;
    document.body.classList.remove('is-subanagrams');
    if (typeof adjustPlayHeaderForDevice === 'function') {
        adjustPlayHeaderForDevice();
    }
    const boardEl = document.getElementById('game-board');
    if (boardEl) {
        boardEl.classList.remove('is-subanagrams-board');
        boardEl.style.removeProperty('width');
        boardEl.style.removeProperty('padding-left');
        boardEl.style.removeProperty('padding-right');
    }
    const submitBtn = document.getElementById('submit-word-btn');
    if (submitBtn) submitBtn.textContent = 'Enter';
    const headingEl = document.getElementById('players-heading');
    if (headingEl && !window.isTournamentPlay && !document.body.classList.contains('is-tournament-round')) {
        headingEl.style.removeProperty('display');
    }
    
    const playBtn = document.getElementById('play-btn');
    if (playBtn) {
        playBtn.disabled = true;
        playBtn.classList.remove('active');
        playBtn.title = "Join a room to play.";
    }
    if (window.updateManualToolState) window.updateManualToolState();

    try {
        if (!window._isEnteringRoom && !window._isCreatingRoom && window.location.hash === '#page-play') {
            history.replaceState(null, null, '#page-lobby');
        }
    } catch (e) {}

    if (!roomId) return;

    // 2. Immediate fetch to notify server of leave (with short timeout so UI never blocks)
    const url = `/api/room/${roomId}/leave`;
    try {
        const leaveController = new AbortController();
        const leaveTimer = setTimeout(() => leaveController.abort(), 2000);
        await fetch(url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({}),
            signal: leaveController.signal
        }).finally(() => clearTimeout(leaveTimer));
    } catch (e) {
        console.warn('[play.js] fetch /leave completed or timed out in leaveCurrentRoom:', e.message);
        if (navigator.sendBeacon) {
            try {
                const blob = new Blob(['{}'], { type: 'application/json' });
                navigator.sendBeacon(url, blob);
            } catch (bErr) {}
        }
    }

    // 3. Refresh lobby stats in background without blocking
    if (typeof window.fetchLobbyStats === 'function') {
        window.fetchLobbyStats().catch(() => {});
    }
}
window.leaveCurrentRoom = leaveCurrentRoom;

const returnBtnEl = document.getElementById('return-lobby-btn');
if (returnBtnEl) {
    returnBtnEl.addEventListener('click', async () => {
        if (isTournamentPlay) {
            // User leaving tournament mid-round = forfeit
            const confirmLeave = confirm("Leaving mid-round will end your tournament turn and record a score of 0. Are you sure?");
            if (!confirmLeave) return;
            try { await fetch('/api/tournament/forfeit', { method: 'POST' }); } catch (e) { }
            exitTournamentPlay();
            return;
        }
        if (isPrivateMatchPlay) {
            const confirmLeave = confirm("Leaving mid-round will end your turn and submit your current words. Are you sure?");
            if (!confirmLeave) return;
            await finishPrivateMatchTurn();
            return;
        }
        leaveCurrentRoom().catch(() => {});
        showPage('page-lobby');
    });
}

window.isUserBoardTransposed = false;

window.shuffleSubanagramsBoard = function(e) {
    if (e) {
        if (typeof e.preventDefault === 'function' && e.cancelable !== false) {
            e.preventDefault();
        }
        if (typeof e.stopPropagation === 'function') {
            e.stopPropagation();
        }
    }
    const now = Date.now();
    if (window._lastShuffleBoardTime && (now - window._lastShuffleBoardTime < 250)) {
        return;
    }
    window._lastShuffleBoardTime = now;

    const isSubanagrams = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');
    if (!isSubanagrams) return;

    let currentLetters = null;
    if (window.lastGameState && window.lastGameState.board) {
        const b = window.lastGameState.board;
        if (Array.isArray(b) && b.length > 0) {
            if (Array.isArray(b[0])) {
                currentLetters = b.flat().filter(ch => ch && typeof ch === 'string' && ch.trim() !== '');
            } else if (typeof b[0] === 'string') {
                currentLetters = b.filter(ch => ch && typeof ch === 'string' && ch.trim() !== '');
            }
        }
    }
    if (!currentLetters || currentLetters.length === 0) {
        const cells = document.querySelectorAll('#game-board .board-cell');
        if (cells.length > 0) {
            currentLetters = Array.from(cells)
                .map(cell => cell.dataset.letter || (cell.textContent || '').trim())
                .filter(ch => ch && ch.length > 0);
        }
    }

    if (!currentLetters || currentLetters.length <= 1) return;

    const shuffleArray = (arr) => {
        const copy = [...arr];
        for (let i = copy.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            const tmp = copy[i];
            copy[i] = copy[j];
            copy[j] = tmp;
        }
        return copy;
    };

    const hasDistinct = currentLetters.some(l => l !== currentLetters[0]);
    let shuffled = shuffleArray(currentLetters);
    if (hasDistinct && currentLetters.length > 1) {
        let attempts = 0;
        while (attempts < 15 && shuffled.every((l, idx) => l === currentLetters[idx])) {
            shuffled = shuffleArray(currentLetters);
            attempts++;
        }
    }

    const lettersKey = [...currentLetters].sort().join('');
    window.subanagramsCustomBoard = [...shuffled];
    window.subanagramsBoardKey = lettersKey;

    if (window.lastGameState) {
        window.lastGameState.board = [shuffled];
    }

    if (typeof mouseState !== 'undefined' && mouseState) {
        mouseState.isDown = false;
    }

    // Force re-render of board
    lastRenderedBoardJSON = null;
    window.lastRenderedBoardJSON = null;
    renderBoard([shuffled], false, false, window.lastGameState);

    // If word-input has a typed/selected word, remap mouseState and live highlights to new tile coordinates
    const wordInputEl = document.getElementById('word-input');
    const word = wordInputEl ? wordInputEl.value.trim().toUpperCase() : '';
    if (word && typeof highlightSubanagramsInput === 'function') {
        highlightSubanagramsInput(word);
    } else if (typeof reapplyBoardHighlights === 'function') {
        reapplyBoardHighlights();
    }

    if (typeof BoardAudio !== 'undefined' && BoardAudio.playTileSound) {
        BoardAudio.playTileSound(1);
    }
};

document.addEventListener('touchend', (e) => {
    const submitBtn = e.target ? e.target.closest('#submit-word-btn') : null;
    if (submitBtn) {
        if (e.cancelable !== false) e.preventDefault();
        e.stopPropagation();
        console.log('[play.js] Enter touchend!');
        if (window.submitSubanagramsInput) window.submitSubanagramsInput(e);
        return;
    }
    const shuffleBtn = e.target ? e.target.closest('#shuffle-board-btn') : null;
    if (shuffleBtn) {
        if (e.cancelable !== false) e.preventDefault();
        e.stopPropagation();
        console.log('[play.js] Shuffle touchend!');
        window.shuffleSubanagramsBoard(e);
        return;
    }
}, { passive: false });

document.addEventListener('click', (e) => {
    const submitBtn = e.target ? e.target.closest('#submit-word-btn') : null;
    if (submitBtn) {
        if (e.cancelable !== false) e.preventDefault();
        e.stopPropagation();
        console.log('[play.js] Enter clicked!');
        if (window.submitSubanagramsInput) window.submitSubanagramsInput(e);
        return;
    }
    const shuffleBtn = e.target ? e.target.closest('#shuffle-board-btn') : null;
    if (shuffleBtn) {
        if (e.cancelable !== false) e.preventDefault();
        e.stopPropagation();
        console.log('[play.js] Shuffle clicked!');
        window.shuffleSubanagramsBoard(e);
        return;
    }

    const transposeBtn = e.target ? e.target.closest('#transpose-board-btn') : null;
    if (transposeBtn) {
        e.preventDefault();
        e.stopPropagation();
        window.isUserBoardTransposed = !window.isUserBoardTransposed;
        console.log('[play.js] Transpose clicked! isUserBoardTransposed:', window.isUserBoardTransposed);
        if (window.lastGameState && window.lastGameState.board) {
            let boardToRender = window.lastGameState.board;
            let isIntermission = window.lastGameState.state === 'intermission';
            const is3D = window.lastGameState.game_type === '3d' || (boardToRender && boardToRender.length === 6 && Array.isArray(boardToRender[0]) && Array.isArray(boardToRender[0][0]));
            renderBoard(boardToRender, isIntermission, is3D);
        }
        return;
    }

    const rotateBtn = e.target ? e.target.closest('#rotate-board-btn') : null;
    if (rotateBtn) {
        e.preventDefault();
        e.stopPropagation();
        isBoardRotated = !isBoardRotated;
        console.log('[play.js] Rotate clicked! isBoardRotated:', isBoardRotated);
        if (window.lastGameState && window.lastGameState.board) {
            let boardToRender = window.lastGameState.board;
            let isIntermission = window.lastGameState.state === 'intermission';
            const is3D = window.lastGameState.game_type === '3d' || (boardToRender && boardToRender.length === 6 && Array.isArray(boardToRender[0]) && Array.isArray(boardToRender[0][0]));
            renderBoard(boardToRender, isIntermission, is3D);
        }
        return;
    }
});

// --- 24H ROOM CELEBRATION FIREWORKS ENGINE ---
let defFireworksActive = false;
let defFireworksAnimId = null;
let defFireworksRockets = [];
let defFireworksParticles = [];

const defPalette = [
    '#ff3b30', '#ff9500', '#ffcc00', '#34c759', 
    '#00c7be', '#30b0c7', '#32ade6', '#007aff', 
    '#5856d6', '#af52de', '#ff2d55', '#ffffff', '#ffd700'
];

class DefParticle {
    constructor(x, y, color) {
        this.x = x;
        this.y = y;
        this.color = color;
        const angle = Math.random() * Math.PI * 2;
        const speed = Math.random() * 3.6 + 0.8;
        this.vx = Math.cos(angle) * speed;
        this.vy = Math.sin(angle) * speed;
        this.alpha = 1;
        this.decay = Math.random() * 0.02 + 0.015;
        this.gravity = 0.055;
        this.radius = Math.random() * 1.8 + 1.2;
    }
    update() {
        this.vx *= 0.96;
        this.vy *= 0.96;
        this.vy += this.gravity;
        this.x += this.vx;
        this.y += this.vy;
        this.alpha -= this.decay;
    }
    draw(c) {
        c.save();
        c.globalAlpha = Math.max(this.alpha, 0);
        c.fillStyle = this.color;
        c.shadowColor = this.color;
        c.shadowBlur = 4;
        c.beginPath();
        c.arc(this.x, this.y, this.radius, 0, Math.PI * 2);
        c.fill();
        c.restore();
    }
}

class DefRocket {
    constructor(w, h) {
        this.x = Math.random() * (w - 40) + 20;
        this.y = h + 5;
        this.targetY = Math.random() * (h * 0.6) + (h * 0.15);
        this.speed = Math.random() * 2.5 + 4.5;
        this.color = defPalette[Math.floor(Math.random() * defPalette.length)];
        this.exploded = false;
    }
    update() {
        this.y -= this.speed;
        if (this.y <= this.targetY) {
            this.exploded = true;
        }
    }
    draw(c) {
        c.save();
        c.fillStyle = this.color;
        c.shadowColor = this.color;
        c.shadowBlur = 6;
        c.beginPath();
        c.arc(this.x, this.y, 2, 0, Math.PI * 2);
        c.fill();
        c.restore();
    }
}

function startDefinitionFireworks() {
    const defPanel = document.querySelector('.definitions-panel');
    if (!defPanel) return;

    if (defFireworksActive && document.getElementById('def-fireworks-canvas')) {
        return; // Already running
    }

    defFireworksActive = true;
    defPanel.classList.add('has-fireworks');

    // Hide standard definition elements while celebration is active
    const defHeader = document.getElementById('definition-header');
    if (defHeader) {
        defHeader.classList.add('hidden');
        defHeader.style.display = 'none';
    }
    const defContent = document.getElementById('definition-content');
    if (defContent) {
        defContent.style.display = 'none';
    }

    // Remove old elements if any
    const oldCanvas = document.getElementById('def-fireworks-canvas');
    if (oldCanvas) oldCanvas.remove();
    const oldOverlay = document.getElementById('def-congrats-overlay');
    if (oldOverlay) oldOverlay.remove();

    // Create canvas
    const canvas = document.createElement('canvas');
    canvas.id = 'def-fireworks-canvas';
    canvas.className = 'def-fireworks-canvas';
    defPanel.appendChild(canvas);

    // Create congratulations overlay
    const overlay = document.createElement('div');
    overlay.id = 'def-congrats-overlay';
    overlay.className = 'def-congrats-overlay';
    overlay.innerHTML = `
        <h2 class="def-congrats-title">Congratulations!</h2>
        <div class="def-congrats-sub">You found all the words!</div>
        <div class="def-badge-all-words">
            <span>✨</span> Board Cleared <span>✨</span>
        </div>
    `;
    defPanel.appendChild(overlay);

    const ctx = canvas.getContext('2d');
    let width = 0;
    let height = 0;

    function resizeCanvas() {
        if (!canvas) return;
        const rect = defPanel.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        width = rect.width || 300;
        height = rect.height || 130;
        canvas.width = width * dpr;
        canvas.height = height * dpr;
        ctx.scale(dpr, dpr);
    }
    resizeCanvas();
    window.addEventListener('resize', resizeCanvas);

    defFireworksRockets = [];
    defFireworksParticles = [];

    function renderLoop() {
        if (!defFireworksActive || !document.getElementById('def-fireworks-canvas')) {
            window.removeEventListener('resize', resizeCanvas);
            return;
        }

        ctx.fillStyle = 'rgba(20, 20, 28, 0.28)';
        ctx.fillRect(0, 0, width, height);

        if (Math.random() < 0.055) {
            defFireworksRockets.push(new DefRocket(width, height));
        }

        for (let i = defFireworksRockets.length - 1; i >= 0; i--) {
            const r = defFireworksRockets[i];
            r.update();
            r.draw(ctx);
            if (r.exploded) {
                const count = Math.floor(Math.random() * 26) + 30;
                for (let k = 0; k < count; k++) {
                    const pColor = (Math.random() < 0.3) ? defPalette[Math.floor(Math.random() * defPalette.length)] : r.color;
                    defFireworksParticles.push(new DefParticle(r.x, r.y, pColor));
                }
                defFireworksRockets.splice(i, 1);
            }
        }

        for (let i = defFireworksParticles.length - 1; i >= 0; i--) {
            const p = defFireworksParticles[i];
            p.update();
            p.draw(ctx);
            if (p.alpha <= 0) {
                defFireworksParticles.splice(i, 1);
            }
        }

        defFireworksAnimId = requestAnimationFrame(renderLoop);
    }

    if (defFireworksAnimId) cancelAnimationFrame(defFireworksAnimId);
    defFireworksAnimId = requestAnimationFrame(renderLoop);
}

function stopDefinitionFireworks() {
    defFireworksActive = false;
    if (defFireworksAnimId) {
        cancelAnimationFrame(defFireworksAnimId);
        defFireworksAnimId = null;
    }
    defFireworksRockets = [];
    defFireworksParticles = [];

    const defPanel = document.querySelector('.definitions-panel');
    if (defPanel) {
        defPanel.classList.remove('has-fireworks');
    }

    const canvas = document.getElementById('def-fireworks-canvas');
    if (canvas) canvas.remove();
    const overlay = document.getElementById('def-congrats-overlay');
    if (overlay) overlay.remove();

    const defContent = document.getElementById('definition-content');
    if (defContent) {
        defContent.style.display = '';
    }
}

function formatDefinitionWithLinks(text) {
    if (!text) return '';
    const escaped = String(text)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');

    return escaped.replace(/\[inflections:\s*([^\]]+)\]/gi, (match, wordsStr) => {
        const words = wordsStr.split(',').map(s => s.trim()).filter(Boolean);
        const links = words.map(w => {
            return `<span class="clickable-word-link" onclick="if(window.fetchDefinition){window.fetchDefinition('${w}');}else if(window.lookupWord){window.lookupWord('${w}',event);}" style="font-weight: 700; text-decoration: underline; cursor: pointer; color: #ffd700;" title="Click to view definition for ${w}">${w}</span>`;
        });
        return `<span class="def-inflections-container" style="color: inherit; opacity: 0.95;">[inflections: ${links.join(', ')}]</span>`;
    });
}
window.formatDefinitionWithLinks = formatDefinitionWithLinks;

// Definition Logic
function calculateCombinedFindCount(data, roundFinders) {
    const totalTally = (data && typeof data.count === 'number') ? data.count : (typeof data === 'number' ? data : 0);
    const roundFindersCount = Array.isArray(roundFinders) ? roundFinders.length : 0;
    if (roundFindersCount === 0) return totalTally;

    const recent = (data && Array.isArray(data.recent)) ? data.recent : [];
    const now = Date.now();
    // Recent match window: finds recorded in the last 8 minutes
    const recentWindowMs = 8 * 60 * 1000;

    let alreadyRecorded = 0;
    const matchedRecentIndices = new Set();

    for (const rf of roundFinders) {
        const uName = ((typeof rf === 'object' && rf !== null) ? rf.username : rf) || '';
        if (!uName) continue;
        const uLower = uName.toLowerCase();

        for (let i = 0; i < recent.length; i++) {
            if (matchedRecentIndices.has(i)) continue;
            const item = recent[i];
            if (!item || !item.username) continue;
            if (item.username.toLowerCase() === uLower) {
                let itemTs = 0;
                try {
                    itemTs = new Date(item.timestamp).getTime();
                } catch (e) {}
                if (itemTs && (now - itemTs) < recentWindowMs && (now - itemTs) >= -60000) {
                    matchedRecentIndices.add(i);
                    alreadyRecorded++;
                    break;
                }
            }
        }
    }

    const unrecorded = Math.max(0, roundFindersCount - alreadyRecorded);
    return totalTally + unrecorded;
}
window.calculateCombinedFindCount = calculateCombinedFindCount;

function clearDefinitionPanel() {
    window._currentDefWord = null;
    const defHeader = document.getElementById('definition-header');
    if (defHeader) {
        defHeader.classList.add('hidden');
        defHeader.style.display = 'none';
    }
    const defWord = document.getElementById('definition-word');
    if (defWord) defWord.textContent = '';
    const defLenBadge = document.getElementById('definition-len-badge');
    if (defLenBadge) {
        defLenBadge.textContent = '';
        defLenBadge.style.display = 'none';
    }
    const defPron = document.getElementById('definition-pronunciation');
    if (defPron) {
        defPron.textContent = '';
        defPron.classList.add('hidden');
        defPron.style.display = 'none';
    }
    const defContent = document.getElementById('definition-content');
    if (defContent) {
        defContent.innerHTML = '<p class="placeholder">Select a word to see its definition</p>';
    }
    const defActions = document.getElementById('definition-actions');
    if (defActions) {
        defActions.style.display = 'none';
    }
}
window.clearDefinitionPanel = clearDefinitionPanel;

function toggleWordSelection(word, clickedElement = null) {
    if (!word) return false;
    const cleanWord = String(word).trim().toUpperCase();

    // Check if this word is ALREADY selected
    if (highlightedFoundWord === cleanWord) {
        // RETRACT / DESELECT THE WORD
        clearReviewPathTimeouts();
        highlightedFoundWord = null;
        window._lastAnimatedReviewWord = null;
        window._activeReviewWord = null;
        window.wordPressedDuringIntermission = false;
        window.userViewingDefinitionIntermission = false;

        // Remove .finder-active from all word elements
        document.querySelectorAll('.word-item.finder-active, .feed-item.finder-active, .clue-item.finder-active, .notepad-item.finder-active, .notepad-word-line.finder-active').forEach(el => {
            el.classList.remove('finder-active');
        });

        // Remove board review highlights immediately
        document.querySelectorAll('.board-cell.review-highlight').forEach(el => {
            el.classList.remove('review-highlight');
        });

        // Remove player roster finder highlights immediately
        document.querySelectorAll('.player-card.finder-highlight, .player-item.finder-highlight').forEach(el => {
            el.classList.remove('finder-highlight');
        });

        // Clear definition panel
        if (typeof window.clearDefinitionPanel === 'function') {
            window.clearDefinitionPanel();
        }

        return false; // Retracted
    } else {
        // SELECT THE WORD
        highlightedFoundWord = cleanWord;

        if (window.lastGameState && window.lastGameState.state === 'intermission') {
            window.wordPressedDuringIntermission = true;
            window.userViewingDefinitionIntermission = true;
        }

        // Update .finder-active on matching word elements
        document.querySelectorAll('.word-item, .feed-item, .clue-item, .notepad-item, .notepad-word-line').forEach(el => {
            const w = (el.dataset.word || '').trim().toUpperCase();
            el.classList.toggle('finder-active', w === cleanWord);
        });

        // Fetch and show definition
        if (typeof window.fetchDefinition === 'function') {
            window.fetchDefinition(cleanWord);
        }

        // Update player card finder highlights directly without full board rebuild
        if (typeof updatePlayerCardFinderHighlights === 'function') {
            updatePlayerCardFinderHighlights(cleanWord);
        }

        // Sequentially trace and highlight the path tiles on the board
        if (typeof animateReviewWordPath === 'function') {
            animateReviewWordPath(cleanWord);
        }

        // Ensure the selected item stays fully visible within its scrolling container only if outside visible view
        try {
            const activeItem = clickedElement || document.querySelector('.word-item.finder-active');
            const listContainer = document.getElementById('submitted-words-list');
            if (activeItem && listContainer && typeof activeItem.scrollIntoView === 'function') {
                const cRect = listContainer.getBoundingClientRect();
                const aRect = activeItem.getBoundingClientRect();
                if (aRect.top < cRect.top || aRect.bottom > cRect.bottom) {
                    activeItem.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
                }
            }
        } catch (scrollErr) {}

        return true; // Selected
    }
}
window.toggleWordSelection = toggleWordSelection;

window._gameDefCache = window._gameDefCache || new Map();

function renderDefinitionData(data, word, defContent, defPron) {
    if (window._currentDefWord !== word) return;
    const defDivBadge = document.getElementById('definition-division-badge');
    if (defDivBadge) {
        defDivBadge.style.setProperty('display', 'none', 'important');
    }

    const defListsContainer = document.getElementById('definition-lists-container');
    if (defListsContainer) {
        defListsContainer.innerHTML = '';
        const lists = Array.isArray(data && data.lists) ? data.lists : [];
        ['NWL', 'CSW', 'AW'].forEach(dictName => {
            if (lists.includes(dictName)) {
                const badge = document.createElement('span');
                badge.className = `work-on-badge work-on-badge-${dictName.toLowerCase()}`;
                badge.textContent = dictName;
                defListsContainer.appendChild(badge);
            }
        });
        const isNewWord = Boolean(data && (data.is_new || lists.includes('all_new') || lists.includes('new_nwl') || lists.includes('new_csw') || lists.includes('new_added')));
        if (isNewWord) {
            const newEl = document.createElement('span');
            newEl.className = 'work-on-new-label';
            newEl.textContent = 'NEW';
            newEl.title = 'Recently added to word list';
            defListsContainer.appendChild(newEl);
        }
        defListsContainer.style.setProperty('display', (lists.length || isNewWord) ? 'inline-flex' : 'none', 'important');
    }

    if (data && (data.definition || data.pronunciation || data.image_url || (data.lists && data.lists.length) || data.division_info)) {
        if (data.pronunciation && defPron) {
            defPron.textContent = data.pronunciation;
            defPron.classList.remove('hidden');
            defPron.style.setProperty('display', 'block', 'important');
        } else if (defPron) {
            defPron.textContent = '';
            defPron.classList.add('hidden');
            defPron.style.setProperty('display', 'none', 'important');
        }

        let html = '';
        if (data.pronunciation && !defPron) {
            html += `<div class="pronunciation">${data.pronunciation}</div>`;
        }
        if (data.definition && data.definition !== "No definition available for this word.") {
            html += `<span class="definition-text">${formatDefinitionWithLinks(data.definition)}</span>`;
        } else {
            html += `<p class="placeholder" style="margin: 4px 0 8px 0; font-style: italic; opacity: 0.85;">No definition available for this word.</p>`;
        }
        const dInfo = data && data.division_info;
        if (dInfo && (dInfo.has_divisions || (dInfo.length && dInfo.length >= 5))) {
            const divLabel = `Div ${dInfo.division || 1} of ${dInfo.max_divisions || 1} (${dInfo.points || dInfo.base_points || 0} of ${dInfo.max_points || 0} pts)`;
            html += `<div class="definition-division-row"><span class="tool-def-division-badge" title="Point Value: ${dInfo.points || dInfo.base_points || 0} pts (Division ${dInfo.division || 1} of ${dInfo.max_divisions || 1}, Max: ${dInfo.max_points || 0} pts)">${divLabel}</span></div>`;
        } else if (dInfo && (dInfo.points || dInfo.base_points)) {
            const pts = dInfo.points || dInfo.base_points || 1;
            html += `<div class="definition-division-row"><span class="tool-def-division-badge" title="Point Value: ${pts} pt${pts === 1 ? '' : 's'}">${pts} pt${pts === 1 ? '' : 's'}</span></div>`;
        }
        if ((data.is_noun && data.wiki_url) || (data.wiki_url && data.is_noun !== false)) {
            const wikiTitle = data.wiki_title || word;
            const safeTitle = (wikiTitle || '').replace(/'/g, "\\'");
            const safeUrl = (data.wiki_url || '').replace(/'/g, "\\'");
            const safeWord = (word || '').replace(/'/g, "\\'");
            html += `<div class="definition-wiki-row"><button type="button" class="definition-wiki-link" onclick="if(window.openWikipediaModal)window.openWikipediaModal('${safeTitle}', '${safeUrl}', '${safeWord}');" title="Read Wikipedia article for ${wikiTitle}"><span>📖 Wikipedia:</span> <span class="wiki-title-text">${wikiTitle}</span> <span class="wiki-external-arrow">↗</span></button></div>`;
        }
        if (data.image_url) {
            html += `<div class="definition-image-container" style="margin-top: 15px; text-align: center;"><img src="${data.image_url}" class="definition-image" style="max-width: 100%; max-height: 180px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.1); box-shadow: 0 4px 15px rgba(0,0,0,0.4);" /></div>`;
        }
        defContent.innerHTML = html;
        defContent.scrollTop = 0;
    } else {
        if (defPron) {
            defPron.textContent = '';
            defPron.classList.add('hidden');
            defPron.style.setProperty('display', 'none', 'important');
        }
        defContent.innerHTML = `<p class="placeholder" style="margin: 4px 0 8px 0; font-style: italic; opacity: 0.85;">No definition available for this word.</p>`;
        defContent.scrollTop = 0;
    }
}

let _prefetchDebounceTimer = null;
let _pendingPrefetchWords = new Set();
window._inFlightPrefetchWords = window._inFlightPrefetchWords || new Set();

async function prefetchDefinitions(words) {
    if (!words || !words.length) return;
    if (!window._gameDefCache) window._gameDefCache = new Map();

    for (const raw of words) {
        const w = (typeof raw === 'object' && raw !== null ? (raw.word || '') : String(raw)).trim().toUpperCase();
        if (w && !window._gameDefCache.has(w) && !window._inFlightPrefetchWords.has(w)) {
            _pendingPrefetchWords.add(w);
        }
    }
    if (_pendingPrefetchWords.size === 0) return;

    if (_prefetchDebounceTimer) clearTimeout(_prefetchDebounceTimer);
    _prefetchDebounceTimer = setTimeout(async () => {
        const toFetch = Array.from(_pendingPrefetchWords).slice(0, 100);
        _pendingPrefetchWords.clear();
        if (!toFetch.length) return;

        toFetch.forEach(w => window._inFlightPrefetchWords.add(w));

        try {
            const resp = await fetch('/api/definitions/batch', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ words: toFetch })
            });
            if (resp.ok) {
                const data = await resp.json();
                if (data && data.definitions) {
                    for (const [wKey, defInfo] of Object.entries(data.definitions)) {
                        if (defInfo) {
                            window._gameDefCache.set(wKey.toUpperCase(), defInfo);
                        }
                    }
                }
            }
        } catch (e) {
            console.warn('[prefetchDefinitions] Batch prefetch error:', e);
        } finally {
            toFetch.forEach(w => window._inFlightPrefetchWords.delete(w));
        }
    }, 250);
}
window.prefetchDefinitions = prefetchDefinitions;

async function fetchDefinition(word) {
    if (!word) return;
    const s = window.lastGameState;
    const is24H = !!((s && ((s.time_limit >= 7200) || (s.room_id && (s.room_id.includes('24h') || s.room_id.includes('86400'))) || (s.game_type === '24h'))) ||
        (window.currentRoomId && (window.currentRoomId.includes('24h') || window.currentRoomId.includes('86400'))) ||
        (window.location.hash && (window.location.hash.includes('24h') || window.location.hash.includes('86400'))));
    const isSolo = !!((s && (s.is_solo || (s.room_id && s.room_id.toLowerCase().includes('solo')) || (s.game_type && s.game_type.includes('solo')))) ||
        (window.currentRoomId && window.currentRoomId.toLowerCase().includes('solo')) ||
        (window.location.hash && window.location.hash.toLowerCase().includes('solo')));
    if (defFireworksActive) return; // Keep fireworks playing in 24h room when all words found

    const cleanWord = String(word).trim().toUpperCase();
    window._currentDefWord = cleanWord;

    // Track word selection during intermission so definition persists into next round
    if (window.lastGameState && window.lastGameState.state === 'intermission') {
        window.wordPressedDuringIntermission = true;
        window.userViewingDefinitionIntermission = true;
    }
    const defPanel = document.querySelector('.definitions-panel');
    if (defPanel) {
        if (defPanel.classList.contains('winner-flash')) {
            defPanel.classList.remove('winner-flash');
        }
        if (defPanel.style.display === 'none') {
            defPanel.style.removeProperty('display');
        }
    }
    const specPanel = document.getElementById('spectator-status-panel');
    if (specPanel) {
        specPanel.style.display = 'none';
    }
    const defContent = document.getElementById('definition-content');
    if (defContent) {
        defContent.style.display = '';
    }
    const defWord = document.getElementById('definition-word');
    const defLenBadge = document.getElementById('definition-len-badge');
    const defHeader = document.getElementById('definition-header');
    const defPron = document.getElementById('definition-pronunciation');
    const defActions = document.getElementById('definition-actions');
    const ccBtn = document.getElementById('game-def-cc-btn');
    const fcBtn = document.getElementById('game-def-fc-btn');
    const addBtn = document.getElementById('game-def-add-btn');

    if (!defContent) return;

    // Show word and length badge immediately in dedicated header
    if (defWord && defHeader) {
        defWord.textContent = cleanWord;
        if (cleanWord.length > 18) {
            defWord.style.fontSize = '0.98rem';
        } else if (cleanWord.length > 14) {
            defWord.style.fontSize = '1.08rem';
        } else {
            defWord.style.fontSize = '';
        }
        defHeader.classList.remove('hidden');
        defHeader.style.setProperty('display', 'block', 'important');
    }
    if (defLenBadge) {
        defLenBadge.textContent = `${cleanWord.length}L`;
        defLenBadge.style.setProperty('display', 'inline-flex', 'important');
    }
    const defListsContainer = document.getElementById('definition-lists-container');
    if (defListsContainer) {
        defListsContainer.innerHTML = '';
        defListsContainer.style.setProperty('display', 'none', 'important');
    }
    const defDivBadge = document.getElementById('definition-division-badge');
    if (defDivBadge) {
        defDivBadge.style.setProperty('display', 'none', 'important');
    }
    if (defPron) {
        defPron.textContent = '';
        defPron.classList.add('hidden');
        defPron.style.setProperty('display', 'none', 'important');
    }

    // Configure and display the 3 action buttons along the bottom
    if (defActions) {
        defActions.style.setProperty('display', 'flex', 'important');
    }

    // 1. CC Button: Set dictionary and navigate to Combo Checker
    if (ccBtn) {
        ccBtn.onclick = (e) => {
            if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
            const state = window.lastGameState || {};
            const sp = state.spinner_params || {};
            const rawDict = (sp && sp.dictionary) ? sp.dictionary : (state.current_dictionary || 'NWL');
            const isAW = state.use_added_words === true || /\+\s*AW/i.test(state.current_dictionary || '') || (sp && (sp.use_added_words === true || /\+\s*AW/i.test(sp.dictionary || '')));
            let targetDict = 'NWL';
            if (isAW) {
                targetDict = 'ALL';
            } else if (/CSW/i.test(rawDict)) {
                targetDict = 'CSW';
            } else {
                targetDict = 'NWL';
            }

            if (typeof window.searchWordInComboChecker === 'function') {
                window.searchWordInComboChecker(cleanWord, targetDict, 'page-play');
            }
        };
    }

    // 2. FC Button: Count finders from this round and total find count including this round
    if (fcBtn) {
        fcBtn.dataset.word = cleanWord;
        if (is24H || isSolo) {
            fcBtn.innerHTML = 'FC';
            fcBtn.title = 'Search word in Find Count (Tools)';
            fcBtn.onclick = (e) => {
                if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
                if (typeof window.navigateToFindCount === 'function') {
                    window.navigateToFindCount(cleanWord, 'page-play');
                }
            };
            if (!window._wordTallyCache) window._wordTallyCache = {};
            const updateFcIsolated = (cnt) => {
                fcBtn.innerHTML = `FC <span class="fc-btn-count" style="font-size: 0.82em; font-weight: 600; margin-left: 2px;">(${cnt})</span>`;
            };
            const now = Date.now();
            const cached = window._wordTallyCache[cleanWord];
            if (cached && (now - (cached.time || 0) < 5000)) {
                const cnt = (cached.data && typeof cached.data.count === 'number') ? cached.data.count : (typeof cached.count === 'number' ? cached.count : 0);
                updateFcIsolated(cnt);
            } else {
                fetch(`/api/word_tally/${encodeURIComponent(cleanWord)}?t=${now}`)
                    .then(res => res.json())
                    .then(data => {
                        window._wordTallyCache[cleanWord] = { time: Date.now(), data: data, count: (data && typeof data.count === 'number') ? data.count : 0 };
                        if (window._currentDefWord === cleanWord && fcBtn.dataset.word === cleanWord) {
                            updateFcIsolated(data && typeof data.count === 'number' ? data.count : 0);
                        }
                    })
                    .catch(err => {
                        console.error('[fetchDefinition] Error fetching word tally for FC:', err);
                    });
            }
        } else {
            let roundFinders = [];
            if (s && s.players) {
                roundFinders = s.players.filter(p =>
                    p && p.username && p.submitted_words && p.submitted_words.some(sw =>
                        ((typeof sw === 'object' && sw !== null ? sw.word : sw) || '').toUpperCase() === cleanWord
                    )
                );
            }
            const roundFindersCount = roundFinders.length;
            const isSub = !!(
                (s && (s.game_type === 'subanagrams' || (s.room_id && s.room_id.includes('subanagrams')))) ||
                (window.currentRoomId && window.currentRoomId.includes('subanagrams')) ||
                (window.location.hash && window.location.hash.includes('subanagrams')) ||
                document.body.classList.contains('is-subanagrams')
            );

            // Immediate label while tally fetches
            fcBtn.innerHTML = `FC <span class="fc-btn-count" style="font-size: 0.82em; font-weight: 600; margin-left: 2px;">[${roundFindersCount}]</span>`;
            fcBtn.title = isSub ? 'Find Count (FC: Room / Outside)' : 'Find Count (FC)';

            if (!window._wordTallyCache) window._wordTallyCache = {};
            const now = Date.now();
            const cached = window._wordTallyCache[cleanWord];
            if (cached && (now - (cached.time || 0) < 5000)) {
                const tallyData = cached.data || cached;
                const outsideCount = (tallyData && typeof tallyData.count === 'number') ? tallyData.count : 0;
                const totalCombined = isSub ? outsideCount : calculateCombinedFindCount(tallyData, roundFinders);
                fcBtn.innerHTML = `FC <span class="fc-btn-count" style="font-size: 0.82em; font-weight: 600; margin-left: 2px;">[${roundFindersCount} / ${totalCombined}]</span>`;
            } else {
                fetch(`/api/word_tally/${encodeURIComponent(cleanWord)}?t=${now}`)
                    .then(res => res.json())
                    .then(data => {
                        window._wordTallyCache[cleanWord] = { time: Date.now(), data: data, count: (data && typeof data.count === 'number') ? data.count : 0 };
                        if (window._currentDefWord === cleanWord && fcBtn.dataset.word === cleanWord) {
                            const outsideCount = (data && typeof data.count === 'number') ? data.count : 0;
                            const totalCombined = isSub ? outsideCount : calculateCombinedFindCount(data, roundFinders);
                            fcBtn.innerHTML = `FC <span class="fc-btn-count" style="font-size: 0.82em; font-weight: 600; margin-left: 2px;">[${roundFindersCount} / ${totalCombined}]</span>`;
                        }
                    })
                    .catch(err => {
                        console.error('[fetchDefinition] Error fetching word tally for FC:', err);
                    });
            }

            fcBtn.onclick = (e) => {
                if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
                if (typeof window.showFinderModal === 'function') {
                    window.showFinderModal(cleanWord);
                }
            };
        }
    }

    // 3. ADD Button: Check Words to Work on list
    if (addBtn) {
        const storedRaw = localStorage.getItem('morpheme_words_to_work_on');
        let curList = [];
        try {
            if (storedRaw) curList = JSON.parse(storedRaw) || [];
        } catch(e) {}
        const isAlreadyOnList = curList.some(item => {
            const w = (typeof item === 'object' && item !== null) ? item.word : item;
            return (w || '').toUpperCase() === cleanWord;
        });

        if (isAlreadyOnList) {
            addBtn.textContent = 'ADDED';
            addBtn.classList.add('is-added');
            addBtn.style.pointerEvents = 'none';
            addBtn.onclick = null;
        } else {
            addBtn.textContent = 'ADD';
            addBtn.classList.remove('is-added');
            addBtn.style.pointerEvents = 'auto';
            addBtn.onclick = async (e) => {
                if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
                if (typeof window.addWordToWorkOn === 'function') {
                    const added = await window.addWordToWorkOn(cleanWord);
                    if (added) {
                        addBtn.textContent = 'ADDED';
                        addBtn.classList.add('is-added');
                        addBtn.style.pointerEvents = 'none';
                    }
                } else {
                    try {
                        const resp = await fetch(`/api/tools/word-membership?word=${encodeURIComponent(cleanWord)}`);
                        const info = await resp.json();
                        if (info && info.valid) {
                            curList.unshift({
                                word: cleanWord,
                                lists: info.lists || ['NWL', 'CSW'],
                                timestamp: Date.now()
                            });
                            localStorage.setItem('morpheme_words_to_work_on', JSON.stringify(curList));
                            addBtn.textContent = 'ADDED';
                            addBtn.classList.add('is-added');
                            addBtn.style.pointerEvents = 'none';
                        }
                    } catch(err) {
                        console.error('Failed to add word to work on list:', err);
                    }
                }
            };
        }
    }

    // Check instant client-side cache
    if (window._gameDefCache && window._gameDefCache.has(cleanWord)) {
        renderDefinitionData(window._gameDefCache.get(cleanWord), cleanWord, defContent, defPron);
        return;
    }

    defContent.innerHTML = '<p class="placeholder">Loading definition...</p>';

    try {
        const resp = await fetch(`/api/definition?word=${encodeURIComponent(word)}`);
        let data;
        if (!resp.ok) {
            data = {
                word: cleanWord,
                definition: "No definition available for this word.",
                lists: []
            };
        } else {
            data = await resp.json();
        }

        if (window._gameDefCache) {
            window._gameDefCache.set(cleanWord, data);
        }
        renderDefinitionData(data, cleanWord, defContent, defPron);
    } catch (e) {
        if (window._currentDefWord !== cleanWord) return;
        console.error('Definition error:', e);
        if (defPron) {
            defPron.textContent = '';
            defPron.classList.add('hidden');
            defPron.style.setProperty('display', 'none', 'important');
        }
        const fallbackData = {
            word: cleanWord,
            definition: "No definition available for this word.",
            lists: []
        };
        renderDefinitionData(fallbackData, cleanWord, defContent, defPron);
    }
}

const submittedWordsListEl = document.getElementById('submitted-words-list');
if (submittedWordsListEl) {
    submittedWordsListEl.addEventListener('click', (e) => {
        // If in intermission, displayAllWords handles word clicks completely (finder highlights, board path trace, definition)
        if (window.lastGameState && window.lastGameState.state === 'intermission') {
            return;
        }

        // Handle clicks on feed items, notepads, etc.
        const item = e.target.closest('.word-item') ||
            e.target.closest('.feed-item') ||
            e.target.closest('.clue-item') ||
            e.target.closest('.notepad-item'); // Added intermission items
        if (item) {
            let word = item.dataset.word;

            // Fallback parsing if data-word is missing (Legacy or dynamic)
            if (!word) {
                if (item.classList.contains('feed-item')) {
                    const wEl = item.querySelector('.feed-word');
                    if (wEl) word = wEl.textContent.trim();
                } else {
                    // Try first span or bold text
                    const bold = item.querySelector('span[style*="bold"]');
                    const firstSpan = item.querySelector('span');
                    if (bold) word = bold.textContent.trim();
                    else if (firstSpan) word = firstSpan.textContent.trim();
                }
            }

            if (word && typeof window.toggleWordSelection === 'function') {
                window.toggleWordSelection(word, item);
            }
        }
    });
}

let _sentCloseLeaveBeacon = false;
function _handleBrowserCloseRoomLeave(e) {
    if (e && e.persisted) return;
    if (_sentCloseLeaveBeacon) return;
    const roomId = (typeof getCurrentRoomId === 'function' ? getCurrentRoomId() : window.currentRoomId)
        || (window.lastGameState && window.lastGameState.room_id)
        || localStorage.getItem('last_joined_room');
    if (!roomId) return;
    _sentCloseLeaveBeacon = true;
    try { localStorage.removeItem('last_joined_room'); } catch (err) {}
    const url = `/api/room/${roomId}/leave`;
    if (navigator.sendBeacon) {
        try {
            const blob = new Blob(['{}'], { type: 'application/json' });
            if (navigator.sendBeacon(url, blob)) return;
        } catch (err) {}
    }
    try {
        fetch(url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: '{}',
            keepalive: true
        }).catch(() => {});
    } catch (err) {}
}
window.addEventListener('beforeunload', _handleBrowserCloseRoomLeave);
window.addEventListener('pagehide', _handleBrowserCloseRoomLeave);

function createSpectatorPanel() {
    const panel = document.createElement('div');
    panel.id = 'spectator-status-panel';
    panel.className = 'spectator-status-panel';

    // Append to DEFINITIONS PANEL (Right Column)
    // Sacrifice definition space for spectator info
    const defPanel = document.querySelector('.definitions-panel');
    if (defPanel) {
        defPanel.appendChild(panel);
    } else {
        // Fallback to board panel if definitions panel missing
        const boardPanel = document.querySelector('.board-panel');
        if (boardPanel) boardPanel.appendChild(panel);
    }

    return panel;
}

// ─────────── Subanagrams Board Interaction & Backtrack Logic ───────────

function handleSubanagramsTileClick(cell, r, c, f, letter, key) {
    if (!mouseState.selectedPath) mouseState.selectedPath = [];
    if (!mouseState.visitedCells) mouseState.visitedCells = new Set();
    const pathLen = mouseState.selectedPath.length;

    // Clear any stale typing highlights when selecting board tiles directly
    document.querySelectorAll('.board-cell.typing-highlight').forEach(c => {
        c.classList.remove('typing-highlight');
        applyDensityToCell(c);
    });

    mouseState.isBoardTileSelection = true;

    // Check if clicking the MOST RECENT letter entered in the sequence
    if (pathLen > 0) {
        const lastCell = mouseState.selectedPath[pathLen - 1];
        const lastKey = (lastCell.face !== null && lastCell.face !== undefined)
            ? `${lastCell.face},${lastCell.row},${lastCell.col}`
            : `${lastCell.row},${lastCell.col}`;

        if (lastKey === key) {
            // BACKTRACK / UNDO: Remove the most recent letter
            mouseState.selectedPath.pop();
            mouseState.visitedCells.delete(key);
            cell.classList.remove('selected', 'current', 'typing-highlight');
            applyDensityToCell(cell);

            if (mouseState.selectedPath.length === 0) {
                mouseState.isBoardTileSelection = false;
            }

            updateWordInputFromPath();
            BoardAudio.playTileSound(mouseState.selectedPath.length);
            return;
        }
    }

    // If cell was already selected earlier in the current sequence, ignore (cannot duplicate tile)
    if (mouseState.visitedCells.has(key)) {
        return;
    }

    // Otherwise, append this letter to sequence!
    mouseState.visitedCells.add(key);
    mouseState.selectedPath.push({ row: r, col: c, letter, face: f });

    // In Subanagrams, all tiles in the sequence get the exact same highlight
    cell.classList.add('selected');
    cell.classList.remove('current');
    applyDensityToCell(cell);

    updateWordInputFromPath();
    BoardAudio.playTileSound(mouseState.selectedPath.length);
}

function clearWordInputAndSelection() {
    const input = document.getElementById('word-input');
    if (input) {
        window.isProgrammaticClear = true;
        input.value = '';
        input.dispatchEvent(new Event('input'));
        window.isProgrammaticClear = false;
    }
    if (typeof mouseState !== 'undefined' && mouseState) {
        mouseState.selectedPath = [];
        mouseState.visitedCells = new Set();
        mouseState.isDown = false;
        mouseState.isBoardTileSelection = false;
    }
    document.querySelectorAll('.board-cell.selected, .board-cell.current, .board-cell.typing-highlight').forEach(c => {
        c.classList.remove('selected', 'current', 'typing-highlight');
        if (typeof applyDensityToCell === 'function') applyDensityToCell(c);
    });
    const subTappedEl = document.getElementById('subanagrams-tapped-word');
    if (subTappedEl) {
        subTappedEl.textContent = '';
    }
    const isMobile = (window.innerWidth <= 992) || (document.body && document.body.classList.contains('is-mobile')) || /Mobi|Android|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
    if (isMobile) {
        const subTappedEl = document.getElementById('subanagrams-tapped-word');
        if (subTappedEl) {
            subTappedEl.textContent = '';
        }
        const statusEl = document.getElementById('word-validation-status');
        if (statusEl) {
            statusEl.textContent = '';
            statusEl.className = 'validation-status';
            statusEl.style.color = '';
        }
    }
}
window.clearWordInputAndSelection = clearWordInputAndSelection;

// ─────────── Mouse & Touch Board Interaction ───────────

function selectCell(row, col, letter, cellEl, face = null) {
    if (window.isPopupVisible) return;
    const key = face !== null ? `${face},${row},${col}` : `${row},${col}`;
    const pathLen = mouseState.selectedPath.length;

    // Check for backtracking (mousing back to the second-to-last letter)
    if (pathLen >= 2) {
        const secondToLast = mouseState.selectedPath[pathLen - 2];
        const match = face !== null ?
            (secondToLast.face === face && secondToLast.row === row && secondToLast.col === col) :
            (secondToLast.row === row && secondToLast.col === col);

        if (match) {
            const lastCell = mouseState.selectedPath.pop();
            const lastKey = lastCell.face !== null ? `${lastCell.face},${lastCell.row},${lastCell.col}` : `${lastCell.row},${lastCell.col}`;
            mouseState.visitedCells.delete(lastKey);

            let oldSelector = `.board-cell[data-r="${lastCell.row}"][data-c="${lastCell.col}"]`;
            if (lastCell.face !== null && lastCell.face !== undefined) {
                oldSelector = `.board-cell[data-f="${lastCell.face}"][data-r="${lastCell.row}"][data-c="${lastCell.col}"]`;
            }
            const oldCellEl = document.querySelector(oldSelector);
            if (oldCellEl) {
                oldCellEl.classList.remove('selected', 'current');
                applyDensityToCell(oldCellEl);
            }

            if (cellEl) {
                document.querySelectorAll('.board-cell.current').forEach(c => {
                    c.classList.remove('current');
                    applyDensityToCell(c);
                });
                cellEl.classList.add('selected', 'current');
                applyDensityToCell(cellEl);
            }

            updateWordInputFromPath();
            BoardAudio.playTileSound(mouseState.selectedPath.length);
            return;
        }
    }

    if (mouseState.visitedCells.has(key)) return;

    // Enforce strict grid adjacency during drag/mouse selection
    const isSubanagrams = window.lastGameState && window.lastGameState.game_type === 'subanagrams';
    if (pathLen > 0 && !isSubanagrams) {
        const lastCell = mouseState.selectedPath[pathLen - 1];
        const isAdjacent = (face !== null && lastCell.face !== null) ?
            (Math.abs(lastCell.row - row) <= 1 && Math.abs(lastCell.col - col) <= 1) :
            (Math.abs(lastCell.row - row) <= 1 && Math.abs(lastCell.col - col) <= 1);

        if (!isAdjacent) {
            console.log(`[play.js] Rejecting non-adjacent tile selection: (${row},${col}) from (${lastCell.row},${lastCell.col})`);
            return;
        }
    }

    mouseState.visitedCells.add(key);
    mouseState.selectedPath.push({ row, col, letter, face });

    if (cellEl) {
        document.querySelectorAll('.board-cell.current').forEach(c => {
            c.classList.remove('current');
            applyDensityToCell(c);
        });
        cellEl.classList.add('selected', 'current');
        applyDensityToCell(cellEl);
    }

    updateWordInputFromPath();
    BoardAudio.playTileSound(mouseState.selectedPath.length);
}

function getLetterFromPathIndex(path, i, isForDisplay = false) {
    if (!path || i < 0 || i >= path.length) return '';
    const p = path[i];
    const L = p.letter;
    
    if (isForDisplay && L && L.includes('/')) {
        const parts = L.split('/').map(part => (part === 'Q' || part === 'QU') ? 'QU' : part);
        return `[${parts.join('/')}]`;
    }
    
    let cleanL = (L && L.includes('/')) ? L.split('/')[0] : L;
    if (L && L.includes('/')) {
        const parts = L.split('/');
        const qPart = parts.find(x => x.toUpperCase() === 'Q' || x.toUpperCase() === 'QU');
        if (qPart) cleanL = qPart;
    }
    
    if (cleanL === 'Q' || cleanL === 'QU') {
        const prevP = i > 0 ? path[i - 1] : null;
        const nextP = i < path.length - 1 ? path[i + 1] : null;
        
        const prevL = prevP && prevP.letter ? (prevP.letter.includes('/') ? prevP.letter.split('/')[0] : prevP.letter) : null;
        const nextL = nextP && nextP.letter ? (nextP.letter.includes('/') ? nextP.letter.split('/')[0] : nextP.letter) : null;
        
        if ((cleanL === 'Q' || cleanL === 'QU') && (prevL === 'U' || nextL === 'U')) {
            return 'Q';
        }
        return 'QU';
    }
    
    return cleanL;
}

function updateWordInputFromPath() {
    window.isUpdatingFromPath = true;
    try {
        const displayWord = mouseState.selectedPath.map((p, i) => getLetterFromPathIndex(mouseState.selectedPath, i, true)).join('');
        const wordInputEl = document.getElementById('word-input');
        if (wordInputEl) {
            wordInputEl.value = displayWord;
        }

        const isMobile = (window.innerWidth <= 992) || (document.body && document.body.classList.contains('is-mobile')) || /Mobi|Android|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
        const isSubanagrams = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || (document.body && document.body.classList.contains('is-subanagrams'));
        if (isMobile && isSubanagrams) {
            const subTappedEl = document.getElementById('subanagrams-tapped-word');
            if (subTappedEl) {
                subTappedEl.textContent = displayWord.toUpperCase();
            }
        } else if (isMobile) {
            const statusEl = document.getElementById('word-validation-status');
            if (statusEl) {
                if (mouseState && mouseState.isDown && mouseState.selectedPath && mouseState.selectedPath.length > 0) {
                    if (validationTimeout) {
                        clearTimeout(validationTimeout);
                        validationTimeout = null;
                    }
                    const capitalLetters = displayWord.toUpperCase();
                    statusEl.textContent = capitalLetters;
                    statusEl.className = 'validation-status status-swiping';
                    statusEl.style.color = '';
                } else if (statusEl.classList.contains('status-swiping')) {
                    statusEl.textContent = '';
                    statusEl.className = 'validation-status';
                    statusEl.style.color = '';
                }
            }
        }
    } finally {
        window.isUpdatingFromPath = false;
    }
}

function handleIntermissionTilePress(cell, r, c, f, letter) {
    // Do not allow a letter to be pressed on the board during intermission until 5 seconds into the intermission have elapsed
    if (window.lastGameState && window.lastGameState.state === 'intermission') {
        const intermission_duration = (window.lastGameState.time_limit >= 7200) ? 5 : 60;
        const now = Date.now() / 1000;
        const remaining = localEndTime ? Math.max(0, localEndTime - now) : (window.lastGameState.time_remaining || 0);
        const elapsed = intermission_duration - remaining;
        
        if (elapsed < 5) {
            console.log(`[IntermissionPress] Press ignored. Only ${elapsed.toFixed(1)}s elapsed in intermission (requires 5.0s).`);
            return;
        }
    }

    console.log(`[IntermissionPress] Pressed tile at row=${r}, col=${c}, face=${f}, letter=${letter}`);
    
    let tabSwitched = false;
    
    // Toggle/Set the filter
    if (window.intermissionTileFilter && 
        window.intermissionTileFilter.r === r && 
        window.intermissionTileFilter.c === c && 
        window.intermissionTileFilter.f === f) {
        // Clicking again clears the filter!
        window.intermissionTileFilter = null;
        cell.classList.remove('intermission-highlight');
    } else {
        // Remove highlight from any other cell
        document.querySelectorAll('.board-cell.intermission-highlight').forEach(el => {
            el.classList.remove('intermission-highlight');
        });
        
        // Set the new filter
        window.intermissionTileFilter = { r, c, f, letter };
        cell.classList.add('intermission-highlight');
        
        // Automatically switch to 'found' (All Words) tab if not already on it
        if (activeWordsTab !== 'found') {
            const foundTabBtn = document.querySelector('.word-tab[data-tab="found"]');
            if (foundTabBtn) {
                tabSwitched = true;
                foundTabBtn.click();
            }
        }
    }
    
    // Re-display all words (Render instantly BEFORE scrolling, unless tab click already did it)
    if (!tabSwitched && window.lastDisplayAllWordsArgs) {
        displayAllWords(...window.lastDisplayAllWordsArgs);
    }

    // Scroll to the Words panel instantly (Only on mobile devices to prevent viewport jumps on desktop)
    const isMobile = window.innerWidth <= 992;
    if (isMobile && window.intermissionTileFilter) {
        if (typeof window.switchPlayPanel === 'function') {
            window.switchPlayPanel('words');
        }
    }
}

// Returns true when the active game board is a 3D cube (3×3×3).
// On cube boards, tile interaction is disabled — words must be typed in the textbox.
function isCubeBoard() {
    const gs = window.lastGameState;
    if (!gs) return false;
    if (gs.board_dimensions === '3x3x3') return true;
    const b = gs.board;
    return Array.isArray(b) && b.length === 6 && Array.isArray(b[0]) && Array.isArray(b[0][0]);
}

function handleCellMouseDown(e) {
    if (isCubeBoard()) return; // Cube: typing-only, no mouse tile selection
    if (window.isPopupVisible) return;
    if (e.button !== 0) return; // Only left click
    if (Date.now() - lastTouchTime < 1500) return; // Ignore simulated mouse events on touch devices
    initAudioOnUserInteraction();

    const cell = e.target.closest('.board-cell');
    if (!cell) return;

    // INTERMISSION TILE PRESS FILTERS
    if (window.lastGameState && window.lastGameState.state === 'intermission') {
        e.preventDefault();
        const f = cell.dataset.f !== undefined ? parseInt(cell.dataset.f) : null;
        const r = parseInt(cell.dataset.r || cell.dataset.row);
        const c = parseInt(cell.dataset.c || cell.dataset.col);
        const letter = cell.dataset.letter;
        handleIntermissionTilePress(cell, r, c, f, letter);
        return;
    }

    if (window.isSpectatorMode) return;

    window._playedCurrentRound = true;

    if (cell.classList.contains('grayed')) return;

    // Prevent native browser drag/selection behavior from interrupting our swipe
    e.preventDefault();

    const f = cell.dataset.f !== undefined ? parseInt(cell.dataset.f) : null;
    const r = parseInt(cell.dataset.r || cell.dataset.row);
    const c = parseInt(cell.dataset.c || cell.dataset.col);
    const letter = getLetterFromCellAndEvent(cell, e);
    const key = f !== null ? `${f},${r},${c}` : `${r},${c}`;

    const isSubanagrams = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');
    if (isSubanagrams) {
        handleSubanagramsTileClick(cell, r, c, f, letter, key);
        return;
    }

    // If we already have an active path started (e.g. trackpad relaxed pressure momentarily)
    if (mouseState.selectedPath.length > 0) {
        const lastCell = mouseState.selectedPath[mouseState.selectedPath.length - 1];
        const lastKey = lastCell.face !== null ? `${lastCell.face},${lastCell.row},${lastCell.col}` : `${lastCell.row},${lastCell.col}`;
        
        // If clicking exact same cell, keep state active
        if (lastKey === key) {
            mouseState.isDown = true;
            return;
        }

        const isSubanagrams = window.lastGameState && window.lastGameState.game_type === 'subanagrams';
        // Check if adjacent to lastCell
        const isAdjacent = isSubanagrams || ((f !== null && lastCell.face !== null) ?
            (Math.abs(lastCell.row - r) <= 1 && Math.abs(lastCell.col - c) <= 1) :
            (Math.abs(lastCell.row - r) <= 1 && Math.abs(lastCell.col - c) <= 1));

        if (isAdjacent && !mouseState.visitedCells.has(key)) {
            // Flawless continuation!
            mouseState.isDown = true;
            selectCell(r, c, letter, cell, f);
            return;
        }
    }

    // Otherwise (brand new sequence or clicked non-adjacent starting tile): reset path
    mouseState.isDown = true;
    mouseState.selectedPath = [];
    mouseState.visitedCells = new Set();
    document.querySelectorAll('.board-cell.selected, .board-cell.current').forEach(c => {
        c.classList.remove('selected', 'current');
        applyDensityToCell(c);
    });

    selectCell(r, c, letter, cell, f);
}

function getLetterFromCellAndEvent(cell, e) {
    const letter = cell.dataset.letter;
    // USER REQUEST: Do not split Either/Or letters based on touch position.
    // Return the full string (e.g. "G/O") and let the server resolve the valid word from the path.
    return letter;
}

function handleCellMouseOver(e) {
    if (isCubeBoard()) return; // Cube: typing-only
    if (!mouseState.isDown) return;
    if (window.isSpectatorMode) return;
    const isSubanagrams = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');
    if (isSubanagrams) return;

    const cell = e.target.closest('.board-cell');
    if (!cell || cell.classList.contains('grayed')) return;

    const f = cell.dataset.f !== undefined ? parseInt(cell.dataset.f) : null;
    const r = parseInt(cell.dataset.r || cell.dataset.row);
    const c = parseInt(cell.dataset.c || cell.dataset.col);
    const letter = getLetterFromCellAndEvent(cell, e);
    selectCell(r, c, letter, cell, f);
}

function handleCellMouseMove(e) {
    if (isCubeBoard()) return; // Cube: typing-only
    if (!mouseState.isDown) return;
    if (window.isSpectatorMode) return;
    const isSubanagrams = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');
    if (isSubanagrams) return;

    const target = document.elementFromPoint(e.clientX, e.clientY);
    const cell = target && target.closest('.board-cell');
    if (!cell || cell.classList.contains('grayed')) return;

    const f = cell.dataset.f !== undefined ? parseInt(cell.dataset.f) : null;
    const r = parseInt(cell.dataset.r || cell.dataset.row);
    const c = parseInt(cell.dataset.c || cell.dataset.col);
    const letter = getLetterFromCellAndEvent(cell, e);
    selectCell(r, c, letter, cell, f);
}
// High-performance touch tracking state to eliminate mobile swiping lag
let lastTouchX = -1;
let lastTouchY = -1;

function handleCellTouchStart(e) {
    if (window.isPopupVisible) return;
    lastTouchTime = Date.now();
    initAudioOnUserInteraction();
    
    // Unconditionally prevent default scroll/gestures immediately on any board touch start
    if (e.cancelable !== false) {
        e.preventDefault();
    }

    // If top menu was revealed on mobile, ensure touching the board hides it so the full game room is in view
    if (window.innerWidth <= 992) {
        const headerH = getTopHeaderHeight();
        if (headerH > 0 && window.scrollY < headerH - 5) {
            window.scrollTo(0, headerH);
        }
    }

    if (isCubeBoard()) return; // Cube: typing-only, no touch tile selection

    const touch = e.changedTouches ? e.changedTouches[0] : e.touches[0];
    let cell = e.target.closest('.board-cell');
    if (!cell) {
        const target = touch && document.elementFromPoint(touch.clientX, touch.clientY);
        cell = target && target.closest('.board-cell');
    }
    if (!cell) return;

    // INTERMISSION TILE PRESS FILTERS
    if (window.lastGameState && window.lastGameState.state === 'intermission') {
        const f = cell.dataset.f !== undefined ? parseInt(cell.dataset.f) : null;
        const r = parseInt(cell.dataset.r || cell.dataset.row);
        const c = parseInt(cell.dataset.c || cell.dataset.col);
        const letter = cell.dataset.letter;
        handleIntermissionTilePress(cell, r, c, f, letter);
        return;
    }

    if (window.isSpectatorMode) return;

    window._playedCurrentRound = true;

    const isSubanagrams = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');
    if (isSubanagrams) {
        if (cell && !cell.classList.contains('grayed')) {
            const f = cell.dataset.f !== undefined ? parseInt(cell.dataset.f) : null;
            const r = parseInt(cell.dataset.r || cell.dataset.row);
            const c = parseInt(cell.dataset.c || cell.dataset.col);
            const letter = getLetterFromCellAndEvent(cell, e);
            const key = f !== null ? `${f},${r},${c}` : `${r},${c}`;
            handleSubanagramsTileClick(cell, r, c, f, letter, key);
        }
        return;
    }

    if (mouseState.isDown) return; // Prevent double touch/accidental brushes from erasing path

    lastTouchX = touch.clientX;
    lastTouchY = touch.clientY;
    
    if (cell && !cell.classList.contains('grayed')) {
        mouseState.isDown = true;
        window.activeTouchIdentifier = touch ? touch.identifier : undefined;
        mouseState.selectedPath = [];
        mouseState.visitedCells = new Set();
        document.querySelectorAll('.board-cell.selected, .board-cell.current').forEach(c => {
            c.classList.remove('selected', 'current');
            applyDensityToCell(c);
        });

        const f = cell.dataset.f !== undefined ? parseInt(cell.dataset.f) : null;
        const r = parseInt(cell.dataset.r || cell.dataset.row);
        const c = parseInt(cell.dataset.c || cell.dataset.col);
        const letter = getLetterFromCellAndEvent(cell, e);
        selectCell(r, c, letter, cell, f);
    }
}

function handleCellTouchMove(e) {
    // Prevent mobile scrolling/gestures unconditionally during any board swipe interaction
    if (e.cancelable !== false) {
        e.preventDefault();
    }

    if (isCubeBoard()) return; // Cube: typing-only, no touch tile selection
    const isSubanagrams = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');
    if (isSubanagrams) return;
    if (!mouseState.isDown) return;
    if (window.isSpectatorMode) return;

    let touch = e.touches[0];
    if (window.activeTouchIdentifier !== undefined && e.touches) {
        const match = Array.from(e.touches).find(t => t.identifier === window.activeTouchIdentifier);
        if (match) touch = match;
    }
    if (!touch) return;
    
    // PERFORMANCE THROTTLE: Skip expensive DOM calculation if the finger hasn't moved a meaningful distance
    if (Math.abs(touch.clientX - lastTouchX) < 10 && Math.abs(touch.clientY - lastTouchY) < 10) {
        return;
    }
    lastTouchX = touch.clientX;
    lastTouchY = touch.clientY;

    const target = document.elementFromPoint(touch.clientX, touch.clientY);
    const cell = target && target.closest('.board-cell');

    if (cell && !cell.classList.contains('grayed')) {
        const f = cell.dataset.f !== undefined ? parseInt(cell.dataset.f) : null;
        const r = parseInt(cell.dataset.r || cell.dataset.row);
        const c = parseInt(cell.dataset.c || cell.dataset.col);
        const letter = getLetterFromCellAndEvent(cell, e);
        selectCell(r, c, letter, cell, f);
    }
}

function finishDragSelection(e) {
    const isSubanagrams = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');
    if (isSubanagrams) {
        mouseState.isDown = false;
        return;
    }
    if (!mouseState.isDown) return;
    
    // If this was triggered by a touchend/touchcancel but the user's swiping touch has not ended yet, do NOT terminate the swipe!
    if (e && e.changedTouches && window.activeTouchIdentifier !== undefined) {
        // FAIL-SAFE: If no active touch points remain on the screen, always terminate the swipe!
        if (e.touches && e.touches.length === 0) {
            // Proceed to terminate
        } else {
            let hasEnded = false;
            for (let i = 0; i < e.changedTouches.length; i++) {
                if (e.changedTouches[i].identifier === window.activeTouchIdentifier) {
                    hasEnded = true;
                    break;
                }
            }
            if (!hasEnded) {
                return;
            }
        }
    }

    mouseState.isDown = false;

    const path = mouseState.selectedPath;
    
    // Clear selection state immediately so that synchronous validation calls don't see it as active!
    mouseState.selectedPath = [];
    mouseState.visitedCells = new Set();
    window.activeTouchIdentifier = undefined;

    // Clear visual selection and typing highlights from DOM immediately
    document.querySelectorAll('.board-cell.selected, .board-cell.current, .board-cell.typing-highlight').forEach(c => {
        c.classList.remove('selected', 'current', 'typing-highlight');
        applyDensityToCell(c);
    });

    // If round ended before touch/mouse release, clear validation status immediately and suppress submission
    const isRoundOver = window.lastGameState && (window.lastGameState.state === 'intermission' || window.lastGameState.state === 'waiting');
    if (isRoundOver) {
        const statusEl = document.getElementById('word-validation-status');
        if (statusEl) {
            statusEl.textContent = '';
            statusEl.className = 'validation-status';
            statusEl.style.color = '';
        }
        return;
    }

    if (path.length >= 1) {
        try {
            const word = path.map((p, i) => getLetterFromPathIndex(path, i, false)).join('');
            const serverPath = path.map(p => {
                if (p.face !== null && p.face !== undefined) {
                    return [p.face, p.row, p.col];
                }
                return [p.row, p.col];
            });

            // Unconditionally submit word
            submitWord(word, serverPath);
        } catch (err) {
            console.error('[play.js] Error in finishDragSelection submission:', err);
        }
    } else {
        const isMobile = (window.innerWidth <= 992) || (document.body && document.body.classList.contains('is-mobile')) || /Mobi|Android|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
        const isSubanagrams = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || (document.body && document.body.classList.contains('is-subanagrams'));
        if (isMobile && isSubanagrams) {
            const subTappedEl = document.getElementById('subanagrams-tapped-word');
            if (subTappedEl) {
                subTappedEl.textContent = displayWord.toUpperCase();
            }
        } else if (isMobile) {
            const statusEl = document.getElementById('word-validation-status');
            if (statusEl && statusEl.classList.contains('status-swiping')) {
                statusEl.textContent = '';
                statusEl.className = 'validation-status';
                statusEl.style.color = '';
            }
        }
    }

    // UX: Refocus chat if pending
    const inputEl = document.getElementById('word-input');
    if (window.refocusChatPending) {
        window.refocusChatPending = false;
        const chatInput = document.getElementById('chat-input');
        const isMobile = window.innerWidth <= 992;
        if (chatInput && !isMobile) setTimeout(() => chatInput.focus(), 150);
    }

    if (inputEl) {
        inputEl.value = '';
    }

    // Apply deferred board re-render now that the swipe gesture has completed
    if (window._pendingBoardRender) {
        const pending = window._pendingBoardRender;
        window._pendingBoardRender = null;
        renderBoard(pending.board, pending.grayed, pending.is3D, pending.state);
    }
}

// Wire board events via delegation on the static board wrapper
(function initBoardInteraction() {
    const boardEl = document.getElementById('game-board');
    if (!boardEl) return;

    boardEl.addEventListener('dragstart', (e) => e.preventDefault());
    boardEl.addEventListener('mousedown', handleCellMouseDown);

    boardEl.addEventListener('mouseover', handleCellMouseOver);
    document.addEventListener('mousemove', handleCellMouseMove, { passive: true });
    // Prevent board touches from starting page/panel scrolling ONLY during active board gameplay (not notepads)
    boardEl.addEventListener('touchstart', (e) => {
        if (boardEl.classList.contains('split-notepads-container') || (e.target && e.target.closest && e.target.closest('.user-notepad, .split-notepads-container'))) {
            return; // Allow native touch scrolling for notepads
        }
        if (e.cancelable !== false) {
            e.preventDefault();
        }
        handleCellTouchStart(e);
    }, { passive: false });

    boardEl.addEventListener('touchmove', (e) => {
        if (boardEl.classList.contains('split-notepads-container') || (e.target && e.target.closest && e.target.closest('.user-notepad, .split-notepads-container'))) {
            return; // Allow native touch scrolling for notepads
        }
        if (e.cancelable !== false) {
            e.preventDefault();
        }
        handleCellTouchMove(e);
    }, { passive: false });

    // Release: commit word
    document.addEventListener('mouseup', finishDragSelection);
    document.addEventListener('touchend', finishDragSelection);
    document.addEventListener('touchcancel', finishDragSelection);
})();

// Word Tabs Switching
document.addEventListener('click', (e) => {
    if (e.target.classList.contains('word-tab')) {
        activeWordsTab = e.target.dataset.tab;

        if (activeWordsTab === 'score-sum') {
            const currentRoom = window.currentRoomId || (window.lastGameState ? window.lastGameState.room_id : null);
            if (window._dailyScoreSumsData && window._dailyScoreSumsData.length > 0) {
                renderDailyScoreSums();
            } else {
                fetchDailyScoreSums(currentRoom);
            }
        }

        // Update UI immediately for responsiveness
        document.querySelectorAll('.word-tab').forEach(btn => {
            btn.classList.toggle('active', btn.dataset.tab === activeWordsTab);
        });
        // Update visibility of ALL tab contents
        document.querySelectorAll('.tab-content').forEach(content => {
            const tabId = content.id.replace('tab-content-', '');
            content.classList.toggle('active', activeWordsTab === tabId);
            content.style.removeProperty('display');
        });

        // Toggle Definitions Panel Visibility (Found/Words and Previous Day tabs on all devices)
        const defPanel = document.querySelector('.definitions-panel');
        if (defPanel) {
            defPanel.style.display = (activeWordsTab === 'found' || activeWordsTab === 'previous') ? '' : 'none';
        }

        // Refresh state visualization
        if (window.lastGameState) {
            updateGameState(window.lastGameState);
        }
    }
});

// Clues toggle button click listener
document.addEventListener('click', (e) => {
    if (e.target.closest('#clues-toggle-remaining-btn')) {
        window._cluesShowRemaining = !window._cluesShowRemaining;
        lastRemainingWordsHtml = null;
        lastCluesWordsHtml = null;
        window.lastRenderedStateJSON = null;
        // When switching TO Remaining, reset scroll to top so word counts
        // per letter length are visible from the start (user request).
        if (window._cluesShowRemaining) {
            const cluesListEl = document.getElementById('clues-list');
            if (cluesListEl) cluesListEl.scrollTop = 0;
        }
        if (window.lastGameState) {
            updateGameState(window.lastGameState);
        }
    }
});

// Clues letter length tab click listener
document.addEventListener('click', (e) => {
    const tabBtn = e.target.closest('.clues-len-tab');
    if (tabBtn) {
        const lenVal = tabBtn.getAttribute('data-length');
        if (lenVal && window._cluesLengthFilter !== lenVal) {
            window._cluesLengthFilter = lenVal;
            const cluesListEl = document.getElementById('clues-list');
            if (cluesListEl) cluesListEl.scrollTop = 0;
            window.lastRenderedStateJSON = null;
            if (window.lastGameState) {
                updateGameState(window.lastGameState);
            }
        }
    }
});

// Score sum search and find-me input listeners
document.addEventListener('input', (e) => {
    if (e.target.id === 'score-sum-search') {
        renderDailyScoreSums();
    }
});

document.addEventListener('click', (e) => {
    if (e.target.id === 'score-sum-find-me-btn') {
        const currentUserNameNormalized = window.currentUser ? window.currentUser.toLowerCase().trim() : '';
        if (!currentUserNameNormalized) return;
        
        // Find if user exists in the list
        const searchInput = document.getElementById('score-sum-search');
        if (searchInput && searchInput.value !== '') {
            searchInput.value = '';
            renderDailyScoreSums();
        }
        
        const row = document.querySelector(`.score-sum-row[data-username="${currentUserNameNormalized}"]`);
        if (row) {
            const listEl = document.getElementById('score-sum-list');
            if (listEl) {
                const containerRect = listEl.getBoundingClientRect();
                const rowRect = row.getBoundingClientRect();
                const relativeTop = rowRect.top - containerRect.top;
                const scrollTarget = listEl.scrollTop + relativeTop - (containerRect.height / 2) + (rowRect.height / 2);
                listEl.scrollTo({
                    top: scrollTarget,
                    behavior: 'instant'
                });
            } else {
                row.scrollIntoView({ behavior: 'instant', block: 'center' });
            }
            // Flash effect for visibility
            row.style.transition = 'background-color 0.3s ease';
            const originalBg = row.style.background;
            row.style.background = 'rgba(var(--text-primary-rgb), 0.35)';
            setTimeout(() => {
                row.style.background = originalBg;
            }, 1000);
        } else {
            alert("You are not on the Score Sum list yet! Play in the daily 24h room to get ranked.");
        }
    }
});

// --- TOURNAMENT PLAY LOGIC ---

// Helper to ensure UI is correctly reset for active play (escapes spectator mode)
function resetPlayUI() {
    console.log('[play.js] resetPlayUI() called for active play session');
    if (typeof cleanupGuessingPopup === 'function') cleanupGuessingPopup();
    wrongGuessesOnBoardCount = 0;
    const wordInputSection = document.querySelector('.word-input-section');
    const wordInput = document.getElementById('word-input');
    const submitBtn = document.getElementById('submit-word-btn');
    const defContent = document.getElementById('definition-content');
    const specPanel = document.getElementById('spectator-status-panel');
    const boardPanel = document.querySelector('.board-panel');

    if (wordInputSection) wordInputSection.style.display = 'flex';
    if (wordInput) {
        wordInput.disabled = false;
        wordInput.value = '';
        wordInput.style.display = '';
        const isMobile = window.innerWidth <= 992;
        if (!isMobile) {
            setTimeout(() => wordInput.focus(), 150);
        }
    }
    if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.style.display = '';
    }
    if (defContent) defContent.style.display = 'block';
    if (specPanel) specPanel.style.display = 'none';
    if (boardPanel) {
        boardPanel.style.pointerEvents = 'auto';
        boardPanel.style.opacity = '1';
    }

    // Ensure spectator mode flag is reset
    window.isSpectatorMode = false;

    // Refresh submission listeners to ensure DOM sync
    if (typeof initWordSubmission === 'function') {
        initWordSubmission();
    }

    // Refresh layout sizing
    setTimeout(checkBoardOverflow, 100);

    // Refresh and sync Word Length Radar on UI reset
    if (typeof updateWordLengthRadar === 'function' && window.lastGameState) {
        updateWordLengthRadar(window.lastGameState);
    }
}

async function initTournamentPlay() {
    const activeData = JSON.parse(localStorage.getItem('tournament_play_active'));
    if (!activeData) return;

    console.log('[Tournament] Initializing turn session:', activeData);
    isTournamentPlay = true;
    window.isTournamentPlay = true;
    tournamentWords = []; // Will now store {word, points, timestamp}
    tournamentScore = 0;
    tournamentStartTime = Date.now() / 1000;

    // Stop any standard polling
    stopPolling();

    // Tournament mode: mark body and hide player filters, color chart & Players title
    document.body.classList.add('is-tournament-round');
    const colorBar = document.getElementById('game-color-bar');
    if (colorBar) colorBar.style.setProperty('display', 'none', 'important');
    const headingEl = document.getElementById('players-heading');
    if (headingEl) headingEl.style.setProperty('display', 'none', 'important');
    const playerActionsRow = document.querySelector('.player-actions-row');
    if (playerActionsRow) playerActionsRow.style.setProperty('display', 'none', 'important');
    const findMeBtn = document.getElementById('find-me-btn');
    if (findMeBtn) findMeBtn.style.setProperty('display', 'none', 'important');
    const findFriendsBtn = document.getElementById('find-friends-btn');
    if (findFriendsBtn) findFriendsBtn.style.setProperty('display', 'none', 'important');
    const showEveryoneBtn = document.getElementById('show-everyone-btn');
    if (showEveryoneBtn) showEveryoneBtn.style.setProperty('display', 'none', 'important');
    const chatPanel = document.querySelector('.chat-panel');
    if (chatPanel) chatPanel.style.setProperty('display', 'none', 'important');

    // Clear UI
    resetChat();
    
    // Configure words panel for Tournament play: Hide Words/History tabs and display pure words list
    const tabsContainer = document.getElementById('words-tabs-container');
    if (tabsContainer) tabsContainer.style.display = 'none';

    document.querySelectorAll('.tab-content').forEach(tc => {
        tc.classList.remove('active');
        tc.style.removeProperty('display');
    });
    const foundContent = document.getElementById('tab-content-found');
    if (foundContent) {
        foundContent.classList.add('active');
        foundContent.style.removeProperty('display');
    }

    const wordsPanelHeader = document.getElementById('words-panel-title');
    if (wordsPanelHeader) wordsPanelHeader.textContent = 'Words';

    const findersBtn = document.getElementById('finders-button-container');
    if (findersBtn) findersBtn.style.display = 'none';

    const lengthFilter = document.getElementById('length-filter-container');
    if (lengthFilter) lengthFilter.style.display = 'none';

    const wordsList = document.getElementById('submitted-words-list');
    if (wordsList) wordsList.innerHTML = '<p class="placeholder">No words yet</p>';
    const wordsStats = document.getElementById('words-stats');
    if (wordsStats) wordsStats.textContent = '';

    try {
        const response = await fetch('/api/tournament/game-state');
        const data = await response.json();

        if (data.error) {
            alert(data.error);
            exitTournamentPlay();
            return;
        }

        // Mobile Device Restriction: Cube is not allowed on mobile!
        const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
        const is3D = data.params.board_dimensions === '3x3x3' || (data.board && data.board.length === 6 && Array.isArray(data.board[0]) && Array.isArray(data.board[0][0]));
        if (isMobile && is3D) {
            console.log('[Mobile] Cube tournament matches are not permitted on mobile devices. Kicking player.');
            localStorage.removeItem('tournament_play_active');
            ejectToLobby("mobile-cube-restriction");
            return;
        }

        window.tournamentParams = data.params;
        const tournamentGameState = {
            board: data.board,
            state: 'active',
            timer: data.params.time_limit,
            game_type: 'tournament',
            status: 'active',
            board_dimensions: data.params.board_dimensions,
            time_limit: data.params.time_limit,
            current_board_format: data.params.board_format || 'Normal',
            current_min_length: data.params.min_word_length || 3,
            current_dictionary: data.params.dictionary || 'NWL',
            spinner_params: data.params,
            bonus_word: data.bonus_word,
            all_words: data.all_words || [],
            word_points: data.word_points || {},
            csw_only_words: data.csw_only_words || [],
            added_words: data.added_words || [],
            total_counts_by_len: data.total_counts_by_len || {},
            bonus_cell: data.bonus_cell
        };
        window.lastGameState = tournamentGameState;
        lastRenderedBoardJSON = null; // Force re-render

        // On mobile, if the board data is wider than tall (landscape), transpose it to
        // portrait so the long dimension runs vertically and fills the phone screen naturally.
        isBoardTransposed = false; // reset
        isBoardRotated = false;    // reset
        safelyTransposeState(tournamentGameState);
        data.board = tournamentGameState.board;
        data.bonus_cell = tournamentGameState.bonus_cell;

        // Render Board
        console.log('[Tournament] Rendering tournament board. Format:', (data.params.board_format || 'Normal'));
        renderBoard(data.board, false, is3D);
        updateParameters(tournamentGameState);
        resetPlayUI();

        // Timer Setup: The tournament game has its OWN local timer starting from the moment they click play
        localEndTime = (Date.now() / 1000) + data.params.time_limit;

        if (timerInterval) clearInterval(timerInterval);
        
        // Update immediately to prevent initial visual delay of 1s (showing stale values)
        const initialDiff = Math.max(0, Math.ceil(localEndTime - (Date.now() / 1000)));
        updateSpecialMatchTimer(initialDiff);

        timerInterval = setInterval(() => {
            const current = Date.now() / 1000;
            const diff = Math.max(0, Math.ceil(localEndTime - current));
            updateSpecialMatchTimer(diff); // Use the new helper

            if (diff <= 0) {
                clearInterval(timerInterval);
                finishTournamentTurn();
            }
        }, 1000);

        // UI Adjustments - Show Opponent
        const playerList = document.getElementById('players-list');
        if (playerList) {
            let oppName = "None (Bye)";
            try {
                const statusResp = await fetch('/api/tournament/status');
                const statusData = await statusResp.json();
                if (statusData.user_status && statusData.user_status.matchup) {
                    oppName = statusData.user_status.matchup.opponent_name || oppName;
                }
            } catch (e) { console.error("Failed to fetch matchup for display:", e); }

            playerList.innerHTML = `
                <div class="player-card active" style="border-left: none;">
                    <div class="player-info">
                        <div class="username">TOURNAMENT TURN</div>
                        <div class="score">Versus: <span style="color:#2ecc71">${oppName}</span></div>
                    </div>
                </div>
            `;
        }

    } catch (e) {
        console.error("Failed to load tournament game:", e);
        exitTournamentPlay();
    }
}

async function handleTournamentWord(word, path = null) {
    if (!word) return;

    // Check if word is on board
    const board = window.lastGameState ? window.lastGameState.board : null;
    if (!board) {
        console.error('[Tournament] No board found in lastGameState');
        return;
    }

    const is3D = board.length === 6 && Array.isArray(board[0]) && Array.isArray(board[0][0]);
    const fmt = (window.tournamentParams && typeof window.tournamentParams.board_format === 'string') ? window.tournamentParams.board_format : 'Normal';
    const isEO = fmt && fmt.toLowerCase().includes('either');

    let resolvedWord = word.toUpperCase();
    let resolvedPath = path;

    let hasSpecialTileInPath = false;
    if (resolvedPath && board) {
        for (const node of resolvedPath) {
            let cellVal = '';
            let f = undefined, r = undefined, c = undefined;
            if (Array.isArray(node)) {
                if (node.length === 3) [f, r, c] = node;
                else if (node.length === 2) [r, c] = node;
            } else if (node && typeof node === 'object') {
                r = node.r; c = node.c; f = node.f;
            }
            if (f !== undefined && f !== null && f >= 0 && f < board.length && r >= 0 && r < board[f].length && c >= 0 && c < board[f][r].length) {
                cellVal = String(board[f][r][c]);
            } else if (r !== undefined && c !== undefined && r >= 0 && r < board.length && c >= 0 && c < board[0].length) {
                cellVal = String(board[r][c]);
            }
            const cU = cellVal.toUpperCase();
            if (cellVal.includes('/') || cU === 'Q' || cU === 'QU') {
                hasSpecialTileInPath = true;
                break;
            }
        }
    }

    if (resolvedPath && (isEO || hasSpecialTileInPath)) {
        // Reconstruct all possible words from the path
        let possibleWords = [''];
        let validPath = true;

        for (const node of resolvedPath) {
            let cellVal = '';
            let f = undefined, r = undefined, c = undefined;
            if (Array.isArray(node)) {
                if (node.length === 3) {
                    [f, r, c] = node;
                } else if (node.length === 2) {
                    [r, c] = node;
                }
            } else if (node && typeof node === 'object') {
                r = node.r;
                c = node.c;
                f = node.f;
            }

            if (f !== undefined && f !== null) {
                if (f >= 0 && f < board.length && r >= 0 && r < board[f].length && c >= 0 && c < board[f][r].length) {
                    cellVal = String(board[f][r][c]);
                } else {
                    validPath = false;
                    break;
                }
            } else if (r !== undefined && c !== undefined) {
                if (r >= 0 && r < board.length && c >= 0 && c < board[0].length) {
                    cellVal = String(board[r][c]);
                } else {
                    validPath = false;
                    break;
                }
            } else {
                validPath = false;
                break;
            }

            if (cellVal.includes('/')) {
                const options = cellVal.split('/');
                let newWords = [];
                for (const prefix of possibleWords) {
                    for (const opt of options) {
                        const optUpper = opt.toUpperCase();
                        if (optUpper === 'Q' || optUpper === 'QU') {
                            newWords.push(prefix + 'QU');
                            newWords.push(prefix + 'Q');
                        } else {
                            newWords.push(prefix + opt);
                        }
                    }
                }
                possibleWords = newWords;
            } else {
                const cellUpper = cellVal.toUpperCase();
                let additions = [cellVal];
                if (cellUpper === 'Q' || cellUpper === 'QU') {
                    additions = ['QU', 'Q'];
                }
                let newWords = [];
                for (const prefix of possibleWords) {
                    for (const add of additions) {
                        newWords.push(prefix + add);
                    }
                }
                possibleWords = newWords;
            }
        }

        if (validPath) {
            let validOptions = [];
            let wordList = [];
            if (window.lastGameState && window.lastGameState.all_words) {
                const allWordsState = window.lastGameState.all_words;
                if (Array.isArray(allWordsState)) {
                    wordList = allWordsState;
                } else if (allWordsState && typeof allWordsState === 'object') {
                    wordList = Object.keys(allWordsState);
                }
            }

            // Check dictionary validity for each possible word locally
            for (const w of possibleWords) {
                const isVal = wordList.some(item => {
                    const wText = (typeof item === 'string' ? item : (item.word || '')) || '';
                    return wText.toUpperCase() === w.toUpperCase();
                });
                if (isVal) {
                    validOptions.push(w.toUpperCase());
                }
            }

            // Find which option to select
            let submittedClean = resolvedWord.replace(/\[|\]|\//g, '').toUpperCase();
            if (validOptions.includes(submittedClean)) {
                resolvedWord = submittedClean;
            } else if (validOptions.length >= 1) {
                resolvedWord = validOptions[0];
            } else if (possibleWords.length > 1) {
                const resolved = await resolveEitherOrCandidate(possibleWords, submittedClean, window.tournamentParams ? window.tournamentParams.dictionary : null);
                if (resolved) {
                    resolvedWord = resolved;
                } else if (possibleWords.some(w => w.toUpperCase() === submittedClean)) {
                    resolvedWord = submittedClean;
                } else if (possibleWords.length > 0) {
                    resolvedWord = possibleWords[0];
                }
            } else if (possibleWords.some(w => w.toUpperCase() === submittedClean)) {
                resolvedWord = submittedClean;
            } else if (possibleWords.length > 0) {
                resolvedWord = possibleWords[0];
            }
        }
    } else if (!resolvedPath) {
        // If not Either/Or or no path, validate the path using findWordPath
        const p = is3D ? findWordPathOnCube(resolvedWord, board) : findWordPathOnBoard(resolvedWord, board);
        if (!p) {
            showValidationFeedback(`${resolvedWord} is invalid.`, false);
            recordGuessResult(false, false);
            return;
        }
        resolvedPath = p;
    }

    if (tournamentWords.find(w => w.word === resolvedWord)) {
        showValidationFeedback('Already found!', false, false, resolvedPath);
        recordGuessResult(false, resolvedPath && resolvedPath.length > 0, true);
        return;
    }

    word = resolvedWord;
    path = resolvedPath;

    // Check dictionary locally using all_words list
    let is_valid_dict = false;
    if (window.lastGameState && window.lastGameState.all_words) {
        const allWordsState = window.lastGameState.all_words;
        let wordList = [];
        if (Array.isArray(allWordsState)) {
            wordList = allWordsState;
        } else if (allWordsState && typeof allWordsState === 'object') {
            wordList = Object.keys(allWordsState);
        }
        is_valid_dict = wordList.some(w => {
            const wText = (typeof w === 'string' ? w : (w.word || '')) || '';
            return wText.toUpperCase() === word.toUpperCase();
        });
    }

    // Check length and dictionary validity
    const minLen = window.tournamentParams ? window.tournamentParams.min_word_length : 3;
    const effectiveLen = word.replace(/Q(?!U)/g, 'QU').length;
    if (effectiveLen < minLen) {
        showValidationFeedback(`${word.toUpperCase()} IS TOO SHORT (MIN: ${minLen}L)`, false, false, path);
        recordGuessResult(false, path && path.length > 0, true);
        return;
    }

    if (!is_valid_dict) {
        showValidationFeedback(`${word.toUpperCase()} INVALID`, false, false, path);
        recordGuessResult(false, path && path.length > 0);
        return;
    }

    // Prefer authoritative server-calculated word points (includes rarity/division bonuses)
    const upperW = word.toUpperCase();
    let pts = (window.lastGameState && window.lastGameState.word_points && typeof window.lastGameState.word_points[upperW] === 'number')
        ? window.lastGameState.word_points[upperW]
        : calculateWordScoreLocally(word, path);

    // Bonus Word
    let isBonus = false;
    if (window.lastGameState && window.lastGameState.bonus_word && typeof window.lastGameState.bonus_word === 'string' && word === window.lastGameState.bonus_word.toUpperCase()) {
        isBonus = true;
    }

    tournamentWords.push({
        word: word,
        points: pts,
        timestamp: Date.now() / 1000,
        is_bonus: isBonus
    });
    tournamentScore += pts;

    // Check if the path uses Either/Or tile
    let usesEitherOrTile = false;
    if (path && board) {
        for (const node of path) {
            let cellVal = '';
            let f = undefined, r = undefined, c = undefined;
            if (Array.isArray(node)) {
                if (node.length === 3) {
                    [f, r, c] = node;
                } else if (node.length === 2) {
                    [r, c] = node;
                }
            } else if (node && typeof node === 'object') {
                r = node.r;
                c = node.c;
                f = node.f;
            }

            if (f !== undefined && f !== null) {
                if (f >= 0 && f < board.length && r >= 0 && r < board[f].length && c >= 0 && c < board[f][r].length) {
                    cellVal = String(board[f][r][c]);
                }
            } else if (r !== undefined && c !== undefined) {
                if (r >= 0 && r < board.length && c >= 0 && c < board[0].length) {
                    cellVal = String(board[r][c]);
                }
            }

            if (cellVal && cellVal.includes('/')) {
                usesEitherOrTile = true;
                break;
            }
        }
    }

    // Show success feedback
    const showBonusMsg = isBonus && !usesEitherOrTile;
    showValidationFeedback(showBonusMsg ? `BONUS WORD! (${pts} PTS)` : `${word.toUpperCase()} VALID (${pts} PTS)`, true, isBonus, path);
    recordGuessResult(true, true);

    // Update Score UI
    const scoreEl = document.querySelector('.player-card .score');
    if (scoreEl) scoreEl.textContent = `Score: ${tournamentScore}`;

    // Update Found List
    const list = document.getElementById('submitted-words-list');
    if (list) {
        // Remove placeholder if it exists
        const placeholder = list.querySelector('.placeholder');
        if (placeholder) placeholder.remove();

        const item = document.createElement('div');
        item.className = 'word-item player-word' + (isBonus ? ' bonus-word' : '');
        item.style.display = 'flex';
        item.style.justifyContent = 'space-between';
        item.style.animation = 'slideIn 0.3s ease';
        item.style.cursor = 'pointer';
        item.dataset.word = word;
        item.innerHTML = `<span>${word}</span> <span style="opacity:0.8">${pts}</span>`;
        item.onclick = (e) => {
            if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
            if (typeof window.toggleWordSelection === 'function') {
                window.toggleWordSelection(word, item);
            }
        };
        list.prepend(item);
    }

    // Flash Highlight
    reapplyBoardHighlights();

    // Save Draft to Server
    saveTournamentDraft();
}

function saveTournamentDraft() {
    const activeData = JSON.parse(localStorage.getItem('tournament_play_active'));
    if (!activeData) return;

    fetch('/api/tournament/save-draft', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            tournament_id: activeData.tid,
            round_number: activeData.round,
            words: tournamentWords,
            score: Math.floor(tournamentScore),
            round_start_time: tournamentStartTime
        })
    }).catch(err => console.warn('[Tournament] Failed to save draft:', err));
}

async function finishTournamentTurn(targetPage = 'tournaments') {
    console.log('[Tournament] Finish Turn. Final Score:', tournamentScore);
    const activeData = JSON.parse(localStorage.getItem('tournament_play_active'));
    if (!activeData) {
        exitTournamentPlay(targetPage);
        return;
    }

    try {
        const response = await fetch('/api/tournament/submit', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                tournament_id: activeData.tid,
                round_number: activeData.round,
                words: tournamentWords,
                score: Math.floor(tournamentScore),
                round_start_time: tournamentStartTime
            })
        });

        const res = await response.json();
        if (res.success) {
            const finalScore = (typeof res.score === 'number') ? res.score : tournamentScore;
            alert(`Turn Complete! You scored ${finalScore} points.`);
        } else {
            alert("Error submitting score: " + res.error);
        }
    } catch (e) {
        console.error("Submit error:", e);
    }

    exitTournamentPlay(targetPage);
}

function exitTournamentPlay(targetPage = 'tournaments') {
    localStorage.removeItem('tournament_play_active');
    isTournamentPlay = false;
    window.isTournamentPlay = false;
    document.body.classList.remove('is-tournament-round');
    document.querySelectorAll('.low-time-warning').forEach(el => el.classList.remove('low-time-warning'));
    const colorBar = document.getElementById('game-color-bar');
    if (colorBar) colorBar.style.removeProperty('display');
    const headingEl = document.getElementById('players-heading');
    if (headingEl) headingEl.style.removeProperty('display');
    const playerActionsRow = document.querySelector('.player-actions-row');
    if (playerActionsRow) playerActionsRow.style.removeProperty('display');
    applyGameRoomChatSetting();
    isBoardTransposed = false; // RESET: clear portrait transposition set for tournament mobile
    isBoardRotated = false;    // RESET: ensure board isn't flipped from previous game
    clearGameUIAndCache();
    if (window.navigateToPage) {
        window.navigateToPage(targetPage);
    } else {
        window.location.href = '#page-' + targetPage;
    }
}

window.saveTournamentDraft = saveTournamentDraft;
window.finishTournamentTurn = finishTournamentTurn;
window.exitTournamentPlay = exitTournamentPlay;
window.finishPrivateMatchTurn = finishPrivateMatchTurn;
window.exitPrivateMatchPlay = exitPrivateMatchPlay;

// --- PRIVATE MATCH PLAY LOGIC ---
window.initPrivateMatchPlay = function () {
    console.log('[play.js] initPrivateMatchPlay() START');
    isPrivateMatchPlay = true;
    window.isPrivateMatchPlay = true;
    isBoardRotated = false; // RESET: Ensure board isn't flipped 180 from a previous public game
    isTournamentPlay = false;
    privateMatchWords = [];
    privateMatchScore = 0;

    const activeMatch = JSON.parse(localStorage.getItem('private_match_active'));
    if (!activeMatch) {
        exitPrivateMatchPlay();
        return;
    }

    // Mobile Device Restriction: Cube is not allowed on mobile!
    const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
    const is3D = activeMatch.parameters.board_dimensions === '3x3x3' || (activeMatch.board && activeMatch.board.length === 6 && Array.isArray(activeMatch.board[0]) && Array.isArray(activeMatch.board[0][0]));
    if (isMobile && is3D) {
        console.log('[Mobile] Cube rooms are not permitted on mobile devices. Kicking player.');
        localStorage.removeItem('private_match_active');
        ejectToLobby("mobile-cube-restriction");
        return;
    }

    privateMatchParams = activeMatch.parameters;

    const mockState = {
        board: activeMatch.board,
        state: 'active',
        round: activeMatch.round,
        game_type: 'private',
        board_dimensions: activeMatch.parameters.board_dimensions,
        time_limit: activeMatch.parameters.time_limit,
        current_board_format: activeMatch.parameters.board_format || 'Normal',
        current_difficulty: activeMatch.parameters.difficulty || 'Medium',
        current_dictionary: activeMatch.parameters.dictionary || 'NWL',
        current_min_length: activeMatch.parameters.min_word_length || 3,
        current_word_count_range: activeMatch.parameters.word_count_range || '100-200',
        spinner_params: activeMatch.parameters,
        bonus_word: activeMatch.bonus_word,
        all_words: activeMatch.all_words || [],
        csw_only_words: activeMatch.csw_only_words || [],
        added_words: activeMatch.added_words || [],
        total_counts_by_len: activeMatch.total_counts_by_len || {},
        bonus_cell: activeMatch.bonus_cell
    };
    safelyTransposeState(mockState);
    activeMatch.board = mockState.board;
    activeMatch.bonus_cell = mockState.bonus_cell;
    
    window.lastGameState = mockState;
    lastRenderedBoardJSON = null; // Force re-render

    console.log('[play.js] Rendering private match board:', activeMatch.board);
    renderBoard(activeMatch.board, false, is3D);

    updateParameters(mockState);
    resetPlayUI();

    // Clear UI
    resetChat();
    const wordsList = document.getElementById('submitted-words-list');
    if (wordsList) wordsList.innerHTML = '';
    const wordsStats = document.getElementById('words-stats');
    if (wordsStats) wordsStats.textContent = '';

    // Stop random multiplayer polling
    stopPolling();

    // Start local timer
    // Calculate remaining time based on end_time stored in localStorage
    // If we just launched, end_time was set.
    // If we reloaded page, it persists.
    let endTime = activeMatch.end_time;

    // Fix: If endTime is too far in past/future or invalid, reset it? 
    // Actually server doesn't enforce real-time for private turns as strictly 
    // unless we validate start_time there. 
    // For now trust client storage or reset if expired.

    if (endTime < Date.now() / 1000) {
        // Already expired? Or maybe just started and time offset issue?
        // Let's assume user just clicked Play if it's super old.
        // But launchPrivateMatch sets it to now + limit.
        // So play execution is correct.
    }

    // UI Adjustments
    const playerList = document.getElementById('players-list');
    if (playerList) {
        playerList.innerHTML = `
            <div class="player-card active" style="border-left: 4px solid var(--accent-color);">
                <div class="player-info">
                    <div class="username">PRIVATE MATCH</div>
                    <div class="score">Round ${activeMatch.round}</div>
                </div>
            </div>
        `;
    }

    startPrivateMatchTimer(endTime);
};

function startPrivateMatchTimer(endTime) {
    if (timerInterval) clearInterval(timerInterval);

    console.log('[play.js] Starting private match timer for endTime:', endTime);

    // Update immediately to prevent initial visual delay of 1s
    const updateImmediate = () => {
        const now = Date.now() / 1000;
        const remaining = Math.max(0, Math.ceil(endTime - now));
        updateSpecialMatchTimer(remaining);
        return remaining;
    };

    const initialRemaining = updateImmediate();
    if (initialRemaining <= 0) {
        console.log('[play.js] Private match timer already expired! Triggering auto-finish immediately.');
        setTimeout(() => {
            finishPrivateMatchTurn();
        }, 500);
        return;
    }

    timerInterval = setInterval(() => {
        const remaining = updateImmediate();

        if (remaining <= 0) {
            console.log('[play.js] Private match timer reached 0! Triggering auto-finish.');
            clearInterval(timerInterval);
            timerInterval = null;

            // Tiny delay to ensure user actually sees the 0:00
            setTimeout(() => {
                finishPrivateMatchTurn();
            }, 500);
        }
    }, 1000);
}

async function handlePrivateMatchWord(word, path = null) {
    if (!word) return;

    // Check if word is on board
    const board = window.lastGameState ? window.lastGameState.board : null;
    if (!board) {
        console.error('[Private Match] No board found in lastGameState');
        return;
    }

    const is3D = board.length === 6 && Array.isArray(board[0]) && Array.isArray(board[0][0]);
    const fmt = privateMatchParams ? privateMatchParams.board_format : 'Normal';
    const isEO = fmt.toLowerCase().includes('either');

    let resolvedWord = word.toUpperCase();
    let resolvedPath = path;

    let usesEitherOrTile = false;
    let hasSpecialTileInPath = false;
    if (resolvedPath && board) {
        for (const node of resolvedPath) {
            let cellVal = '';
            let f = undefined, r = undefined, c = undefined;
            if (Array.isArray(node)) {
                if (node.length === 3) [f, r, c] = node;
                else if (node.length === 2) [r, c] = node;
            } else if (node && typeof node === 'object') {
                r = node.r; c = node.c; f = node.f;
            }
            if (f !== undefined && f !== null && f >= 0 && f < board.length && r >= 0 && r < board[f].length && c >= 0 && c < board[f][r].length) {
                cellVal = String(board[f][r][c]);
            } else if (r !== undefined && c !== undefined && r >= 0 && r < board.length && c >= 0 && c < board[0].length) {
                cellVal = String(board[r][c]);
            }
            const cU = cellVal.toUpperCase();
            if (cellVal.includes('/') || cU === 'Q' || cU === 'QU') {
                hasSpecialTileInPath = true;
                break;
            }
        }
    }

    if (resolvedPath && (isEO || hasSpecialTileInPath)) {
        // Reconstruct all possible words from the path
        let possibleWords = [''];
        let validPath = true;

        for (const node of resolvedPath) {
            let cellVal = '';
            let f = undefined, r = undefined, c = undefined;
            if (Array.isArray(node)) {
                if (node.length === 3) {
                    [f, r, c] = node;
                } else if (node.length === 2) {
                    [r, c] = node;
                }
            } else if (node && typeof node === 'object') {
                r = node.r;
                c = node.c;
                f = node.f;
            }

            if (f !== undefined && f !== null) {
                if (f >= 0 && f < board.length && r >= 0 && r < board[f].length && c >= 0 && c < board[f][r].length) {
                    cellVal = String(board[f][r][c]);
                } else {
                    validPath = false;
                    break;
                }
            } else if (r !== undefined && c !== undefined) {
                if (r >= 0 && r < board.length && c >= 0 && c < board[0].length) {
                    cellVal = String(board[r][c]);
                } else {
                    validPath = false;
                    break;
                }
            } else {
                validPath = false;
                break;
            }

            if (cellVal.includes('/')) {
                usesEitherOrTile = true;
                const options = cellVal.split('/');
                let newWords = [];
                for (const prefix of possibleWords) {
                    for (const opt of options) {
                        const optUpper = opt.toUpperCase();
                        if (optUpper === 'Q' || optUpper === 'QU') {
                            newWords.push(prefix + 'QU');
                            newWords.push(prefix + 'Q');
                        } else {
                            newWords.push(prefix + opt);
                        }
                    }
                }
                possibleWords = newWords;
            } else {
                const cellUpper = cellVal.toUpperCase();
                let additions = [cellVal];
                if (cellUpper === 'Q' || cellUpper === 'QU') {
                    additions = ['QU', 'Q'];
                }
                let newWords = [];
                for (const prefix of possibleWords) {
                    for (const add of additions) {
                        newWords.push(prefix + add);
                    }
                }
                possibleWords = newWords;
            }
        }

        if (validPath) {
            const dict = privateMatchParams ? privateMatchParams.dictionary : 'NWL';
            let validOptions = [];

            // Check dictionary validity for each possible word locally
            let pmWordList = [];
            if (window.lastGameState && window.lastGameState.all_words) {
                const allWordsState = window.lastGameState.all_words;
                if (Array.isArray(allWordsState)) {
                    pmWordList = allWordsState;
                } else if (allWordsState && typeof allWordsState === 'object') {
                    pmWordList = Object.keys(allWordsState);
                }
            }
            for (const w of possibleWords) {
                const isVal = pmWordList.some(item => {
                    const wText = (typeof item === 'string' ? item : (item.word || '')) || '';
                    return wText.toUpperCase() === w.toUpperCase();
                });
                if (isVal) {
                    validOptions.push(w.toUpperCase());
                }
            }

            // Find which option to select
            // Check if the submitted word matches one of the valid options (clean version)
            let submittedClean = resolvedWord.replace(/\[|\]|\//g, '').toUpperCase();
            if (validOptions.includes(submittedClean)) {
                resolvedWord = submittedClean;
            } else if (validOptions.length >= 1) {
                resolvedWord = validOptions[0];
            } else if (possibleWords.length > 1) {
                const resolved = await resolveEitherOrCandidate(possibleWords, submittedClean, privateMatchParams ? privateMatchParams.dictionary : null);
                if (resolved) {
                    resolvedWord = resolved;
                } else if (possibleWords.some(w => w.toUpperCase() === submittedClean)) {
                    resolvedWord = submittedClean;
                } else if (possibleWords.length > 0) {
                    resolvedWord = possibleWords[0];
                }
            } else if (possibleWords.some(w => w.toUpperCase() === submittedClean)) {
                resolvedWord = submittedClean;
            } else if (possibleWords.length > 0) {
                resolvedWord = possibleWords[0];
            }
        }
    } else if (!resolvedPath) {
        // If not Either/Or or no path, validate the path using findWordPath
        const p = is3D ? findWordPathOnCube(resolvedWord, board) : findWordPathOnBoard(resolvedWord, board);
        if (!p) {
            showValidationFeedback('Not on board!', false);
            recordGuessResult(false, false);
            return;
        }
        resolvedPath = p;
    }

    if (privateMatchWords.find(w => w.word === resolvedWord)) {
        showValidationFeedback('Already found!', false, false, resolvedPath);
        recordGuessResult(false, resolvedPath && resolvedPath.length > 0, true);
        return;
    }

    // Set word to the resolved clean word for dictionary check and subsequent scoring
    word = resolvedWord;

    // 1. Initial Checks (Dictionary & Min Length) - Checked locally
    let isDictionaryValid = false;
    if (window.lastGameState && window.lastGameState.all_words) {
        const allWordsState = window.lastGameState.all_words;
        let pmWordList = [];
        if (Array.isArray(allWordsState)) {
            pmWordList = allWordsState;
        } else if (allWordsState && typeof allWordsState === 'object') {
            pmWordList = Object.keys(allWordsState);
        }
        isDictionaryValid = pmWordList.some(item => {
            const wText = (typeof item === 'string' ? item : (item.word || '')) || '';
            return wText.toUpperCase() === word.toUpperCase();
        });
    }

    const minLen = privateMatchParams ? privateMatchParams.min_word_length : 3;
    const effectiveLen = word.replace(/Q(?!U)/g, 'QU').length;
    if (effectiveLen < minLen) {
        showValidationFeedback(`${word.toUpperCase()} IS TOO SHORT (MIN: ${minLen}L)`, false, false, resolvedPath);
        recordGuessResult(false, resolvedPath && resolvedPath.length > 0, true);
        return;
    }

    // 2. Format & Bonus Info
    const fmtLower = fmt.toLowerCase();
    const activeMatch = JSON.parse(localStorage.getItem('private_match_active'));
    const bonusCell = activeMatch ? activeMatch.bonus_cell : null;
    let pts = 0;
    let isPenalty = false;

    // 3. Scoring Logic
    if (isDictionaryValid) {
        // Valid Word Scoring
        if (fmtLower.includes('valued') || fmtLower.includes('value')) {
            const letterValues = {
                'A': 2, 'B': 4, 'C': 4, 'D': 3, 'E': 1, 'F': 5, 'G': 3, 'H': 5, 'I': 2, 'J': 10,
                'K': 6, 'L': 3, 'M': 4, 'N': 2, 'O': 2, 'P': 4, 'Q': 10, 'R': 2, 'S': 2, 'T': 2,
                'U': 4, 'V': 5, 'W': 5, 'X': 8, 'Y': 5, 'Z': 8
            };
            for (let char of word.toUpperCase()) {
                pts += letterValues[char] || 1;
            }
        } else {
            // Standard length-based scoring
            const L = word.length;
            if (L <= 2) pts = 0;
            else if (L <= 4) pts = 1;
            else if (L === 5) pts = 2;
            else if (L === 6) pts = 3;
            else if (L === 7) pts = 5;
            else if (L === 8) pts = 9;
            else if (L === 9) pts = 13;
            else if (L === 10) pts = 17;
            else if (L === 11) pts = 21;
            else if (L === 12) pts = 25;
            else if (L === 13) pts = 29;
            else if (L === 14) pts = 33;
            else pts = 37;
        }

        // Hidden Bonus Word (+Length)
        let isBonus = false;
        if (activeMatch && activeMatch.bonus_word && activeMatch.bonus_word.toUpperCase() === word) {
            pts += word.length;
            isBonus = true;
        }

        // Format Bonus (+1 point for Either/Or or Bonus Letter tile)
        // User requested: No bonuses for Checkerboard
        if (bonusCell && !fmtLower.includes('checkerboard')) {
            const wordPath = is3D ? findWordPathOnCube(word, board) : findWordPathOnBoard(word, board);
            if (wordPath) {
                const hitsBonus = wordPath.some(coord => {
                    const cell = is3D ? board[coord.f][coord.r][coord.c] : board[coord.r][coord.c];
                    const isEitherOr = typeof cell === 'string' && cell.includes('/');
                    
                    if (isEitherOr) return true; // Any Either/Or tile usage triggers bonus
                    
                    if (!bonusCell) return false;

                    let targetR, targetC;
                    if (Array.isArray(bonusCell)) {
                        if (is3D && bonusCell.length === 3) return coord.f === bonusCell[0] && coord.r === bonusCell[1] && coord.c === bonusCell[2];
                        targetR = bonusCell[0];
                        targetC = bonusCell[1];
                    } else if (typeof bonusCell === 'object') {
                        if (is3D && bonusCell.f !== undefined) return coord.f === bonusCell.f && coord.r === bonusCell.r && coord.c === bonusCell.c;
                        targetR = bonusCell.r;
                        targetC = bonusCell.c;
                    }
                    return coord.r === Number(targetR) && coord.c === Number(targetC);
                });
                if (hitsBonus) {
                    pts += 1;
                    console.log('[Private Match] Awarded +1 Bonus for Special Tile');
                }
            }
        }

        if (isBonus) {
            if (usesEitherOrTile) {
                showValidationFeedback(`${word.toUpperCase()} VALID (${pts} PTS)`, true, true, resolvedPath);
            } else {
                showValidationFeedback(`BONUS WORD FOUND! (${pts} PTS)`, true, true, resolvedPath);
            }
        } else {
            showValidationFeedback(`${word.toUpperCase()} VALID (${pts} PTS)`, true, false, resolvedPath);
        }
    } else {
        // Invalid Word Check for Penalty
        if (fmtLower.includes('penalty')) {
            const wordPath = is3D ? findWordPathOnCube(word, board) : findWordPathOnBoard(word, board);
            if (wordPath) {
                pts = -3;
                isPenalty = true;
                showValidationFeedback(`${word.toUpperCase()} INVALID (-3 PTS)`, false, false, wordPath);
            } else {
                showValidationFeedback(`${word.toUpperCase()} INVALID`, false, false, resolvedPath);
                recordGuessResult(false, resolvedPath && resolvedPath.length > 0);
                return;
            }
        } else {
            showValidationFeedback(`${word.toUpperCase()} INVALID`, false, false, resolvedPath);
            recordGuessResult(false, resolvedPath && resolvedPath.length > 0);
            return;
        }
    }

    privateMatchWords.push({
        word: word,
        points: pts,
        timestamp: Date.now() / 1000,
        is_penalty: isPenalty
    });
    privateMatchScore += pts;
    if (privateMatchScore < 0) privateMatchScore = 0;

    const scoreEl = document.querySelector('.player-card .score');
    if (scoreEl) scoreEl.textContent = `Score: ${privateMatchScore}`;

    const list = document.getElementById('submitted-words-list');
    if (list) {
        // Remove placeholder if it exists
        const placeholder = list.querySelector('.placeholder');
        if (placeholder) placeholder.remove();

        const item = document.createElement('div');
        item.className = 'word-item player-word' + (isBonus ? ' bonus-word' : '') + (isPenalty ? ' penalty-word' : '');
        item.style.display = 'flex';
        item.style.justifyContent = 'space-between';
        item.style.animation = 'slideIn 0.3s ease';
        item.style.cursor = 'pointer';
        item.dataset.word = word;
        item.onclick = (e) => {
            if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
            if (typeof window.toggleWordSelection === 'function') {
                window.toggleWordSelection(word, item);
            }
        };
        item.innerHTML = `<span>${word}</span> <span style="opacity:0.8">${pts}</span>`;
        list.prepend(item);
    }

    // Flash Highlight
    reapplyBoardHighlights();

    if (isDictionaryValid) {
        recordGuessResult(true, true);
    } else {
        recordGuessResult(false, resolvedPath && resolvedPath.length > 0);
    }
}

async function finishPrivateMatchTurn(targetPage = 'lobby') {
    console.log('[play.js] finishPrivateMatchTurn() called');
    const activeMatch = JSON.parse(localStorage.getItem('private_match_active'));
    if (!activeMatch) {
        console.warn('[play.js] finishPrivateMatchTurn: No activeMatch found');
        exitPrivateMatchPlay(targetPage);
        return;
    }

    try {
        console.log('[play.js] Submitting turn for match:', activeMatch.mid, 'Round:', activeMatch.round);
        const resp = await fetch('/api/private-match/submit', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                match_id: activeMatch.mid,
                round_number: activeMatch.round,
                words: privateMatchWords,
                score: privateMatchScore
            })
        });

        if (!resp.ok) {
            throw new Error('Server returned ' + resp.status);
        }

        const data = await resp.json();
        // Assuming success if we got here

        alert("Turn Submitted!");
    } catch (e) {
        console.error(e);
        alert("Error submitting turn: " + e.message);
        // Do not exit if error, so user can try again?
        // Or exit anyway to avoid stuck state?
        // Let's exit for now to avoid state corruption, but user might lose turn data if not saved.
        // Actually, if it failed, we should probably keep them on screen?
        // But the user requested "Instant Lobby Loading", so let's retry navigating.
    }

    exitPrivateMatchPlay(targetPage);
}

function exitPrivateMatchPlay(targetPage = 'lobby') {
    isPrivateMatchPlay = false;
    window.isPrivateMatchPlay = false;
    localStorage.removeItem('private_match_active');
    clearGameUIAndCache();

    // Clean up timers
    if (window.privateMatchInterval) clearInterval(window.privateMatchInterval);

    if (window.navigateToPage) {
        window.navigateToPage(targetPage);
        // Force refresh of match lists immediately
        if (window.loadPrivateMatches) setTimeout(window.loadPrivateMatches, 100);
    }
}

// User Request: Render a smaller, static board for history review
function renderPreviousBoard(board, container) {
    if (!board || board.length === 0 || !container) return;

    container.innerHTML = '';
    
    // Check if 3D (3 layers of arrays) or 2D (2 layers)
    const is3D = board.length === 6 && Array.isArray(board[0]) && Array.isArray(board[0][0]);

    if (is3D) {
        // Render 3D Cube Faces (2x3 grid)
        container.style.display = 'grid';
        container.style.gridTemplateColumns = 'repeat(3, 1fr)';
        container.style.gap = '15px';
        container.style.padding = '15px';
        container.style.background = 'rgba(0,0,0,0.3)';
        container.style.borderRadius = '16px';
        container.style.marginBottom = '20px';

        board.forEach((face, idx) => {
            const faceCont = document.createElement('div');
            faceCont.style.display = 'grid';
            faceCont.style.gap = '2px';
            faceCont.style.padding = '5px';
            faceCont.style.background = 'rgba(0,0,0,0.2)';
            faceCont.style.borderRadius = '8px';
            
            const rows = face.length;
            const cols = face[0].length;
            const fCellSize = rows > 4 ? '18px' : '22px';
            
            faceCont.style.gridTemplateColumns = `repeat(${cols}, ${fCellSize})`;
            faceCont.style.gridTemplateRows = `repeat(${rows}, ${fCellSize})`;
            faceCont.style.justifyContent = 'center';

            for (let r = 0; r < rows; r++) {
                for (let c = 0; c < cols; c++) {
                    const cell = document.createElement('div');
                    cell.style.width = fCellSize;
                    cell.style.height = fCellSize;
                    cell.style.fontSize = '0.7rem';
                    cell.style.display = 'flex';
                    cell.style.justifyContent = 'center';
                    cell.style.alignItems = 'center';
                    cell.style.fontWeight = '800';
                    cell.style.background = 'var(--input-bg)';
                    cell.style.borderRadius = '3px';
                    cell.style.color = 'var(--text-primary)';
                    cell.textContent = face[r][c];
                    faceCont.appendChild(cell);
                }
            }
            container.appendChild(faceCont);
        });
    } else {
        // Render 2D Grid
        container.style.display = 'grid';
        container.style.gap = '4px';
        container.style.padding = '10px';
        container.style.background = 'rgba(0,0,0,0.2)';
        container.style.borderRadius = '12px';
        container.style.marginBottom = '20px';

        const rows = board.length;
        const cols = board[0].length;

        // Use smaller cell size for previous board
        const cellSize = rows > 4 ? '35px' : '45px';
        container.style.gridTemplateColumns = `repeat(${cols}, ${cellSize})`;
        container.style.gridTemplateRows = `repeat(${rows}, ${cellSize})`;
        container.style.justifyContent = 'center';

        for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
                const cell = document.createElement('div');
                cell.className = 'board-cell';
                cell.style.width = cellSize;
                cell.style.height = cellSize;
                cell.style.fontSize = rows > 4 ? '0.9rem' : '1.1rem';
                cell.style.display = 'flex';
                cell.style.justifyContent = 'center';
                cell.style.alignItems = 'center';
                cell.style.fontWeight = '700';
                cell.style.background = 'var(--input-bg)';
                cell.style.border = '1px solid var(--input-border)';
                cell.style.borderRadius = '6px';
                cell.style.color = 'var(--text-primary)';
                cell.textContent = board[r][c];
                container.appendChild(cell);
            }
        }
    }
}

// --- 3D Morpheme Cube Rotation ---
window.cubeRotationX = -25;
window.cubeRotationY = 45; // Must match CSS default: rotateX(-25deg) rotateY(45deg)
function updateCubeFaceCulling(rotX, rotY) {
    const cube = document.getElementById('game-cube');
    if (!cube) return;

    const radX = (rotX || 0) * Math.PI / 180;
    const radY = (rotY || 0) * Math.PI / 180;

    const cosX = Math.cos(radX), sinX = Math.sin(radX);
    const cosY = Math.cos(radY), sinY = Math.sin(radY);

    const faceNormals = [
        [0, 0, 1],   // front (f=0)
        [0, 0, -1],  // back (f=1)
        [-1, 0, 0],  // left (f=2)
        [1, 0, 0],   // right (f=3)
        [0, -1, 0],  // top (f=4)
        [0, 1, 0]    // bottom (f=5)
    ];

    const faceClasses = ['.face-front', '.face-back', '.face-left', '.face-right', '.face-top', '.face-bottom'];

    faceNormals.forEach((n, i) => {
        const x0 = n[0], y0 = n[1], z0 = n[2];

        // 1. Rotate Y by radY:
        const x1 = x0 * cosY + z0 * sinY;
        const y1 = y0;
        const z1 = -x0 * sinY + z0 * cosY;

        // 2. Rotate X by radX:
        const z2 = y1 * sinX + z1 * cosX;

        const el = cube.querySelector(faceClasses[i]);
        if (el) {
            // If z2 <= 0.05, the normal is facing away from camera -> completely cull it
            if (z2 <= 0.05) {
                el.style.display = 'none';
                el.style.visibility = 'hidden';
            } else {
                el.style.display = 'grid';
                el.style.visibility = 'visible';
            }
        }
    });
}

function setupCubeRotation() {
    // We bind a global keydown for arrows to rotate the current active cube
    // This listener is idempotent; only one global listener is needed.
    if (window.cubeListenerAdded) {
        updateCubeFaceCulling(window.cubeRotationX, window.cubeRotationY);
        return;
    }
    window.cubeListenerAdded = true;

    // Initial culling call
    updateCubeFaceCulling(window.cubeRotationX, window.cubeRotationY);

    document.addEventListener('keydown', (e) => {
        const cube = document.getElementById('game-cube');
        if (!cube) return;

        const step = 90;
        let changed = false;

        // Initialize if first time
        if (window.cubeRotationX === undefined) window.cubeRotationX = -25;
        if (window.cubeRotationY === undefined) window.cubeRotationY = 45;

        if (e.key === 'ArrowUp') { 
            // Up Arrow -> Tilted Top View
            window.cubeRotationX = -30;
            changed = true;
        }
        else if (e.key === 'ArrowDown') { 
            // Down Arrow -> Tilted Bottom View
            window.cubeRotationX = 30;
            changed = true;
        }
        else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { 
            // Left/Right -> Rotate sides while maintaining tilt
            const dir = (e.key === 'ArrowLeft') ? -1 : 1;
            window.cubeRotationY += (dir * step);
            changed = true; 
        }

        if (changed) {
            e.preventDefault();
            cube.style.transform = `rotateX(${window.cubeRotationX}deg) rotateY(${window.cubeRotationY}deg)`;
            
            // Allow all faces to remain visible during the 0.6s CSS transition so rotating faces never flash/blink
            cube.querySelectorAll('.cube-face').forEach(face => {
                face.style.display = 'grid';
                face.style.visibility = 'visible';
            });

            if (window._cubeCullTimeout) clearTimeout(window._cubeCullTimeout);
            window._cubeCullTimeout = setTimeout(() => {
                updateCubeFaceCulling(window.cubeRotationX, window.cubeRotationY);
            }, 600);
        }
    });
}

// --- Distributed Board Generation (DBG) Methods ---
function runBoardProbe() {
    const s = window.lastGameState;
    if (!s) return;
    
    // Choose params: Prefer next_spinner_params for proactive search, fallback to current
    const params = s.next_spinner_params || s.spinner_params;
    if (!params) return;
    
    // Safety: Only probe if we are in intermission or a search is explicitly active
    const now = Date.now();
    if (now - lastProbeTime < PROBE_INTERVAL) return;
    lastProbeTime = now;

    console.log('[DBG] Client Probing...');
    const board = generateProbeBoard(params);
    if (!board) return;

    fetch(`/api/room/${s.room_id}/propose-board`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ board: board })
    })
    .then(r => r.json())
    .then(data => {
        if (data.success) {
            console.log(`[DBG] SUCCESS! Server accepted our board (${data.words_found} words, ${Math.round(data.uniqueness*100)}% unique)`);
        }
    })
    .catch(e => {}); // Fail silently
}

function generateProbeBoard(params) {
    const dims = params.dimensions || '4x4';
    const format = params.board_format || params.format || 'Normal';
    const bonusWord = params.bonus_word || '';
    const parts = dims.split('x');
    if (parts.length !== 2) return null;
    const rows = parseInt(parts[0]);
    const cols = parseInt(parts[1]);

    let letters = [];
    if (format === 'Equality Freq') {
         const freq = {
             'A': 700, 'B': 413, 'C': 413, 'D': 413, 'E': 700, 'F': 413, 'G': 413, 'H': 413, 'I': 700, 'J': 25,
             'K': 413, 'L': 413, 'M': 413, 'N': 413, 'O': 700, 'P': 413, 'Q': 25, 'R': 413, 'S': 413, 'T': 413,
             'U': 700, 'V': 413, 'W': 413, 'X': 25, 'Y': 413, 'Z': 25
         };
         let pool = [];
         for (let char in freq) {
             for (let i = 0; i < freq[char]; i++) pool.push(char);
         }
         for (let i = 0; i < rows * cols; i++) {
             letters.push(pool[Math.floor(Math.random() * pool.length)]);
         }
    } else if (rows === 4 && cols === 4 && format !== 'Checkerboard') {
         const dice = [...DICE_CONFIG_4x4];
         for (let i = dice.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [dice[i], dice[j]] = [dice[j], dice[i]];
         }
         letters = dice.map(d => d[Math.floor(Math.random() * 6)]);
    } else {
         const alpha = "EEEEEEEEEEERRRRRRRRRTTTTTTTTTAAAAAAAAAIIIIIIIINNNNNNNNSSSSSSSSOOOOOOOLLLLLLDDDDDDUUUUUCCCGGGMMMYYYPPPBKBVWFZKQXJ";
         for(let i=0; i<rows*cols; i++) letters.push(alpha[Math.floor(Math.random()*alpha.length)]);
    }

    let board = [];
    for(let r=0; r<rows; r++) board.push(letters.slice(r*cols, (r+1)*cols));

    if (format === 'Checkerboard') {
         const vowels = "AEIOU";
         const cons = "BCDFGHJKLMNPQRSTVWXYZ";
         for(let r=0; r<rows; r++) {
             for(let c=0; c<cols; c++) {
                 const isVowelSpace = (r + c) % 2 === 0;
                 board[r][c] = isVowelSpace ? vowels[Math.floor(Math.random()*vowels.length)] : cons[Math.floor(Math.random()*cons.length)];
             }
         }
    }

    if (format && format.toUpperCase().includes('MANIA')) {
         const parts = format.trim().toUpperCase().split(/\s+/);
         if (parts.length >= 2 && parts[0].length === 1 && /[A-Z]/.test(parts[0])) {
             const maniaLetter = parts[0];
             const uncommonLetters = new Set(['Q', 'Z', 'J', 'X', 'K']);
             const targetRatio = uncommonLetters.has(maniaLetter) ? 0.20 : 0.33;
             const targetCount = Math.max(2, Math.round(rows * cols * targetRatio));

             let availablePositions = [];
             for (let r = 0; r < rows; r++) {
                 for (let c = 0; c < cols; c++) {
                     availablePositions.push([r, c]);
                 }
             }
             for (let i = availablePositions.length - 1; i > 0; i--) {
                 const j = Math.floor(Math.random() * (i + 1));
                 [availablePositions[i], availablePositions[j]] = [availablePositions[j], availablePositions[i]];
             }
             for (let i = 0; i < Math.min(targetCount, availablePositions.length); i++) {
                 const [r, c] = availablePositions[i];
                 board[r][c] = maniaLetter;
             }
         }
    }

    if (bonusWord) {
        board = embedBonusWordForProbe(board, bonusWord);
    }

    return board;
}

function embedBonusWordForProbe(board, word) {
    if (!word) return board;
    const rows = board.length;
    const cols = board[0].length;
    const pWord = word.toUpperCase().replace(/QU/g, 'Q').split('');
    if (pWord.length > rows * cols) return board;

    for (let attempt = 0; attempt < 10; attempt++) {
        let r = Math.floor(Math.random() * rows);
        let c = Math.floor(Math.random() * cols);
        let path = [[r, c]];
        let currentBoard = board.map(row => [...row]);
        currentBoard[r][c] = pWord[0];

        let success = true;
        for (let i = 1; i < pWord.length; i++) {
            let neighbors = [];
            for (let dr = -1; dr <= 1; dr++) {
                for (let dc = -1; dc <= 1; dc++) {
                    if (dr === 0 && dc === 0) continue;
                    let nr = r + dr, nc = c + dc;
                    if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && !path.some(p => p[0] === nr && p[1] === nc)) {
                        neighbors.push([nr, nc]);
                    }
                }
            }
            if (neighbors.length === 0) { success = false; break; }
            let next = neighbors[Math.floor(Math.random() * neighbors.length)];
            r = next[0]; c = next[1];
            path.push([r, c]);
            currentBoard[r][c] = pWord[i];
        }
        if (success) return currentBoard;
    }
    return board;
}

/**
 * Global function for opening the finders modal (Shared across play.js logic)
 */
window.showFinderModal = function (word) {
    const modal = document.getElementById('generic-info-modal');
    const title = document.getElementById('generic-modal-title');
    const body = document.getElementById('generic-modal-body');
    const okBtn = document.getElementById('generic-modal-ok-btn');
    const closeBtn = document.getElementById('close-generic-modal');

    if (modal && title && body) {
        const closeModal = (e) => {
            if (e) {
                try { e.preventDefault(); e.stopPropagation(); } catch(err) {}
            }
            modal.classList.remove('forced-show');
            modal.classList.add('hidden');
            modal.style.display = 'none';
            window._hasPriorityModal = false;
        };

        if (okBtn) okBtn.onclick = closeModal;
        if (closeBtn) closeBtn.onclick = closeModal;
        modal.onclick = (e) => {
            if (e.target === modal) closeModal(e);
        };

        const wordUpper = word.toUpperCase();
        
        // Calculate base word points
        let defaultWordVal = 0;
        const len = wordUpper.length;
        if (len === 3 || len === 4) defaultWordVal = 1;
        else if (len === 5) defaultWordVal = 2;
        else if (len === 6) defaultWordVal = 3;
        else if (len === 7) defaultWordVal = 5;
        else if (len === 8) defaultWordVal = 9;
        else if (len === 9) defaultWordVal = 13;
        else if (len === 10) defaultWordVal = 17;
        else if (len === 11) defaultWordVal = 21;
        else if (len === 12) defaultWordVal = 25;
        else if (len === 13) defaultWordVal = 29;
        else if (len === 14) defaultWordVal = 33;
        else if (len >= 15) defaultWordVal = 37;
        
        if (window.lastGameState && window.lastGameState.bonus_word && wordUpper === String(window.lastGameState.bonus_word).toUpperCase()) {
            defaultWordVal += len;
        }

        title.textContent = `Who found "${wordUpper}"?`;

        const s = window.lastGameState || {};
        const isSubanagrams = !!(
            (s && (s.game_type === 'subanagrams' || (s.room_id && s.room_id.includes('subanagrams')))) ||
            (window.currentRoomId && window.currentRoomId.includes('subanagrams')) ||
            (window.location.hash && window.location.hash.includes('subanagrams')) ||
            document.body.classList.contains('is-subanagrams')
        );
        const playersList = Array.isArray(s.players) ? s.players : [];

        // Sort all players to establish round placement
        const sortedAllPlayers = [...playersList].sort((a, b) => (b.score - a.score) || (b.rating - a.rating));
        const playerRankMap = new Map();
        sortedAllPlayers.forEach((p, idx) => {
            playerRankMap.set(p.username, idx + 1);
        });

        const finders = playersList.filter(p =>
            p && p.submitted_words && p.submitted_words.some(sw =>
                (typeof sw === 'object' ? sw.word : sw).toUpperCase() === wordUpper
            )
        ).sort((a, b) => {
            const rankA = playerRankMap.get(a.username) || 999;
            const rankB = playerRankMap.get(b.username) || 999;
            return rankA - rankB;
        });

        const findersCount = finders.length;

        const renderModalContent = (data) => {
            const outsideCount = (data && typeof data.count === 'number') ? data.count : (typeof data === 'number' ? data : 0);
            const totalCombined = isSubanagrams ? outsideCount : calculateCombinedFindCount(data, finders);
            
            const timeStr = (count) => count === 1 ? 'time' : 'times';
            const countMsg = isSubanagrams ?
                `<div><strong>${wordUpper}</strong> has been found <strong>${outsideCount}</strong> ${timeStr(outsideCount)} outside of the multiplayer subanagrams room since Morpheme began in 2026.</div>` :
                `<div><strong>${wordUpper}</strong> has been found <strong>${totalCombined}</strong> ${timeStr(totalCombined)} since Morpheme began in 2026.</div>`;

            let html = `
                <div style="padding: 14px 16px; font-size: 0.95rem; color: var(--text-secondary); border-bottom: 1px solid rgba(255,255,255,0.15); margin-bottom: 15px; text-align: center; width: 100%; box-sizing: border-box;">
                    ${countMsg}
                    <div style="margin-top: 8px;">
                        <a href="javascript:void(0)" id="modal-view-past-finders-link" style="color: #a78bfa; font-weight: 700; text-decoration: underline; font-size: 0.88rem; cursor: pointer;">View past 10 finders</a>
                    </div>
                </div>
            `;
            
            if (findersCount === 0) {
                html += '<p class="placeholder" style="padding: 20px; text-align: center;">No one found this word on this round.</p>';
            } else {
                html += finders.map(p => {
                    const rating = p.rating || 0;
                    const score = p.score || 0;
                    const rank = playerRankMap.get(p.username) || 999;
                    const rColor = window.getRatingColor ? window.getRatingColor(rating) : '#fff';
                    const shineClass = window.getRatingShineClass ? window.getRatingShineClass(rating) : '';
                    
                    const swObj = p.submitted_words ? p.submitted_words.find(sw =>
                        (typeof sw === 'object' ? sw.word : sw).toUpperCase() === wordUpper
                    ) : null;
                    const wordPts = (swObj && typeof swObj === 'object' && typeof swObj.points === 'number') ? swObj.points : defaultWordVal;
                    
                    // Placement Badge Styling
                    let badgeBg = 'rgba(255,255,255,0.05)';
                    let badgeColor = 'var(--text-secondary)';
                    let rankText = `#${rank}`;
                    if (rank === 1) {
                        badgeBg = 'rgba(255, 215, 0, 0.15)';
                        badgeColor = '#FFD700';
                        rankText = '1st';
                    } else if (rank === 2) {
                        badgeBg = 'rgba(192, 192, 192, 0.15)';
                        badgeColor = '#E0E0E0';
                        rankText = '2nd';
                    } else if (rank === 3) {
                        badgeBg = 'rgba(205, 127, 50, 0.15)';
                        badgeColor = '#CD7F32';
                        rankText = '3rd';
                    } else {
                        const j = rank % 10, k = rank % 100;
                        let suffix = "th";
                        if (j === 1 && k !== 11) suffix = "st";
                        else if (j === 2 && k !== 12) suffix = "nd";
                        else if (j === 3 && k !== 13) suffix = "rd";
                        rankText = rank + suffix;
                    }
                    
                    return `
                        <div style="display: flex; justify-content: space-between; align-items: center; padding: 12px; border-bottom: 1px solid rgba(255,255,255,0.05); background: rgba(255,255,255,0.02); margin-bottom: 4px; border-radius: 6px;">
                            <div style="display: flex; align-items: center; gap: 12px;">
                                <div style="display: flex; align-items: center; justify-content: center; width: 36px; height: 22px; background: ${badgeBg}; color: ${badgeColor}; border-radius: 4px; font-size: 0.75rem; font-weight: 800;">
                                    ${rankText}
                                </div>
                                <div class="rating-square${shineClass ? ` ${shineClass}` : ''}" onclick="if (window.showMiniProfile) window.showMiniProfile('${p.username}'); event.stopPropagation();" style="width: 14px; height: 14px; background: ${rColor}; border-radius: 3px; box-shadow: 0 0 10px ${rColor}22; cursor: pointer;" title="View Mini-Profile"></div>
                                <span style="font-weight: 700; font-size: 0.95rem; cursor: pointer;" onclick="if (window.showMiniProfile) window.showMiniProfile('${p.username}'); event.stopPropagation();" title="View Mini-Profile">${p.username}</span>
                            </div>
                            <div style="display: flex; align-items: center; gap: 10px;">
                                <span style="font-size: 0.85rem; font-weight: 700; color: var(--accent-color, #a855f7);">${wordPts} pts</span>
                                <span style="opacity: 0.4; font-size: 0.8rem; font-weight: 600;">⭐ ${rating}</span>
                            </div>
                        </div>
                    `;
                }).join('');
            }
            
            body.innerHTML = html;

            const pastFindersLink = body.querySelector('#modal-view-past-finders-link');
            if (pastFindersLink) {
                pastFindersLink.onclick = (e) => {
                    if (e) {
                        e.preventDefault();
                        e.stopPropagation();
                    }
                    closeModal();
                    if (typeof window.navigateToFindCount === 'function') {
                        window.navigateToFindCount(wordUpper, 'page-play');
                    }
                };
            }
        };

        modal.classList.remove('hidden');
        modal.classList.add('forced-show');
        modal.style.display = 'flex';
        window._hasPriorityModal = true;

        const now = Date.now();
        const cached = window._wordTallyCache && window._wordTallyCache[wordUpper];
        if (cached && (now - (cached.time || 0) < 5000)) {
            renderModalContent(cached.data || cached);
        } else {
            body.innerHTML = '<p class="placeholder" style="padding: 20px; text-align: center;">Loading tally...</p>';
            fetch(`/api/word_tally/${encodeURIComponent(wordUpper)}?t=${now}`)
                .then(res => res.json())
                .then(data => {
                    if (!window._wordTallyCache) window._wordTallyCache = {};
                    window._wordTallyCache[wordUpper] = { time: Date.now(), data: data, count: (data && typeof data.count === 'number') ? data.count : 0 };
                    renderModalContent(data);
                })
                .catch(err => {
                    console.error('[showFinderModal] Error fetching tally:', err);
                    body.innerHTML = '<p class="placeholder" style="padding: 20px; text-align: center;">Error loading tally.</p>';
                });
        }
    }
};

/* ==========================================================================
   Tactile Yellow Lined Notepad Modal for Round-End Word View
   ========================================================================== */

window.showNotepadPopup = function(username) {
    console.log('[Notepad] Requesting notepad for:', username);

    if (typeof window.hideWordDefinitionPopup === 'function') {
        window.hideWordDefinitionPopup();
    }

    const state = window.lastGameState;
    if (!state || !state.players) return;

    const player = state.players.find(p => p.username === username);
    if (!player) return;

    // Get all valid submitted words and sort by length descending (largest words first)
    const rawWords = (player.submitted_words && player.submitted_words.length > 0)
        ? player.submitted_words
        : (player.previous_submitted_words || []);
    const words = [...rawWords].sort((a, b) => {
        const wordA = (typeof a === 'object' ? a.word : a) || '';
        const wordB = (typeof b === 'object' ? b.word : b) || '';
        return (wordB.length - wordA.length) || wordA.localeCompare(wordB);
    });

    const scores = (state.state === 'intermission' ? state.previous_all_word_scores : state.all_word_scores) || state.previous_all_word_scores || state.all_word_scores;

    // Create notepad modal overlay if it doesn't already exist
    let modal = document.getElementById('notepad-modal');
    if (!modal) {
        modal = document.createElement('div');
        modal.id = 'notepad-modal';
        modal.className = 'notepad-overlay hidden';
        document.body.appendChild(modal);
    }

    // Render beautiful lined legal pad structure
    modal.innerHTML = `
        <div class="notepad-card">
            <div class="notepad-binder-rings">
                <div class="binder-ring"></div>
                <div class="binder-ring"></div>
                <div class="binder-ring"></div>
                <div class="binder-ring"></div>
                <div class="binder-ring"></div>
            </div>
            <div class="notepad-header">
                <span class="notepad-title">${username}'s Notepad</span>
                <button class="notepad-close" title="Close Notepad">&times;</button>
            </div>
            <div class="notepad-body">
                <div class="notepad-margin-line"></div>
                <div class="notepad-words-container" id="notepad-words-scroller">
                    ${words.length === 0 ? `
                        <div class="notepad-word-line" style="font-style: italic; color: #93a1a1; font-size: 0.95rem; font-weight: normal;">
                            <span>No words found</span>
                        </div>
                    ` : words.map((w, idx) => {
                        const wordText = (typeof w === 'object' ? w.word : w) || '';
                        const wordUpper = wordText.toUpperCase().trim();
                        let pts = (typeof w === 'object' ? w.points : 0) || 0;
                        if (!pts && scores) {
                            const sc = scores[wordText] || scores[wordUpper];
                            if (sc !== undefined) {
                                pts = (typeof sc === 'object' && sc !== null) ? (sc.total || 0) : Number(sc) || 0;
                            }
                        }

                        return `
                            <div class="notepad-word-line clickable-word-link" data-word="${wordUpper}" style="cursor: pointer;" title="Click to view definition">
                                <span class="notepad-word"><span class="notepad-word-num">${idx + 1}.</span>${wordText}</span>
                                <div class="notepad-word-right">
                                    <span class="notepad-word-points">${pts} pts</span>
                                </div>
                            </div>
                        `;
                    }).join('')}
                </div>
            </div>
            <div class="notepad-controls">
                <button class="notepad-scroll-btn" id="notepad-scroll-up" title="Scroll Up">&#9650;</button>
                <button class="notepad-scroll-btn" id="notepad-scroll-down" title="Scroll Down">&#9660;</button>
            </div>
        </div>
    `;

    // Click outside or close button to close modal
    const closeBtn = modal.querySelector('.notepad-close');
    closeBtn.addEventListener('click', window.closeNotepadPopup);
    
    modal.addEventListener('click', (e) => {
        if (e.target === modal) {
            window.closeNotepadPopup();
        }
    });

    // Click on any word line in notepad to view its definition popup
    modal.querySelectorAll('.notepad-word-line').forEach(line => {
        line.addEventListener('click', (e) => {
            if (e && typeof e.stopPropagation === 'function') {
                e.stopPropagation();
            }
            const w = line.dataset.word;
            if (w) {
                // Highlight word in notepad
                modal.querySelectorAll('.notepad-word-line').forEach(el => {
                    el.classList.toggle('selected', el === line);
                });

                // Trace word path on background board if available
                if (typeof window.toggleWordSelection === 'function') {
                    window.highlightedFoundWord = null; // Guarantee selection
                    window.toggleWordSelection(w, line);
                }

                // Show definition popup for the clicked found word
                if (typeof window.showWordDefinitionPopup === 'function') {
                    window.showWordDefinitionPopup(w, e);
                } else if (typeof window.lookupWord === 'function') {
                    window.lookupWord(w, e);
                }
            }
        });
    });

    // Touch/click scrolling mechanics
    const scroller = modal.querySelector('#notepad-words-scroller');
    const scrollUp = modal.querySelector('#notepad-scroll-up');
    const scrollDown = modal.querySelector('#notepad-scroll-down');

    const updateScrollButtonsState = () => {
        if (!scroller) return;
        const isAtTop = scroller.scrollTop <= 1;
        const isAtBottom = (scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight) <= 1.5;

        if (isAtTop) {
            scrollUp.classList.add('disabled');
        } else {
            scrollUp.classList.remove('disabled');
        }

        if (isAtBottom) {
            scrollDown.classList.add('disabled');
        } else {
            scrollDown.classList.remove('disabled');
        }
    };

    if (words.length <= 15) {
        scrollUp.classList.add('disabled');
        scrollDown.classList.add('disabled');
    } else {
        scrollUp.addEventListener('click', () => {
            scroller.scrollBy({ top: -84, behavior: 'smooth' }); // Scroll by exactly 3 lines (28px * 3)
        });

        scrollDown.addEventListener('click', () => {
            scroller.scrollBy({ top: 84, behavior: 'smooth' });
        });

        scroller.addEventListener('scroll', updateScrollButtonsState);
        // Delay slightly for render layouts
        setTimeout(updateScrollButtonsState, 80);
    }

    // Reveal Notepad with smooth transition
    modal.classList.remove('hidden');
};

window.closeNotepadPopup = function() {
    const modal = document.getElementById('notepad-modal');
    if (modal) {
        modal.classList.add('hidden');
    }
    if (typeof window.hideWordDefinitionPopup === 'function') {
        window.hideWordDefinitionPopup();
    }
};

function updateStandUpButtonVisibility(state, currentUsername, amIPlayer) {
    const standUpBtn = document.getElementById('stand-up-btn');
    if (!standUpBtn || !state) return;
    const baseGt = String(state.game_type || '').replace('solo_', '').toLowerCase();
    const isStandUpMode = (baseGt === 'fcfs' || baseGt === 'split' || baseGt === 'split_points' || baseGt === '3d') && !state.is_solo && !(state.time_limit >= 7200);
    const cuLower = currentUsername ? String(currentUsername).toLowerCase().trim() : '';
    const otherHumans = (state.players && Array.isArray(state.players))
        ? state.players.filter(p => !p.is_ai && p.username && (!cuLower || p.username.toLowerCase().trim() !== cuLower))
        : [];
    if (amIPlayer && isStandUpMode && otherHumans.length > 0) {
        standUpBtn.classList.remove('hidden');
    } else {
        standUpBtn.classList.add('hidden');
    }
}

document.addEventListener('DOMContentLoaded', () => {
    const standUpBtn = document.getElementById('stand-up-btn');
    if (standUpBtn) {
        standUpBtn.addEventListener('click', async () => {
            const roomId = (typeof getCurrentRoomId === 'function' ? getCurrentRoomId() : window.currentRoomId) || (window.lastGameState && window.lastGameState.room_id);
            if (!roomId || standUpBtn.disabled) return;
            standUpBtn.disabled = true;
            try {
                const resp = await fetch(`/api/room/${roomId}/stand-up`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });
                const data = await resp.json();
                if (data && data.success) {
                    window.isSpectatorMode = true;
                    if (typeof clearWordInputAndSelection === 'function') {
                        clearWordInputAndSelection();
                    }
                    standUpBtn.classList.add('hidden');
                    if (data.state && typeof updateGameState === 'function') {
                        updateGameState(data.state);
                    }
                } else {
                    alert((data && data.error) || 'Unable to stand up right now.');
                }
            } catch (err) {
                console.error('[play.js] Stand Up error:', err);
                alert('Network error while switching to Spectator mode.');
            } finally {
                standUpBtn.disabled = false;
            }
        });
    }
});

