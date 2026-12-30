// settings.js - Handle user preferences

// Debounce helper
function debounce(func, wait) {
    let timeout;
    return function (...args) {
        clearTimeout(timeout);
        timeout = setTimeout(() => func.apply(this, args), wait);
    };
}

(function () {
    console.log('[settings.js] Loading settings module...');

    // Canonical default settings definition
    function getDefaultSettings() {
        return {
            lobby_music: true,
            triple_music: true,
            chat_font_size: 13,
            def_font_size: 15,
            board_size: 54,
            corner_cutoff: 31,
            board_sizes: { '4x4': 82, '4x6': 82, '5x7': 65, '6x8': 54 },
            cube_size: 220,
            subanagrams_tile_size: 64,
            highlight_typing: true,
            highlight_typing_color: '#ffcc00',
            highlight_mouse: true,
            highlight_mouse_color: '#00ffff',
            next_round_bell_enabled: true,
            next_round_bell_type: 'bell1',
            vibration_alert: true,
            letter_colors: {},
            word_flash: true,
            board_sounds: true,
            app_theme: 'default',
            allow_pm: true,
            allow_invites: true,
            game_room_chat: true,
            lobby_guide_dismissed: (localStorage.getItem('morpheme_lobby_guide_dismissed') === 'true')
        };
    }
    window.getDefaultSettings = getDefaultSettings;

    function getHighlightTextColor(color) {
        if (!color) return '#000000';
        const c = color.toLowerCase().trim();
        if (c === '#000000' || c === '#000' || c === 'black' || c === '#4a4a4a') {
            return '#ffffff';
        }
        return '#000000';
    }
    window.getHighlightTextColor = getHighlightTextColor;

    // Get strictly namespaced localStorage key per user to guarantee zero cross-user data bleeding
    function getSettingsStorageKey() {
        const username = (window.currentUser || (typeof currentUser !== 'undefined' && currentUser) || localStorage.getItem('morpheme_username') || '').trim();
        if (username) {
            return `morpheme_settings_${username.toLowerCase()}`;
        }
        return 'morpheme_settings_guest';
    }
    window.getSettingsStorageKey = getSettingsStorageKey;

    function saveSettingsToStorage() {
        try {
            if (window.userSettings) {
                localStorage.setItem(getSettingsStorageKey(), JSON.stringify(window.userSettings));
            }
        } catch (e) {}
    }
    window.saveSettingsToStorage = saveSettingsToStorage;

    function loadCachedSettings() {
        try {
            // Remove legacy shared unpartitioned key that previously leaked across different users
            localStorage.removeItem('morpheme_settings');

            const key = getSettingsStorageKey();
            const saved = localStorage.getItem(key);
            let parsed = null;
            if (saved) {
                try { parsed = JSON.parse(saved); } catch(e) {}
            }
            if (!parsed && window.initialSettings && typeof window.initialSettings === 'object' && Object.keys(window.initialSettings).length > 0) {
                parsed = Object.assign({}, window.initialSettings);
            }
            const cachedTheme = (window.initialTheme && window.initialTheme !== 'default') 
                ? window.initialTheme 
                : localStorage.getItem('morpheme_app_theme');
            if (parsed) {
                if (localStorage.getItem('morpheme_lobby_guide_dismissed') === 'true') {
                    parsed.lobby_guide_dismissed = 'true';
                }
                if (cachedTheme && cachedTheme !== 'default' && (!parsed.app_theme || parsed.app_theme === 'default')) {
                    parsed.app_theme = cachedTheme;
                }
                return Object.assign(getDefaultSettings(), parsed);
            } else {
                const defaults = getDefaultSettings();
                if (cachedTheme && cachedTheme !== 'default') {
                    defaults.app_theme = cachedTheme;
                }
                return defaults;
            }
        } catch (e) {}
        return getDefaultSettings();
    }

    // Apply theme synchronously to both body and documentElement without layout flicker
    function applyTheme(theme) {
        const t = theme || 'default';
        const hasBodyTheme = (t === 'default')
            ? !document.body.className.match(/\btheme-\S+/)
            : document.body.classList.contains(`theme-${t}`);
        const hasDocTheme = (t === 'default')
            ? (!document.documentElement || !document.documentElement.className.match(/\btheme-\S+/))
            : (document.documentElement && document.documentElement.classList.contains(`theme-${t}`));

        if (!hasBodyTheme || !hasDocTheme) {
            document.body.className = document.body.className.replace(/\btheme-\S+/g, '').trim();
            if (document.documentElement) {
                document.documentElement.className = document.documentElement.className.replace(/\btheme-\S+/g, '').trim();
            }
            if (t && t !== 'default') {
                document.body.classList.add(`theme-${t}`);
                if (document.documentElement) {
                    document.documentElement.classList.add(`theme-${t}`);
                }
            }
        }
        try {
            if (t && t !== 'default') {
                localStorage.setItem('morpheme_app_theme', t);
            }
        } catch (e) {}

        const btns = (typeof themeBtns !== 'undefined' && themeBtns) ? themeBtns : document.querySelectorAll('.theme-btn');
        if (btns && btns.forEach) {
            btns.forEach(b => {
                if (b.getAttribute('data-theme') === t) b.classList.add('active');
                else b.classList.remove('active');
            });
        }
        syncThemeColorMeta(t);
    }
    window.applyTheme = applyTheme;

    function syncThemeColorMeta(themeName) {
        try {
            const meta = document.querySelector('meta[name="theme-color"]');
            if (!meta) return;
            const t = themeName || (window.userSettings && window.userSettings.app_theme) || localStorage.getItem('morpheme_app_theme') || 'default';
            const themeColors = {
                'black': '#000000',
                'white': '#ffffff',
                'light-light-gray': '#ececec',
                'light-gray': '#d8d8d8',
                'gray': '#484848',
                'dark-gray': '#242424',
                'light-light-red': '#ffe5e5',
                'light-red': '#ffcccc',
                'red': '#801010',
                'dark-red': '#440000',
                'light-light-orange': '#fff0db',
                'light-orange': '#ffe0b3',
                'orange': '#8c3e00',
                'dark-orange': '#4a2000',
                'light-light-yellow': '#ffffe5',
                'light-yellow': '#ffffcc',
                'yellow': '#705f00',
                'dark-yellow': '#3d3400',
                'light-light-green': '#e6ffe6',
                'light-green': '#ccffcc',
                'green': '#0f590f',
                'dark-green': '#002900',
                'light-light-blue': '#e5f6ff',
                'light-blue': '#cceeff',
                'blue': '#0a3a78',
                'dark-blue': '#001445',
                'light-light-purple': '#f9f2fa',
                'light-purple': '#f3e5f5',
                'purple': '#591759',
                'dark-purple': '#2e082e',
                'light-light-pink': '#fef0f5',
                'light-pink': '#fce4ec',
                'pink': '#851b47',
                'dark-pink': '#4a0a26',
                'light-light-brown': '#f7efe5',
                'light-brown': '#efe0cc',
                'brown': '#52362b',
                'dark-brown': '#2b1812',
                'default': '#1a1a2e'
            };
            const col = themeColors[t] || '#1a1a2e';
            meta.setAttribute('content', col);
        } catch (e) {}
    }
    window.syncThemeColorMeta = syncThemeColorMeta;
    syncThemeColorMeta();

    // Immediately put into effect all settings and the correct layout color
    function applyAllSettingsImmediate(settingsOverride) {
        try {
            const settings = settingsOverride || window.userSettings || loadCachedSettings();
            if (!settings) return;

            // 1. Immediately apply selected Theme / Layout Color
            const theme = settings.app_theme || localStorage.getItem('morpheme_app_theme') || 'default';
            applyTheme(theme);

            // 2. Put into effect all settings (sizes, sounds, highlights, alerts, fonts, bells, toggles, synesthesia colors)
            applySettings(settings);
        } catch (err) {
            console.error('[settings.js] Exception in applyAllSettingsImmediate:', err);
        }
    }
    window.applyAllSettingsImmediate = applyAllSettingsImmediate;
    window.loadCachedSettings = loadCachedSettings;

    // Global Settings State - Isolated per user & applied immediately
    window.userSettings = loadCachedSettings();
    applyAllSettingsImmediate(window.userSettings);

    // 1. Load Settings on Startup / User Login
    async function loadSettings() {
        try {
            // Apply cached settings immediately first so there is zero delay or flash
            applyAllSettingsImmediate();

            const response = await fetch('/api/settings');
            const data = await response.json();

            if (data && data.settings) {
                console.log('[settings.js] Settings loaded from server:', data.settings);
                applySettings(data.settings);
            } else {
                console.log('[settings.js] No server settings, providing clean user defaults');
                applySettings({});
            }
        } catch (error) {
            console.error('[settings.js] Failed to load settings:', error);
            applySettings(loadCachedSettings());
        }
    }

    // 2. Apply Settings to UI and State
    function applySettings(settings) {
        // Lobby Guide Dismissal State
        if (settings && settings.lobby_guide_dismissed !== undefined) {
            try {
                const isDismissed = settings.lobby_guide_dismissed === 'true' || settings.lobby_guide_dismissed === true;
                localStorage.setItem('morpheme_lobby_guide_dismissed', isDismissed ? 'true' : 'false');
                if (window.userSettings) window.userSettings.lobby_guide_dismissed = isDismissed ? 'true' : 'false';
                const guideToggle = document.getElementById('setting-lobby-guide-toggle');
                if (guideToggle) guideToggle.checked = !isDismissed;
                if (typeof window.initLobbyGuideState === 'function') {
                    window.initLobbyGuideState();
                }
            } catch (e) {}
        }

        // Dimension Specific Board Sizes
        if (settings.board_sizes) {
            let sizes = settings.board_sizes;
            if (typeof sizes === 'string') {
                try { sizes = JSON.parse(sizes); } catch (e) { sizes = { '4x4': 82, '4x6': 82, '5x7': 65, '6x8': 54 }; }
            }
            if (!window.userSettings) window.userSettings = {};
            window.userSettings.board_sizes = sizes;

            Object.keys(sizes).forEach(dim => {
                const slider = document.querySelector(`.dim-size-slider[data-dim="${dim}"]`);
                const valEl = document.getElementById(`val-dim-${dim}`);
                if (slider) slider.value = sizes[dim];
                if (valEl) valEl.textContent = `${sizes[dim]}px`;
            });

            // Initial preview board size set to the 4x4 grid size
            const previewBoard = document.getElementById('preview-board');
            if (previewBoard) {
                previewBoard.style.setProperty('--cell-size', `${sizes['4x4'] || 82}px`);
            }
        }

        // Cube Size (3D)
        if (settings.cube_size) {
            const size = parseInt(settings.cube_size);
            if (!isNaN(size)) {
                document.documentElement.style.setProperty('--cube-face-size', `${size}px`);
                document.documentElement.style.setProperty('--cube-half-size', `${size / 2}px`);
                document.documentElement.style.setProperty('--cube-container-size', `${size * 1.45}px`);
                const mobileFace = Math.round(size * 0.75);
                document.documentElement.style.setProperty('--cube-mobile-face-size', `${mobileFace}px`);
                document.documentElement.style.setProperty('--cube-mobile-half-size', `${mobileFace / 2}px`);
                document.documentElement.style.setProperty('--cube-mobile-container-size', `${Math.round(mobileFace * 1.43)}px`);
                
                const slider = document.getElementById('setting-cube-size');
                if (slider) slider.value = size;
                const label = document.getElementById('setting-cube-size-val');
                if (label) label.textContent = `${size}px`;
            }
        }

        // Subanagrams Tile Size (Desktops & Laptops Only)
        const subTileSizeVal = (settings && settings.subanagrams_tile_size !== undefined)
            ? parseInt(settings.subanagrams_tile_size)
            : ((window.userSettings && window.userSettings.subanagrams_tile_size !== undefined)
                ? parseInt(window.userSettings.subanagrams_tile_size)
                : 64);
        const finalSubTileSize = (!isNaN(subTileSizeVal) && subTileSizeVal >= 44 && subTileSizeVal <= 96) ? subTileSizeVal : 64;
        document.documentElement.style.setProperty('--subanagrams-cell-size', `${finalSubTileSize}px`);
        const subTileSlider = document.getElementById('setting-subanagrams-tile-size');
        if (subTileSlider) subTileSlider.value = finalSubTileSize;
        const subTileLabel = document.getElementById('val-subanagrams-tile-size');
        if (subTileLabel) subTileLabel.textContent = `${finalSubTileSize}px`;
        if (!window.userSettings) window.userSettings = getDefaultSettings();
        window.userSettings.subanagrams_tile_size = finalSubTileSize;

        // Corner Cutoff (Octagon vs Diamond Selectable Space)
        const cutoffVal = (settings && settings.corner_cutoff !== undefined)
            ? parseInt(settings.corner_cutoff)
            : ((window.userSettings && window.userSettings.corner_cutoff !== undefined)
                ? parseInt(window.userSettings.corner_cutoff)
                : 31);
        const finalCutoff = !isNaN(cutoffVal) ? cutoffVal : 31;
        document.documentElement.style.setProperty('--corner-cutoff', `${finalCutoff}%`);
        const cutoffSlider = document.getElementById('setting-corner-cutoff');
        if (cutoffSlider) cutoffSlider.value = finalCutoff;
        const cutoffLabel = document.getElementById('setting-corner-cutoff-val');
        if (cutoffLabel) cutoffLabel.textContent = `${finalCutoff}%`;
        const shape = document.getElementById('preview-hitbox-shape');
        if (shape) {
            shape.style.clipPath = `polygon(${finalCutoff}% 0%, calc(100% - ${finalCutoff}%) 0%, 100% ${finalCutoff}%, 100% calc(100% - ${finalCutoff}%), calc(100% - ${finalCutoff}%) 100%, ${finalCutoff}% 100%, 0% calc(100% - ${finalCutoff}%), 0% ${finalCutoff}%)`;
        }
        if (!window.userSettings) window.userSettings = getDefaultSettings();
        window.userSettings.corner_cutoff = finalCutoff;

        // Chat Font Size
        if (settings.chat_font_size) {
            const size = parseInt(settings.chat_font_size);
            if (!isNaN(size)) {
                document.documentElement.style.setProperty('--chat-font-size', `${size}px`, 'important');
                const slider = document.getElementById('setting-chat-size');
                if (slider) slider.value = size;
                const label = document.getElementById('setting-chat-size-val');
                if (label) label.textContent = `${size}px`;
                const preview = document.getElementById('preview-chat-text');
                if (preview) {
                    const container = preview.closest('.settings-preview-box');
                    if (container) container.style.fontSize = `${size}px`;
                    preview.style.fontSize = `${size}px`;
                }
                const chatInput = document.getElementById('chat-input');
                if (chatInput) chatInput.style.fontSize = `${size}px`;
                const lobbyChatInput = document.getElementById('lobby-chat-input');
                if (lobbyChatInput) lobbyChatInput.style.fontSize = `${size}px`;
            }
        }

        // Definition Font Size
        if (settings.def_font_size) {
            const size = parseInt(settings.def_font_size);
            if (!isNaN(size)) {
                document.documentElement.style.setProperty('--def-font-size', `${size}px`, 'important');
                const slider = document.getElementById('setting-def-size');
                if (slider) slider.value = size;
                const label = document.getElementById('setting-def-size-val');
                if (label) label.textContent = `${size}px`;
                const preview = document.getElementById('preview-def-text');
                if (preview) {
                    const container = preview.closest('.settings-preview-box');
                    if (container) container.style.fontSize = `${size}px`;
                    preview.style.fontSize = `${size}px`;
                }
            }
        }

        // Lobby Music
        if (settings.lobby_music !== undefined) {
            let val = settings.lobby_music;
            if (val === 'true' || val === 'True' || val === true) val = true;
            else if (val === 'false' || val === 'False' || val === false) val = false;

            const musicToggle = document.getElementById('setting-lobby-music');
            if (musicToggle) musicToggle.checked = val;

            if (window.userSettings) window.userSettings.lobby_music = val;

            if (typeof handleLobbyMusicState === 'function') {
                handleLobbyMusicState();
            }
        }

        // Triple Format Music
        if (settings.triple_music !== undefined) {
            let val = settings.triple_music;
            if (val === 'true' || val === 'True' || val === true) val = true;
            else if (val === 'false' || val === 'False' || val === false) val = false;

            const tripleMusicToggle = document.getElementById('setting-triple-music');
            if (tripleMusicToggle) tripleMusicToggle.checked = val;

            if (window.userSettings) window.userSettings.triple_music = val;

            if (typeof updateTripleMusicState === 'function') {
                const remaining = (window.lastGameState && window.lastGameState.time_remaining) || 0;
                updateTripleMusicState(remaining);
            }
        }

        // App Theme
        if (settings.app_theme && settings.app_theme !== 'default') {
            applyTheme(settings.app_theme);
        } else if (settings.app_theme === 'default') {
            const cached = localStorage.getItem('morpheme_app_theme');
            if (!cached || cached === 'default') {
                applyTheme('default');
            }
        }

        // Highlight as you type
        if (settings.highlight_typing !== undefined) {
            let val = settings.highlight_typing;
            if (val === 'true' || val === 'True' || val === true) val = true;
            else if (val === 'false' || val === 'False' || val === false) val = false;

            const highlightToggle = document.getElementById('setting-highlight-typing');
            if (highlightToggle) highlightToggle.checked = val;

            if (!window.userSettings) window.userSettings = {};
            window.userSettings.highlight_typing = val;
        }

        // Word Flash Effect
        if (settings.word_flash !== undefined) {
            let val = settings.word_flash;
            if (val === 'true' || val === 'True' || val === true) val = true;
            else if (val === 'false' || val === 'False' || val === false) val = false;

            const flashToggle = document.getElementById('setting-word-flash');
            if (flashToggle) flashToggle.checked = val;

            if (!window.userSettings) window.userSettings = {};
            window.userSettings.word_flash = val;
        }

        // Board Sound Effects
        if (settings.board_sounds !== undefined) {
            let val = settings.board_sounds;
            if (val === 'true' || val === 'True' || val === true) val = true;
            else if (val === 'false' || val === 'False' || val === false) val = false;

            const soundsToggle = document.getElementById('setting-board-sounds');
            if (soundsToggle) soundsToggle.checked = val;

            if (!window.userSettings) window.userSettings = {};
            window.userSettings.board_sounds = val;
        }


        // Highlight as you Type color
        if (settings.highlight_typing_color) {
            const color = settings.highlight_typing_color;
            document.documentElement.style.setProperty('--highlight-typing-color', color);
            document.documentElement.style.setProperty('--highlight-typing-text-color', getHighlightTextColor(color));

            const dots = document.querySelectorAll('#highlight-color-picker .color-dot');
            dots.forEach(dot => {
                if (dot.getAttribute('data-color') === color) dot.classList.add('active');
                else dot.classList.remove('active');
            });
        }

        // Highlight as you Mouse/Swipe
        if (settings.highlight_mouse !== undefined) {
            let val = settings.highlight_mouse;
            if (val === 'true' || val === 'True' || val === true) val = true;
            else if (val === 'false' || val === 'False' || val === false) val = false;

            const highlightToggle = document.getElementById('setting-highlight-mouse');
            if (highlightToggle) highlightToggle.checked = val;

            if (!window.userSettings) window.userSettings = {};
            window.userSettings.highlight_mouse = val;
        }

        // Highlight mouse color
        if (settings.highlight_mouse_color) {
            const color = settings.highlight_mouse_color;
            document.documentElement.style.setProperty('--highlight-mouse-color', color);
            document.documentElement.style.setProperty('--highlight-mouse-text-color', getHighlightTextColor(color));

            const dots = document.querySelectorAll('#highlight-mouse-color-picker .color-dot');
            dots.forEach(dot => {
                if (dot.getAttribute('data-color') === color) dot.classList.add('active');
                else dot.classList.remove('active');
            });
        }

        // Next Round Bell Enabled
        if (settings.next_round_bell_enabled !== undefined) {
            let val = settings.next_round_bell_enabled;
            if (val === 'true' || val === 'True' || val === true) val = true;
            else if (val === 'false' || val === 'False' || val === false) val = false;

            const bellToggle = document.getElementById('setting-next-round-bell');
            if (bellToggle) bellToggle.checked = val;

            const container = document.getElementById('bell-selection-container');
            if (container) container.style.display = val ? 'flex' : 'none';

            if (!window.userSettings) window.userSettings = getDefaultSettings();
            window.userSettings.next_round_bell_enabled = val;
        }

        // Intermission Vibration Alert
        if (settings.vibration_alert !== undefined) {
            let val = settings.vibration_alert;
            if (val === 'true' || val === 'True' || val === true) val = true;
            else if (val === 'false' || val === 'False' || val === false) val = false;

            const vibrationToggle = document.getElementById('setting-vibration-alert');
            if (vibrationToggle) vibrationToggle.checked = val;

            if (!window.userSettings) window.userSettings = getDefaultSettings();
            window.userSettings.vibration_alert = val;
        }

        // Time Zone
        const tzSelect = document.getElementById('setting-timezone-select');
        const currentTz = (settings && settings.timezone) || window.currentUserTimezone || 'auto';
        if (tzSelect) {
            tzSelect.value = currentTz;
        }
        window.currentUserTimezone = currentTz;
        try { localStorage.setItem('morpheme_timezone', currentTz); } catch (e) {}
        if (typeof window.refreshLobbyChatDates === 'function') {
            window.refreshLobbyChatDates();
        }
        if (typeof window.refreshCurrentToolDates === 'function') {
            window.refreshCurrentToolDates();
        }

        // Allow Private Messages
        if (settings.allow_pm !== undefined) {
            let val = settings.allow_pm;
            if (val === 'true' || val === 'True' || val === true) val = true;
            else if (val === 'false' || val === 'False' || val === false) val = false;

            const pmToggle = document.getElementById('setting-allow-pm');
            if (pmToggle) pmToggle.checked = val;

            if (!window.userSettings) window.userSettings = getDefaultSettings();
            window.userSettings.allow_pm = val;
        }

        // Allow Game Invitations
        if (settings.allow_invites !== undefined) {
            let val = settings.allow_invites;
            if (val === 'true' || val === 'True' || val === true) val = true;
            else if (val === 'false' || val === 'False' || val === false) val = false;

            const invitesToggle = document.getElementById('setting-allow-invites');
            if (invitesToggle) invitesToggle.checked = val;

            if (!window.userSettings) window.userSettings = getDefaultSettings();
            window.userSettings.allow_invites = val;
        }

        // Game Room Chat
        if (settings.game_room_chat !== undefined) {
            let val = settings.game_room_chat;
            if (val === 'true' || val === 'True' || val === true) val = true;
            else if (val === 'false' || val === 'False' || val === false) val = false;

            const chatToggle = document.getElementById('setting-game-room-chat');
            if (chatToggle) chatToggle.checked = val;

            if (!window.userSettings) window.userSettings = getDefaultSettings();
            window.userSettings.game_room_chat = val;
            try {
                localStorage.setItem('morpheme_game_room_chat', val.toString());
            } catch (e) {}

            if (typeof window.applyGameRoomChatSetting === 'function') {
                window.applyGameRoomChatSetting();
            } else {
                document.body.classList.toggle('game-chat-disabled', !val);
            }
        }

        // Next Round Bell Type
        if (settings.next_round_bell_type) {
            const type = settings.next_round_bell_type;
            const bellBtns = document.querySelectorAll('.bell-btn[data-bell]');
            bellBtns.forEach(btn => {
                if (btn.getAttribute('data-bell') === type) btn.classList.add('active');
                else btn.classList.remove('active');
            });

            if (!window.userSettings) window.userSettings = getDefaultSettings();
            window.userSettings.next_round_bell_type = type;

            if (typeof window.updateIntermissionBellSource === 'function') {
                window.updateIntermissionBellSource();
            }
            if (typeof BoardAudio !== 'undefined' && typeof BoardAudio.preloadBell === 'function') {
                BoardAudio.preloadBell(type);
            }
        }

        // Synesthesia: Letter Colors
        // CRITICAL: Always strip all 26 previous CSS variables first so previous user's colors never bleed into this session
        const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');
        alphabet.forEach(letter => {
            document.documentElement.style.removeProperty(`--letter-${letter}-color`);
        });

        if (settings.letter_colors) {
            let colors = settings.letter_colors;
            if (typeof colors === 'string') {
                try {
                    colors = JSON.parse(colors);
                } catch (e) {
                    console.warn('[settings.js] Failed to parse letter colors:', e);
                    colors = {};
                }
            }
            if (!window.userSettings) window.userSettings = getDefaultSettings();
            window.userSettings.letter_colors = colors || {};

            // Apply all variables for this user only
            Object.keys(window.userSettings.letter_colors).forEach(letter => {
                document.documentElement.style.setProperty(`--letter-${letter}-color`, window.userSettings.letter_colors[letter]);
            });
        } else {
            if (!window.userSettings) window.userSettings = getDefaultSettings();
            window.userSettings.letter_colors = {};
        }

        // Update UI pickers
        updateSynesthesiaUI();

        // Cache the fully merged settings under this specific user's namespaced key
        saveSettingsToStorage();
    }

    // 3. Update Helpers
    const saveSettingDebounced = debounce(async (key, value) => {
        if (!window.userSettings) window.userSettings = getDefaultSettings();
        window.userSettings[key] = value;
        let saveVal = value;
        if (key === 'letter_colors' || key === 'board_sizes') {
            saveVal = JSON.stringify(value);
        }
        console.log(`[settings.js] Saving ${key}: ${saveVal}`);
        try {
            // Cache locally for this user
            saveSettingsToStorage();

            await fetch('/api/settings/update', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    key,
                    value: saveVal
                })
            });
        } catch (error) {
            console.error('[settings.js] Failed to save setting:', error);
        }
    }, 500);

    // Initializer for UI
    function initSynesthesia() {
        const grid = document.getElementById('synesthesia-letters-grid');
        if (!grid) return;

        grid.innerHTML = '';
        const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');

        alphabet.forEach(letter => {
            const unit = document.createElement('div');
            unit.className = 'synesthesia-unit';
            const curColor = (window.userSettings && window.userSettings.letter_colors && window.userSettings.letter_colors[letter]) || '#111111';
            unit.innerHTML = `
                <label>${letter}</label>
                <input type="color" data-letter="${letter}" value="${curColor}">
            `;
            grid.appendChild(unit);

            const picker = unit.querySelector('input');
            picker.addEventListener('input', (e) => {
                const color = e.target.value;
                document.documentElement.style.setProperty(`--letter-${letter}-color`, color);
                if (!window.userSettings) window.userSettings = getDefaultSettings();
                if (!window.userSettings.letter_colors) window.userSettings.letter_colors = {};
                window.userSettings.letter_colors[letter] = color;
                saveSettingDebounced('letter_colors', window.userSettings.letter_colors);
            });
        });
        const resetBtn = document.getElementById('setting-synesthesia-reset');
        if (resetBtn) {
            resetBtn.onclick = () => {
                const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');
                alphabet.forEach(letter => {
                    document.documentElement.style.removeProperty(`--letter-${letter}-color`);
                });
                if (!window.userSettings) window.userSettings = getDefaultSettings();
                window.userSettings.letter_colors = {};
                updateSynesthesiaUI();
                saveSettingDebounced('letter_colors', {});
            };
        }
    }

    function updateSynesthesiaUI() {
        const grid = document.getElementById('synesthesia-letters-grid');
        if (!grid) return;

        const colors = (window.userSettings && window.userSettings.letter_colors) || {};
        const pickers = grid.querySelectorAll('input[type="color"]');
        pickers.forEach(p => {
            const letter = p.getAttribute('data-letter');
            p.value = colors[letter] || '#111111';
        });
    }

    const dimSliders = document.querySelectorAll('.dim-size-slider');
    dimSliders.forEach(slider => {
        slider.addEventListener('input', (e) => {
            const dim = e.target.getAttribute('data-dim');
            const val = parseInt(e.target.value);
            console.log('[settings.js] dimSlider input:', dim, val);
            const valEl = document.getElementById(`val-dim-${dim}`);
            if (valEl) valEl.textContent = `${val}px`;

            const previewBoard = document.getElementById('preview-board');
            if (previewBoard) {
                previewBoard.style.setProperty('--cell-size', `${val}px`);
            }

            if (!window.userSettings) window.userSettings = getDefaultSettings();
            if (!window.userSettings.board_sizes) window.userSettings.board_sizes = {};
            window.userSettings.board_sizes[dim] = val;
            saveSettingsToStorage();
            saveSettingDebounced('board_sizes', window.userSettings.board_sizes);

            // Check if the active room matches this dimension; if so apply immediately
            const gs = window.lastGameState;
            if (gs && gs.board && gs.board[0]) {
                const activeCols = gs.board[0].length;
                const activeRows = gs.board.length;
                const minD = Math.min(activeCols, activeRows);
                const maxD = Math.max(activeCols, activeRows);
                if (`${minD}x${maxD}` === dim) {
                    window.userManuallyOverrodeBoardSize = true;
                    if (!window.cachedCellSizes) window.cachedCellSizes = {};
                    window.cachedCellSizes[dim] = val;
                    document.documentElement.style.setProperty('--cell-size', `${val}px`);
                    const playPage = document.getElementById('page-play');
                    if (playPage) playPage.style.setProperty('--cell-size', `${val}px`);
                    const boardEl = document.getElementById('game-board');
                    if (boardEl) boardEl.style.setProperty('--cell-size', `${val}px`);
                    // Recalculate panel widths directly
                    if (typeof window.checkBoardOverflow === 'function') {
                        window.checkBoardOverflow();
                    } else if (typeof window.applyPanelLayout === 'function') {
                        window.applyPanelLayout(val, activeCols);
                    }
                }
            }
        });
    });

    // Reset Board Sizes to Defaults
    function resetBoardSizesToDefault() {
        const defaultSizes = { '4x4': 82, '4x6': 82, '5x7': 65, '6x8': 54 };
        if (!window.userSettings) window.userSettings = getDefaultSettings();
        window.userSettings.board_sizes = { ...defaultSizes };

        Object.keys(defaultSizes).forEach(dim => {
            const slider = document.querySelector(`.dim-size-slider[data-dim="${dim}"]`);
            const valEl = document.getElementById(`val-dim-${dim}`);
            if (slider) slider.value = defaultSizes[dim];
            if (valEl) valEl.textContent = `${defaultSizes[dim]}px`;
        });

        const previewBoard = document.getElementById('preview-board');
        if (previewBoard) {
            previewBoard.style.setProperty('--cell-size', `${defaultSizes['4x4']}px`);
        }

        saveSettingsToStorage();
        saveSettingDebounced('board_sizes', window.userSettings.board_sizes);

        // Update live game board if in a matching room
        const gs = window.lastGameState;
        if (gs && gs.board && gs.board[0]) {
            const activeCols = gs.board[0].length;
            const activeRows = gs.board.length;
            const minD = Math.min(activeCols, activeRows);
            const maxD = Math.max(activeCols, activeRows);
            const dim = `${minD}x${maxD}`;
            if (defaultSizes[dim]) {
                const val = defaultSizes[dim];
                window.userManuallyOverrodeBoardSize = false;
                if (!window.cachedCellSizes) window.cachedCellSizes = {};
                window.cachedCellSizes[dim] = val;
                document.documentElement.style.setProperty('--cell-size', `${val}px`);
                const playPage = document.getElementById('page-play');
                if (playPage) playPage.style.setProperty('--cell-size', `${val}px`);
                const boardEl = document.getElementById('game-board');
                if (boardEl) boardEl.style.setProperty('--cell-size', `${val}px`);
                if (typeof window.checkBoardOverflow === 'function') {
                    window.checkBoardOverflow();
                } else if (typeof window.applyPanelLayout === 'function') {
                    window.applyPanelLayout(val, activeCols);
                }
            }
        }
    }
    window.resetBoardSizesToDefault = resetBoardSizesToDefault;

    const resetBoardSizesBtn = document.getElementById('btn-reset-board-sizes');
    if (resetBoardSizesBtn) {
        resetBoardSizesBtn.onclick = () => {
            resetBoardSizesToDefault();
        };
    }

    // Delegated click handler as backup
    document.addEventListener('click', (e) => {
        if (e.target && (e.target.id === 'btn-reset-board-sizes' || e.target.closest('#btn-reset-board-sizes'))) {
            resetBoardSizesToDefault();
        }
    });

    const chatSizeSlider = document.getElementById('setting-chat-size');
    if (chatSizeSlider) {
        chatSizeSlider.addEventListener('input', (e) => {
            const val = e.target.value;
            document.documentElement.style.setProperty('--chat-font-size', `${val}px`, 'important');
            const label = document.getElementById('setting-chat-size-val');
            if (label) label.textContent = `${val}px`;
            const preview = document.getElementById('preview-chat-text');
            if (preview) {
                const container = preview.closest('.settings-preview-box');
                if (container) container.style.fontSize = `${val}px`;
                preview.style.fontSize = `${val}px`;
            }
            const chatInput = document.getElementById('chat-input');
            if (chatInput) chatInput.style.fontSize = `${val}px`;
            const lobbyChatInput = document.getElementById('lobby-chat-input');
            if (lobbyChatInput) lobbyChatInput.style.fontSize = `${val}px`;
            saveSettingDebounced('chat_font_size', val);
        });
    }

    const defSizeSlider = document.getElementById('setting-def-size');
    if (defSizeSlider) {
        defSizeSlider.addEventListener('input', (e) => {
            const val = e.target.value;
            document.documentElement.style.setProperty('--def-font-size', `${val}px`, 'important');
            const label = document.getElementById('setting-def-size-val');
            if (label) label.textContent = `${val}px`;
            const preview = document.getElementById('preview-def-text');
            if (preview) {
                const container = preview.closest('.settings-preview-box');
                if (container) container.style.fontSize = `${val}px`;
                preview.style.fontSize = `${val}px`;
            }
            saveSettingDebounced('def_font_size', val);
        });
    }

    const subTileSlider = document.getElementById('setting-subanagrams-tile-size');
    if (subTileSlider) {
        subTileSlider.addEventListener('input', (e) => {
            const val = parseInt(e.target.value);
            document.documentElement.style.setProperty('--subanagrams-cell-size', `${val}px`);
            const label = document.getElementById('val-subanagrams-tile-size');
            if (label) label.textContent = `${val}px`;
            if (!window.userSettings) window.userSettings = getDefaultSettings();
            window.userSettings.subanagrams_tile_size = val;
            saveSettingsToStorage();
            saveSettingDebounced('subanagrams_tile_size', val);
            if (window.fitSubanagramsBoard) window.fitSubanagramsBoard();
        });
    }

    const cubeSizeSlider = document.getElementById('setting-cube-size');
    if (cubeSizeSlider) {
        const applyCubeSize = (val) => {
            if (isNaN(val)) return;
            document.documentElement.style.setProperty('--cube-face-size', `${val}px`);
            document.documentElement.style.setProperty('--cube-half-size', `${val / 2}px`);
            document.documentElement.style.setProperty('--cube-container-size', `${val * 1.45}px`);
            const mobileFace = Math.round(val * 0.75);
            document.documentElement.style.setProperty('--cube-mobile-face-size', `${mobileFace}px`);
            document.documentElement.style.setProperty('--cube-mobile-half-size', `${mobileFace / 2}px`);
            document.documentElement.style.setProperty('--cube-mobile-container-size', `${Math.round(mobileFace * 1.43)}px`);
            const label = document.getElementById('setting-cube-size-val');
            if (label) label.textContent = `${val}px`;
            if (!window.userSettings) window.userSettings = getDefaultSettings();
            window.userSettings.cube_size = val;
            saveSettingsToStorage();
        };
        cubeSizeSlider.addEventListener('input', (e) => {
            const val = parseInt(e.target.value);
            applyCubeSize(val);
            saveSettingDebounced('cube_size', val);
        });
        cubeSizeSlider.addEventListener('change', (e) => {
            const val = parseInt(e.target.value);
            applyCubeSize(val);
            fetch('/api/settings/update', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ key: 'cube_size', value: val })
            }).catch(err => console.error('[settings.js] Failed to save cube_size:', err));
        });
    }

    const cutoffSlider = document.getElementById('setting-corner-cutoff');
    if (cutoffSlider) {
        cutoffSlider.addEventListener('input', (e) => {
            const val = parseInt(e.target.value);
            document.documentElement.style.setProperty('--corner-cutoff', `${val}%`);
            const label = document.getElementById('setting-corner-cutoff-val');
            if (label) label.textContent = `${val}%`;
            const shape = document.getElementById('preview-hitbox-shape');
            if (shape) {
                shape.style.clipPath = `polygon(${val}% 0%, calc(100% - ${val}%) 0%, 100% ${val}%, 100% calc(100% - ${val}%), calc(100% - ${val}%) 100%, ${val}% 100%, 0% calc(100% - ${val}%), 0% ${val}%)`;
            }
            if (!window.userSettings) window.userSettings = getDefaultSettings();
            window.userSettings.corner_cutoff = val;
            saveSettingsToStorage();
            saveSettingDebounced('corner_cutoff', val);
        });
    }

    const musicToggle = document.getElementById('setting-lobby-music');
    if (musicToggle) {
        musicToggle.addEventListener('change', (e) => {
            const val = e.target.checked;
            window.userSettings.lobby_music = val;
            if (typeof handleLobbyMusicState === 'function') handleLobbyMusicState();
            saveSettingDebounced('lobby_music', val);
        });
    }

    const tripleMusicToggle = document.getElementById('setting-triple-music');
    if (tripleMusicToggle) {
        tripleMusicToggle.addEventListener('change', (e) => {
            const val = e.target.checked;
            window.userSettings.triple_music = val;
            if (typeof updateTripleMusicState === 'function') {
                const remaining = (window.lastGameState && window.lastGameState.time_remaining) || 0;
                updateTripleMusicState(remaining);
            }
            saveSettingDebounced('triple_music', val);
        });
    }

    const highlightToggle = document.getElementById('setting-highlight-typing');
    if (highlightToggle) {
        highlightToggle.addEventListener('change', (e) => {
            const val = e.target.checked;
            window.userSettings.highlight_typing = val;
            saveSettingDebounced('highlight_typing', val);
        });
    }
 
    const flashToggle = document.getElementById('setting-word-flash');
    if (flashToggle) {
        flashToggle.addEventListener('change', (e) => {
            const val = e.target.checked;
            window.userSettings.word_flash = val;
            saveSettingDebounced('word_flash', val);
        });
    }

    const soundsToggle = document.getElementById('setting-board-sounds');
    if (soundsToggle) {
        soundsToggle.addEventListener('change', (e) => {
            const val = e.target.checked;
            window.userSettings.board_sounds = val;
            saveSettingDebounced('board_sounds', val);
        });
    }

    const typingColorDots = document.querySelectorAll('#highlight-color-picker .color-dot');
    typingColorDots.forEach(dot => {
        dot.addEventListener('click', () => {
            const color = dot.getAttribute('data-color');
            document.documentElement.style.setProperty('--highlight-typing-color', color);
            document.documentElement.style.setProperty('--highlight-typing-text-color', getHighlightTextColor(color));
            window.userSettings.highlight_typing_color = color;
            typingColorDots.forEach(d => d.classList.remove('active'));
            dot.classList.add('active');
            saveSettingDebounced('highlight_typing_color', color);
        });
    });

    const mouseHighlightToggle = document.getElementById('setting-highlight-mouse');
    if (mouseHighlightToggle) {
        mouseHighlightToggle.addEventListener('change', (e) => {
            const val = e.target.checked;
            window.userSettings.highlight_mouse = val;
            saveSettingDebounced('highlight_mouse', val);
        });
    }

    const mouseColorDots = document.querySelectorAll('#highlight-mouse-color-picker .color-dot');
    mouseColorDots.forEach(dot => {
        dot.addEventListener('click', () => {
            const color = dot.getAttribute('data-color');
            document.documentElement.style.setProperty('--highlight-mouse-color', color);
            document.documentElement.style.setProperty('--highlight-mouse-text-color', getHighlightTextColor(color));
            window.userSettings.highlight_mouse_color = color;
            mouseColorDots.forEach(d => d.classList.remove('active'));
            dot.classList.add('active');
            saveSettingDebounced('highlight_mouse_color', color);
        });
    });

    const themeBtns = document.querySelectorAll('.theme-btn');
    themeBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const theme = btn.getAttribute('data-theme') || 'default';
            applyTheme(theme);
            if (!window.userSettings) window.userSettings = getDefaultSettings();
            window.userSettings.app_theme = theme;
            saveSettingsToStorage();
            try { localStorage.setItem('morpheme_app_theme', theme); } catch (e) {}
            saveSettingDebounced('app_theme', theme);
        });
    });

    const bellToggle = document.getElementById('setting-next-round-bell');
    if (bellToggle) {
        bellToggle.addEventListener('change', (e) => {
            const val = e.target.checked;
            const container = document.getElementById('bell-selection-container');
            if (container) container.style.display = val ? 'flex' : 'none';
            window.userSettings.next_round_bell_enabled = val;
            saveSettingDebounced('next_round_bell_enabled', val);
        });
    }

    const vibrationToggle = document.getElementById('setting-vibration-alert');
    if (vibrationToggle) {
        vibrationToggle.addEventListener('change', (e) => {
            const val = e.target.checked;
            window.userSettings.vibration_alert = val;
            saveSettingDebounced('vibration_alert', val);
            if (val) {
                if (typeof triggerIntermissionVibration === 'function') {
                    triggerIntermissionVibration();
                } else if (typeof window.triggerIntermissionVibration === 'function') {
                    window.triggerIntermissionVibration();
                } else {
                    if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
                        try {
                            let vib = false;
                            try { vib = navigator.vibrate([400, 150, 400]); } catch (_) {}
                            if (!vib) try { navigator.vibrate(500); } catch (_) {}
                        } catch (_) {}
                    }
                    const bridge = (typeof MorphemeAudioBridge !== 'undefined' ? MorphemeAudioBridge : (typeof window !== 'undefined' && window.MorphemeAudioBridge ? window.MorphemeAudioBridge : null));
                    if (bridge && typeof bridge.postMessage === 'function') {
                        try { bridge.postMessage(JSON.stringify({ action: 'vibrate', sound: 'vibrate', duration: 500 })); } catch (_) {}
                    }
                }
            }
        });
    }

    const testVibBtn = document.getElementById('btn-test-vibration');
    if (testVibBtn) {
        testVibBtn.addEventListener('click', (e) => {
            const statusEl = document.getElementById('test-vibration-status');
            const hasApi = (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function');
            if (!hasApi) {
                if (statusEl) statusEl.innerHTML = `<span style="color: #ef4444; font-weight: 600;">✗ Vibration API not supported by your browser.</span>`;
                return;
            }
            try {
                let res = false;
                if (typeof triggerIntermissionVibration === 'function') {
                    res = triggerIntermissionVibration();
                } else if (typeof window.triggerIntermissionVibration === 'function') {
                    res = window.triggerIntermissionVibration();
                } else {
                    res = navigator.vibrate([400, 150, 400]);
                }
                if (statusEl) {
                    if (res !== false) {
                        statusEl.innerHTML = `<span style="color: #10b981; font-weight: 600;">✓ Browser triggered vibration successfully!</span><br>If your phone still didn't buzz, Android is muting it: check <b>Phone Settings → Sounds and vibration → Vibration intensity</b> (turn up Touch/System vibration slider) and ensure <b>Battery Saver</b> is OFF.`;
                    } else {
                        statusEl.innerHTML = `<span style="color: #ef4444; font-weight: 600;">✗ Vibration was blocked by browser.</span>`;
                    }
                }
            } catch (err) {
                if (statusEl) statusEl.innerHTML = `<span style="color: #ef4444;">Error: ${err.message}</span>`;
            }
        });
    }

    const tzSettingSelect = document.getElementById('setting-timezone-select');
    if (tzSettingSelect) {
        tzSettingSelect.value = window.currentUserTimezone || 'auto';
        tzSettingSelect.addEventListener('change', async (e) => {
            const newTz = e.target.value;
            window.currentUserTimezone = newTz;
            localStorage.setItem('morpheme_timezone', newTz);
            if (!window.userSettings) window.userSettings = {};
            window.userSettings.timezone = newTz;
            saveSettingDebounced('timezone', newTz);
            if (window.renderTournament && window.currentTournamentState) {
                window.renderTournament(window.currentTournamentState);
            }
            fetch('/api/profile/update', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ timezone: newTz })
            }).catch(err => console.error(err));
            if (typeof window.refreshCurrentToolDates === 'function') {
                window.refreshCurrentToolDates();
            }
            if (typeof window.refreshLobbyChatDates === 'function') {
                window.refreshLobbyChatDates();
            }
        });
    }

    const pmToggle = document.getElementById('setting-allow-pm');
    if (pmToggle) {
        pmToggle.addEventListener('change', (e) => {
            const val = e.target.checked;
            window.userSettings.allow_pm = val;
            saveSettingDebounced('allow_pm', val);
        });
    }

    const invitesToggle = document.getElementById('setting-allow-invites');
    if (invitesToggle) {
        invitesToggle.addEventListener('change', (e) => {
            const val = e.target.checked;
            window.userSettings.allow_invites = val;
            saveSettingDebounced('allow_invites', val);
        });
    }

    const gameChatToggle = document.getElementById('setting-game-room-chat');
    if (gameChatToggle) {
        gameChatToggle.addEventListener('change', (e) => {
            const val = e.target.checked;
            if (!window.userSettings) window.userSettings = getDefaultSettings();
            window.userSettings.game_room_chat = val;
            try {
                localStorage.setItem('morpheme_game_room_chat', val.toString());
            } catch (err) {}
            saveSettingsToStorage();
            saveSettingDebounced('game_room_chat', val);
            if (typeof window.applyGameRoomChatSetting === 'function') {
                window.applyGameRoomChatSetting();
            } else {
                document.body.classList.toggle('game-chat-disabled', !val);
                const cp = document.querySelector('.chat-panel');
                if (cp) {
                    if (!val) cp.style.setProperty('display', 'none', 'important');
                    else cp.style.removeProperty('display');
                }
            }
        });
    }

    const guideToggle = document.getElementById('setting-lobby-guide-toggle');
    if (guideToggle) {
        guideToggle.addEventListener('change', (e) => {
            const isEnabled = e.target.checked;
            const dismissed = (!isEnabled).toString();
            if (!window.userSettings) window.userSettings = getDefaultSettings();
            window.userSettings.lobby_guide_dismissed = dismissed;
            localStorage.setItem('morpheme_lobby_guide_dismissed', dismissed);
            saveSettingDebounced('lobby_guide_dismissed', dismissed);
            if (typeof window.initLobbyGuideState === 'function') {
                window.initLobbyGuideState();
            }
        });
    }

    const bellBtns = document.querySelectorAll('.bell-btn[data-bell]');
    bellBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const bell = btn.getAttribute('data-bell');
            window.userSettings.next_round_bell_type = bell;
            bellBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            
            if (typeof window.updateIntermissionBellSource === 'function') {
                window.updateIntermissionBellSource();
            }
            if (typeof BoardAudio !== 'undefined' && typeof BoardAudio.preloadBell === 'function') {
                BoardAudio.preloadBell(bell);
            }
            
            playPreviewBell(bell);
            saveSettingDebounced('next_round_bell_type', bell);
        });
    });
 
    function playPreviewBell(type) {
        if (typeof MorphemeAudioBridge !== 'undefined') {
            try {
                // Send bell chime natively for mobile app wrappers
                MorphemeAudioBridge.postMessage(JSON.stringify({ sound: 'bell', type: type }));
            } catch (e) {
                console.error("MorphemeAudioBridge error:", e);
            }
            return;
        }
        const audio = new Audio(`/static/audio/${type}.wav?v=1790990000`);
        audio.play().catch(e => console.log('Audio play failed:', e));
    }


    // Initialize
    initSynesthesia();
    loadSettings();
    initPreviewInteraction();

    // Board Mouse interaction logic for preview
    function initPreviewInteraction() {
        const previewBoard = document.getElementById('preview-board');
        if (!previewBoard) return;
        let isDown = false;
        const start = (e) => {
            isDown = true;
            highlightCell(e);
            e.preventDefault();
        };
        const move = (e) => {
            if (!isDown) return;
            highlightCell(e);
            e.preventDefault();
        };
        const end = () => {
            isDown = false;
            setTimeout(() => {
                previewBoard.querySelectorAll('.board-cell').forEach(c => c.classList.remove('selected'));
            }, 300);
        };
        previewBoard.addEventListener('mousedown', start);
        previewBoard.addEventListener('touchstart', start, {
            passive: false
        });
        document.addEventListener('mousemove', move);
        document.addEventListener('touchmove', move, {
            passive: false
        });
        document.addEventListener('mouseup', end);
        document.addEventListener('touchend', end);
    }

    function highlightCell(e) {
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        const clientY = e.touches ? e.touches[0].clientY : e.clientY;
        const point = {
            x: clientX,
            y: clientY
        };
        const cells = document.querySelectorAll('#preview-board .board-cell');
        for (const cell of cells) {
            if (isPointInOctagon(point, cell)) {
                cell.classList.add('selected');
                break;
            }
        }
    }

    function isPointInOctagon(point, cell) {
        const rect = cell.getBoundingClientRect();
        const centerX = rect.left + rect.width / 2;
        const centerY = rect.top + rect.height / 2;
        const r = rect.width * 0.58;
        const dx = point.x - centerX;
        const dy = point.y - centerY;
        const distance = Math.sqrt(dx * dx + dy * dy);
        if (distance > r) return false;
        const absDx = Math.abs(dx);
        const absDy = Math.abs(dy);
        const maxDist = Math.max(absDx, absDy);
        const minDist = Math.min(absDx, absDy);
        return maxDist + 0.414 * minDist <= r;
    }

    // --- Settings Tab Navigation ---
    window.showSettingTab = function(tabId) {
        if (window._settingsSlideTimeout) {
            clearTimeout(window._settingsSlideTimeout);
            window._settingsSlideTimeout = null;
        }
        const sidebar = document.querySelector('#page-settings .tools-sidebar');
        const content = document.querySelector('#page-settings .tools-content');
        const titleHeader = document.querySelector('#page-settings .page-title-header');
        let tabTitle = '';
        const activeBtn = sidebar ? sidebar.querySelector(`.tool-nav-btn[data-setting-tab="${tabId}"]`) : null;
        if (activeBtn) {
            const titleEl = activeBtn.querySelector('.tool-btn-title');
            if (titleEl) tabTitle = titleEl.textContent.trim();
        }
        if (!tabTitle && content) {
            const paneTitle = content.querySelector(`#setting-tab-${tabId} .tool-header h2`);
            if (paneTitle) tabTitle = paneTitle.textContent.trim();
        }
        const fullTitle = tabTitle ? `Settings - ${tabTitle}` : 'Settings';
        const descEl = content ? content.querySelector(`#setting-tab-${tabId} .tool-header p`) : null;
        const tabDesc = descEl ? descEl.textContent.trim() : (window.TITLE_HELP_DESCRIPTIONS ? window.TITLE_HELP_DESCRIPTIONS[fullTitle] : '');
        if (typeof window.updatePageTitleWithHelp === 'function') {
            window.updatePageTitleWithHelp('page-settings', fullTitle, tabDesc);
        } else if (titleHeader) {
            titleHeader.innerHTML = `<span class="page-title-text">${fullTitle}</span> <button class="title-help-btn" type="button" data-title="${fullTitle}" data-desc="${tabDesc}">?</button>`;
            titleHeader.classList.remove('title-hidden');
        }
        if (!sidebar || !content) return;

        // Update active class on buttons
        sidebar.querySelectorAll('.tool-nav-btn').forEach(btn => {
            if (btn.dataset.settingTab === tabId) {
                btn.classList.add('active');
            } else {
                btn.classList.remove('active');
            }
        });

        // Update active class on panes
        content.querySelectorAll('.tool-pane').forEach(pane => {
            if (pane.id === `setting-tab-${tabId}`) {
                pane.classList.add('active');
                // Ensure subnav menu and header are visible, and any subpages hidden
                const subnav = pane.querySelector('.settings-subnav-menu');
                const tabHeader = pane.querySelector('.tool-header');
                if (subnav) subnav.style.display = '';
                if (tabHeader) tabHeader.style.display = '';
                pane.querySelectorAll('.setting-subpage').forEach(page => {
                    page.style.display = 'none';
                    page.classList.remove('active');
                });
            } else {
                pane.classList.remove('active');
            }
        });

        const bottomNav = document.querySelector('#page-settings .settings-bottom-nav');
        if (bottomNav) bottomNav.classList.remove('show-setting-back');

        // Trigger scroll to content area on mobile with smooth sliding animation
        const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
        if (isMobile) {
            const layout = document.querySelector('#page-settings .tools-split-layout');
            if (layout) {
                layout.scrollTo({ left: layout.clientWidth || layout.scrollWidth, behavior: 'smooth' });
            }
        }
    };

    window.switchSettingsTab = window.showSettingTab;
    window.switchSettingTab = window.showSettingTab;

    window.showSettingSubTab = function(tabId, subPageId) {
        const pane = document.getElementById(`setting-tab-${tabId}`);
        if (!pane) return;

        // Hide sub-navigation menu and main tab header
        const subnav = pane.querySelector('.settings-subnav-menu');
        const tabHeader = pane.querySelector('.tool-header');
        if (subnav) subnav.style.display = 'none';
        if (tabHeader) tabHeader.style.display = 'none';

        // Hide all subpages in this tab
        pane.querySelectorAll('.setting-subpage').forEach(page => {
            page.style.display = 'none';
            page.classList.remove('active');
        });

        // Show the selected subpage
        const targetPage = document.getElementById(`setting-subpage-${subPageId}`);
        if (targetPage) {
            targetPage.style.display = 'block';
            targetPage.classList.add('active');

            let subTitle = '';
            let subDesc = '';
            const tEl = targetPage.querySelector('.setting-subpage-title');
            if (tEl) {
                const clone = tEl.cloneNode(true);
                const inClone = clone.querySelector('.title-help-btn');
                if (inClone) inClone.remove();
                subTitle = clone.textContent.trim();
            }
            const pEl = targetPage.querySelector('.setting-subpage-desc');
            if (pEl) subDesc = pEl.textContent.trim();
            if (typeof window.updatePageTitleWithHelp === 'function') {
                window.updatePageTitleWithHelp('page-settings', subTitle ? `Settings - ${subTitle}` : 'Settings', subDesc);
            }

            if (subPageId === 'board-size') {
                const previewBoard = document.getElementById('preview-board');
                const sizes = (window.userSettings && window.userSettings.board_sizes) ? window.userSettings.board_sizes : { '4x4': 82 };
                if (previewBoard) {
                    previewBoard.style.setProperty('--cell-size', `${sizes['4x4'] || 82}px`);
                }
            }
        }

        const bottomNav = document.querySelector('#page-settings .settings-bottom-nav');
        if (bottomNav) bottomNav.classList.add('show-setting-back');

        // Scroll content area to top
        const toolsContent = document.querySelector('#page-settings .tools-content');
        if (toolsContent) toolsContent.scrollTop = 0;
    };

    window.backToSettingSubMenu = function(tabId) {
        const pane = document.getElementById(`setting-tab-${tabId}`);
        if (!pane) return;

        // Hide all subpages in this tab
        pane.querySelectorAll('.setting-subpage').forEach(page => {
            page.style.display = 'none';
            page.classList.remove('active');
        });

        // Show subnav menu and tab tool-header
        const subnav = pane.querySelector('.settings-subnav-menu');
        const tabHeader = pane.querySelector('.tool-header');
        if (subnav) subnav.style.display = '';
        if (tabHeader) tabHeader.style.display = '';

        const sidebar = document.querySelector('#page-settings .tools-sidebar');
        const activeBtn = sidebar ? sidebar.querySelector(`.tool-nav-btn[data-setting-tab="${tabId}"]`) : null;
        let tabTitle = '';
        if (activeBtn) {
            const titleEl = activeBtn.querySelector('.tool-btn-title');
            if (titleEl) tabTitle = titleEl.textContent.trim();
        }
        if (typeof window.updatePageTitleWithHelp === 'function') {
            const descEl = pane ? pane.querySelector('.tool-header p') : null;
            const tabDesc = descEl ? descEl.textContent.trim() : '';
            window.updatePageTitleWithHelp('page-settings', tabTitle ? `Settings - ${tabTitle}` : 'Settings', tabDesc);
        }

        const bottomNav = document.querySelector('#page-settings .settings-bottom-nav');
        if (bottomNav) bottomNav.classList.remove('show-setting-back');

        // Reset scroll position
        const toolsContent = document.querySelector('#page-settings .tools-content');
        if (toolsContent) toolsContent.scrollTop = 0;
    };

    window.resetSettingsTab = function(immediate = false) {
        if (window._settingsSlideTimeout) {
            clearTimeout(window._settingsSlideTimeout);
            window._settingsSlideTimeout = null;
        }
        const layoutEl = document.querySelector('#page-settings .tools-split-layout');
        const sidebar = document.querySelector('#page-settings .tools-sidebar');
        const content = document.querySelector('#page-settings .tools-content');
        const titleHeader = document.querySelector('#page-settings .page-title-header');
        if (typeof window.updatePageTitleWithHelp === 'function') {
            window.updatePageTitleWithHelp('page-settings', 'Settings', 'Customize your game appearance, audio, and gameplay preferences.');
        } else if (titleHeader) {
            titleHeader.innerHTML = '<span class="page-title-text">Settings</span> <button class="title-help-btn" type="button" data-title="Settings" data-desc="Customize your game appearance, audio, and gameplay preferences.">?</button>';
            titleHeader.classList.remove('title-hidden');
        }

        const resetPanes = () => {
            if (sidebar) sidebar.querySelectorAll('.tool-nav-btn').forEach(btn => btn.classList.remove('active'));
            if (content) {
                content.querySelectorAll('.tool-pane').forEach(pane => {
                    pane.classList.remove('active');
                    const subnav = pane.querySelector('.settings-subnav-menu');
                    const tabHeader = pane.querySelector('.tool-header');
                    if (subnav) subnav.style.display = '';
                    if (tabHeader) tabHeader.style.display = '';
                    pane.querySelectorAll('.setting-subpage').forEach(page => {
                        page.style.display = 'none';
                        page.classList.remove('active');
                    });
                });
            }
            const bottomNav = document.querySelector('#page-settings .settings-bottom-nav');
            if (bottomNav) bottomNav.classList.remove('show-setting-back');
        };

        if (immediate) {
            if (layoutEl) layoutEl.scrollLeft = 0;
            resetPanes();
            return;
        }

        if (layoutEl) {
            layoutEl.scrollTo({ left: 0, behavior: 'smooth' });
        }

        window._settingsSlideTimeout = setTimeout(() => {
            resetPanes();
            window._settingsSlideTimeout = null;
        }, 320);
    };

    function setupSettingsNavigation() {
        const sidebar = document.querySelector('#page-settings .tools-sidebar');
        if (!sidebar) return;

        sidebar.addEventListener('click', (e) => {
            const btn = e.target.closest('.tool-nav-btn');
            if (!btn) return;

            const tabId = btn.dataset.settingTab;
            if (tabId) {
                window.showSettingTab(tabId);
            }
        });

        // Mobile Back button inside settings content with smooth sliding effect
        const settingsBackBtn = document.getElementById('settings-mobile-back-btn');
        if (settingsBackBtn) {
            settingsBackBtn.addEventListener('click', () => {
                const activePane = document.querySelector('#page-settings .tool-pane.active');
                if (activePane) {
                    const activeSubpage = activePane.querySelector('.setting-subpage.active');
                    if (activeSubpage && activeSubpage.style.display !== 'none') {
                        const tabId = activePane.id.replace('setting-tab-', '');
                        window.backToSettingSubMenu(tabId);
                        return;
                    }
                }
                if (typeof window.resetSettingsTab === 'function') {
                    window.resetSettingsTab(false);
                } else {
                    const layoutEl = document.querySelector('#page-settings .tools-split-layout');
                    if (layoutEl) {
                        layoutEl.scrollTo({ left: 0, behavior: 'smooth' });
                    }
                }
            });
        }

        // Mobile Layout snapping on navigation (immediate reset)
        const settingsPage = document.getElementById('page-settings');
        if (settingsPage) {
            let wasActive = settingsPage.classList.contains('active');
            const observer = new MutationObserver(() => {
                const isActive = settingsPage.classList.contains('active');
                if (isActive && !wasActive) {
                    if (window._navigatingViaDefPopup) {
                        wasActive = isActive;
                        return;
                    }
                    const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
                    if (isMobile && typeof window.resetSettingsTab === 'function') {
                        window.resetSettingsTab(true);
                    }
                }
                wasActive = isActive;
            });
            observer.observe(settingsPage, {
                attributes: true,
                attributeFilter: ['class']
            });
        }


        // Mobile touch swipe handling for sliding back to settings list
        const settingsContent = document.querySelector('#page-settings .tools-content');
        const settingsSidebar = document.querySelector('#page-settings .tools-sidebar');
        if (settingsContent && settingsSidebar) {
            let touchStartX = 0;
            let touchStartY = 0;
            settingsContent.addEventListener('touchstart', (e) => {
                touchStartX = e.changedTouches[0].screenX;
                touchStartY = e.changedTouches[0].screenY;
            }, { passive: true });
            
            settingsContent.addEventListener('touchend', (e) => {
                const touchEndX = e.changedTouches[0].screenX;
                const touchEndY = e.changedTouches[0].screenY;
                const diffX = touchEndX - touchStartX;
                const diffY = touchEndY - touchStartY;
                
                // If swiped right (diffX > 80) and horizontal movement was dominant
                if (diffX > 80 && Math.abs(diffX) > Math.abs(diffY)) {
                    if (typeof window.resetSettingsTab === 'function') {
                        window.resetSettingsTab();
                    } else {
                        const layoutEl = document.querySelector('#page-settings .tools-split-layout');
                        if (layoutEl) layoutEl.scrollTo({ left: 0, behavior: 'smooth' });
                    }
                }
            }, { passive: true });
        }

        // Mobile swipe up on "Settings" title to make it disappear
        const titleHeader = document.querySelector('#page-settings .page-title-header');
        if (titleHeader) {
            let titleTouchStartY = 0;
            let titleTouchStartX = 0;
            let isTitleTracking = false;

            titleHeader.addEventListener('touchstart', (e) => {
                const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
                if (!isMobile) return;

                // Only enable swipe-up to disappear when a tab is selected
                const activeBtn = document.querySelector('#page-settings .tools-sidebar .tool-nav-btn.active');
                const activePane = document.querySelector('#page-settings .tools-content .tool-pane.active');
                if (!activeBtn && !activePane) return;

                if (e.touches && e.touches.length === 1) {
                    titleTouchStartY = e.touches[0].clientY;
                    titleTouchStartX = e.touches[0].clientX;
                    isTitleTracking = true;
                }
            }, { passive: true });

            titleHeader.addEventListener('touchmove', (e) => {
                if (!isTitleTracking) return;
                if (!e.touches || e.touches.length !== 1) return;

                const diffY = e.touches[0].clientY - titleTouchStartY;
                const diffX = Math.abs(e.touches[0].clientX - titleTouchStartX);

                // If swiped up (diffY < -15px) and vertical movement is dominant
                if (diffY < -15 && Math.abs(diffY) > diffX) {
                    isTitleTracking = false;
                    titleHeader.classList.add('title-hidden');
                }
            }, { passive: true });

            titleHeader.addEventListener('touchend', (e) => {
                if (!isTitleTracking) return;
                isTitleTracking = false;
                if (e.changedTouches && e.changedTouches.length === 1) {
                    const diffY = e.changedTouches[0].clientY - titleTouchStartY;
                    const diffX = Math.abs(e.changedTouches[0].clientX - titleTouchStartX);
                    if (diffY < -15 && Math.abs(diffY) > diffX) {
                        titleHeader.classList.add('title-hidden');
                    }
                }
            }, { passive: true });
        }

        // Mobile swipe down from the top edge to restore "Settings" title if hidden
        if (settingsPage) {
            let pageTouchStartY = 0;
            let pageTouchStartX = 0;
            let isPageTopTracking = false;

            settingsPage.addEventListener('touchstart', (e) => {
                const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
                if (!isMobile) return;

                const th = document.querySelector('#page-settings .page-title-header');
                if (!th || !th.classList.contains('title-hidden')) return;

                if (e.touches && e.touches.length === 1) {
                    const touchY = e.touches[0].clientY;
                    const pageRect = settingsPage.getBoundingClientRect();
                    if (touchY - pageRect.top <= 70) {
                        pageTouchStartY = touchY;
                        pageTouchStartX = e.touches[0].clientX;
                        isPageTopTracking = true;
                    }
                }
            }, { passive: true });

            settingsPage.addEventListener('touchmove', (e) => {
                if (!isPageTopTracking) return;
                if (!e.touches || e.touches.length !== 1) return;

                const diffY = e.touches[0].clientY - pageTouchStartY;
                const diffX = Math.abs(e.touches[0].clientX - pageTouchStartX);

                // Swiping down (diffY > 15px) restores the title
                if (diffY > 15 && diffY > diffX) {
                    isPageTopTracking = false;
                    const th = document.querySelector('#page-settings .page-title-header');
                    if (th) th.classList.remove('title-hidden');
                }
            }, { passive: true });

            settingsPage.addEventListener('touchend', () => {
                isPageTopTracking = false;
            }, { passive: true });
        }
    }

    // Mobile settings visibility (3D Cube Scale is now adjustable on mobile devices too)
    function applyMobileSettingsVisibility() {
        const cubeScalePanel = document.getElementById('setting-panel-cube-scale');
        if (cubeScalePanel) {
            cubeScalePanel.style.display = '';
        }
    }
    window.addEventListener('resize', applyMobileSettingsVisibility);
    applyMobileSettingsVisibility();

    // Initialize navigation
    setupSettingsNavigation();

    window.loadSettings = loadSettings;
    window.applySettings = applySettings;
    window.applyTheme = applyTheme;
    window.applyAllSettingsImmediate = applyAllSettingsImmediate;
    window.loadCachedSettings = loadCachedSettings;
    window.getSettingsStorageKey = getSettingsStorageKey;
    window.resetSettingsToDefault = function() { applySettings({}); };
    window.applyMobileSettingsVisibility = applyMobileSettingsVisibility;
})();
