// Leaderboard Logic

document.addEventListener('DOMContentLoaded', () => {
    // Only init if leaderboard page exists
    if (!document.getElementById('page-leaderboards')) return;

    // Default State
    let currentPeriod = 'day';
    let currentFilters = {
        game_type: 'all',
        board_dimensions: 'all',
        time_limit: 'all'
    };
    let leaderboardData = null; // Cache

    // -- HTML Structure Injection --
    // We will inject the UI structure here to keep index.html cleaner or just for modularity
    const leaderboardPage = document.getElementById('page-leaderboards');
    leaderboardPage.innerHTML = `
        <div class="leaderboard-container">
            <div class="lb-header">
                <h2>LEADERBOARDS</h2>
                <div class="lb-tabs">
                    <button class="lb-tab active" data-period="day">DAY</button>
                    <button class="lb-tab" data-period="week">WEEK</button>
                    <button class="lb-tab" data-period="month">MONTH</button>
                    <button class="lb-tab" data-period="year">YEAR</button>
                    <button class="lb-tab" data-period="all">ALL-TIME</button>
                </div>
            </div>

            <div class="lb-controls-row">
                <div class="lb-filters">
                    <select id="lb-filter-game">
                        <option value="all">All Game Types</option>
                        <option value="accumulative">Accumulative</option>
                        <option value="3d">Cube</option>
                        <option value="fcfs">First Come First Serve</option>
                        <option value="split">Split Points</option>
                    </select>
                    <select id="lb-filter-dims">
                        <option value="all">All Sizes</option>
                        <option value="4x4">4x4</option>
                        <option value="4x6">4x6</option>
                        <option value="5x7">5x7</option>
                        <option value="6x8">6x8</option>
                        <option value="3x3x3">3x3x3 Cube</option>
                    </select>
                    <select id="lb-filter-time">
                        <option value="all">All Time Lengths</option>
                        <option value="45">45s Blitz</option>
                        <option value="180">3m Standard</option>
                        <option value="300">5m Speed</option>
                        <option value="600">10m Relaxed</option>
                    </select>
                </div>
                
                <div class="lb-search">
                    <div class="lb-search-input-wrap">
                        <input type="search" id="lb-search-input" name="lb_player_q" placeholder="Search Player..." autocomplete="one-time-code" autocorrect="off" autocapitalize="none" spellcheck="false" data-lpignore="true" data-1p-ignore="true" data-form-type="other" aria-autocomplete="none">
                        <div id="lb-friends-dropdown" class="friends-invite-dropdown hidden" role="listbox"></div>
                    </div>
                    <button type="button" id="lb-find-user-btn" class="lb-search-btn">FIND USER</button>
                    <button type="button" id="lb-find-me-btn" class="lb-search-btn">FIND ME</button>
                </div>
            </div>

            <div id="lb-content-area" class="lb-grid">
                <!-- Grid of Cards (Best Score, Best Word, etc.) -->
                <div class="lb-loading">Loading rankings...</div>
            </div>
            
            <div class="lb-attribution">
                * Leaderboards update in real-time. Only non-24h and non-multiplayer Subanagrams rooms are tracked.
            </div>

            <!-- Mobile Vertical Scroller Track & Thumb -->
            <div id="lb-mobile-scrollbar-track" class="lb-mobile-scrollbar-track">
                <div id="lb-mobile-scrollbar-thumb" class="lb-mobile-scrollbar-thumb"></div>
            </div>
        </div>
    `;

    // Filter Configurations and Cascading Logic
    const allGameTypes = [
        { value: 'all', text: 'All Game Types' },
        { value: 'accumulative', text: 'Accumulative' },
        { value: '3d', text: 'Cube' },
        { value: 'fcfs', text: 'First Come First Serve' },
        { value: 'split', text: 'Split Points' }
    ];

    const allDims = [
        { value: 'all', text: 'All Sizes' },
        { value: '4x4', text: '4x4' },
        { value: '4x6', text: '4x6' },
        { value: '5x7', text: '5x7' },
        { value: '6x8', text: '6x8' },
        { value: '3x3x3', text: '3x3x3 Cube' }
    ];

    const allTimes = [
        { value: 'all', text: 'All Time Lengths' },
        { value: '45', text: '45s Blitz' },
        { value: '180', text: '3m Standard' },
        { value: '300', text: '5m Speed' },
        { value: '600', text: '10m Relaxed' }
    ];

    const modeConfig = {
        'all': {
            dims: ['4x4', '4x6', '5x7', '6x8', '3x3x3'],
            times: ['45', '180', '300', '600']
        },
        'accumulative': {
            dims: ['4x4', '4x6', '5x7', '6x8'],
            times: ['45', '180', '600']
        },
        'fcfs': {
            dims: ['4x4', '4x6', '5x7', '6x8'],
            times: ['45', '180']
        },
        'split': {
            dims: ['4x4', '4x6', '5x7', '6x8'],
            times: ['45', '180']
        },
        '3d': {
            dims: ['3x3x3'],
            times: ['180', '300', '600']
        }
    };

    function updateFilterDropdowns(source = 'game') {
        const gameSelect = document.getElementById('lb-filter-game');
        const dimsSelect = document.getElementById('lb-filter-dims');
        const timeSelect = document.getElementById('lb-filter-time');
        if (!gameSelect || !dimsSelect || !timeSelect) return;

        let selectedGame = gameSelect.value;
        let selectedDim = dimsSelect.value;
        let selectedTime = timeSelect.value;

        if (source === 'dims') {
            if (selectedDim === '3x3x3') {
                if (selectedGame !== '3d' && selectedGame !== 'all') {
                    selectedGame = '3d';
                    gameSelect.value = '3d';
                }
            } else if (selectedDim !== 'all') {
                if (selectedGame === '3d') {
                    selectedGame = 'all';
                    gameSelect.value = 'all';
                }
            }
        } else if (source === 'time') {
            if (selectedTime === '300') {
                if (selectedGame !== '3d' && selectedGame !== 'all') {
                    selectedGame = '3d';
                    gameSelect.value = '3d';
                }
            } else if (selectedTime === '45') {
                if (selectedGame === '3d') {
                    selectedGame = 'all';
                    gameSelect.value = 'all';
                }
            }
        }

        const cfg = modeConfig[selectedGame] || modeConfig['all'];

        // Determine allowed game modes if dimension or time was changed
        let allowedGames = ['all', 'accumulative', '3d', 'fcfs', 'split'];
        if (selectedDim === '3x3x3' || selectedTime === '300') {
            allowedGames = ['all', '3d'];
        } else if (selectedDim !== 'all') {
            allowedGames = ['all', 'accumulative', 'fcfs', 'split'];
        }
        if (selectedTime === '45') {
            allowedGames = allowedGames.filter(g => g !== '3d');
        } else if (selectedTime === '600') {
            allowedGames = allowedGames.filter(g => g !== 'fcfs' && g !== 'split');
        }

        if (source !== 'game') {
            const currentG = gameSelect.value;
            gameSelect.innerHTML = allGameTypes
                .filter(g => g.value === 'all' || allowedGames.includes(g.value))
                .map(g => `<option value="${g.value}">${g.text}</option>`)
                .join('');
            if (allowedGames.includes(currentG) || currentG === 'all') {
                gameSelect.value = currentG;
            } else {
                gameSelect.value = 'all';
            }
        }

        // Rebuild Dims select
        const allowedDims = cfg.dims;
        const currentDim = dimsSelect.value;
        dimsSelect.innerHTML = '<option value="all">All Sizes</option>' + 
            allDims
                .filter(d => d.value !== 'all' && allowedDims.includes(d.value))
                .map(d => `<option value="${d.value}">${d.text}</option>`)
                .join('');
        if (allowedDims.includes(currentDim) || currentDim === 'all') {
            dimsSelect.value = currentDim;
        } else {
            dimsSelect.value = 'all';
        }

        // Rebuild Time select
        const allowedTimes = cfg.times;
        const currentTime = timeSelect.value;
        timeSelect.innerHTML = '<option value="all">All Time Lengths</option>' + 
            allTimes
                .filter(t => t.value !== 'all' && allowedTimes.includes(t.value))
                .map(t => `<option value="${t.value}">${t.text}</option>`)
                .join('');
        if (allowedTimes.includes(currentTime) || currentTime === 'all') {
            timeSelect.value = currentTime;
        } else {
            timeSelect.value = 'all';
        }

        currentFilters.game_type = gameSelect.value;
        currentFilters.board_dimensions = dimsSelect.value;
        currentFilters.time_limit = timeSelect.value;
    }

    // -- Event Listeners --

    // Tabs
    const tabs = leaderboardPage.querySelectorAll('.lb-tab');
    tabs.forEach(tab => {
        tab.addEventListener('click', () => {
            tabs.forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            currentPeriod = tab.dataset.period;
            fetchLeaderboard();
        });
    });

    // Filters
    document.getElementById('lb-filter-game').addEventListener('change', () => {
        updateFilterDropdowns('game');
        fetchLeaderboard();
    });
    document.getElementById('lb-filter-dims').addEventListener('change', () => {
        updateFilterDropdowns('dims');
        fetchLeaderboard();
    });
    document.getElementById('lb-filter-time').addEventListener('change', () => {
        updateFilterDropdowns('time');
        fetchLeaderboard();
    });

    // Search Controls: only trigger on FIND USER / FIND ME / Enter key
    const searchInput = document.getElementById('lb-search-input');
    const findUserBtn = document.getElementById('lb-find-user-btn');
    const findMeBtn = document.getElementById('lb-find-me-btn');

    function preserveScreenPosition(callback) {
        const pageLb = document.getElementById('page-leaderboards');
        const prevPageScroll = pageLb ? pageLb.scrollTop : 0;
        const prevWinScroll = window.scrollY || document.documentElement.scrollTop || 0;

        callback();

        // Lock scroll position on mobile / desktop
        if (pageLb) pageLb.scrollTop = prevPageScroll;
        window.scrollTo(0, prevWinScroll);
        requestAnimationFrame(() => {
            if (pageLb) pageLb.scrollTop = prevPageScroll;
            window.scrollTo(0, prevWinScroll);
        });
    }

    function executeFindUser(e) {
        if (e) {
            e.preventDefault();
            e.stopPropagation();
        }
        preserveScreenPosition(() => {
            const query = searchInput ? searchInput.value.trim().toLowerCase() : '';
            highlightRows(query);
        });
    }

    function executeFindMe(e) {
        if (e) {
            e.preventDefault();
            e.stopPropagation();
        }
        let user = '';
        if (window.currentUser) {
            if (typeof window.currentUser === 'object' && window.currentUser.username) {
                user = window.currentUser.username;
            } else if (typeof window.currentUser === 'string') {
                user = window.currentUser;
            }
        }
        if (!user && window.user && window.user.username) {
            user = window.user.username;
        }
        if (!user) {
            try {
                const stored = localStorage.getItem('morpheme_username') || sessionStorage.getItem('username');
                if (stored) user = stored;
            } catch (e) {}
        }

        if (user) {
            if (searchInput) searchInput.value = user;
            preserveScreenPosition(() => {
                highlightRows(user.toLowerCase());
            });
        } else {
            alert("Please log in to use FIND ME.");
        }
    }

    if (findUserBtn) {
        findUserBtn.addEventListener('click', executeFindUser);
    }
    if (findMeBtn) {
        findMeBtn.addEventListener('click', executeFindMe);
    }

    // Friends Dropdown for Leaderboard Username Search
    let lbFriendsCache = null;
    let isFetchingLbFriends = false;
    let lbJustSelected = false;
    let lbDropdownState = { matches: [], selectedIndex: -1, query: '' };

    function escapeHtmlLb(str) {
        if (!str) return '';
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }

    async function fetchLbFriendsList(force = false) {
        if (lbFriendsCache !== null && !force) return lbFriendsCache;
        if (isFetchingLbFriends) return lbFriendsCache || [];
        isFetchingLbFriends = true;
        try {
            const res = await fetch('/api/friends/list');
            if (res.ok) {
                const data = await res.json();
                lbFriendsCache = data.friends || [];
                return lbFriendsCache;
            } else if (res.status === 401) {
                lbFriendsCache = null;
                return null;
            }
        } catch (e) {
            console.warn('[leaderboard] Failed to fetch friends list:', e);
        } finally {
            isFetchingLbFriends = false;
        }
        return lbFriendsCache || [];
    }

    function filterLbFriends(friends, query) {
        if (friends === null) return null;
        if (!Array.isArray(friends)) return [];
        if (!query) return friends;
        const qLower = query.toLowerCase();
        return friends.filter(f => (f.username || '').toLowerCase().startsWith(qLower));
    }

    function hideLbFriendsDropdown() {
        const dropdown = document.getElementById('lb-friends-dropdown');
        if (dropdown) {
            dropdown.classList.add('hidden');
            dropdown.innerHTML = '';
        }
        lbDropdownState.matches = [];
        lbDropdownState.selectedIndex = -1;
        lbDropdownState.query = '';
    }

    function renderLbFriendsDropdown(friends, query, selectedIdx = 0) {
        const dropdown = document.getElementById('lb-friends-dropdown');
        if (!dropdown) return;

        if (friends === null) {
            dropdown.innerHTML = `<div class="friends-dropdown-empty">Please log in to view your friends list.</div>`;
            dropdown.classList.remove('hidden');
            lbDropdownState.matches = [];
            lbDropdownState.selectedIndex = -1;
            return;
        }

        if (friends.length === 0) {
            const emptyMessage = query
                ? `No friends starting with "<strong>${escapeHtmlLb(query)}</strong>"`
                : 'No friends found on your list.';
            dropdown.innerHTML = `
                <div class="friends-dropdown-header"><span>Friends (0)</span></div>
                <div class="friends-dropdown-empty">${emptyMessage}</div>
            `;
            dropdown.classList.remove('hidden');
            lbDropdownState.matches = [];
            lbDropdownState.selectedIndex = -1;
            return;
        }

        lbDropdownState.matches = friends;
        lbDropdownState.selectedIndex = Math.max(0, Math.min(selectedIdx, friends.length - 1));
        lbDropdownState.query = query;

        const itemsHtml = friends.map((friend, idx) => {
            const uname = friend.username || '';
            const qLen = query ? query.length : 0;
            let nameHtml;
            if (qLen > 0 && uname.toLowerCase().startsWith(query.toLowerCase())) {
                nameHtml = `<strong>${escapeHtmlLb(uname.slice(0, qLen))}</strong>${escapeHtmlLb(uname.slice(qLen))}`;
            } else {
                nameHtml = escapeHtmlLb(uname);
            }
            const initial = uname ? uname[0].toUpperCase() : '?';
            const avatarStyle = friend.avatar_url ? `style="background-image: url('${friend.avatar_url}');"` : '';
            const flagHtml = window.getFlagHtml ? window.getFlagHtml(friend.country_flag) : (friend.country_flag || '');
            const onlineDot = friend.is_online ? '<span class="friends-dropdown-online" title="Online"></span>' : '';

            return `
                <div class="friends-dropdown-item ${idx === lbDropdownState.selectedIndex ? 'active' : ''}" data-index="${idx}" role="option">
                    <div class="friends-dropdown-avatar" ${avatarStyle}>${friend.avatar_url ? '' : initial}</div>
                    ${flagHtml ? `<span class="friends-dropdown-flag">${flagHtml}</span>` : ''}
                    <span class="friends-dropdown-name">${nameHtml}</span>
                    ${onlineDot}
                </div>
            `;
        }).join('');

        dropdown.innerHTML = `
            <div class="friends-dropdown-header"><span>Friends (${friends.length})</span></div>
            <div class="friends-dropdown-list">${itemsHtml}</div>
        `;
        dropdown.classList.remove('hidden');

        const activeItem = dropdown.querySelector(`.friends-dropdown-item[data-index="${lbDropdownState.selectedIndex}"]`);
        if (activeItem) {
            const itemTop = activeItem.offsetTop;
            const itemBottom = itemTop + activeItem.offsetHeight;
            if (itemTop < dropdown.scrollTop) {
                dropdown.scrollTop = itemTop;
            } else if (itemBottom > dropdown.scrollTop + dropdown.clientHeight) {
                dropdown.scrollTop = itemBottom - dropdown.clientHeight;
            }
        }
    }

    function updateLbDropdownSelection(newIdx) {
        const dropdown = document.getElementById('lb-friends-dropdown');
        if (!dropdown || lbDropdownState.matches.length === 0) return;
        const count = lbDropdownState.matches.length;
        const clamped = ((newIdx % count) + count) % count;
        lbDropdownState.selectedIndex = clamped;

        const items = dropdown.querySelectorAll('.friends-dropdown-item');
        items.forEach((el, i) => {
            el.classList.toggle('active', i === clamped);
        });
        const activeItem = items[clamped];
        if (activeItem) {
            const itemTop = activeItem.offsetTop;
            const itemBottom = itemTop + activeItem.offsetHeight;
            if (itemTop < dropdown.scrollTop) {
                dropdown.scrollTop = itemTop;
            } else if (itemBottom > dropdown.scrollTop + dropdown.clientHeight) {
                dropdown.scrollTop = itemBottom - dropdown.clientHeight;
            }
        }
    }

    function selectLbFriendItem(friend) {
        if (!friend || !friend.username || !searchInput) return;
        lbJustSelected = true;
        searchInput.value = friend.username;
        hideLbFriendsDropdown();
        executeFindUser();
    }

    async function showLbDropdownWithMatches(forceFetch = false) {
        if (!searchInput) return;
        const query = searchInput.value.trim();
        const friends = await fetchLbFriendsList(forceFetch);
        const filtered = filterLbFriends(friends, query);
        renderLbFriendsDropdown(filtered, query, 0);
    }

    const lbDropdown = document.getElementById('lb-friends-dropdown');
    if (searchInput && lbDropdown) {
        searchInput.addEventListener('focus', () => {
            if (lbJustSelected) {
                lbJustSelected = false;
                return;
            }
            showLbDropdownWithMatches(true);
        });

        searchInput.addEventListener('click', () => {
            if (lbJustSelected) {
                lbJustSelected = false;
                return;
            }
            showLbDropdownWithMatches(true);
        });

        searchInput.addEventListener('input', () => {
            lbJustSelected = false;
            showLbDropdownWithMatches(false);
        });

        searchInput.addEventListener('keydown', (e) => {
            if (lbDropdown.classList.contains('hidden')) {
                if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                    e.preventDefault();
                    showLbDropdownWithMatches(true);
                } else if (e.key === 'Enter') {
                    e.preventDefault();
                    executeFindUser(e);
                }
                return;
            }

            if (e.key === 'ArrowDown') {
                e.preventDefault();
                updateLbDropdownSelection(lbDropdownState.selectedIndex + 1);
            } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                updateLbDropdownSelection(lbDropdownState.selectedIndex - 1);
            } else if (e.key === 'Enter') {
                e.preventDefault();
                if (lbDropdownState.matches && lbDropdownState.matches.length > 0 && lbDropdownState.selectedIndex >= 0) {
                    const sel = lbDropdownState.matches[lbDropdownState.selectedIndex];
                    if (sel) {
                        selectLbFriendItem(sel);
                        return;
                    }
                }
                hideLbFriendsDropdown();
                executeFindUser(e);
            } else if (e.key === 'Escape') {
                e.preventDefault();
                hideLbFriendsDropdown();
            } else if (e.key === 'Tab') {
                if (lbDropdownState.matches && lbDropdownState.matches.length > 0 && lbDropdownState.selectedIndex >= 0) {
                    const sel = lbDropdownState.matches[lbDropdownState.selectedIndex];
                    if (sel) {
                        e.preventDefault();
                        selectLbFriendItem(sel);
                    }
                } else {
                    hideLbFriendsDropdown();
                }
            }
        });

        let lbTouchStartY = 0;
        let lbIsTouchScroll = false;

        lbDropdown.addEventListener('touchstart', (e) => {
            if (e.touches && e.touches[0]) {
                lbTouchStartY = e.touches[0].clientY;
                lbIsTouchScroll = false;
            }
        }, { passive: true });

        lbDropdown.addEventListener('touchmove', (e) => {
            if (e.touches && e.touches[0] && Math.abs(e.touches[0].clientY - lbTouchStartY) > 8) {
                lbIsTouchScroll = true;
            }
        }, { passive: true });

        lbDropdown.addEventListener('touchend', (e) => {
            if (lbIsTouchScroll) return;
            const item = e.target.closest('.friends-dropdown-item');
            if (item) {
                const idx = parseInt(item.dataset.index, 10);
                if (!isNaN(idx) && lbDropdownState.matches[idx]) {
                    e.preventDefault();
                    selectLbFriendItem(lbDropdownState.matches[idx]);
                }
            }
        });

        lbDropdown.addEventListener('click', (e) => {
            const item = e.target.closest('.friends-dropdown-item');
            if (item) {
                const idx = parseInt(item.dataset.index, 10);
                if (!isNaN(idx) && lbDropdownState.matches[idx]) {
                    selectLbFriendItem(lbDropdownState.matches[idx]);
                }
            }
        });

        document.addEventListener('pointerdown', (e) => {
            if (!lbDropdown.classList.contains('hidden')) {
                if (!searchInput.contains(e.target) && !lbDropdown.contains(e.target)) {
                    hideLbFriendsDropdown();
                }
            }
        });
    }

    // -- Functions --

    async function fetchLeaderboard() {
        const contentArea = document.getElementById('lb-content-area');
        contentArea.innerHTML = '<div class="lb-loading">Fetching data...</div>';

        try {
            const params = new URLSearchParams({
                period: currentPeriod,
                ...currentFilters
            });

            const response = await fetch(`/api/leaderboard?${params}&t=${Date.now()}`);
            const data = await response.json();

            // Process JSON strings into objects so Replay tool can read them
            const processList = (list) => {
                if (!list) return [];
                return list.map(row => {
                    const r = { ...row };
                    if (r.words_json) {
                        try { r.words = JSON.parse(r.words_json); } catch (e) { }
                    }
                    if (r.board_json) {
                        try { r.board = JSON.parse(r.board_json); } catch (e) { }
                    }
                    // watchRoundHistory expects round_number and game_id
                    // but DB sometimes says round_num or id
                    if (!r.round_number && r.round_num) r.round_number = r.round_num;
                    if (!r.game_id && r.id) r.game_id = r.id;
                    return r;
                });
            };

            data.best_scores = processList(data.best_scores);
            data.best_words = processList(data.best_words);
            data.best_pes = processList(data.best_pes);
            data.best_pcts = processList(data.best_pcts);
            data.best_obscure = processList(data.best_obscure);
            data.best_word_counts = processList(data.best_word_counts);

            leaderboardData = data;

            // SYNC with global replay system
            window.lastRenderedRounds = [
                ...(data.best_scores || []),
                ...(data.best_words || []),
                ...(data.best_pes || []),
                ...(data.best_pcts || []),
                ...(data.best_obscure || []),
                ...(data.best_word_counts || [])
            ];

            renderLeaderboard(data);

        } catch (error) {
            console.error("Leaderboard fetch error:", error);
            contentArea.innerHTML = '<div class="error-msg">Failed to load leaderboards.</div>';
        }
    }

    function renderLeaderboard(data) {
        const contentArea = document.getElementById('lb-content-area');
        contentArea.innerHTML = '';

        const filterGame = document.getElementById('lb-filter-game')?.value || 'all';
        const filterDims = document.getElementById('lb-filter-dims')?.value || 'all';
        const filterTime = document.getElementById('lb-filter-time')?.value || 'all';
        const showType = filterGame === 'all';
        const showDims = filterDims === 'all';
        const showTime = filterTime === 'all';
        const hideMetaCol = !showType && !showDims && !showTime;

        const formatDuration = (sec) => {
            if (!sec && sec !== 0) return '';
            const s = parseInt(sec, 10);
            if (isNaN(s)) return sec;
            return s < 60 ? `${s}s` : (s % 60 === 0 ? `${s / 60}m` : `${(s / 60).toFixed(1)}m`);
        };

        const renderTypeBadge = (type) => {
            if (!showType || !type) return '';
            const label = type === '3d' ? 'Cube' :
                          type === 'accumulative' ? 'Acc' :
                          type === 'fcfs' ? 'FCFS' :
                          type === 'split' ? 'Split' : type;
            const bg = type === '3d' ? 'rgba(235, 68, 90, 0.2)' :
                       type === 'accumulative' ? 'rgba(56, 128, 255, 0.2)' :
                       type === 'fcfs' ? 'rgba(45, 211, 111, 0.2)' :
                       'rgba(152, 116, 248, 0.2)';
            const color = type === '3d' ? '#eb445a' :
                          type === 'accumulative' ? '#3880ff' :
                          type === 'fcfs' ? '#2dd36f' :
                          '#9874f8';
            return `<span style="background:${bg}; color:${color}; padding: 2px 6px; border-radius: 4px; font-size: 0.6rem; font-weight: 800; text-transform: uppercase; vertical-align: middle; display: inline-block;">${label}</span>`;
        };

        const formatConfigMeta = (dims, sec, gameType = null) => {
            if (hideMetaCol) return '';
            const lines = [];
            const dStr = showDims && dims ? dims : '';
            const dur = showTime ? formatDuration(sec) : '';
            const badge = showType ? renderTypeBadge(gameType) : '';
            if (dStr) lines.push(`<div class="lb-meta-line">${dStr}${dur || badge ? ' ·' : ''}</div>`);
            if (dur) lines.push(`<div class="lb-meta-line">${dur}${badge ? ' ·' : ''}</div>`);
            if (badge) lines.push(`<div class="lb-meta-line">${badge}</div>`);
            return lines.join('');
        };

        const renderMetaTd = (metaStr, fallback = '-') => {
            if (hideMetaCol) return '';
            return `<td class="col-meta">${metaStr || fallback}</td>`;
        };

        createTableCard(contentArea, "Highest Single Round Scores", data.best_scores, (row, i) => {
            return `
                <td class="col-rank">#${i + 1}</td>
                <td class="col-user">
                    ${renderUserLink(row)}
                </td>
                <td class="col-val highlight lb-gold-pts">${row.total_score} pts</td>
                ${renderMetaTd(formatConfigMeta(row.board_dimensions, row.round_duration, row.game_type), '-')}
                <td class="col-date">${formatDate(row.timestamp)}</td>
                <td class="col-action">
                    ${renderReplayBtn(row)}
                </td>
            `;
        });

        createTableCard(contentArea, "Highest Average Score (Min 7 Rounds)", data.avg_scores, (row, i) => {
            return `
                 <td class="col-rank">#${i + 1}</td>
                 <td class="col-user">
                      ${renderUserLink(row)}
                 </td>
                 <td class="col-val highlight">${Math.round(row.avg_score)}</td>
                 <td class="col-meta">${row.games} rounds</td>
                 <td class="col-date">${formatDate(row.last_active)}</td>
                 <td class="col-action"></td>
             `;
        });

        createTableCard(contentArea, "Best Words Played", data.best_words, (row, i) => {
            const metaStr = formatConfigMeta(row.board_dimensions, row.round_duration, row.game_type);
            return `
                <td class="col-rank">#${i + 1}</td>
                <td class="col-user">
                     ${renderUserLink(row)}
                </td>
                <td class="col-val highlight">
                    <div class="lb-val-main">${row.best_word}</div>
                    <div class="lb-val-sub lb-gold-pts">${row.best_word_score} pts</div>
                </td>
                ${renderMetaTd(metaStr, '-')}
                <td class="col-date">${formatDate(row.timestamp)}</td>
                 <td class="col-action">
                    ${renderReplayBtn(row)}
                </td>
            `;
        }, 'card-best-words');

        createTableCard(contentArea, "Highest Efficiency (PE)", data.best_pes, (row, i) => {
            const metaStr = formatConfigMeta(row.board_dimensions, row.round_duration, row.game_type);
            return `
                 <td class="col-rank">#${i + 1}</td>
                 <td class="col-user">
                      ${renderUserLink(row)}
                 </td>
                 <td class="col-val highlight">
                    <div class="lb-val-main">${parseFloat(row.performance_ratio).toFixed(2)}x</div>
                    <div class="lb-val-sub lb-gold-pts">${row.total_score} pts</div>
                 </td>
                 <td class="col-stat">
                    <div class="lb-stat-label">Words Found</div>
                    <div class="lb-stat-val${row.pct_found > 50 ? ' is-high' : ''}">${row.pct_found || 0}%</div>
                 </td>
                 ${renderMetaTd(metaStr, '-')}
                 <td class="col-date">${formatDate(row.timestamp)}</td>
                  <td class="col-action">
                    ${renderReplayBtn(row)}
                </td>
            `;
        }, 'card-efficiency');

        createTableCard(contentArea, "Highest Percentage of Words Found", data.best_pcts, (row, i) => {
            const metaStr = formatConfigMeta(row.board_dimensions, row.round_duration, row.game_type);
            return `
                 <td class="col-rank">#${i + 1}</td>
                 <td class="col-user">
                      ${renderUserLink(row)}
                 </td>
                 <td class="col-val highlight">
                    <div class="lb-val-main${row.pct_found > 50 ? ' is-high' : ''}">${row.pct_found || 0}%</div>
                    <div class="lb-val-sub lb-gold-pts">${row.total_score} pts</div>
                 </td>
                 <td class="col-stat">
                    <div class="lb-stat-label">User Avg</div>
                    <div class="lb-stat-val">${row.avg_pct}%</div>
                 </td>
                 ${renderMetaTd(metaStr, '-')}
                 <td class="col-date">${formatDate(row.timestamp)}</td>
                  <td class="col-action">
                     ${renderReplayBtn(row)}
                 </td>
            `;
        }, 'card-pct-found');

        createTableCard(contentArea, "Highest Avg Percentage of Words Found", data.best_avg_pcts, (row, i) => {
            return `
                 <td class="col-rank">#${i + 1}</td>
                 <td class="col-user">
                      ${renderUserLink(row)}
                 </td>
                 <td class="col-val highlight">${row.avg_pct}%</td>
                 <td class="col-meta">${row.games} games</td>
                 <td class="col-date">-</td>
                 <td class="col-action"></td>
             `;
        });

        createTableCard(contentArea, "Highest number of Hard words found", data.best_obscure, (row, i) => {
            const metaStr = formatConfigMeta(row.board_dimensions, row.round_duration, row.game_type);
            return `
                 <td class="col-rank">#${i + 1}</td>
                 <td class="col-user">
                      ${renderUserLink(row)}
                 </td>
                 <td class="col-val highlight">
                    <div class="lb-val-main">${row.obscure_count}</div>
                    <div class="lb-val-sub lb-gold-pts">${row.total_score} pts</div>
                 </td>
                 ${renderMetaTd(metaStr, '-')}
                 <td class="col-date">${formatDate(row.timestamp)}</td>
                  <td class="col-action">
                     ${renderReplayBtn(row)}
                 </td>
            `;
        }, 'card-hard-words');

        createTableCard(contentArea, "Highest Number of Words Found", data.best_word_counts, (row, i) => {
            const metaStr = formatConfigMeta(row.board_dimensions, row.round_duration, row.game_type);
            return `
                 <td class="col-rank">#${i + 1}</td>
                 <td class="col-user">
                      ${renderUserLink(row)}
                 </td>
                 <td class="col-val highlight">
                    <div class="lb-val-main">${row.word_count}</div>
                    <div class="lb-val-sub lb-gold-pts">${row.total_score} pts</div>
                 </td>
                 ${renderMetaTd(metaStr, '-')}
                 <td class="col-date">${formatDate(row.timestamp)}</td>
                 <td class="col-action">
                     ${renderReplayBtn(row)}
                 </td>
            `;
        }, 'card-word-counts');

        createTableCard(contentArea, "Peak Ratings Achieved", data.best_ratings, (row, i) => {
            const metaStr = formatConfigMeta(row.board_dimensions, row.round_duration, row.game_type);
            return `
                 <td class="col-rank">#${i + 1}</td>
                 <td class="col-user">
                      ${renderUserLink(row)}
                 </td>
                 <td class="col-val highlight" style="color: #409cff;">${row.max_rating}</td> 
                 ${renderMetaTd(metaStr, 'Peak')}
                 <td class="col-date">${formatDate(row.timestamp)}</td>
                 <td class="col-action"></td>
             `;
        }, false);

        createTableCard(contentArea, "Most Games Played", data.most_games, (row, i) => {
            const metaStr = formatConfigMeta(row.board_dimensions, row.round_duration, row.game_type);
            return `
                 <td class="col-rank">#${i + 1}</td>
                 <td class="col-user">
                      ${renderUserLink(row)}
                 </td>
                 <td class="col-val highlight">${row.game_count}</td> 
                 ${renderMetaTd(metaStr, '-')}
                 <td class="col-date">${formatDate(row.last_active)}</td>
                 <td class="col-action"></td>
             `;
        });

        createTableCard(contentArea, "Current Top Rated Active Players", data.current_ratings, (row, i) => {
            const metaStr = formatConfigMeta(row.board_dimensions, row.round_duration, row.game_type);
            return `
                 <td class="col-rank">#${i + 1}</td>
                 <td class="col-user">
                      ${renderUserLink(row)}
                 </td>
                 <td class="col-val highlight">${row.rating}</td>
                 ${renderMetaTd(metaStr, 'Current')}
                 <td class="col-date">${formatDate(row.last_active)}</td>
                 <td class="col-action"></td>
             `;
        });

        // Re-apply search if it exists
        const searchInput = document.getElementById('lb-search-input');
        if (searchInput && searchInput.value.trim()) {
            highlightRows(searchInput.value.trim().toLowerCase());
        }

        if (typeof mobileScrollbarScheduleUpdate === 'function') {
            mobileScrollbarScheduleUpdate();
            setTimeout(mobileScrollbarScheduleUpdate, 50);
            setTimeout(mobileScrollbarScheduleUpdate, 150);
        }
    }

    const LB_TABLE_DESCRIPTIONS = {
        "Highest Single Round Scores": "Ranks the highest raw point totals ever achieved in a single round by any player across all competitive non-24h rooms matching the selected filters (Timeframe, Game Mode, Dimensions, and Round Time). Also displays the date the score was set and the board difficulty.",
        "Highest Average Score (Min 7 Rounds)": "Ranks players by their highest mean (average) score per round across all qualifying competitive rounds played within the selected filters. A minimum of 7 completed rounds is required to qualify so that single lucky boards do not skew long-term averages.",
        "Best Words Played": "Showcases the highest-scoring individual words ever found and submitted by players in competitive play. Point values reflect the word's length, letter/division value (or dynamic tally division), and any applicable Bonus Word or Format premiums.",
        "Highest Efficiency (PE)": "Ranks the most efficient single rounds based on Point Efficiency (PE) percentage—your points scored divided by the total points available on that board (or Actual Score vs. Expected Score ratio). Higher PE indicates extracting a larger share of the board's total scoring potential.",
        "Highest Percentage of Words Found": "Ranks single-round performances where players uncovered the highest percentage of all valid words available on that grid (Words Found / Total Words on Board).",
        "Highest Avg Percentage of Words Found": "Measures long-term board-clearing consistency by ranking players with the highest average percentage of available words found per round across multiple competitive games matching the selected filters.",
        "Highest number of Hard words found": "Tracks the all-time single-round records for uncovering the greatest total number of Hard-difficulty (obscure/rare vocabulary) words on a single board.",
        "Highest Number of Words Found": "Tracks the all-time single-round records for finding the greatest total number of valid words on a single board.",
        "Peak Ratings Achieved": "Chronicles the highest Glicko-2 skill rating ever reached at any point in a player's competitive history for the selected game mode, board dimensions, and round duration.",
        "Most Games Played": "Recognizes the most active and dedicated competitors by total number of completed competitive rounds within the chosen timeframe and game configuration.",
        "Current Top Rated Active Players": "The live competitive ladder ranking the highest-rated active players currently holding a rating in the selected game mode, board dimensions, and round duration."
    };

    function createTableCard(container, title, rows, rowRenderer, customClass = '') {
        if (!rows || rows.length === 0) return;

        const card = document.createElement('div');
        card.className = `lb-card ${customClass}`;

        // Generate Rows
        const tableRows = rows.map((row, index) => {
            return `<tr class="lb-row lb-row-${index}" data-username="${(row.username || '').toLowerCase()}">
                ${rowRenderer(row, index)}
            </tr>`;
        }).join('');

        const desc = (LB_TABLE_DESCRIPTIONS[title] || '').replace(/"/g, '&quot;');
        const helpBtnHtml = desc
            ? ` <button class="title-help-btn" type="button" data-title="${title.replace(/"/g, '&quot;')}" data-desc="${desc}" title="About ${title.replace(/"/g, '&quot;')}" aria-label="About ${title.replace(/"/g, '&quot;')}" style="margin-left: 6px; vertical-align: middle;">?</button>`
            : '';

        card.innerHTML = `
            <div class="lb-card-header" style="display: flex; justify-content: space-between; align-items: center;">
                <div class="lb-card-header-text">${title}${helpBtnHtml}</div>
            </div>
            <div class="lb-table-wrapper">
                <table class="lb-table">
                    <tbody>${tableRows}</tbody>
                </table>
            </div>
        `;

        container.appendChild(card);
    }

    function formatDate(isoStr) {
        if (!isoStr) return '-';
        if (typeof window.formatAppDate === 'function') {
            return window.formatAppDate(isoStr);
        }
        const dateStr = isoStr.includes('Z') || isoStr.includes('+') ? isoStr.replace(' ', 'T') : isoStr.replace(' ', 'T') + 'Z';
        const d = new Date(dateStr);
        if (isNaN(d.getTime())) return isoStr;
        const day = String(d.getDate()).padStart(2, '0');
        const month = String(d.getMonth() + 1).padStart(2, '0');
        const year = d.getFullYear();
        return `${day}/${month}/${year}`;
    }

    function renderUserLink(row) {
        // Colored square logic: use user's rating
        const rating = (row.user_rating !== undefined && row.user_rating !== null && row.user_rating > 0)
            ? row.user_rating
            : ((row.rating !== undefined && row.rating !== null && row.rating > 0) ? row.rating : 1200);

        let color = '#0044ff'; // blue default (1200)
        if (window.getRatingColor) {
            color = window.getRatingColor(rating);
        } else {
            // Fallback if getRatingColor not avail globally yet
            if (rating >= 2400) color = '#e74c3c'; // red
            else if (rating >= 2000) color = '#e67e22'; // orange
            else if (rating >= 1800) color = '#f1c40f'; // yellow
            else if (rating >= 1500) color = '#2ecc71'; // green
            else if (rating >= 1200) color = '#0044ff'; // blue
            else color = '#9b59b6'; // purple/basic
        }

        const shineClass = window.getRatingShineClass ? window.getRatingShineClass(rating) : '';
        const flagHtml = window.getFlagHtml ? window.getFlagHtml(row.country_flag) : (row.country_flag || '');

        return `
            <div class="lb-user-cell" onclick="if (window.showMiniProfile) { window.getSelection()?.removeAllRanges(); window.showMiniProfile('${row.username}'); }">
                <div class="rating-square${shineClass ? ` ${shineClass}` : ''}" onclick="if (window.showMiniProfile) { window.getSelection()?.removeAllRanges(); window.showMiniProfile('${row.username}'); } event.stopPropagation();" style="background-color: ${color}; cursor: pointer; -webkit-tap-highlight-color: transparent; -webkit-touch-callout: none; user-select: none;" title="View Mini-Profile"></div>
                <span class="user-flag" style="-webkit-tap-highlight-color: transparent; -webkit-touch-callout: none; user-select: none;">${flagHtml}</span>
                <span class="username" onclick="if (window.showMiniProfile) { window.getSelection()?.removeAllRanges(); window.showMiniProfile('${row.username}'); } event.stopPropagation();" style="cursor: pointer; -webkit-tap-highlight-color: transparent; -webkit-touch-callout: none; user-select: none;" title="View Mini-Profile">${row.username}</span>
            </div>
        `;
    }

    function renderReplayBtn(row) {
        // Assuming we have window.watchRoundHistory(roomId, roundNum)
        if (!row.room_id || !row.round_number) return '';
        const gameId = row.game_id || row.id || 'null';
        return `
            <button class="lb-replay-btn" title="Watch Replay" 
                onclick="window.openReplayModal('${row.room_id}', ${row.round_number}, ${gameId})">
                ▶
            </button>
        `;
    }

    // Helper to open replay modal specifically (linking to existing logic)
    // We attach this to window so button onclick works
    window.openReplayModal = function (roomId, roundNum, gameId = null) {
        console.log(`Opening replay for ${roomId} - Round ${roundNum} (GameID: ${gameId})`);
        if (window.watchRoundHistory) {
            // Default to interactive replay (false)
            window.watchRoundHistory(roomId, roundNum, false, gameId);
        } else {
            alert("Replay viewer context not loaded. Please ensure you are logged in.");
        }
    };

    function highlightRows(query) {
        const allRows = document.querySelectorAll('.lb-row');
        if (!query) {
            allRows.forEach(row => row.classList.remove('highlight-search'));
            return;
        }

        // 1. Mark matching rows across all tables
        allRows.forEach(row => {
            const u = (row.dataset.username || '').toLowerCase();
            if (u === query) {
                row.classList.add('highlight-search');
            } else {
                row.classList.remove('highlight-search');
            }
        });

        // 2. Position the matching row in the middle of each table card
        const scrollMatchingRows = () => {
            const cards = document.querySelectorAll('.lb-card');
            cards.forEach(card => {
                const matchingRow = card.querySelector('.lb-row.highlight-search');
                const wrapper = card.querySelector('.lb-table-wrapper');
                if (matchingRow && wrapper) {
                    const rowRect = matchingRow.getBoundingClientRect();
                    const wrapRect = wrapper.getBoundingClientRect();
                    const currentScroll = wrapper.scrollTop;
                    const delta = (rowRect.top + (rowRect.height / 2)) - (wrapRect.top + (wrapRect.height / 2));
                    const targetScroll = Math.max(0, currentScroll + delta);
                    wrapper.scrollTop = targetScroll;
                    wrapper.scrollTo({
                        top: targetScroll,
                        behavior: 'smooth'
                    });
                }
            });
        };

        scrollMatchingRows();
        requestAnimationFrame(scrollMatchingRows);
        setTimeout(scrollMatchingRows, 50);
        setTimeout(scrollMatchingRows, 150);
    }

    let mobileScrollbarScheduleUpdate = null;

    function initMobileScrollbar() {
        const page = document.getElementById('page-leaderboards');
        const track = document.getElementById('lb-mobile-scrollbar-track');
        const thumb = document.getElementById('lb-mobile-scrollbar-thumb');
        if (!page || !track || !thumb) return;
        if (track.dataset.initialized === 'true') {
            if (mobileScrollbarScheduleUpdate) mobileScrollbarScheduleUpdate();
            return;
        }
        track.dataset.initialized = 'true';

        let isDragging = false;
        let startY = 0;
        let startThumbTop = 0;
        let rafId = null;

        function updateThumb() {
            if (isDragging) return;
            if (window.innerWidth > 992) {
                track.style.display = 'none';
                return;
            }

            const scrollHeight = page.scrollHeight;
            const clientHeight = page.clientHeight;
            const scrollTop = page.scrollTop;

            if (scrollHeight <= clientHeight + 15 || clientHeight <= 0) {
                track.style.display = 'none';
                return;
            }
            track.style.display = 'block';

            const trackHeight = track.clientHeight;
            const ratio = Math.min(1, clientHeight / scrollHeight);
            const thumbHeight = Math.max(35, Math.min(trackHeight, trackHeight * ratio));
            thumb.style.height = `${thumbHeight}px`;

            const maxScrollTop = scrollHeight - clientHeight;
            const maxThumbTop = Math.max(0, trackHeight - thumbHeight);
            const thumbTop = maxScrollTop > 0 ? (scrollTop / maxScrollTop) * maxThumbTop : 0;
            thumb.style.top = `${thumbTop}px`;
        }

        function scheduleUpdate() {
            if (rafId) return;
            rafId = requestAnimationFrame(() => {
                rafId = null;
                updateThumb();
            });
        }
        mobileScrollbarScheduleUpdate = scheduleUpdate;

        page.addEventListener('scroll', scheduleUpdate, { passive: true });
        window.addEventListener('resize', scheduleUpdate, { passive: true });

        if (window.ResizeObserver) {
            const ro = new ResizeObserver(scheduleUpdate);
            ro.observe(page);
        }
        if (window.MutationObserver) {
            const mo = new MutationObserver(scheduleUpdate);
            mo.observe(page, { childList: true, subtree: true });
        }

        function onDragStart(e) {
            isDragging = true;
            thumb.classList.add('dragging');
            document.body.style.userSelect = 'none';
            startY = e.touches ? e.touches[0].clientY : e.clientY;
            startThumbTop = parseFloat(thumb.style.top) || 0;

            document.addEventListener('mousemove', onDragMove, { passive: false });
            document.addEventListener('mouseup', onDragEnd);
            document.addEventListener('touchmove', onDragMove, { passive: false });
            document.addEventListener('touchend', onDragEnd);
            document.addEventListener('touchcancel', onDragEnd);

            if (e.cancelable !== false) e.preventDefault();
        }

        function onDragMove(e) {
            if (!isDragging) return;
            const clientY = e.touches ? e.touches[0].clientY : e.clientY;
            const deltaY = clientY - startY;

            const trackHeight = track.clientHeight;
            const thumbHeight = thumb.offsetHeight;
            const maxThumbTop = Math.max(0, trackHeight - thumbHeight);

            let newThumbTop = Math.max(0, Math.min(maxThumbTop, startThumbTop + deltaY));
            thumb.style.top = `${newThumbTop}px`;

            const scrollHeight = page.scrollHeight;
            const clientHeight = page.clientHeight;
            const maxScrollTop = scrollHeight - clientHeight;
            if (maxThumbTop > 0) {
                page.scrollTop = (newThumbTop / maxThumbTop) * maxScrollTop;
            }

            if (e.cancelable !== false) e.preventDefault();
        }

        function onDragEnd() {
            if (isDragging) {
                isDragging = false;
                thumb.classList.remove('dragging');
                document.body.style.userSelect = '';

                document.removeEventListener('mousemove', onDragMove);
                document.removeEventListener('mouseup', onDragEnd);
                document.removeEventListener('touchmove', onDragMove);
                document.removeEventListener('touchend', onDragEnd);
                document.removeEventListener('touchcancel', onDragEnd);

                scheduleUpdate();
            }
        }

        thumb.addEventListener('mousedown', onDragStart);
        thumb.addEventListener('touchstart', onDragStart, { passive: false });

        track.addEventListener('click', (e) => {
            if (e.target === thumb) return;
            const rect = track.getBoundingClientRect();
            const clickY = e.clientY - rect.top;
            const trackHeight = track.clientHeight;
            const thumbHeight = thumb.offsetHeight;
            const maxThumbTop = Math.max(0, trackHeight - thumbHeight);
            const targetThumbTop = Math.max(0, Math.min(maxThumbTop, clickY - (thumbHeight / 2)));
            
            const scrollHeight = page.scrollHeight;
            const clientHeight = page.clientHeight;
            const maxScrollTop = scrollHeight - clientHeight;
            if (maxThumbTop > 0) {
                page.scrollTo({
                    top: (targetThumbTop / maxThumbTop) * maxScrollTop,
                    behavior: 'smooth'
                });
            }
        });

        scheduleUpdate();
        setTimeout(scheduleUpdate, 200);
        setTimeout(scheduleUpdate, 600);
    }

    initMobileScrollbar();

    // Initial Fetch
    // We delay slightly to ensure global styles/scripts are ready
    setTimeout(() => {
        // Check if we are already viewing the page?
        // The script loads once. We should fetch if the page is active.
        const page = document.getElementById('page-leaderboards');
        if (page && page.classList.contains('active')) {
            fetchLeaderboard();
        }

        // Also hook into navigation changes to refresh
        const observer = new MutationObserver((mutations) => {
            mutations.forEach((mutation) => {
                if (mutation.target.classList.contains('active')) {
                    fetchLeaderboard();
                    initMobileScrollbar();
                }
            });
        });
        observer.observe(page, { attributes: true, attributeFilter: ['class'] });

    }, 100);

});
