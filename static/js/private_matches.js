(function () {
    let soloBots = [];
    let userFriendsCache = null;
    let isFetchingFriends = false;
    let waitingForComma = false;
    let selectionValueAtClose = '';
    let selectionCommaCount = 0;

    let friendsDropdownState = {
        matches: [],
        selectedIndex: -1,
        query: ''
    };

    function escapeHtml(str) {
        if (!str) return '';
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }

    async function fetchFriendsList(force = false) {
        if (userFriendsCache && !force) return userFriendsCache;
        if (isFetchingFriends) return userFriendsCache || [];
        isFetchingFriends = true;
        try {
            const res = await fetch('/api/friends/list');
            if (res.ok) {
                const data = await res.json();
                userFriendsCache = data.friends || [];
                return userFriendsCache;
            } else if (res.status === 401) {
                userFriendsCache = null;
                return null;
            }
        } catch (e) {
            console.warn('[private_matches] Failed to fetch friends list:', e);
        } finally {
            isFetchingFriends = false;
        }
        return userFriendsCache || [];
    }

    function getCurrentQueryToken(val) {
        if (!val) return '';
        const parts = val.split(',');
        return parts[parts.length - 1].trim();
    }

    function getAddedUsernames(val) {
        if (!val) return new Set();
        const parts = val.split(',');
        const added = new Set();
        // Tokens before the last comma represent already added users
        for (let i = 0; i < parts.length - 1; i++) {
            const u = parts[i].trim().toLowerCase();
            if (u) added.add(u);
        }
        return added;
    }

    function filterFriends(friends, query, excludedUsernames = new Set()) {
        if (friends === null) return null; // Not logged in
        if (!Array.isArray(friends)) return [];

        // Exclude friends who have already been added to the input
        let remaining = friends.filter(f => {
            const unameLower = (f.username || '').toLowerCase();
            return !excludedUsernames.has(unameLower);
        });

        if (!query) return remaining;
        const qLower = query.toLowerCase();
        return remaining.filter(f => {
            const uname = (f.username || '').toLowerCase();
            return uname.startsWith(qLower);
        });
    }

    function hideFriendsDropdown() {
        const dropdown = document.getElementById('friends-invite-dropdown');
        if (dropdown) {
            dropdown.classList.add('hidden');
            dropdown.innerHTML = '';
        }
        friendsDropdownState.matches = [];
        friendsDropdownState.selectedIndex = -1;
        friendsDropdownState.query = '';
    }

    function renderFriendsDropdown(friends, query, selectedIdx = 0, hasExcludedFriends = false) {
        const dropdown = document.getElementById('friends-invite-dropdown');
        if (!dropdown) return;

        if (friends === null) {
            dropdown.innerHTML = `
                <div class="friends-dropdown-empty">
                    Please log in to view your friends list.
                </div>
            `;
            dropdown.classList.remove('hidden');
            friendsDropdownState.matches = [];
            friendsDropdownState.selectedIndex = -1;
            return;
        }

        if (friends.length === 0) {
            let emptyMessage = 'No friends found on your list.';
            if (query) {
                emptyMessage = `No friends starting with "<strong>${escapeHtml(query)}</strong>"`;
            } else if (hasExcludedFriends) {
                emptyMessage = 'All friends from your list have been added.';
            }
            dropdown.innerHTML = `
                <div class="friends-dropdown-header">
                    <span>Friends (0)</span>
                </div>
                <div class="friends-dropdown-empty">
                    ${emptyMessage}
                </div>
            `;
            dropdown.classList.remove('hidden');
            friendsDropdownState.matches = [];
            friendsDropdownState.selectedIndex = -1;
            return;
        }

        friendsDropdownState.matches = friends;
        friendsDropdownState.selectedIndex = Math.max(0, Math.min(selectedIdx, friends.length - 1));
        friendsDropdownState.query = query;

        const itemsHtml = friends.map((friend, idx) => {
            const uname = friend.username || '';
            const qLen = query.length;
            let nameHtml;
            if (qLen > 0 && uname.toLowerCase().startsWith(query.toLowerCase())) {
                const matched = uname.slice(0, qLen);
                const rest = uname.slice(qLen);
                nameHtml = `<strong>${escapeHtml(matched)}</strong>${escapeHtml(rest)}`;
            } else {
                nameHtml = escapeHtml(uname);
            }

            const initial = uname ? uname[0].toUpperCase() : '?';
            const avatarStyle = friend.avatar_url ? `style="background-image: url('${friend.avatar_url}');"` : '';
            const flagHtml = window.getFlagHtml ? window.getFlagHtml(friend.country_flag) : (friend.country_flag || '');
            const onlineDot = friend.is_online ? '<span class="friends-dropdown-online" title="Online"></span>' : '';

            return `
                <div class="friends-dropdown-item ${idx === friendsDropdownState.selectedIndex ? 'active' : ''}" data-index="${idx}" role="option">
                    <div class="friends-dropdown-avatar" ${avatarStyle}>${friend.avatar_url ? '' : initial}</div>
                    ${flagHtml ? `<span class="friends-dropdown-flag">${flagHtml}</span>` : ''}
                    <span class="friends-dropdown-name">${nameHtml}</span>
                    ${onlineDot}
                </div>
            `;
        }).join('');

        dropdown.innerHTML = `
            <div class="friends-dropdown-header">
                <span>Friends (${friends.length})</span>
            </div>
            <div class="friends-dropdown-list">
                ${itemsHtml}
            </div>
        `;

        dropdown.classList.remove('hidden');

        const activeItem = dropdown.querySelector(`.friends-dropdown-item[data-index="${friendsDropdownState.selectedIndex}"]`);
        if (activeItem) {
            activeItem.scrollIntoView({ block: 'nearest' });
        }
    }

    function selectFriendItem(friend) {
        if (!friend || !friend.username) return;
        const input = document.getElementById('friends-invite-input');
        if (!input) return;

        const parts = input.value.split(',');
        parts.pop(); // Remove partial query
        const prefix = parts.map(p => p.trim()).filter(p => p);
        prefix.push(friend.username);

        input.value = prefix.join(', ');
        selectionValueAtClose = input.value;
        selectionCommaCount = (input.value.match(/,/g) || []).length;
        waitingForComma = true;

        hideFriendsDropdown();
        input.focus();

        if (typeof input.setSelectionRange === 'function') {
            const len = input.value.length;
            input.setSelectionRange(len, len);
        }
    }

    function updateDropdownSelection(newIndex) {
        const dropdown = document.getElementById('friends-invite-dropdown');
        if (!dropdown || dropdown.classList.contains('hidden') || friendsDropdownState.matches.length === 0) return;

        const count = friendsDropdownState.matches.length;
        if (newIndex < 0) newIndex = count - 1;
        if (newIndex >= count) newIndex = 0;

        friendsDropdownState.selectedIndex = newIndex;

        const items = dropdown.querySelectorAll('.friends-dropdown-item');
        items.forEach((item, idx) => {
            if (idx === newIndex) {
                item.classList.add('active');
                item.scrollIntoView({ block: 'nearest' });
            } else {
                item.classList.remove('active');
            }
        });
    }

    function initFriendsDropdown() {
        const input = document.getElementById('friends-invite-input');
        const dropdown = document.getElementById('friends-invite-dropdown');
        if (!input || !dropdown) return;

        const showDropdownWithMatches = async (isPressEvent = false) => {
            if (isPressEvent && waitingForComma) {
                hideFriendsDropdown();
                return;
            }

            const friends = await fetchFriendsList();
            const token = getCurrentQueryToken(input.value);
            const addedUsernames = getAddedUsernames(input.value);
            const matches = filterFriends(friends, token, addedUsernames);
            renderFriendsDropdown(matches, token, 0, addedUsernames.size > 0);
        };

        // When pressing / focusing / clicking textbox
        input.addEventListener('focus', () => showDropdownWithMatches(true));
        input.addEventListener('click', () => showDropdownWithMatches(true));

        // When typing
        input.addEventListener('input', () => {
            const val = input.value;
            const currentCommaCount = (val.match(/,/g) || []).length;

            if (waitingForComma) {
                if (currentCommaCount > selectionCommaCount) {
                    // User typed a comma!
                    waitingForComma = false;
                } else if (!val || !selectionValueAtClose || !val.startsWith(selectionValueAtClose)) {
                    // User backspaced or changed away from selected username
                    waitingForComma = false;
                } else {
                    // Keep popup closed until comma is typed
                    hideFriendsDropdown();
                    return;
                }
            }

            showDropdownWithMatches(false);
        });

        // Keyboard navigation
        input.addEventListener('keydown', (e) => {
            if (dropdown.classList.contains('hidden')) {
                if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                    if (waitingForComma) return;
                    e.preventDefault();
                    showDropdownWithMatches(false);
                }
                return;
            }

            if (e.key === 'ArrowDown') {
                e.preventDefault();
                updateDropdownSelection(friendsDropdownState.selectedIndex + 1);
            } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                updateDropdownSelection(friendsDropdownState.selectedIndex - 1);
            } else if (e.key === 'Enter' || e.key === 'Tab') {
                if (friendsDropdownState.matches && friendsDropdownState.matches.length > 0) {
                    const sel = friendsDropdownState.matches[friendsDropdownState.selectedIndex];
                    if (sel) {
                        e.preventDefault();
                        e.stopPropagation();
                        selectFriendItem(sel);
                    }
                }
            } else if (e.key === 'Escape') {
                e.preventDefault();
                hideFriendsDropdown();
            }
        });

        // Touch and click handling for dropdown items
        let touchStartY = 0;
        let isTouchScroll = false;

        dropdown.addEventListener('touchstart', (e) => {
            if (e.touches && e.touches[0]) {
                touchStartY = e.touches[0].clientY;
                isTouchScroll = false;
            }
        }, { passive: true });

        dropdown.addEventListener('touchmove', (e) => {
            if (e.touches && e.touches[0]) {
                if (Math.abs(e.touches[0].clientY - touchStartY) > 8) {
                    isTouchScroll = true;
                }
            }
        }, { passive: true });

        dropdown.addEventListener('touchend', (e) => {
            if (isTouchScroll) return;
            const item = e.target.closest('.friends-dropdown-item');
            if (item) {
                const idx = parseInt(item.dataset.index, 10);
                if (!isNaN(idx) && friendsDropdownState.matches[idx]) {
                    e.preventDefault();
                    selectFriendItem(friendsDropdownState.matches[idx]);
                }
            }
        });

        dropdown.addEventListener('click', (e) => {
            const item = e.target.closest('.friends-dropdown-item');
            if (item) {
                const idx = parseInt(item.dataset.index, 10);
                if (!isNaN(idx) && friendsDropdownState.matches[idx]) {
                    selectFriendItem(friendsDropdownState.matches[idx]);
                }
            }
        });

        // Outside click handler
        document.addEventListener('pointerdown', (e) => {
            if (!dropdown.classList.contains('hidden')) {
                if (!input.contains(e.target) && !dropdown.contains(e.target)) {
                    hideFriendsDropdown();
                }
            }
        });
    }

    function updateBotControlsVisibility(tab) {
        const isFriends = tab === 'friends';
        const botGroup = document.querySelector('.bot-toggle-group');
        const botsList = document.getElementById('solo-bots-list');
        const addBotBtn = document.getElementById('add-bot-btn');
        if (botGroup) botGroup.classList.toggle('hidden', isFriends);
        if (botsList) botsList.classList.toggle('hidden', isFriends);
        if (addBotBtn) addBotBtn.disabled = isFriends;
    }

    function init() {
        // Tab switching
        document.querySelectorAll('.sf-tab-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                document.querySelectorAll('.sf-tab-btn').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                const tab = btn.dataset.sfTab;
                document.querySelectorAll('.sf-tab-content').forEach(c => c.classList.add('hidden'));
                document.getElementById('sf-tab-' + tab).classList.remove('hidden');
                updateBotControlsVisibility(tab);
                if (tab === 'friends') {
                    fetchFriendsList();
                } else {
                    hideFriendsDropdown();
                    waitingForComma = false;
                    selectionValueAtClose = '';
                    selectionCommaCount = 0;
                }
            });
        });
        const activeSfTab = document.querySelector('.sf-tab-btn.active');
        updateBotControlsVisibility(activeSfTab ? activeSfTab.dataset.sfTab : 'solo');

        // Subtab switching
        document.querySelectorAll('.sf-subtab-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                document.querySelectorAll('.sf-subtab-btn').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                const subtab = btn.dataset.friendsSubtab;
                document.querySelectorAll('.friends-matches-list').forEach(c => c.classList.add('hidden'));
                document.getElementById('friends-list-' + subtab).classList.remove('hidden');
            });
        });

        // Add Bot
        const addBotBtn = document.getElementById('add-bot-btn');
        if (addBotBtn) {
            addBotBtn.addEventListener('click', () => {
                const botId = Date.now();
                const names = ['AlphaBot', 'BetaBot', 'GammaBot', 'ZetaBot', 'BoggleMaster', 'WordWiz'];
                const botName = names[Math.floor(Math.random() * names.length)] + '_' + Math.floor(Math.random() * 999);
                soloBots.push({ id: botId, username: botName, rating: 1200 });
                renderBots();
            });
        }

        // Start Solo
        const startSoloBtn = document.getElementById('start-solo-btn');
        if (startSoloBtn) {
            startSoloBtn.addEventListener('click', startSoloMatch);
        }

        // Send Invite
        const inviteBtn = document.getElementById('invite-friends-btn');
        if (inviteBtn) {
            inviteBtn.addEventListener('click', sendFriendsInvite);
        }

        // Friends Autocomplete Dropdown
        initFriendsDropdown();

        // Initial Load
        loadPrivateMatches();
        setInterval(loadPrivateMatches, 5000); // Poll every 5 seconds for fast processing of invitations and turns

        // Dynamic Min Word Len options
        const soloDims = document.getElementById('sf-config-dims');
        if (soloDims) {
            soloDims.addEventListener('change', () => {
                updateMinWordLenOptions();
                updateFormatOptions();
            });
            updateMinWordLenOptions();
            updateFormatOptions();
        }

        const soloDict = document.getElementById('sf-config-dict');
        if (soloDict) {
            soloDict.addEventListener('change', updateWordCountRangeOptions);
            updateWordCountRangeOptions();
        }
    }

    function updateMinWordLenOptions() {
        const soloDims = document.getElementById('sf-config-dims');
        const soloMinLen = document.getElementById('sf-config-min-len');
        if (!soloDims || !soloMinLen) return;

        const dim = soloDims.value;
        const config = {
            '4x4': [3, 4, 5],
            '4x6': [4, 5, 6],
            '5x7': [5, 6, 7],
            '6x8': [6, 7, 8],
            '3x3x3': [6, 7, 8]
        };

        const options = config[dim] || [3, 4, 5];
        const currentVal = soloMinLen.value || 'random';

        let html = `<option value="random" ${currentVal === 'random' ? 'selected' : ''}>Random (25/50/25)</option>`;
        const pctMap = [25, 50, 25];
        options.forEach((opt, idx) => {
            const pct = pctMap[idx] || 25;
            const isSel = (String(opt) === String(currentVal));
            html += `<option value="${opt}" ${isSel ? 'selected' : ''}>${opt} Letters (${pct}%)</option>`;
        });

        soloMinLen.innerHTML = html;

        const validValues = ['random', ...options.map(String)];
        if (!validValues.includes(String(soloMinLen.value))) {
            soloMinLen.value = 'random';
        }
    }

    function updateFormatOptions() {
        const soloDims = document.getElementById('sf-config-dims');
        const soloFormat = document.getElementById('sf-config-format');
        if (!soloDims || !soloFormat) return;

        if (soloDims.value === '3x3x3') {
            // Force Normal OR Density
            if (soloFormat.value !== 'Normal' && soloFormat.value !== 'Density') {
                soloFormat.value = 'Normal';
            }
            // Disable other options to prevent selection
            Array.from(soloFormat.options).forEach(opt => {
                if (opt.value !== 'Normal' && opt.value !== 'Density') {
                    opt.disabled = true;
                }
            });
        } else {
            // Re-enable options for 2D boards
            Array.from(soloFormat.options).forEach(opt => {
                opt.disabled = false;
            });
        }
    }

    function updateWordCountRangeOptions() {
        const soloDict = document.getElementById('sf-config-dict');
        const soloRange = document.getElementById('sf-config-range');
        if (!soloDict || !soloRange) return;

        const val = soloDict.value;
        const currentVal = soloRange.value;

        let options = [];
        if (val === 'NWL + AW' || val === 'CSW + AW') {
            options = [
                { value: 'random', text: 'Random (33/33/33)' },
                { value: '300-400', text: '300-400 (33%)' },
                { value: '400-500', text: '400-500 (33%)' },
                { value: '500+', text: '500+ (34%)' }
            ];
        } else {
            options = [
                { value: 'random', text: 'Random (9/30/30/30/1)' },
                { value: '50-100', text: '50-100 (9%)' },
                { value: '100-200', text: '100-200 (30%)' },
                { value: '200-300', text: '200-300 (30%)' },
                { value: '300-400', text: '300-400 (30%)' },
                { value: '500+', text: '500+ (1%)' }
            ];
        }

        const validValues = options.map(opt => opt.value);
        const isAw = (val === 'NWL + AW' || val === 'CSW + AW');
        const prevWasAw = (soloDict._prevDict === 'NWL + AW' || soloDict._prevDict === 'CSW + AW');
        soloDict._prevDict = val;

        let selectedVal = options[0].value;
        if (currentVal && validValues.includes(currentVal)) {
            if (isAw && !prevWasAw) {
                selectedVal = 'random';
            } else {
                selectedVal = currentVal;
            }
        }

        soloRange.innerHTML = options.map(opt =>
            `<option value="${opt.value}" ${opt.value === selectedVal ? 'selected' : ''}>${opt.text}</option>`
        ).join('');

        soloRange.value = selectedVal;
    }

    function renderBots() {
        const container = document.getElementById('solo-bots-list');
        if (!container) return;
        container.innerHTML = soloBots.map(bot => `
            <div class="bot-entry" data-bot-id="${bot.id}">
                <span>${bot.username}</span>
                <input type="number" value="${bot.rating}" min="400" max="3000" step="100" onchange="window.updateBotRating(${bot.id}, this.value)">
                <button class="bot-remove-btn" onclick="window.removeBot(${bot.id})">×</button>
            </div>
        `).join('');
    }

    window.updateBotRating = (id, rating) => {
        const bot = soloBots.find(b => b.id === id);
        if (bot) bot.rating = parseInt(rating);
    };

    window.removeBot = (id) => {
        soloBots = soloBots.filter(b => b.id !== id);
        renderBots();
    };

    function checkBoardConfigFeasibility(params) {
        if (!params) return { feasible: true };
        const dims = String(params.board_dimensions || '4x4').toLowerCase().replace(/\s+/g, '');
        const minLen = parseInt(params.min_word_length, 10);
        const range = String(params.word_count_range || '').trim();
        const dict = String(params.dictionary || '').toUpperCase();
        const isAw = dict.includes('+ AW') || dict.includes('+AW') || dict === 'AW' || dict === 'ADDED_WORDS';

        // If min_word_length or word_count_range is 'random', SpinnerSet will automatically pick achievable combinations
        if (isNaN(minLen) || !range || range === 'random') {
            return { feasible: true };
        }

        let isUnfeasible = false;

        if (dims === '6x8' || dims === '3x3x3') {
            if (minLen >= 8 && ['300-400', '400-500', '500+'].includes(range)) {
                isUnfeasible = true;
            } else if (minLen >= 7 && ['400-500', '500+'].includes(range)) {
                isUnfeasible = true;
            } else if (minLen >= 6 && !isAw && range === '500+') {
                isUnfeasible = true;
            }
        } else if (dims === '5x7') {
            if (minLen >= 7 && ['200-300', '300-400', '400-500', '500+'].includes(range)) {
                isUnfeasible = true;
            } else if (minLen >= 6 && ['300-400', '400-500', '500+'].includes(range)) {
                isUnfeasible = true;
            } else if (minLen >= 5 && range === '500+') {
                isUnfeasible = true;
            }
        } else if (dims === '4x6') {
            if (minLen >= 6 && ['200-300', '300-400', '400-500', '500+'].includes(range)) {
                isUnfeasible = true;
            } else if (minLen >= 5 && ['300-400', '400-500', '500+'].includes(range)) {
                isUnfeasible = true;
            } else if (minLen >= 4 && range === '500+') {
                isUnfeasible = true;
            }
        } else if (dims === '4x4') {
            if (minLen >= 5 && ['200-300', '300-400', '400-500', '500+'].includes(range)) {
                isUnfeasible = true;
            } else if (minLen >= 4 && ['300-400', '400-500', '500+'].includes(range)) {
                isUnfeasible = true;
            } else if (range === '500+') {
                isUnfeasible = true;
            }
        }

        if (isUnfeasible) {
            return {
                feasible: false,
                title: 'Configuration Notice',
                message: `Finding a board that meets these specific criteria (<strong>${dims.toUpperCase()}</strong>, <strong>${minLen}-letter minimum</strong>, and <strong>${range} words</strong>) takes too long and may not be achievable.<br><br>We recommend adjusting your parameters—such as choosing a slightly lower word count range or a shorter minimum word length—to start your match right away.`
            };
        }

        return { feasible: true };
    }

    async function startSoloMatch(e) {
        if (e && e.preventDefault) e.preventDefault();
        if (window._isSoloCreating) {
            console.warn('[private_matches.js] startSoloMatch already in progress');
            return;
        }
        window._isSoloCreating = true;
        window._isStartingSoloMatch = true;
        window._isEnteringRoom = true;
        window._isEnteringRoomTime = Date.now();

        const startSoloBtn = document.getElementById('start-solo-btn');
        if (startSoloBtn) {
            startSoloBtn.disabled = true;
            startSoloBtn.style.opacity = '0.6';
            startSoloBtn.style.pointerEvents = 'none';
        }

        // Show loading notice IMMEDIATELY so the user is never stalled
        if (typeof window.showLoadingOverlay === 'function') {
            window.showLoadingOverlay('Loading...', 120000);
        }

        const getVal = (id, def = 'random') => {
            const el = document.getElementById(id);
            return el ? el.value : def;
        };
        const parseNum = (val, def = 3) => {
            if (!val || val === 'random') return 'random';
            const n = parseInt(val);
            return isNaN(n) ? 'random' : n;
        };

        const params = {
            board_dimensions: getVal('sf-config-dims', '4x4'),
            time_limit: parseNum(getVal('sf-config-time', '60'), 60),
            dictionary: getVal('sf-config-dict', 'random'),
            min_word_length: parseNum(getVal('sf-config-min-len', 'random'), 'random'),
            bonus_word_length: parseNum(getVal('sf-config-bonus', 'random'), 'random'),
            difficulty: getVal('sf-config-difficulty', 'random'),
            board_format: getVal('sf-config-format', 'random'),
            word_count_range: getVal('sf-config-range', 'random')
        };

        const feasibility = checkBoardConfigFeasibility(params);
        if (!feasibility.feasible) {
            window._isEnteringRoom = false;
            window._isStartingSoloMatch = false;
            window._isSoloCreating = false;
            if (typeof window.hideLoadingOverlay === 'function') {
                window.hideLoadingOverlay(true);
            }
            if (startSoloBtn) {
                startSoloBtn.disabled = false;
                startSoloBtn.style.opacity = '1';
                startSoloBtn.style.pointerEvents = 'auto';
            }
            if (window.showAlertModal) {
                window.showAlertModal(feasibility.title, feasibility.message);
            } else {
                alert(feasibility.message.replace(/<br>/g, '\n').replace(/<[^>]+>/g, ''));
            }
            return;
        }

        const participants = soloBots.map(b => ({ username: b.username, is_ai: true, ai_rating: b.rating }));

        try {
            const res = await fetch('/api/solo-match/create', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ parameters: params, participants })
            });
            const data = await res.json();
            if (data.success) {
                // Important: Clear any special play mode tokens so standard polling takes over
                localStorage.removeItem('private_match_active');
                localStorage.removeItem('tournament_play_active');

                window.currentRoomId = data.room_id;
                localStorage.setItem('last_joined_room', data.room_id);
                window.isSpectatorMode = false; // Guarantee active player mode for Solo matches
                if (typeof window.clearGameUIAndCache === 'function') {
                    window.clearGameUIAndCache();
                }
                if (typeof window.showPage === 'function') {
                    window.showPage('page-play');
                } else if (window.navigateToPage) {
                    window.navigateToPage('play');
                }
                if (typeof window.switchPlayPanel === 'function') {
                    window.switchPlayPanel('board', false);
                }
                if (data.state && typeof window.updateGameState === 'function') {
                    window.updateGameState(data.state);
                }
                window._isEnteringRoom = false;
                window._isStartingSoloMatch = false;
                if (typeof window.hideLoadingOverlay === 'function') {
                    window.hideLoadingOverlay(true);
                }
                if (window.startGamePolling) {
                    window.startGamePolling();
                }
            } else {
                window._isEnteringRoom = false;
                window._isStartingSoloMatch = false;
                if (typeof window.hideLoadingOverlay === 'function') {
                    window.hideLoadingOverlay(true);
                }
                const title = data.title || 'Configuration Notice';
                const msg = data.message || data.error || 'Failed to create solo match.';
                if (window.showAlertModal) {
                    window.showAlertModal(title, msg);
                } else {
                    alert(msg.replace(/<br>/g, '\n').replace(/<[^>]+>/g, ''));
                }
            }
        } catch (e) {
            console.error('[private_matches.js] Error creating solo match:', e);
            window._isEnteringRoom = false;
            window._isStartingSoloMatch = false;
            if (typeof window.hideLoadingOverlay === 'function') {
                window.hideLoadingOverlay(true);
            }
            const failMsg = 'Could not create the Solo match (server did not respond properly). Please press Start Solo Match again in a moment.';
            if (window.showAlertModal) {
                window.showAlertModal('Solo Match Error', failMsg);
            } else {
                alert(failMsg);
            }
        } finally {
            window._isSoloCreating = false;
            if (startSoloBtn) {
                startSoloBtn.disabled = false;
                startSoloBtn.style.opacity = '1';
                startSoloBtn.style.pointerEvents = 'auto';
            }
        }
    }

    async function sendFriendsInvite() {
        const input = document.getElementById('friends-invite-input');
        const usernames = input.value.split(',').map(u => u.trim()).filter(u => u);
        if (usernames.length === 0) return;

        const getVal = (id, def = 'random') => {
            const el = document.getElementById(id);
            return el ? el.value : def;
        };
        const parseNum = (val, def = 'random') => {
            if (!val || val === 'random') return 'random';
            const n = parseInt(val);
            return isNaN(n) ? 'random' : n;
        };

        const params = {
            board_dimensions: getVal('sf-config-dims', '4x4'),
            time_limit: parseNum(getVal('sf-config-time', '60'), 60),
            dictionary: getVal('sf-config-dict', 'random'),
            min_word_length: parseNum(getVal('sf-config-min-len', 'random'), 'random'),
            bonus_word_length: parseNum(getVal('sf-config-bonus', 'random'), 'random'),
            difficulty: getVal('sf-config-difficulty', 'random'),
            board_format: getVal('sf-config-format', 'random'),
            word_count_range: getVal('sf-config-range', 'random')
        };

        const feasibility = checkBoardConfigFeasibility(params);
        if (!feasibility.feasible) {
            if (window.showAlertModal) {
                window.showAlertModal(feasibility.title, feasibility.message);
            } else {
                alert(feasibility.message.replace(/<br>/g, '\n').replace(/<[^>]+>/g, ''));
            }
            return;
        }

        const participants = usernames.map(u => ({ username: u, is_ai: false }));

        try {
            const res = await fetch('/api/private-match/create', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ match_type: 'with_friends', parameters: params, participants })
            });
            const data = await res.json();
            if (data.success) {
                input.value = "";
                waitingForComma = false;
                selectionValueAtClose = '';
                selectionCommaCount = 0;
                hideFriendsDropdown();
                loadPrivateMatches();
                showInviteSentToast();
            } else {
                const title = data.title || 'Configuration Notice';
                const msg = data.message || data.error || 'Failed to send invitation.';
                if (window.showAlertModal) {
                    window.showAlertModal(title, msg);
                } else {
                    alert(msg.replace(/<br>/g, '\n').replace(/<[^>]+>/g, ''));
                }
            }
        } catch (e) {
            console.error(e);
        }
    }

    async function loadPrivateMatches() {
        if (!window.currentUser || window.currentUserIsGuest) return;
        if ((typeof isOnPlayPage === 'function' && isOnPlayPage()) || window.currentRoomId) return;
        try {
            const res = await fetch('/api/private-match/list', { cache: 'no-store' });
            const data = await res.json();
            renderMatchList('your-turn', data.your_turn);
            renderMatchList('their-turn', data.their_turn);
            renderMatchList('history', data.history, true);

            // Fetch invites too, to combine badges
            const invRes = await fetch('/api/private-match/invites', { cache: 'no-store' });
            const invData = await invRes.json();
            renderInvites(invData);

            // --- NOTIFICATION LOGIC ---
            if (invData && invData.length > 0) {
                const notifiedInvites = JSON.parse(localStorage.getItem('morpheme_notified_invites') || '[]');
                let hasNew = false;
                let latestSender = '';

                invData.forEach(inv => {
                    if (!notifiedInvites.includes(inv.id)) {
                        hasNew = true;
                        latestSender = inv.sender_name;
                        notifiedInvites.push(inv.id);
                    }
                });

                if (hasNew) {
                    localStorage.setItem('morpheme_notified_invites', JSON.stringify(notifiedInvites));
                    showInviteNotification(latestSender, invData.length);
                }
            }

            // --- BADGING LOGIC ---
            const turnCount = data.your_turn ? data.your_turn.length : 0;
            const inviteCount = invData ? invData.length : 0;
            const totalActionCount = turnCount + inviteCount;

            // ... rest of badge logic ...
            // 1. Friends Tab Badge (inside Lobby - Total turns + invites)
            const tabBadge = document.getElementById('friends-tab-badge');
            if (tabBadge) {
                tabBadge.textContent = totalActionCount > 0 ? totalActionCount : '';
                tabBadge.classList.toggle('hidden', totalActionCount === 0);
            }

            // 2. Friends Subtab Badges
            // Your Turn
            const turnBadge = document.getElementById('your-turn-badge');
            if (turnBadge) {
                turnBadge.textContent = turnCount > 0 ? turnCount : '';
                turnBadge.classList.toggle('hidden', turnCount === 0);
            }
            // Invites
            const subBadge = document.getElementById('invite-count-badge');
            if (subBadge) {
                subBadge.textContent = inviteCount > 0 ? inviteCount : '';
                subBadge.classList.toggle('hidden', inviteCount === 0);
            }

            // 3. Global Lobby Badge (Nav)
            const lobbyBadge = document.getElementById('lobby-badge');
            if (lobbyBadge) {
                if (totalActionCount > 0) {
                    lobbyBadge.textContent = totalActionCount;
                    lobbyBadge.classList.remove('hidden');
                } else {
                    lobbyBadge.classList.add('hidden');
                    lobbyBadge.textContent = '';
                }
            }

        } catch (e) { console.error('Error loading private matches:', e); }
    }
    window.loadPrivateMatches = loadPrivateMatches;

    function showInviteSentToast() {
        const existing = document.getElementById('invite-sent-toast');
        if (existing) existing.remove();

        const toast = document.createElement('div');
        toast.id = 'invite-sent-toast';
        toast.className = 'pm-toast-notification';
        toast.innerHTML = `
            <div class="pm-toast-content" style="border-left: 4px solid #a78bfa;">
                <div class="pm-toast-icon" style="background: rgba(167,139,250,0.2); font-size:1.5rem;">✉️</div>
                <div class="pm-toast-details">
                    <div class="pm-toast-title" style="color:#a78bfa;">Invitation Sent!</div>
                    <div class="pm-toast-text">Your friend will see the invite in their lobby.</div>
                </div>
                <div class="pm-toast-actions">
                    <button class="pm-toast-btn close" onclick="this.closest('#invite-sent-toast').remove()">Dismiss</button>
                </div>
            </div>
        `;
        document.body.appendChild(toast);
        setTimeout(() => toast.remove(), 4000);
    }

    function showInviteNotification(sender, count) {
        const existing = document.getElementById('invite-toast');
        if (existing) {
            existing.remove();
        }

        const toast = document.createElement('div');
        toast.id = 'invite-toast';
        toast.className = 'pm-toast-notification'; // Reuse PM styles for consistency
        toast.innerHTML = `
            <div class="pm-toast-content" style="border-left: 4px solid #4ade80;">
                <div class="pm-toast-icon" style="background: rgba(74, 222, 128, 0.2);">🤝</div>
                <div class="pm-toast-details">
                    <div class="pm-toast-title">Game Invitation</div>
                    <div class="pm-toast-text"><strong>${sender}</strong> invited you to play!</div>
                </div>
                <div class="pm-toast-actions">
                    <button class="pm-toast-btn respond" style="background: #4ade80; color: #000;" onclick="handleInviteToastClick()">View</button>
                    <button class="pm-toast-btn close" onclick="this.closest('.pm-toast-notification').remove()">Dismiss</button>
                </div>
            </div>
        `;
        document.body.appendChild(toast);

        // Auto-remove after 10s
        setTimeout(() => toast.remove(), 10000);
    }

    window.handleInviteToastClick = () => {
        document.getElementById('invite-toast')?.remove();
        if (!window.navigateToPage) return;

        // 1. Navigate to lobby
        window.navigateToPage('lobby');

        // 2. Give the lobby time to render, then click through tabs + scroll
        setTimeout(() => {
            // Click "With Friends" sf-tab
            const friendsSfTab = document.querySelector('.sf-tab-btn[data-sf-tab="friends"]');
            if (friendsSfTab) friendsSfTab.click();

            setTimeout(() => {
                // Click "Invites" subtab
                const inviteSubtab = document.querySelector('[data-friends-subtab="invites"]');
                if (inviteSubtab) inviteSubtab.click();

                // Reload invites so they are fresh, then scroll + highlight
                loadPrivateMatches().then(() => {
                    setTimeout(() => {
                        const invitesList = document.getElementById('friends-list-invites');
                        if (invitesList) {
                            // Scroll the invite panel into view
                            invitesList.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

                            // Pulse-highlight each invite card so it's obvious
                            const panels = invitesList.querySelectorAll('.invite-panel');
                            panels.forEach(panel => {
                                panel.style.transition = 'box-shadow 0.3s ease, transform 0.3s ease';
                                panel.style.boxShadow = '0 0 24px 6px rgba(74, 222, 128, 0.7)';
                                panel.style.transform = 'scale(1.02)';
                                setTimeout(() => {
                                    panel.style.boxShadow = '';
                                    panel.style.transform = '';
                                }, 1800);
                            });
                        }
                    }, 150);
                }).catch(() => {
                    // Fallback: just scroll without reload
                    const invitesList = document.getElementById('friends-list-invites');
                    if (invitesList) invitesList.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                });
            }, 100);
        }, 150);
    };

    function renderMatchList(type, matches, isHistory = false) {
        const container = document.getElementById('friends-list-' + type);
        if (!container) return;
        if (matches.length === 0) {
            container.innerHTML = `<p class="placeholder">No matches in this category.</p>`;
            return;
        }

        container.innerHTML = matches.map(m => {
            const formattedDate = m.last_activity ? (typeof window.formatAppDate === 'function' ? window.formatAppDate(m.last_activity) : new Date(m.last_activity * 1000).toLocaleDateString()) : '';
            const isAw = m.parameters.use_added_words === true || /\+\s*AW/i.test(m.parameters.dictionary || '');
            const wordsRange = (() => {
                let wr = m.parameters.word_count_range;
                if (Array.isArray(wr)) {
                    if (wr[1] > 900) wr = wr[0] + '+';
                    else wr = wr[0] + '-' + wr[1];
                } else {
                    wr = wr === 'random' ? '200-300' : (wr || '100-200');
                }
                if (isAw && !['300-400', '400-500', '500+'].includes(String(wr).trim())) {
                    wr = '300-400';
                }
                return wr;
            })();
            const bonusText = (() => {
                const b = m.parameters.bonus_word_length;
                return (b && b !== 'None') ? b + 'L' : 'None';
            })();
            const diffText = m.parameters.difficulty === 'Normal' ? 'Medium' : (m.parameters.difficulty || 'Medium');

            return `
            <div class="friends-match-panel ${isHistory ? 'history-panel' : ''}">
                <div class="match-info">
                    <h4>With Friends ${m.current_round > 1 ? `(Round ${m.current_round})` : ''}</h4>
                    <p style="font-size:0.85em; opacity:0.85; line-height:1.4;">
                        Board: ${m.parameters.board_dimensions || '4x4'} | Time: ${m.parameters.time_limit || 60}s | Diff: ${diffText} | Min: ${m.parameters.min_word_length || 3}L | Dict: ${m.parameters.dictionary || 'NWL'} | Words: ${wordsRange} | Format: ${m.parameters.board_format || 'Normal'} | Bonus: ${bonusText}
                        ${isHistory && formattedDate ? `<br><strong>Completed:</strong> ${formattedDate}` : ''}
                    </p>
                    <p style="margin-top:5px;">Players: ${m.players.map(p => `
                        <span class="player-pill ${p.status}">
                            ${p.username}${p.status === 'pending' ? ' (Pending)' : ''}
                        </span>
                    `).join('')}</p>
                </div>
                <div class="match-actions">
                    ${!isHistory ? (m.current_round === 0 ? `<span class="waiting-label" style="opacity: 0.7; font-size: 0.9em; font-weight: 500;">Initializing...</span>` : (type === 'their-turn' ? `<span class="waiting-label" style="opacity: 0.7; font-size: 0.9em; font-weight: 500;">Waiting for Friend</span>` : `<button class="sf-action-btn" onclick="window.launchPrivateMatch(${m.id})">Play Turn</button>`)) : ''}
                    ${isHistory ? `<button class="rematch-btn" onclick="window.rematchPrivate(${m.id})">Rematch</button>` : ''}
                    ${isHistory ? `<button class="replay-btn-friends" onclick="window.showPrivateHistory(${m.id})">View History</button>` : ''}
                </div>
            </div>
        `;
        }).join('');
    }

    function renderInvites(invites) {
        const container = document.getElementById('friends-list-invites');
        if (!container) return;
        if (invites.length === 0) {
            container.innerHTML = '<p class="placeholder">No pending invitations.</p>';
            return;
        }

        container.innerHTML = invites.map(inv => {
            const isAw = inv.parameters.use_added_words === true || /\+\s*AW/i.test(inv.parameters.dictionary || '');
            const wordsRange = (() => {
                let wr = inv.parameters.word_count_range;
                if (Array.isArray(wr)) {
                    if (wr[1] > 900) wr = wr[0] + '+';
                    else wr = wr[0] + '-' + wr[1];
                } else {
                    wr = wr === 'random' ? '200-300' : (wr || '100-200');
                }
                if (isAw && !['300-400', '400-500', '500+'].includes(String(wr).trim())) {
                    wr = '300-400';
                }
                return wr;
            })();
            const bonusText = (() => {
                const b = inv.parameters.bonus_word_length;
                return (b && b !== 'None') ? b + 'L' : 'None';
            })();
            const diffText = inv.parameters.difficulty === 'Normal' ? 'Medium' : (inv.parameters.difficulty || 'Medium');

            return `
            <div class="friends-match-panel invite-panel">
                <div class="match-info">
                    <h4>Invite from ${inv.sender_name}</h4>
                    <p style="font-size:0.85em; opacity:0.85; line-height:1.4;">
                        Board: ${inv.parameters.board_dimensions || '4x4'} | Time: ${inv.parameters.time_limit || 60}s | Diff: ${diffText} | Min: ${inv.parameters.min_word_length || 3}L | Dict: ${inv.parameters.dictionary || 'NWL'} | Words: ${wordsRange} | Format: ${inv.parameters.board_format || 'Normal'} | Bonus: ${bonusText}
                    </p>
                </div>
                <div class="match-actions">
                    <button class="sf-primary-btn" onclick="window.acceptInvite(${inv.id})">Accept</button>
                    <button class="sf-action-btn" style="background:#444;" onclick="window.declineInvite(${inv.id})">Decline</button>
                </div>
            </div>
        `;
        }).join('');
    }

    window.acceptInvite = async (inviteId) => {
        try {
            const res = await fetch('/api/private-match/invite/accept', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ invite_id: inviteId })
            });
            const data = await res.json();
            if (data.success) {
                loadPrivateMatches();
                // Switch to Your Turn subtab
                document.querySelector('[data-friends-subtab="your-turn"]').click();
            }
        } catch (e) { }
    };

    window.declineInvite = async (inviteId) => {
        // Just delete for now, maybe add explicit decline later
        try {
            await fetch('/api/private-match/invite/accept', { // We can reuse or add a delete endpoint
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ invite_id: inviteId, action: 'decline' })
            });
            loadPrivateMatches();
        } catch (e) { }
    };

    window.launchPrivateMatch = async (matchId) => {
        try {
            const res = await fetch('/api/private-match/status/' + matchId, { cache: 'no-store' });
            const data = await res.json();
            if (data.error) {
                alert(data.error);
                return;
            }

            // Setup local state for play.js
            localStorage.setItem('private_match_active', JSON.stringify({
                mid: matchId,
                round: data.current_round,
                parameters: data.parameters,
                board: data.board,
                bonus_word: data.bonus_word,
                bonus_cell: data.bonus_cell,
                all_words: data.all_words || [],
                end_time: (data.time_remaining !== undefined) ? (Date.now() / 1000 + data.time_remaining) : (data.end_time || (Date.now() / 1000 + data.parameters.time_limit))
            }));

            // Navigate to play page
            if (window.navigateToPage) window.navigateToPage('play');

            // Start game
            if (window.startGamePolling) window.startGamePolling();
        } catch (e) {
            console.error(e);
        }
    };

    window.rematchPrivate = (matchId) => {
        if (window.showConfirmModal) {
            window.showConfirmModal("Rematch", "Start a new match with the same players and settings?", async () => {
                await executeRematch(matchId);
            });
        } else {
            if (confirm("Start a new match with the same players and settings?")) {
                executeRematch(matchId);
            }
        }
    };

    async function executeRematch(matchId) {
        try {
            const res = await fetch('/api/private-match/rematch', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ match_id: matchId })
            });
            const data = await res.json();

            if (data.success) {
                // Fetch matches again immediately without alerting first so UI updates safely
                loadPrivateMatches();
                if (window.showAlertModal) {
                    window.showAlertModal("Success", "New match created! Check 'Your Turn'.");
                } else {
                    alert("New match created! Check 'Your Turn'.");
                }
            } else {
                if (window.showAlertModal) window.showAlertModal("Error", "Error starting rematch: " + (data.error || 'Unknown'));
                else alert("Error starting rematch: " + (data.error || 'Unknown'));
            }
        } catch (e) {
            console.error(e);
            if (window.showAlertModal) window.showAlertModal("Error", "Error connecting to server.");
            else alert("Error connecting to server.");
        }
    }

    window.showPrivateHistory = async (matchId) => {
        try {
            const res = await fetch('/api/private-match/history/' + matchId);
            const data = await res.json();
            // Show a simple modal or list with results and replay buttons
            let html = '<div style="padding:20px; color:#fff; background:var(--bg-panel); border-radius:12px; min-width:400px; max-height:80vh; overflow-y:auto; text-align:center;"><h3>Match Results</h3>';

            if (!data || data.length === 0) {
                html += '<div style="padding:40px; opacity:0.6; font-style:italic;">No turns recorded for this match yet.</div>';
            } else {
                data.slice(0, 25).forEach(t => {
                    let wordListHtml = '';
                    try {
                        let words = t.submitted_words;
                        if (typeof words === 'string') {
                            words = JSON.parse(words);
                        }

                        if (Array.isArray(words) && words.length > 0) {
                            // Sort by length (desc) then alphabetically (asc)
                            words.sort((a, b) => b.word.length - a.word.length || a.word.localeCompare(b.word));
                            const wordStrs = words.map(w => {
                                const isBonus = w.is_bonus;
                                let ptsDisplay = w.points;
                                if (w.score_details) {
                                    const bonusWordPts = w.score_details.bonus_word_points || 0;
                                    const bonusLetterPts = w.score_details.bonus_letter_points || 0;
                                    if (bonusLetterPts > 0) {
                                        const originalValue = w.score_details.base + bonusWordPts;
                                        ptsDisplay = `${originalValue}+${bonusLetterPts}=${w.points}`;
                                    } else if (bonusWordPts > 0) {
                                        ptsDisplay = `${w.score_details.base}+${bonusWordPts}=${w.points}`;
                                    }
                                }
                                const bg = isBonus ? 'rgba(76, 175, 80, 0.3)' : 'rgba(255,255,255,0.1)';
                                const border = isBonus ? '1px solid rgba(76, 175, 80, 0.5)' : 'none';
                                return `<span style="background:${bg}; border:${border}; padding:2px 6px; border-radius:4px; margin:2px; display:inline-block; font-size:0.8em;">${w.word} (${ptsDisplay})</span>`;
                            }).join('');
                            wordListHtml = `<div style="margin-top:5px; text-align:left; opacity:0.8;">${wordStrs}</div>`;
                        } else {
                            wordListHtml = `<div style="margin-top:5px; text-align:left; font-style:italic; opacity:0.6;">No words found.</div>`;
                        }
                    } catch (e) {
                        console.error("Error parsing words:", e);
                        wordListHtml = `<div style="margin-top:5px; text-align:left; color:red; font-size:0.8em;">Error loading words</div>`;
                    }

                    // Prepare a safe subset of turn data for the replay button to avoid huge HTML attributes
                    const safeTurn = {
                        match_id: t.match_id,
                        round_number: t.round_number,
                        board: t.board,
                        submitted_words: t.submitted_words,
                        score: t.score,
                        submitted_at: t.submitted_at,
                        username: t.username
                    };

                    html += `
                        <div style="background:rgba(255,255,255,0.05); padding:15px; margin-bottom:15px; border-radius:10px; display:flex; flex-direction:column; gap:10px; text-align:left;">
                            <div style="display:flex; justify-content:space-between; align-items:center;">
                                <div>
                                    <strong style="font-size:1.1em; color:var(--accent-color);">${t.username}</strong>
                                    <div style="font-size:0.9em; opacity:0.7;">Round ${t.round_number} • ${t.score} pts</div>
                                </div>
                                <button class="sf-action-btn" onclick="window.watchPrivateReplay(${JSON.stringify(safeTurn).replace(/"/g, '&quot;')})">Replay</button>
                            </div>
                            ${wordListHtml}
                        </div>
                    `;
                });
            }
            html += '<button class="sf-primary-btn" onclick="document.getElementById(\'private-history-modal\').remove()">Close</button></div>';

            const modal = document.createElement('div');
            modal.id = 'private-history-modal';
            modal.style.position = 'fixed';
            modal.style.inset = '0';
            modal.style.background = 'rgba(0,0,0,0.8)';
            modal.style.zIndex = '9999';
            modal.style.display = 'flex';
            modal.style.alignItems = 'center';
            modal.style.justifyContent = 'center';
            modal.innerHTML = html;

            // Close on background click
            modal.onclick = (e) => {
                if (e.target === modal) modal.remove();
            };

            document.body.appendChild(modal);
        } catch (e) { }
    };

    window.watchPrivateReplay = (turnData) => {
        // TurnData has board, words, score, etc.
        // Convert to format watchRoundHistory expects
        const mockRound = {
            room_id: 'private_' + turnData.match_id,
            round_number: turnData.round_number,
            board: turnData.board,
            words: turnData.submitted_words,
            total_score: turnData.score,
            round_duration: 60, // Fallback
            round_start_time: turnData.submitted_at - 60,
            timestamp: turnData.submitted_at * 1000,
            username: turnData.username
        };

        window.lastTournamentReplay = mockRound;
        if (window.watchRoundHistory) {
            window.watchRoundHistory('private_' + turnData.match_id, turnData.round_number);
        }
    };

    // Global event delegation for Start Solo Match and Send Invite to ensure they work in SPA navigation
    document.addEventListener('click', (e) => {
        const btn = e.target.closest('#start-solo-btn');
        if (btn) {
            e.preventDefault();
            if (typeof window.showLoadingOverlay === 'function') {
                window.showLoadingOverlay('Loading...', 120000);
            }
            console.log('[private_matches.js] Global delegation intercepted Start Solo Match click');
            startSoloMatch();
            return;
        }
        const inviteBtn = e.target.closest('#invite-friends-btn');
        if (inviteBtn) {
            e.preventDefault();
            console.log('[private_matches.js] Global delegation intercepted Send Invite click');
            sendFriendsInvite();
            return;
        }
    });

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
    window.initPrivateMatches = init;
    window.refreshPrivateMatchesFriends = () => fetchFriendsList(true);
})();
