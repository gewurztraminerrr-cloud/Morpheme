
function escapeHtml(text) {
    if (text === null || text === undefined) return '';
    return String(text)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}
window.escapeHtml = escapeHtml;
window.escapeHTML = escapeHtml;

async function checkModStatus() {
    try {
        const isLoggedOut = (sessionStorage.getItem('morpheme_logged_out') === 'true' || localStorage.getItem('morpheme_logged_out') === 'true');
        if (isLoggedOut) {
            window.currentUserIsMod = false;
            window.currentUserIsRootMod = false;
            try { localStorage.removeItem('morpheme_is_mod'); } catch (e) {}
            const modsBtn = document.getElementById('nav-mods-btn');
            if (modsBtn) modsBtn.style.display = 'none';
            document.querySelectorAll('.mod-only-btn').forEach(btn => btn.style.display = 'none');
            return;
        }

        const response = await fetch('/api/mods/status');
        const data = await response.json();
        
        window.currentUserIsMod = Boolean(data.is_mod);
        window.currentUserIsRootMod = Boolean(data.is_root);
        try { localStorage.setItem('morpheme_is_mod', data.is_mod ? 'true' : 'false'); } catch (e) {}
        if (data.username && !isLoggedOut && sessionStorage.getItem('morpheme_logged_out') !== 'true' && localStorage.getItem('morpheme_logged_out') !== 'true') {
            if (typeof window.setCurrentUser === 'function') {
                window.setCurrentUser(data.username, null, false, Boolean(data.is_mod));
            } else {
                window.currentUser = data.username;
            }
        }
        
        const modsBtn = document.getElementById('nav-mods-btn');
        if (modsBtn) {
            modsBtn.style.display = data.is_mod ? 'block' : 'none';
        }
        
        if (typeof updateAuthUI === 'function') {
            updateAuthUI();
        }
        
        if (data.is_mod) {
            loadModList();
            loadIpBans();
            if (typeof loadUndefinedWords === 'function') {
                loadUndefinedWords();
            }
            if (typeof loadUnpronouncedWords === 'function') {
                loadUnpronouncedWords();
            }
            document.querySelectorAll('.mod-only-btn').forEach(btn => btn.style.display = 'inline-block');
        } else {
            document.querySelectorAll('.mod-only-btn').forEach(btn => btn.style.display = 'none');
            if (modsBtn) {
                modsBtn.style.display = 'none';
            }
        }
    } catch (err) {
        console.error("Error checking mod status:", err);
    }
}

const _modStatusTimeouts = {};

function showModStatus(message, isError = false, targetId = 'mod-status-area') {
    const statusArea = document.getElementById(targetId);
    if (!statusArea) {
        alert(message);
        return;
    }
    
    if (_modStatusTimeouts[targetId]) {
        clearTimeout(_modStatusTimeouts[targetId]);
        delete _modStatusTimeouts[targetId];
    }
    
    statusArea.style.display = 'block';
    statusArea.style.transition = '';
    statusArea.textContent = message;
    statusArea.style.color = (isError || (message.includes('not present in AW') && !message.includes('successfully'))) ? '#f43f5e' : (message.includes('Adding') || message.includes('Removing') || message.includes('Saving')) ? '#38bdf8' : '#4ade80';
    statusArea.style.opacity = '1';
    
    // Clear after 8 seconds for errors/explanations or 5 seconds for normal messages
    if (!message.endsWith('...')) {
        const duration = isError ? 8500 : 5000;
        _modStatusTimeouts[targetId] = setTimeout(() => {
            if (statusArea.textContent === message) {
                statusArea.style.transition = 'opacity 1s ease';
                statusArea.style.opacity = '0';
                setTimeout(() => {
                    if (statusArea.textContent === message) {
                        statusArea.textContent = '';
                        if (targetId !== 'added-word-status-area') {
                            statusArea.style.display = 'none';
                        }
                    }
                    statusArea.style.opacity = '1';
                    statusArea.style.transition = '';
                }, 1000);
            }
        }, duration);
    }
}


async function loadModList() {
    const listEl = document.getElementById('mod-list-container');
    if (!listEl) return;

    const isJeffb = Boolean(window.currentUserIsRootMod) || 
                    (window.currentUser || localStorage.getItem('morpheme_username') || '').toLowerCase().trim() === 'jeffb';

    const addSection = document.querySelector('#mod-tab-access .mod-add-section');
    if (addSection) {
        addSection.style.display = isJeffb ? 'flex' : 'none';
    }

    const descEl = document.querySelector('#mod-tab-access .tool-header p');
    if (descEl && !isJeffb) {
        descEl.textContent = "View active moderators. Only jeffb can add or remove moderators.";
    }

    try {
        const response = await fetch('/api/mods/list');
        const data = await response.json();
        if (data.mods) {
            window._modListLoaded = true;
            listEl.innerHTML = data.mods.map(m => `
                <div class="mod-item">
                    <span class="mod-name">${m}</span>
                    ${isJeffb && !['jeffb', 'system'].includes(m.toLowerCase()) ? `<button class="remove-mod-btn" onclick="removeModerator('${m}')" title="Remove Moderator">&times;</button>` : ''}
                </div>
            `).join('');
        }
    } catch (err) {
        console.error("Error loading mod list:", err);
    }
}


async function addModerator() {
    const isJeffb = Boolean(window.currentUserIsRootMod) || 
                    (window.currentUser || localStorage.getItem('morpheme_username') || '').toLowerCase().trim() === 'jeffb';
    if (!isJeffb) {
        showModStatus("Unauthorized: Only jeffb can add moderators.", true);
        return;
    }

    const input = document.getElementById('new-mod-username');
    const username = input ? input.value.trim() : '';
    if (!username) return;

    try {
        const response = await fetch('/api/mods/add', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username })
        });
        const data = await response.json();
        if (data.success) {
            if (input) input.value = '';
            showModStatus(`User ${username} added as moderator.`);
            window._modListLoaded = false;
            loadModList();
        } else {
            showModStatus(data.error || "Failed to add moderator.", true);
        }
    } catch (err) {
        console.error("Error adding mod:", err);
        showModStatus("Network error adding moderator.", true);
    }
}

async function removeModerator(username) {
    const isJeffb = Boolean(window.currentUserIsRootMod) || 
                    (window.currentUser || localStorage.getItem('morpheme_username') || '').toLowerCase().trim() === 'jeffb';
    if (!isJeffb) {
        showModStatus("Unauthorized: Only jeffb can remove moderators.", true);
        return;
    }

    if (!confirm(`Are you sure you want to remove ${username} as moderator?`)) return;

    try {
        const response = await fetch('/api/mods/remove', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username })
        });
        const data = await response.json();
        if (data.success) {
            showModStatus(`User ${username} removed from moderators.`);
            window._modListLoaded = false;
            loadModList();
        } else {
            showModStatus(data.error || "Failed to remove moderator.", true);
        }
    } catch (err) {
        console.error("Error removing mod:", err);
        showModStatus("Network error removing moderator.", true);
    }
}


async function addPronunciation() {
    const wordInput = document.getElementById('pron-word-input');
    const pronInput = document.getElementById('pron-value-input');
    const word = wordInput ? wordInput.value.trim() : '';
    const pronunciation = pronInput ? pronInput.value.trim() : '';

    if (!word || !pronunciation) {
        alert("Both word and pronunciation are required.");
        return;
    }

    try {
        const response = await fetch('/api/pronunciations/add', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ word, pronunciation })
        });
        const data = await response.json();
        if (data.success) {
            if (wordInput) wordInput.value = '';
            if (pronInput) pronInput.value = '';
            showModStatus(`Pronunciation for ${word} added successfully.`, false, 'pron-status-area');
            if (Array.isArray(unpronouncedWordsList) && unpronouncedWordsList.length > 0) {
                const uWord = word.toUpperCase();
                unpronouncedWordsList = unpronouncedWordsList.filter(w => w !== uWord);
                renderUnpronouncedWords();
            }
        } else {
            showModStatus(data.error || "Failed to add pronunciation.", true, 'pron-status-area');
        }
    } catch (err) {
        console.error("Error adding pronunciation:", err);
        showModStatus("Network error adding pronunciation.", true, 'pron-status-area');
    }
}

async function removePronunciation() {
    const wordInput = document.getElementById('pron-word-input');
    const word = wordInput ? wordInput.value.trim() : '';

    if (!word) {
        alert("Word is required to remove pronunciation.");
        return;
    }

    if (!confirm(`Are you sure you want to remove the pronunciation for ${word}?`)) return;

    try {
        const response = await fetch('/api/pronunciations/remove', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ word })
        });
        const data = await response.json();
        if (data.success) {
            if (wordInput) wordInput.value = '';
            showModStatus(`Pronunciation for ${word} removed successfully.`, false, 'pron-status-area');
            if (Array.isArray(unpronouncedWordsList)) {
                const uWord = word.toUpperCase();
                if (!unpronouncedWordsList.includes(uWord)) {
                    unpronouncedWordsList.push(uWord);
                    unpronouncedWordsList.sort((a, b) => a.length - b.length || a.localeCompare(b));
                    renderUnpronouncedWords();
                }
            }
        } else {
            showModStatus(data.error || "Failed to remove pronunciation.", true, 'pron-status-area');
        }
    } catch (err) {
        console.error("Error removing pronunciation:", err);
        showModStatus("Network error removing pronunciation.", true, 'pron-status-area');
    }
}

async function addAddedWord() {
    const wordInput = document.getElementById('added-word-input');
    const rawVal = wordInput ? wordInput.value.trim() : '';

    if (!rawVal) {
        showModStatus('Please enter a word.', true, 'added-word-status-area');
        if (wordInput) wordInput.focus();
        return;
    }

    // Letters, commas, spaces allowed
    if (!/^[A-Za-z,\s]+$/.test(rawVal)) {
        showModStatus('❌ Invalid entry: only letters (A–Z) and commas are allowed.', true, 'added-word-status-area');
        if (wordInput) wordInput.focus();
        return;
    }

    // Instantly clear input and maintain focus for continuous typing flow
    if (wordInput) {
        wordInput.value = '';
        wordInput.focus();
    }

    showModStatus(`Adding word(s)...`, false, 'added-word-status-area');

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 60000);

    const isMob = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    try {
        const response = await fetch('/api/mods/added_words/add', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ word: rawVal }),
            signal: controller.signal
        });
        clearTimeout(timeoutId);
        const data = await response.json();

        if (data.success) {
            const msg = data.message || `Word(s) added successfully.`;
            showModStatus(`✅ ${msg}`, false, 'added-word-status-area');
            if (window._comboClientCache) window._comboClientCache.clear();
            if (window._cachedFullWordLists) window._cachedFullWordLists = {};
            const toolsActive = document.getElementById('page-tools')?.classList.contains('active');
            const listsPaneActive = document.getElementById('tool-pane-lists')?.classList.contains('active');
            if (toolsActive && listsPaneActive && typeof window.loadAddedWords === 'function') {
                window.loadAddedWords('added');
            }
        } else {
            const errorMsg = data.error || "Failed to add word.";
            showModStatus(`❌ ${errorMsg}`, true, 'added-word-status-area');
        }
        if (wordInput && !isMob) wordInput.focus();
    } catch (err) {
        clearTimeout(timeoutId);
        console.error("Error adding word:", err);
        const errMsg = (err.name === 'AbortError') ? '❌ Request timed out adding word.' : '❌ Network error adding word.';
        showModStatus(errMsg, true, 'added-word-status-area');
        if (wordInput && !isMob) wordInput.focus();
    }
}

async function removeAddedWord() {
    const wordInput = document.getElementById('added-word-input');
    const rawVal = wordInput ? wordInput.value.trim() : '';
    const isMob = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);

    if (!rawVal) {
        showModStatus('Please enter a word to remove.', true, 'added-word-status-area');
        if (wordInput && !isMob) wordInput.focus();
        return;
    }

    // Letters, commas, spaces allowed
    if (!/^[A-Za-z,\s]+$/.test(rawVal)) {
        showModStatus('❌ Invalid entry: only letters (A–Z) and commas are allowed.', true, 'added-word-status-area');
        if (wordInput && !isMob) wordInput.focus();
        return;
    }

    // Instantly clear input and keep focus for lightning-fast consecutive removal
    if (wordInput) {
        wordInput.value = '';
        if (!isMob) wordInput.focus();
    }

    showModStatus(`Removing word(s)...`, false, 'added-word-status-area');

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 60000);

    try {
        const response = await fetch('/api/mods/added_words/remove', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ word: rawVal }),
            signal: controller.signal
        });
        clearTimeout(timeoutId);
        const data = await response.json();

        if (data.success && (!data.not_found || (data.removed_words && data.removed_words.length > 0))) {
            const msg = data.message || `Word(s) removed from Added Words list.`;
            showModStatus(`✅ ${msg}`, false, 'added-word-status-area');
            if (window._comboClientCache) window._comboClientCache.clear();
            if (window._cachedFullWordLists) window._cachedFullWordLists = {};
            const toolsActive = document.getElementById('page-tools')?.classList.contains('active');
            const listsPaneActive = document.getElementById('tool-pane-lists')?.classList.contains('active');
            if (toolsActive && listsPaneActive && typeof window.loadAddedWords === 'function') {
                window.loadAddedWords('added');
            }
        } else {
            const errorMsg = data.error || data.message || "Failed to remove word.";
            showModStatus(`❌ ${errorMsg}`, true, 'added-word-status-area');
        }
        if (wordInput && !isMob) wordInput.focus();
    } catch (err) {
        clearTimeout(timeoutId);
        console.error("Error removing added word:", err);
        const errMsg = (err.name === 'AbortError') ? '❌ Request timed out removing word.' : '❌ Network error removing word.';
        showModStatus(errMsg, true, 'added-word-status-area');
        if (wordInput && !isMob) wordInput.focus();
    }
}
window.addAddedWord = addAddedWord;
window.removeAddedWord = removeAddedWord;
window.loadAddedWordsConfig = loadAddedWordsConfig;

async function loadAddedWordsConfig() {
    const toggle = document.getElementById('toggle-use-added-words');
    const toggleOffensive = document.getElementById('toggle-use-offensive-words');
    if (!toggle && !toggleOffensive) return;
    
    try {
        const response = await fetch('/api/mods/added_words/config');
        const data = await response.json();
        if (toggle && data.hasOwnProperty('use_added_words')) {
            toggle.checked = data.use_added_words;
        }
        if (toggleOffensive && data.hasOwnProperty('use_offensive_words')) {
            toggleOffensive.checked = data.use_offensive_words;
        }
    } catch (err) {
        console.error("Error loading added words config:", err);
    }
}


async function toggleAddedWords(enabled) {
    try {
        const response = await fetch('/api/mods/added_words/toggle', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enabled })
        });
        const data = await response.json();
        if (data.success) {
            showModStatus(`Added Words are now ${enabled ? 'ENABLED' : 'DISABLED'} game-wide.`, false, 'added-word-status-area');
        } else {
            showModStatus(data.error || "Failed to toggle added words.", true, 'added-word-status-area');
        }
    } catch (err) {
        console.error("Error toggling added words:", err);
        showModStatus("Network error toggling added words.", true, 'added-word-status-area');
    }
}

async function toggleOffensiveWords(enabled) {
    try {
        const response = await fetch('/api/mods/offensive_words/toggle', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enabled })
        });
        const data = await response.json();
        if (data.success) {
            showModStatus(`Offensive Words are now ${enabled ? 'ENABLED' : 'DISABLED'} game-wide.`, false, 'added-word-status-area');
        } else {
            showModStatus(data.error || "Failed to toggle offensive words.", true, 'added-word-status-area');
        }
    } catch (err) {
        console.error("Error toggling offensive words:", err);
        showModStatus("Network error toggling offensive words.", true, 'added-word-status-area');
    }
}

// Dictionary Database Submission
async function submitDictionaryToDatabase() {
    const fileInput = document.getElementById('dict-upload-input');
    const statusEl = document.getElementById('dict-upload-status');
    
    if (!fileInput || !fileInput.files || fileInput.files.length === 0) {
        if (statusEl) {
            statusEl.innerText = "Error: No file selected.";
            statusEl.style.color = "#f43f5e";
        }
        return;
    }

    const file = fileInput.files[0];
    const formData = new FormData();
    formData.append('file', file);

    if (statusEl) {
        statusEl.innerText = "Submitting to database...";
        statusEl.style.color = "#00d2ff";
    }

    try {
        const response = await fetch('/api/mods/dictionary/submit', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        
        if (data.success) {
            const addedCount = data.added_count || 0;
            const skippedCount = data.skipped_count || 0;
            const targetName = data.target || 'dictionary';
            if (statusEl) {
                statusEl.innerText = `Success: ${addedCount} words added to ${targetName} (${skippedCount} already present skipped).`;
                statusEl.style.color = "#4ade80";
            }
            alert(`Dictionary Updated:\n• ${addedCount} words added to ${targetName}\n• ${skippedCount} already present words skipped\n• Staging list cleaned.`);
            
            // Reset input
            fileInput.value = '';
            const triggerBtn = document.getElementById('dict-upload-trigger-btn');
            if (triggerBtn) triggerBtn.innerText = "Select .txt File";
            
            // Invalidate full word lists cache
            if (window._cachedFullWordLists) window._cachedFullWordLists = {};
            const toolsActive = document.getElementById('page-tools')?.classList.contains('active');
            const listsPaneActive = document.getElementById('tool-pane-lists')?.classList.contains('active');
            if (toolsActive && listsPaneActive && typeof window.loadAddedWords === 'function') {
                window.loadAddedWords('added');
            }
        } else {
            if (statusEl) {
                statusEl.innerText = "Error: " + (data.error || "Upload failed.");
                statusEl.style.color = "#f43f5e";
            }
        }
    } catch (err) {
        console.error("Dict Upload Error:", err);
        if (statusEl) {
            statusEl.innerText = "Network error during submission.";
            statusEl.style.color = "#f43f5e";
        }
    }
}


// Global initialization

async function loadLobbyNotice() {
    const input = document.getElementById('lobby-notice-input');
    const previewEl = document.getElementById('current-notice-preview');
    const badgeEl = document.getElementById('current-notice-badge');
    if (!input) return;
    
    try {
        const response = await fetch('/api/mods/lobby-notice');
        const data = await response.json();
        if (data.notice && data.notice.trim() !== '') {
            input.value = data.notice;
            if (previewEl) {
                previewEl.textContent = data.notice;
                previewEl.style.fontStyle = 'normal';
                previewEl.style.opacity = '1';
            }
            if (badgeEl) {
                badgeEl.textContent = 'Active Notice';
                badgeEl.style.background = 'rgba(16, 185, 129, 0.2)';
                badgeEl.style.color = '#34d399';
            }
        } else {
            input.value = '';
            if (previewEl) {
                previewEl.textContent = 'No announcement is currently set. Type a message below and click "Broadcast Notice" to publish.';
                previewEl.style.fontStyle = 'italic';
                previewEl.style.opacity = '0.7';
            }
            if (badgeEl) {
                badgeEl.textContent = 'No Active Notice';
                badgeEl.style.background = 'rgba(255, 255, 255, 0.1)';
                badgeEl.style.color = 'var(--text-secondary)';
            }
        }
    } catch (err) {
        console.error("Error loading lobby notice:", err);
    }
}

async function updateLobbyNotice() {
    const input = document.getElementById('lobby-notice-input');
    if (!input) return;
    const notice = input.value.trim();
    
    try {
        const response = await fetch('/api/mods/lobby-notice/update', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ notice })
        });
        const data = await response.json();
        if (data.success) {
            if (notice) {
                showModStatus("Lobby announcement broadcasted successfully!", false, 'notice-status-area');
            } else {
                showModStatus("Lobby notice cleared successfully.", false, 'notice-status-area');
            }
            await loadLobbyNotice();
        } else {
            showModStatus(data.error || "Failed to update notice.", true, 'notice-status-area');
        }
    } catch (err) {
        console.error("Error updating notice:", err);
        showModStatus("Network error updating notice.", true, 'notice-status-area');
    }
}

async function clearLobbyNotice() {
    const input = document.getElementById('lobby-notice-input');
    if (input) input.value = '';
    await updateLobbyNotice();
}

document.addEventListener('DOMContentLoaded', () => {
    loadLobbyNotice(); // Load initial notice
    checkModStatus();
    loadAddedWordsConfig();
    
    // Moderators
    const addModBtn = document.getElementById('add-mod-btn');
    if (addModBtn) {
        addModBtn.addEventListener('click', addModerator);
    }

    // Pronunciations
    const addPronBtn = document.getElementById('add-pron-btn');
    if (addPronBtn) {
        addPronBtn.addEventListener('click', addPronunciation);
    }

    const removePronBtn = document.getElementById('remove-pron-btn');
    if (removePronBtn) {
        removePronBtn.addEventListener('click', removePronunciation);
    }

    // Added Words
    const addAddedWordBtn = document.getElementById('add-added-word-btn');
    if (addAddedWordBtn) {
        addAddedWordBtn.addEventListener('click', addAddedWord);
    }

    const removeAddedWordBtn = document.getElementById('remove-added-word-btn');
    if (removeAddedWordBtn) {
        removeAddedWordBtn.addEventListener('click', removeAddedWord);
    }

    const addedWordInput = document.getElementById('added-word-input');
    if (addedWordInput) {
        // Real-time: strip invalid characters as the user types (letters, commas, spaces allowed).
        addedWordInput.addEventListener('input', () => {
            const before = addedWordInput.value;
            const after = before.replace(/[^A-Za-z,\s]/g, '');
            if (before !== after) {
                // Preserve cursor position after stripping
                const sel = addedWordInput.selectionStart - (before.length - after.length);
                addedWordInput.value = after;
                addedWordInput.setSelectionRange(Math.max(0, sel), Math.max(0, sel));
                showModStatus('❌ Only letters (A–Z) and commas are allowed.', true, 'added-word-status-area');
            }
        });
        addedWordInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                addAddedWord();
            }
        });
    }

    const toggleAddedWordsEl = document.getElementById('toggle-use-added-words');
    if (toggleAddedWordsEl) {
        toggleAddedWordsEl.addEventListener('change', (e) => toggleAddedWords(e.target.checked));
    }

    const toggleOffensiveWordsEl = document.getElementById('toggle-use-offensive-words');
    if (toggleOffensiveWordsEl) {
        toggleOffensiveWordsEl.addEventListener('change', (e) => toggleOffensiveWords(e.target.checked));
    }

    // Definitions
    const addDefBtn = document.getElementById('add-def-btn');
    if (addDefBtn) {
        addDefBtn.addEventListener('click', addDefinition);
    }

    const removeDefBtn = document.getElementById('remove-def-btn');
    if (removeDefBtn) {
        removeDefBtn.addEventListener('click', removeDefinition);
    }

    const defWordInput = document.getElementById('def-word-input');
    const defPronInput = document.getElementById('def-pron-input');
    const defTextInput = document.getElementById('def-text-input');
    if (defWordInput) {
        defWordInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                if (defPronInput && !defPronInput.value.trim() && (!defTextInput || !defTextInput.value.trim())) {
                    defPronInput.focus();
                } else if (defTextInput && defTextInput.value.trim()) {
                    addDefinition();
                } else if (defTextInput) {
                    defTextInput.focus();
                }
            }
        });
    }
    if (defPronInput) {
        defPronInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                if (defTextInput && defTextInput.value.trim()) {
                    addDefinition();
                } else if (defTextInput) {
                    defTextInput.focus();
                }
            }
        });
    }
    if (defTextInput) {
        defTextInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                addDefinition();
            }
        });
    }

    const refreshUndefBtn = document.getElementById('refresh-undef-btn');
    if (refreshUndefBtn) {
        refreshUndefBtn.addEventListener('click', () => loadUndefinedWords(true));
    }

    const undefSearchInput = document.getElementById('undef-search-input');
    if (undefSearchInput) {
        undefSearchInput.addEventListener('input', renderUndefinedWords);
    }

    const undefScrollArea = document.querySelector('.undef-words-list-scroll');
    if (undefScrollArea) {
        undefScrollArea.addEventListener('scroll', () => {
            if (undefScrollArea.scrollTop + undefScrollArea.clientHeight >= undefScrollArea.scrollHeight - 150) {
                appendUndefBatch();
            }
        });
    }

    const refreshUnpronBtn = document.getElementById('refresh-unpron-btn');
    if (refreshUnpronBtn) {
        refreshUnpronBtn.addEventListener('click', () => loadUnpronouncedWords(true));
    }

    const unpronSearchInput = document.getElementById('unpron-search-input');
    if (unpronSearchInput) {
        unpronSearchInput.addEventListener('input', renderUnpronouncedWords);
    }

    const unpronMinLenSelect = document.getElementById('unpron-min-len-select');
    if (unpronMinLenSelect) {
        unpronMinLenSelect.addEventListener('change', renderUnpronouncedWords);
    }

    const unpronScrollArea = document.querySelector('.unpron-words-list-scroll');
    if (unpronScrollArea) {
        unpronScrollArea.addEventListener('scroll', () => {
            if (unpronScrollArea.scrollTop + unpronScrollArea.clientHeight >= unpronScrollArea.scrollHeight - 150) {
                appendUnpronBatch();
            }
        });
    }

    // Ban / Timeout User
    const timeoutUserBtn = document.getElementById('timeout-user-btn');
    if (timeoutUserBtn) {
        timeoutUserBtn.addEventListener('click', timeoutUser);
    }

    const checkTimeoutBtn = document.getElementById('check-timeout-btn');
    if (checkTimeoutBtn) {
        checkTimeoutBtn.addEventListener('click', checkTimeoutStatus);
    }

    const liftTimeoutBtn = document.getElementById('lift-timeout-btn');
    if (liftTimeoutBtn) {
        liftTimeoutBtn.addEventListener('click', liftTimeout);
    }

    const banUserBtn = document.getElementById('ban-user-btn');
    if (banUserBtn) {
        banUserBtn.addEventListener('click', banUser);
    }

    const refreshIpBansBtn = document.getElementById('refresh-ip-bans-btn');
    if (refreshIpBansBtn) {
        refreshIpBansBtn.addEventListener('click', loadIpBans);
    }


    const setNoticeBtn = document.getElementById('set-notice-btn');
    if (setNoticeBtn) {
        setNoticeBtn.addEventListener('click', updateLobbyNotice);
    }

    const clearNoticeBtn = document.getElementById('clear-notice-btn');
    if (clearNoticeBtn) {
        clearNoticeBtn.addEventListener('click', clearLobbyNotice);
    }

    // Dictionary Upload
    const dictTriggerBtn = document.getElementById('dict-upload-trigger-btn');
    const dictFileInput = document.getElementById('dict-upload-input');
    const dictSubmitBtn = document.getElementById('dict-submit-db-btn');
    const dictUploadWrapper = document.getElementById('dict-upload-wrapper');

    if (dictTriggerBtn && dictFileInput) {
        dictFileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files[0]) {
                const name = e.target.files[0].name;
                dictTriggerBtn.innerText = `File: ${name}`;
                const statusEl = document.getElementById('dict-upload-status');
                if (statusEl) {
                    statusEl.innerText = `Selected: ${name}`;
                    statusEl.style.color = "#fff";
                }
            }
        });
    }

    if (dictUploadWrapper && dictFileInput) {
        dictUploadWrapper.addEventListener('dragover', (e) => {
            e.preventDefault();
            if (dictTriggerBtn) {
                dictTriggerBtn.style.background = 'rgba(var(--text-primary-rgb), 0.15)';
                dictTriggerBtn.style.borderColor = 'var(--accent-color)';
            }
        });
        dictUploadWrapper.addEventListener('dragleave', () => {
            if (dictTriggerBtn) {
                dictTriggerBtn.style.background = 'var(--input-bg)';
                dictTriggerBtn.style.borderColor = 'var(--input-border)';
            }
        });
        dictUploadWrapper.addEventListener('drop', (e) => {
            e.preventDefault();
            if (dictTriggerBtn) {
                dictTriggerBtn.style.background = 'var(--input-bg)';
                dictTriggerBtn.style.borderColor = 'var(--input-border)';
            }
            if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                dictFileInput.files = e.dataTransfer.files;
                dictFileInput.dispatchEvent(new Event('change'));
            }
        });
    }

    if (dictSubmitBtn) {
        dictSubmitBtn.addEventListener('click', submitDictionaryToDatabase);
    }
});

async function timeoutUser() {
    const input = document.getElementById('timeout-username-input');
    const username = input ? input.value.trim() : '';
    if (!username) {
        alert("Please enter a username to timeout.");
        return;
    }

    const reasonInput = document.getElementById('timeout-reason-input');
    const reason = reasonInput ? reasonInput.value.trim() : '';

    const hoursInput = document.getElementById('timeout-hours-input');
    const hoursVal = hoursInput ? hoursInput.value.trim() : '';

    if (['jeffbabiak', 'jeffb', 'system'].includes(username.toLowerCase())) {
        alert(`Action Prohibited: User '${username}' cannot be timed out.`);
        return;
    }

    const durPrompt = hoursVal ? `• Duration: ${hoursVal} hour(s)` : '• Duration: Automatic tier duration';
    const reasonPrompt = reason ? `• Reason: "${reason}"` : '• Reason: Moderator timeout';
    const warningMsg = `Are you certain you want to timeout user "${username}"?\n\n${durPrompt}\n${reasonPrompt}\n\nThey will be evicted from their current room and temporarily restricted from playing in all rooms.`;

    const proceedTimeout = async () => {
        try {
            const response = await fetch('/api/mods/timeout_user', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ 
                    username, 
                    reason: reason || 'Moderator timeout',
                    hours: hoursVal || null
                })
            });
            const data = await response.json();
            if (data.success) {
                showModStatus(data.message, false, 'ban-status-area');
                const infoEl = document.getElementById('timeout-info-display');
                if (infoEl) {
                    const rDisplay = reason ? ` | Reason: <em>${reason}</em>` : '';
                    const formattedUntil = (typeof window.formatTimeoutTimestamp === 'function')
                        ? window.formatTimeoutTimestamp(data.timeout_until)
                        : `${data.timeout_until} UTC`;
                    infoEl.innerHTML = `✅ <strong>${username}</strong> timed out for <strong>${data.duration}</strong> (Offense #${data.offense_count})${rDisplay}. Until: ${formattedUntil}`;
                }
                const formattedUntilAlert = (typeof window.formatTimeoutTimestamp === 'function')
                    ? window.formatTimeoutTimestamp(data.timeout_until)
                    : `${data.timeout_until} UTC`;
                if (window.showAlertModal) {
                    window.showAlertModal('User Timed Out', `User "${username}" has been timed out for ${data.duration}.<br>Until: ${formattedUntilAlert}`);
                } else {
                    alert(`User "${username}" has been timed out for ${data.duration}.\nUntil: ${formattedUntilAlert}`);
                }
            } else {
                showModStatus(data.error || "Failed to timeout user.", true, 'ban-status-area');
                alert("Error: " + (data.error || "Failed to timeout user."));
            }
        } catch (err) {
            console.error("Error timing out user:", err);
            showModStatus("Network error timing out user.", true, 'ban-status-area');
        }
    };

    if (window.showConfirmModal) {
        window.showConfirmModal('⚠️ Confirm User Timeout', warningMsg, proceedTimeout, 'Yes, Timeout', 'Cancel');
    } else if (confirm(warningMsg)) {
        proceedTimeout();
    }
}

async function checkTimeoutStatus() {
    const input = document.getElementById('timeout-username-input');
    const username = input ? input.value.trim() : '';
    if (!username) {
        alert("Please enter a username to check timeout status.");
        return;
    }

    try {
        const response = await fetch(`/api/mods/user_timeout_status/${encodeURIComponent(username)}`);
        const data = await response.json();
        const infoEl = document.getElementById('timeout-info-display');
        if (data.error) {
            showModStatus(data.error, true, 'ban-status-area');
            if (infoEl) infoEl.innerHTML = `<span style="color: #f43f5e;">❌ ${data.error}</span>`;
            return;
        }

        let statusHtml = `<strong>Status for ${data.username}:</strong><br>`;
        if (data.is_timed_out) {
            const formattedUntil = (typeof window.formatTimeoutTimestamp === 'function')
                ? window.formatTimeoutTimestamp(data.timeout_until)
                : `${data.timeout_until} UTC`;
            statusHtml += `<span style="color: #f59e0b;">⏱️ CURRENTLY TIMED OUT</span> — Remaining: <strong>${data.remaining}</strong> (Until: ${formattedUntil})<br>`;
            if (data.reason) {
                statusHtml += `Reason: <strong>${data.reason}</strong><br>`;
            }
        } else {
            statusHtml += `<span style="color: #10b981;">✅ Active (Not timed out)</span><br>`;
        }
        statusHtml += `Total Offenses on Record: <strong>${data.offense_count}</strong> | Effective Offense Level (after decay): <strong>${data.effective_offenses}</strong><br>`;
        statusHtml += `Next Offense Timeout Duration: <strong>${data.next_duration}</strong>`;

        if (infoEl) infoEl.innerHTML = statusHtml;
        showModStatus(`Status fetched for ${data.username}`, false, 'ban-status-area');
    } catch (err) {
        console.error("Error checking timeout status:", err);
        showModStatus("Network error checking timeout status.", true, 'ban-status-area');
    }
}

async function liftTimeout() {
    const input = document.getElementById('timeout-username-input');
    const username = input ? input.value.trim() : '';
    if (!username) {
        alert("Please enter a username to lift timeout.");
        return;
    }

    if (!confirm(`Lift timeout for "${username}" and reset their offense record back to 10 minutes?`)) {
        return;
    }

    try {
        const response = await fetch('/api/mods/lift_timeout', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username })
        });
        const data = await response.json();
        if (data.success) {
            showModStatus(data.message, false, 'ban-status-area');
            const infoEl = document.getElementById('timeout-info-display');
            if (infoEl) infoEl.innerHTML = `🔓 <strong>${username}</strong> timeout has been lifted and reset back to <strong>10 minutes</strong>.`;
            alert(data.message);
        } else {
            showModStatus(data.error || "Failed to lift timeout.", true, 'ban-status-area');
            alert("Error: " + (data.error || "Failed to lift timeout."));
        }
    } catch (err) {
        console.error("Error lifting timeout:", err);
        showModStatus("Network error lifting timeout.", true, 'ban-status-area');
    }
}

async function banUser() {
    const input = document.getElementById('ban-username-input');
    const reasonInput = document.getElementById('ban-reason-input');
    const username = input ? input.value.trim() : '';
    const reason = reasonInput ? reasonInput.value.trim() : '';
    if (!username) {
        alert("Please enter a username to ban.");
        return;
    }

    if (['jeffbabiak', 'jeffb', 'system'].includes(username.toLowerCase())) {
        alert(`Action Prohibited: User '${username}' cannot be banned.`);
        return;
    }

    const reasonPrompt = reason ? `• Reason: "${reason}"` : '• Reason: Permanent ban';
    const warningMsg = `Are you certain you want to permanently erase and ban user "${username}"?\n\n${reasonPrompt}\n\nCRITICAL WARNING: This will permanently delete the user account, erase all stats and ratings, and automatically blacklist their IP address(es). This cannot be undone.`;

    const proceedBan = async () => {
        try {
            const response = await fetch('/api/mods/ban_user', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ username, reason })
            });
            const data = await response.json();
            if (data.success) {
                if (input) input.value = '';
                if (reasonInput) reasonInput.value = '';
                showModStatus(data.message, false, 'ban-status-area');
                if (window.showAlertModal) {
                    window.showAlertModal('User Erased & Banned', data.message || `User "${username}" has been permanently erased from the database.`);
                } else {
                    alert(data.message || `User "${username}" has been permanently erased from the database.`);
                }
                loadIpBans();
            } else {
                showModStatus(data.error || "Failed to ban user.", true, 'ban-status-area');
                alert("Error: " + (data.error || "Failed to ban user."));
            }
        } catch (err) {
            console.error("Error banning user:", err);
            showModStatus("Network error banning user.", true, 'ban-status-area');
        }
    };

    if (window.showConfirmModal) {
        window.showConfirmModal('🚨 Confirm Permanent Ban', warningMsg, proceedBan, 'Yes, Permanently Ban', 'Cancel');
    } else if (confirm(warningMsg)) {
        proceedBan();
    }
}

// --- IP BAN MANAGEMENT ---
async function loadIpBans() {
    const tbody = document.getElementById('ip-bans-tbody');
    const tableWrap = document.getElementById('ip-bans-table-wrap');
    const emptyEl = document.getElementById('ip-bans-empty');
    const countEl = document.getElementById('ip-bans-count');
    if (!tbody) return;

    try {
        const response = await fetch('/api/mods/ip_bans');
        const data = await response.json();
        if (data.success && Array.isArray(data.bans)) {
            window._bannedIpsLoaded = true;
            if (countEl) countEl.textContent = data.bans.length;
            if (data.bans.length === 0) {
                if (emptyEl) emptyEl.style.display = 'block';
                if (tableWrap) tableWrap.style.display = 'none';
                tbody.innerHTML = '';
            } else {
                if (emptyEl) emptyEl.style.display = 'none';
                if (tableWrap) tableWrap.style.display = 'block';
                tbody.innerHTML = data.bans.map(b => `
                    <tr style="border-bottom: 1px solid rgba(255,255,255,0.06);">
                        <td style="padding: 8px; font-family: monospace; font-weight: 600; color: #f43f5e;">${escapeHtml(b.ip_address)}</td>
                        <td style="padding: 8px; color: var(--text-secondary);">${escapeHtml(b.banned_username || 'Manual / Unknown')}</td>
                        <td style="padding: 8px; color: var(--text-secondary);">${escapeHtml(b.banned_by || 'Moderator')}</td>
                        <td style="padding: 8px; color: var(--text-secondary);">${escapeHtml(b.reason || '-')}</td>
                        <td style="padding: 8px; font-size: 0.8rem; color: var(--text-secondary);">${typeof window.formatAppDate === 'function' ? window.formatAppDate(b.created_at, true) : escapeHtml(b.created_at || '-')}</td>
                    </tr>
                `).join('');
            }
        }
    } catch (err) {
        console.error("Error loading IP bans:", err);
    }
}

window.loadIpBans = loadIpBans;

async function addDefinition() {
    const wordInput = document.getElementById('def-word-input');
    const pronInput = document.getElementById('def-pron-input');
    const textInput = document.getElementById('def-text-input');
    const word = wordInput ? wordInput.value.trim().toUpperCase() : '';
    const pron = pronInput ? pronInput.value.trim().toUpperCase() : '';
    const def = textInput ? textInput.value.trim() : '';

    if (!word || !def) {
        showModStatus("Both word and definition are required.", true, 'def-inline-status');
        showModStatus("Both word and definition are required.", true, 'def-status-area');
        return;
    }

    const addDefBtn = document.getElementById('add-def-btn');
    const origText = addDefBtn ? addDefBtn.textContent : 'Set Definition';
    if (addDefBtn) {
        addDefBtn.disabled = true;
        addDefBtn.textContent = 'Saving...';
    }

    try {
        const response = await fetch('/api/mods/definitions/add', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ word, pronunciation: pron, definition: def })
        });
        
        if (response.status === 401) {
            const authMsg = "⚠️ Authentication required: Please log in as moderator or refresh your session.";
            showModStatus(authMsg, true, 'def-inline-status');
            showModStatus(authMsg, true, 'def-status-area');
            return;
        }

        const data = await response.json();
        if (data.success) {
            if (wordInput) {
                wordInput.value = '';
                wordInput.focus();
            }
            if (pronInput) pronInput.value = '';
            if (textInput) textInput.value = '';
            const wordsStr = data.words ? data.words.join(', ') : word;
            const successMsg = `✅ Definition for "${wordsStr}" updated successfully.`;
            showModStatus(successMsg, false, 'def-inline-status');
            showModStatus(successMsg, false, 'def-status-area');
            
            // Instantly remove added words from undefined list in-memory without blocking network reload
            if (Array.isArray(undefinedWordsList) && undefinedWordsList.length > 0) {
                const wordsSet = new Set((data.words || [word]).map(w => w.toUpperCase()));
                undefinedWordsList = undefinedWordsList.filter(w => !wordsSet.has(w));
                renderUndefinedWords();
            }

            // If a pronunciation was also declared, update unpronounced list in-memory
            if (pron && Array.isArray(unpronouncedWordsList) && unpronouncedWordsList.length > 0) {
                const wordsSet = new Set((data.words || [word]).map(w => w.toUpperCase()));
                unpronouncedWordsList = unpronouncedWordsList.filter(w => !wordsSet.has(w));
                renderUnpronouncedWords();
            }
        } else {
            const errMsg = "❌ Error: " + (data.error || "Failed to set definition.");
            showModStatus(errMsg, true, 'def-inline-status');
            showModStatus(errMsg, true, 'def-status-area');
        }
    } catch (err) {
        console.error("Error setting definition:", err);
        showModStatus("❌ Network error setting definition.", true, 'def-inline-status');
        showModStatus("❌ Network error setting definition.", true, 'def-status-area');
    } finally {
        if (addDefBtn) {
            addDefBtn.disabled = false;
            addDefBtn.textContent = origText;
        }
    }
}

async function removeDefinition() {
    const wordInput = document.getElementById('def-word-input');
    const word = wordInput ? wordInput.value.trim().toUpperCase() : '';

    if (!word) {
        showModStatus("Word is required to remove definition.", true, 'def-inline-status');
        showModStatus("Word is required to remove definition.", true, 'def-status-area');
        return;
    }

    const removeDefBtn = document.getElementById('remove-def-btn');
    const origText = removeDefBtn ? removeDefBtn.textContent : 'Remove Definition';
    if (removeDefBtn) {
        removeDefBtn.disabled = true;
        removeDefBtn.textContent = 'Removing...';
    }

    try {
        const response = await fetch('/api/mods/definitions/remove', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ word })
        });

        if (response.status === 401) {
            const authMsg = "⚠️ Authentication required: Please log in as moderator or refresh your session.";
            showModStatus(authMsg, true, 'def-inline-status');
            showModStatus(authMsg, true, 'def-status-area');
            return;
        }

        const data = await response.json();
        if (data.success) {
            if (wordInput) {
                wordInput.value = '';
                wordInput.focus();
            }
            const wordsStr = data.words ? data.words.join(', ') : word;
            const successMsg = `🗑️ Definition for "${wordsStr}" removed.`;
            showModStatus(successMsg, false, 'def-inline-status');
            showModStatus(successMsg, false, 'def-status-area');
            
            // Instantly re-add removed words to undefined list in-memory
            if (Array.isArray(undefinedWordsList)) {
                const wordsSet = (data.words || [word]).map(w => w.toUpperCase());
                wordsSet.forEach(w => {
                    if (!undefinedWordsList.includes(w)) undefinedWordsList.push(w);
                });
                undefinedWordsList.sort((a, b) => a.length - b.length || a.localeCompare(b));
                renderUndefinedWords();
            }
        } else {
            const errMsg = "❌ Error: " + (data.error || "Failed to remove definition.");
            showModStatus(errMsg, true, 'def-inline-status');
            showModStatus(errMsg, true, 'def-status-area');
        }
    } catch (err) {
        console.error("Error removing definition:", err);
        showModStatus("❌ Network error removing definition.", true, 'def-inline-status');
        showModStatus("❌ Network error removing definition.", true, 'def-status-area');
    } finally {
        if (removeDefBtn) {
            removeDefBtn.disabled = false;
            removeDefBtn.textContent = origText;
        }
    }
}


window.promptAddAddedWord = async function() {
    const word = prompt("Enter word to add to Added Words list:");
    if (!word) return;
    
    try {
        const response = await fetch('/api/mods/added_words/add', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ word: word.trim() })
        });
        const data = await response.json();
        
        if (data.success) {
            alert(data.message);
            if (window._comboClientCache) window._comboClientCache.clear();
            if (window._cachedFullWordLists) window._cachedFullWordLists = {};
            const toolsActive = document.getElementById('page-tools')?.classList.contains('active');
            const listsPaneActive = document.getElementById('tool-pane-lists')?.classList.contains('active');
            if (toolsActive && listsPaneActive && typeof window.loadAddedWords === 'function') {
                window.loadAddedWords('added');
            }
        } else {
            alert(data.error);
        }
    } catch (err) {
        console.error("Error adding word:", err);
        alert("Failed to add word.");
    }
};

window.promptRemoveAddedWord = async function() {
    const word = prompt("Enter word to remove from Added Words list:");
    if (!word) return;
    
    try {
        const response = await fetch('/api/mods/added_words/remove', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ word: word.trim().toUpperCase() })
        });
        const data = await response.json();
        
        if (data.success && (!data.not_found || (data.removed_words && data.removed_words.length > 0))) {
            alert(data.message || `Word "${word}" removed.`);
            if (window._comboClientCache) window._comboClientCache.clear();
            if (window._cachedFullWordLists) window._cachedFullWordLists = {};
            const toolsActive = document.getElementById('page-tools')?.classList.contains('active');
            const listsPaneActive = document.getElementById('tool-pane-lists')?.classList.contains('active');
            if (toolsActive && listsPaneActive && typeof window.loadAddedWords === 'function') {
                window.loadAddedWords('added');
            }
        } else {
            alert(data.error || data.message || `The sequence '${word}' is not present in AW.`);
        }
    } catch (err) {
        console.error("Error removing word:", err);
        alert("Network error: Could not reach the server.");
    }
};

// Undefined Words Table Support
let undefinedWordsList = [];
let undefRenderedCount = 0;
const UNDEF_BATCH_SIZE = 500;
let currentFilteredUndef = [];

async function loadUndefinedWords(force = false) {
    const container = document.getElementById('undef-words-container');
    if (!container) return;
    
    if (!window.currentUserIsMod) {
        container.style.display = 'none';
        return;
    }
    
    container.style.display = 'block';
    
    if (!force && Array.isArray(undefinedWordsList) && undefinedWordsList.length > 0) {
        renderUndefinedWords();
        return;
    }
    
    const countEl = document.getElementById('undef-words-count');
    const tbody = document.getElementById('undef-words-tbody');
    
    if (countEl) countEl.textContent = '(Loading...)';
    
    try {
        const url = force ? '/api/mods/definitions/undefined?force=true' : '/api/mods/definitions/undefined';
        const response = await fetch(url);
        const data = await response.json();
        
        if (data.success && Array.isArray(data.words)) {
            undefinedWordsList = data.words;
            renderUndefinedWords();
        } else {
            if (tbody) tbody.innerHTML = `<tr><td style="padding: 10px; color: #f43f5e; font-size: 0.85rem;">Failed to load words.</td></tr>`;
        }
    } catch (err) {
        console.error("Error loading undefined words:", err);
        if (tbody) tbody.innerHTML = `<tr><td style="padding: 10px; color: #f43f5e; font-size: 0.85rem;">Error loading words.</td></tr>`;
    }
}

function renderUndefinedWords() {
    const countEl = document.getElementById('undef-words-count');
    const tbody = document.getElementById('undef-words-tbody');
    const searchInput = document.getElementById('undef-search-input');
    const query = searchInput ? searchInput.value.trim().toUpperCase() : '';
    
    if (!tbody) return;
    
    currentFilteredUndef = query 
        ? undefinedWordsList.filter(w => w.includes(query))
        : undefinedWordsList;
        
    if (countEl) {
        countEl.textContent = `(${currentFilteredUndef.length.toLocaleString()} undefined)`;
    }
    
    if (currentFilteredUndef.length === 0) {
        tbody.innerHTML = `<tr><td style="padding: 10px; color: var(--text-secondary, #94a3b8); font-size: 0.85rem; text-align: center;">No undefined words found.</td></tr>`;
        return;
    }
    
    undefRenderedCount = 0;
    tbody.innerHTML = '';
    appendUndefBatch();
}

function appendUndefBatch() {
    const tbody = document.getElementById('undef-words-tbody');
    if (!tbody || undefRenderedCount >= currentFilteredUndef.length) return;
    
    const nextWords = currentFilteredUndef.slice(undefRenderedCount, undefRenderedCount + UNDEF_BATCH_SIZE);
    if (nextWords.length === 0) return;
    
    // Group words by length
    const groups = {};
    nextWords.forEach(word => {
        const len = word.length;
        if (!groups[len]) groups[len] = [];
        groups[len].push(word);
    });
    
    // Sort lengths ascending (fewest letters first)
    const lengths = Object.keys(groups).map(Number).sort((a, b) => a - b);
    
    // Build HTML rows with category headers
    const rowsHTML = [];
    lengths.forEach(len => {
        // Sort words within this length group alphabetically
        groups[len].sort((a, b) => a.localeCompare(b));
        
        // Check if header for this length already exists in DOM
        const existingHeader = tbody.querySelector(`.undef-header-${len}`);
        if (!existingHeader) {
            rowsHTML.push(`
                <tr class="undef-header-${len} mod-length-header">
                    <td>${len} Letters</td>
                </tr>
            `);
        }
        
        // Word Rows
        groups[len].forEach(word => {
            rowsHTML.push(`
                <tr class="mod-word-row" onclick="selectUndefinedWord('${word}')">
                    <td>${word}</td>
                </tr>
            `);
        });
    });
    
    tbody.insertAdjacentHTML('beforeend', rowsHTML.join(''));
    undefRenderedCount += nextWords.length;
}

window.selectUndefinedWord = function(word) {
    const wordInput = document.getElementById('def-word-input');
    const textInput = document.getElementById('def-text-input');
    if (wordInput) {
        wordInput.value = word;
    }
    if (textInput) {
        textInput.focus();
    }
};

window.loadUndefinedWords = loadUndefinedWords;
window.renderUndefinedWords = renderUndefinedWords;
window.appendUndefBatch = appendUndefBatch;

// Unpronounced Words Table Support
let unpronouncedWordsList = [];
let unpronRenderedCount = 0;
const UNPRON_BATCH_SIZE = 500;
let currentFilteredUnpron = [];

async function loadUnpronouncedWords(force = false) {
    const container = document.getElementById('unpron-words-container');
    if (!container) return;
    
    if (!window.currentUserIsMod) {
        container.style.display = 'none';
        return;
    }
    
    container.style.display = 'block';
    
    if (!force && Array.isArray(unpronouncedWordsList) && unpronouncedWordsList.length > 0) {
        renderUnpronouncedWords();
        return;
    }
    
    const countEl = document.getElementById('unpron-words-count');
    const tbody = document.getElementById('unpron-words-tbody');
    
    if (countEl) countEl.textContent = '(Loading...)';
    
    try {
        const url = force ? '/api/mods/pronunciations/unpronounced?force=true' : '/api/mods/pronunciations/unpronounced';
        const response = await fetch(url);
        const data = await response.json();
        
        if (data.success && Array.isArray(data.words)) {
            unpronouncedWordsList = data.words;
            renderUnpronouncedWords();
        } else {
            if (tbody) tbody.innerHTML = `<tr><td style="padding: 10px; color: #f43f5e; font-size: 0.85rem;">Failed to load words.</td></tr>`;
        }
    } catch (err) {
        console.error("Error loading unpronounced words:", err);
        if (tbody) tbody.innerHTML = `<tr><td style="padding: 10px; color: #f43f5e; font-size: 0.85rem;">Error loading words.</td></tr>`;
    }
}

function renderUnpronouncedWords() {
    const countEl = document.getElementById('unpron-words-count');
    const tbody = document.getElementById('unpron-words-tbody');
    const searchInput = document.getElementById('unpron-search-input');
    const minLenSelect = document.getElementById('unpron-min-len-select');
    const minLen = minLenSelect ? parseInt(minLenSelect.value, 10) : 5;
    const query = searchInput ? searchInput.value.trim().toUpperCase() : '';
    
    if (!tbody) return;
    
    currentFilteredUnpron = unpronouncedWordsList.filter(w => {
        if (query) {
            return w.includes(query) && (minLen <= 1 || w.length >= minLen || w.length >= query.length);
        }
        return w.length >= minLen;
    });
        
    if (countEl) {
        const lenLabel = minLen > 1 ? `, ${minLen}+ letters` : '';
        countEl.textContent = `(${currentFilteredUnpron.length.toLocaleString()} unpronounced${query ? '' : lenLabel})`;
    }
    
    if (currentFilteredUnpron.length === 0) {
        tbody.innerHTML = `<tr><td style="padding: 10px; color: var(--text-secondary, #94a3b8); font-size: 0.85rem; text-align: center;">No unpronounced words found.</td></tr>`;
        return;
    }
    
    unpronRenderedCount = 0;
    tbody.innerHTML = '';
    appendUnpronBatch();
}

function appendUnpronBatch() {
    const tbody = document.getElementById('unpron-words-tbody');
    if (!tbody || unpronRenderedCount >= currentFilteredUnpron.length) return;
    
    const nextWords = currentFilteredUnpron.slice(unpronRenderedCount, unpronRenderedCount + UNPRON_BATCH_SIZE);
    if (nextWords.length === 0) return;
    
    // Group words by length
    const groups = {};
    nextWords.forEach(word => {
        const len = word.length;
        if (!groups[len]) groups[len] = [];
        groups[len].push(word);
    });
    
    // Sort lengths ascending (fewest letters first)
    const lengths = Object.keys(groups).map(Number).sort((a, b) => a - b);
    
    // Build HTML rows with category headers
    const rowsHTML = [];
    lengths.forEach(len => {
        // Sort words within this length group alphabetically
        groups[len].sort((a, b) => a.localeCompare(b));
        
        // Check if header for this length already exists in DOM
        const existingHeader = tbody.querySelector(`.unpron-header-${len}`);
        if (!existingHeader) {
            rowsHTML.push(`
                <tr class="unpron-header-${len} mod-length-header">
                    <td>${len} Letters</td>
                </tr>
            `);
        }
        
        // Word Rows
        groups[len].forEach(word => {
            rowsHTML.push(`
                <tr class="mod-word-row" onclick="selectUnpronouncedWord('${word}')">
                    <td>${word}</td>
                </tr>
            `);
        });
    });
    
    tbody.insertAdjacentHTML('beforeend', rowsHTML.join(''));
    unpronRenderedCount += nextWords.length;
}

window.selectUnpronouncedWord = function(word) {
    const wordInput = document.getElementById('pron-word-input');
    const pronInput = document.getElementById('pron-value-input');
    if (wordInput) {
        wordInput.value = word;
    }
    if (pronInput) {
        pronInput.focus();
    }
};

window.loadUnpronouncedWords = loadUnpronouncedWords;
window.renderUnpronouncedWords = renderUnpronouncedWords;
window.appendUnpronBatch = appendUnpronBatch;

window.showModTab = function(tabId) {
    if (window._modsSlideTimeout) {
        clearTimeout(window._modsSlideTimeout);
        window._modsSlideTimeout = null;
    }
    const sidebar = document.querySelector('#page-mods .tools-sidebar');
    const content = document.querySelector('#page-mods .tools-content');
    const titleHeader = document.querySelector('#page-mods .page-title-header');
    let tabTitle = '';
    const activeBtn = sidebar ? sidebar.querySelector(`.tool-nav-btn[data-mod-tab="${tabId}"]`) : null;
    if (activeBtn) {
        const titleEl = activeBtn.querySelector('.tool-btn-title');
        if (titleEl) tabTitle = titleEl.textContent.trim();
    }
    if (!tabTitle && content) {
        const paneTitle = content.querySelector(`#mod-tab-${tabId} .tool-header h2`);
        if (paneTitle) tabTitle = paneTitle.textContent.trim();
    }
    const fullTitle = tabTitle ? `Mods - ${tabTitle}` : 'Mods';
    if (typeof window.updatePageTitleWithHelp === 'function') {
        const targetSel = (tabId === 'access') ? '#mod-tab-access .tool-header p' : null;
        const descEl = content ? content.querySelector(`#mod-tab-${tabId} .tool-header p`) : null;
        const modDesc = (window.TITLE_HELP_DESCRIPTIONS && window.TITLE_HELP_DESCRIPTIONS[fullTitle]) ? window.TITLE_HELP_DESCRIPTIONS[fullTitle] : (descEl ? descEl.textContent.trim() : '');
        window.updatePageTitleWithHelp('page-mods', fullTitle, modDesc, targetSel);
    } else if (titleHeader) {
        titleHeader.innerHTML = `<span class="page-title-text">${fullTitle}</span> <button class="title-help-btn" type="button" data-title="${fullTitle}">?</button>`;
        titleHeader.classList.remove('title-hidden');
    }
    if (!sidebar || !content) return;

    // Update active class on buttons
    sidebar.querySelectorAll('.tool-nav-btn').forEach(btn => {
        if (btn.dataset.modTab === tabId) {
            btn.classList.add('active');
        } else {
            btn.classList.remove('active');
        }
    });

    // Update active class on panes
    content.querySelectorAll('.tool-pane').forEach(pane => {
        if (pane.id === `mod-tab-${tabId}`) {
            pane.classList.add('active');
        } else {
            pane.classList.remove('active');
        }
    });
    content.classList.toggle('has-notice-active', tabId === 'notice');
    content.classList.toggle('has-tally-divisions-active', tabId === 'tally-divisions');

    if (tabId === 'ban') {
        if (!window._bannedIpsLoaded) loadIpBans();
    } else if (tabId === 'notice') {
        loadLobbyNotice();
    } else if (tabId === 'donations') {
        if (!window._donationsLoaded) loadModDonations();
    } else if (tabId === 'def') {
        loadUndefinedWords(false);
    } else if (tabId === 'pron') {
        loadUnpronouncedWords(false);
    } else if (tabId === 'access') {
        if (!window._modListLoaded) loadModList();
    } else if (tabId === 'added') {
        if (!window._addedWordsConfigLoaded && typeof loadAddedWordsConfig === 'function') loadAddedWordsConfig();
    } else if (tabId === 'ratings') {
        loadRatingConfigs();
        loadRatingAdjHistory();
        checkRatingAdjAuth();
    } else if (tabId === 'tally-divisions') {
        loadTallyDivisionsStatus();
        loadTallyDivisionsExamples();
    } else if (tabId === 'forum-maintenance') {
        loadForumThreadsStatus();
    }

    // Trigger scroll to content area on mobile with smooth sliding animation
    const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    if (isMobile) {
        const layout = document.querySelector('#page-mods .tools-split-layout');
        if (layout) {
            layout.scrollTo({ left: layout.clientWidth || layout.scrollWidth, behavior: 'smooth' });
        }
    }
};

window.switchModTab = window.showModTab;

window.resetModsTab = function(immediate = false) {
    if (window._modsSlideTimeout) {
        clearTimeout(window._modsSlideTimeout);
        window._modsSlideTimeout = null;
    }
    const layoutEl = document.querySelector('#page-mods .tools-split-layout');
    const sidebar = document.querySelector('#page-mods .tools-sidebar');
    const content = document.querySelector('#page-mods .tools-content');
    const titleHeader = document.querySelector('#page-mods .page-title-header');
    if (typeof window.updatePageTitleWithHelp === 'function') {
        window.updatePageTitleWithHelp('page-mods', 'Mods', 'Administrative and moderation controls for Morpheme.');
    } else if (titleHeader) {
        titleHeader.innerHTML = '<span class="page-title-text">Mods</span> <button class="title-help-btn" type="button" data-title="Mods" data-desc="Administrative and moderation controls for Morpheme.">?</button>';
        titleHeader.classList.remove('title-hidden');
    }

    if (immediate) {
        if (layoutEl) layoutEl.scrollLeft = 0;
        if (sidebar) sidebar.querySelectorAll('.tool-nav-btn').forEach(btn => btn.classList.remove('active'));
        if (content) content.querySelectorAll('.tool-pane').forEach(pane => pane.classList.remove('active'));
        return;
    }

    if (layoutEl) {
        layoutEl.scrollTo({ left: 0, behavior: 'smooth' });
    }

    window._modsSlideTimeout = setTimeout(() => {
        if (sidebar) sidebar.querySelectorAll('.tool-nav-btn').forEach(btn => btn.classList.remove('active'));
        if (content) content.querySelectorAll('.tool-pane').forEach(pane => pane.classList.remove('active'));
        window._modsSlideTimeout = null;
    }, 320);
};

function setupModsNavigation() {
    const sidebar = document.querySelector('#page-mods .tools-sidebar');
    if (!sidebar) return;

    sidebar.addEventListener('click', (e) => {
        const btn = e.target.closest('.tool-nav-btn');
        if (!btn) return;

        const tabId = btn.dataset.modTab;
        if (tabId) {
            window.showModTab(tabId);
        }
    });

    // Mobile Back button inside mods content with smooth sliding effect
    const modsBackBtn = document.getElementById('mods-mobile-back-btn');
    if (modsBackBtn) {
        modsBackBtn.addEventListener('click', () => {
            if (typeof window.resetModsTab === 'function') {
                window.resetModsTab(false);
            } else {
                const layoutEl = document.querySelector('#page-mods .tools-split-layout');
                if (layoutEl) {
                    layoutEl.scrollTo({ left: 0, behavior: 'smooth' });
                }
            }
        });
    }

    // Layout snapping and menu reset on navigation (immediate reset on all devices)
    const modsPage = document.getElementById('page-mods');
    if (modsPage) {
        let wasActive = modsPage.classList.contains('active');
        const observer = new MutationObserver(() => {
            const isActive = modsPage.classList.contains('active');
            if (isActive && !wasActive) {
                if (window._navigatingViaDefPopup) {
                    wasActive = isActive;
                    return;
                }
                if (typeof window.resetModsTab === 'function') {
                    window.resetModsTab(true);
                }
            }
            wasActive = isActive;
        });
        observer.observe(modsPage, {
            attributes: true,
            attributeFilter: ['class']
        });
    }


    // Mobile touch swipe handling for sliding back to mods list
    const modsContent = document.querySelector('#page-mods .tools-content');
    const modsSidebar = document.querySelector('#page-mods .tools-sidebar');
    if (modsContent && modsSidebar) {
        let touchStartX = 0;
        let touchStartY = 0;
        modsContent.addEventListener('touchstart', (e) => {
            touchStartX = e.changedTouches[0].screenX;
            touchStartY = e.changedTouches[0].screenY;
        }, { passive: true });
        
        modsContent.addEventListener('touchend', (e) => {
            const touchEndX = e.changedTouches[0].screenX;
            const touchEndY = e.changedTouches[0].screenY;
            const diffX = touchEndX - touchStartX;
            const diffY = touchEndY - touchStartY;
            
            // If swiped right (diffX > 80) and horizontal movement was dominant
            if (diffX > 80 && Math.abs(diffX) > Math.abs(diffY)) {
                if (typeof window.resetModsTab === 'function') {
                    window.resetModsTab(false);
                } else {
                    const layoutEl = document.querySelector('#page-mods .tools-split-layout');
                    if (layoutEl) layoutEl.scrollTo({ left: 0, behavior: 'smooth' });
                }
            }
        }, { passive: true });
    }

    // Mobile swipe up on "Mods" title to make it disappear
    const titleHeader = document.querySelector('#page-mods .page-title-header');
    if (titleHeader) {
        let titleTouchStartY = 0;
        let titleTouchStartX = 0;
        let isTitleTracking = false;

        titleHeader.addEventListener('touchstart', (e) => {
            const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
            if (!isMobile) return;

            // Only enable swipe-up to disappear when a tab is selected
            const activeBtn = document.querySelector('#page-mods .tools-sidebar .tool-nav-btn.active');
            const activePane = document.querySelector('#page-mods .tools-content .tool-pane.active');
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

    // Mobile swipe down from the top edge to restore "Mods" title if hidden
    if (modsPage) {
        let pageTouchStartY = 0;
        let pageTouchStartX = 0;
        let isPageTopTracking = false;

        modsPage.addEventListener('touchstart', (e) => {
            const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
            if (!isMobile) return;

            const th = document.querySelector('#page-mods .page-title-header');
            if (!th || !th.classList.contains('title-hidden')) return;

            if (e.touches && e.touches.length === 1) {
                const touchY = e.touches[0].clientY;
                const pageRect = modsPage.getBoundingClientRect();
                if (touchY - pageRect.top <= 70) {
                    pageTouchStartY = touchY;
                    pageTouchStartX = e.touches[0].clientX;
                    isPageTopTracking = true;
                }
            }
        }, { passive: true });

        modsPage.addEventListener('touchmove', (e) => {
            if (!isPageTopTracking) return;
            if (!e.touches || e.touches.length !== 1) return;

            const diffY = e.touches[0].clientY - pageTouchStartY;
            const diffX = Math.abs(e.touches[0].clientX - pageTouchStartX);

            // Swiping down (diffY > 15px) restores the title
            if (diffY > 15 && diffY > diffX) {
                isPageTopTracking = false;
                const th = document.querySelector('#page-mods .page-title-header');
                if (th) th.classList.remove('title-hidden');
            }
        }, { passive: true });

        modsPage.addEventListener('touchend', () => {
            isPageTopTracking = false;
        }, { passive: true });
    }
    // Setup donation management listeners
    const addDonationBtn = document.getElementById('add-donation-btn');
    if (addDonationBtn) {
        addDonationBtn.addEventListener('click', addModDonation);
    }
    const refreshDonationsBtn = document.getElementById('refresh-donations-btn');
    if (refreshDonationsBtn) {
        refreshDonationsBtn.addEventListener('click', loadModDonations);
    }
    const donorAmountInput = document.getElementById('mod-donor-amount');
    if (donorAmountInput) {
        donorAmountInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                addModDonation();
            }
        });
    }
    const donorNameInput = document.getElementById('mod-donor-name');
    if (donorNameInput) {
        donorNameInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                addModDonation();
            }
        });
    }

    setupRatingAdjHandlers();
    setupTallyDivisionsHandlers();
}

async function loadModDonations() {
    const emptyEl = document.getElementById('mod-donations-empty');
    const tableWrap = document.getElementById('mod-donations-table-wrap');
    const tbody = document.getElementById('mod-donations-tbody');
    const countEl = document.getElementById('mod-donations-count');
    if (!tbody) return;

    try {
        const res = await fetch('/api/mods/donations/list');
        const data = await res.json();
        const donations = data.donations || [];
        window._donationsLoaded = true;
        if (countEl) countEl.innerText = donations.length;

        if (donations.length === 0) {
            if (emptyEl) emptyEl.style.display = 'block';
            if (tableWrap) tableWrap.style.display = 'none';
            tbody.innerHTML = '';
            return;
        }

        if (emptyEl) emptyEl.style.display = 'none';
        if (tableWrap) tableWrap.style.display = 'block';

        tbody.innerHTML = donations.map(d => {
            const dateStr = typeof window.formatAppDate === 'function' ? window.formatAppDate(d.timestamp, true) : (d.timestamp || '');
            const isAnon = Boolean(d.is_anonymous);
            return `
                <tr style="border-bottom: 1px solid rgba(255,255,255,0.05);">
                    <td style="padding: 8px; color: var(--text-secondary); white-space: nowrap;">${dateStr}</td>
                    <td style="padding: 8px; font-weight: 700; color: #fff;">${escapeHTML(d.donor_name || 'Anonymous')}</td>
                    <td style="padding: 8px; font-weight: 800; color: #4ade80;">$${parseFloat(d.amount).toFixed(2)}</td>
                    <td style="padding: 8px; color: ${isAnon ? '#f43f5e' : 'var(--text-secondary)'};">${isAnon ? 'Yes (Anon)' : 'Public'}</td>
                    <td style="padding: 8px;"><span style="font-size: 0.75rem; padding: 2px 8px; border-radius: 10px; background: rgba(74, 222, 128, 0.15); color: #4ade80; font-weight: 600;">Confirmed</span></td>
                    <td style="padding: 8px; text-align: right;">
                        <button class="mini-action-btn secondary" style="background: rgba(244, 63, 94, 0.15); border-color: rgba(244, 63, 94, 0.4); color: #f43f5e; padding: 3px 8px; font-size: 0.75rem;" onclick="deleteModDonation(${d.id})">🗑️ Delete</button>
                    </td>
                </tr>
            `;
        }).join('');
    } catch (err) {
        console.error("Error loading donations:", err);
    }
}

async function addModDonation() {
    const nameInput = document.getElementById('mod-donor-name');
    const amountInput = document.getElementById('mod-donor-amount');
    const anonCheckbox = document.getElementById('mod-donor-anon');

    const donor_name = nameInput ? nameInput.value.trim() : '';
    const amount = amountInput ? parseFloat(amountInput.value) : 0;
    const is_anonymous = anonCheckbox ? anonCheckbox.checked : false;

    if (!donor_name) {
        showModStatus("Please enter a donor name or username.", true, 'donation-status-area');
        return;
    }
    if (!amount || isNaN(amount) || amount <= 0) {
        showModStatus("Please enter a valid donation amount greater than $0.", true, 'donation-status-area');
        return;
    }

    try {
        const res = await fetch('/api/mods/donations/add', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ donor_name, amount, is_anonymous })
        });
        const data = await res.json();
        if (data.success) {
            showModStatus(`Successfully recorded $${amount.toFixed(2)} donation for "${donor_name}"!`, false, 'donation-status-area');
            if (nameInput) nameInput.value = '';
            if (amountInput) amountInput.value = '';
            if (anonCheckbox) anonCheckbox.checked = false;
            window._donationsLoaded = false;
            loadModDonations();
            if (typeof window.initDonatePage === 'function') {
                window.initDonatePage();
            }
        } else {
            showModStatus(data.error || "Failed to record donation.", true, 'donation-status-area');
        }
    } catch (err) {
        console.error("Error adding donation:", err);
        showModStatus("Network error recording donation.", true, 'donation-status-area');
    }
}

async function deleteModDonation(id) {
    if (!confirm("Are you sure you want to delete this donation record? This will remove it from the Hall of Fame and progress meter.")) {
        return;
    }

    try {
        const res = await fetch('/api/mods/donations/delete', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id })
        });
        const data = await res.json();
        if (data.success) {
            showModStatus("Donation record deleted.", false, 'donation-status-area');
            window._donationsLoaded = false;
            loadModDonations();
            if (typeof window.initDonatePage === 'function') {
                window.initDonatePage();
            }
        } else {
            showModStatus(data.error || "Failed to delete donation.", true, 'donation-status-area');
        }
    } catch (err) {
        console.error("Error deleting donation:", err);
        showModStatus("Network error deleting donation.", true, 'donation-status-area');
    }
}

window.loadModDonations = loadModDonations;
window.addModDonation = addModDonation;
window.deleteModDonation = deleteModDonation;

// --- CONSTANT PARAMETER RATING ADJUSTMENT ---

let _ratingConfigsCache = [];

async function checkRatingAdjAuth() {
    const warningEl = document.getElementById('rating-adj-auth-warning');
    const applyBtn = document.getElementById('apply-rating-adj-btn');
    const enactBtn = document.getElementById('rating-enact-unrated-btn');
    const revokeBtn = document.getElementById('rating-revoke-unrated-btn');

    // Default to enabled so admin is never locked out by client state delay
    [applyBtn, enactBtn, revokeBtn].forEach(btn => {
        if (btn) {
            btn.disabled = false;
            btn.style.opacity = '1';
            btn.style.cursor = 'pointer';
        }
    });

    try {
        const res = await fetch('/api/mods/status');
        const data = await res.json();
        const isRoot = Boolean(data.is_root);
        if (warningEl) {
            warningEl.style.display = isRoot ? 'none' : 'block';
        }
        if (!isRoot) {
            [applyBtn, enactBtn, revokeBtn].forEach(btn => {
                if (btn) {
                    btn.disabled = true;
                    btn.style.opacity = '0.5';
                    btn.style.cursor = 'not-allowed';
                }
            });
            document.querySelectorAll('.mod-policy-toggle-input').forEach(inp => {
                inp.disabled = true;
                const label = inp.closest('.mod-toggle-switch');
                if (label) {
                    label.style.opacity = '0.45';
                    label.style.cursor = 'not-allowed';
                    label.title = 'Restricted: Only jeffb can toggle rating placement switches.';
                }
            });
        }
    } catch (e) {
        console.warn("Could not check mod status:", e);
    }
}

async function loadRatingConfigs() {
    const container = document.getElementById('rating-configs-container');
    if (!container) return;

    checkRatingAdjAuth();

    try {
        const res = await fetch('/api/mods/rating-configs');
        if (!res.ok) {
            container.innerHTML = `<div style="padding: 15px; color: #ef4444; text-align: center;">Failed to load configurations (${res.status})</div>`;
            return;
        }
        const data = await res.json();
        const isRoot = data.is_root !== undefined ? Boolean(data.is_root) : true;
        _ratingConfigsCache = data.configs || [];

        // Update Stats Overview Banner
        const totals = data.totals || {};
        const statEstEl = document.getElementById('stat-total-established');
        const stat1200El = document.getElementById('stat-total-1200');
        const stat1200BreakdownEl = document.getElementById('stat-1200-breakdown');
        const statUnratedPoliciesEl = document.getElementById('stat-total-unrated-policies');
        const statPlayingNowEl = document.getElementById('stat-total-playing-now');
        const statPlayedTodayEl = document.getElementById('stat-total-played-today');
        if (statEstEl) statEstEl.textContent = totals.established_count ?? '--';
        if (stat1200El) stat1200El.textContent = totals.count_1200 ?? '--';
        if (stat1200BreakdownEl) {
            stat1200BreakdownEl.textContent = totals.count_1200 !== undefined
                ? `(${totals.unestablished_1200 || 0} provisional <50 games, ${totals.established_1200 || 0} established ≥50 games)`
                : '';
        }
        if (statUnratedPoliciesEl) statUnratedPoliciesEl.textContent = totals.unrated_placement_configs ?? '0';
        if (statPlayingNowEl) {
            const pNow = totals.total_playing_now ?? 0;
            const pEst = totals.total_playing_established ?? 0;
            statPlayingNowEl.textContent = pNow > 0 ? `${pNow} (${pEst} est.)` : '0';
        }
        if (statPlayedTodayEl) statPlayedTodayEl.textContent = totals.total_played_today ?? '0';

        const previouslyChecked = new Set(Array.from(document.querySelectorAll('.rating-cfg-checkbox:checked')).map(cb => cb.value));

        // Group into categories
        const groups = {
            'Accumulative (ACC)': [],
            'First-Come-First-Served (FCFS)': [],
            'Split Points': [],
            'Cube (3D)': []
        };

        _ratingConfigsCache.forEach(cfg => {
            const keyLower = cfg.key.toLowerCase();
            if (keyLower.startsWith('accumulative')) {
                groups['Accumulative (ACC)'].push(cfg);
            } else if (keyLower.startsWith('fcfs')) {
                groups['First-Come-First-Served (FCFS)'].push(cfg);
            } else if (keyLower.startsWith('split')) {
                groups['Split Points'].push(cfg);
            } else {
                groups['Cube (3D)'].push(cfg);
            }
        });

        let html = '';
        for (const [groupName, configs] of Object.entries(groups)) {
            if (configs.length === 0) continue;
            html += `
                <div class="rating-group-block" style="background: rgba(255, 255, 255, 0.03); border: 1px solid var(--input-border); border-radius: 6px; padding: 10px 12px;">
                    <div style="font-size: 0.85rem; font-weight: 700; color: var(--text-primary); margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center;">
                        <span>${groupName}</span>
                        <span style="font-size: 0.75rem; opacity: 0.6; font-weight: normal;">${configs.length} configs</span>
                    </div>
                    <div style="display: grid; grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); gap: 10px;">
            `;

            configs.forEach(c => {
                const estCount = c.established_count !== undefined ? c.established_count : (c.user_count || 0);
                const hasUsers = estCount > 0;
                const cardBorder = hasUsers ? 'rgba(59, 130, 246, 0.4)' : 'var(--input-border)';
                const cardBg = hasUsers ? 'rgba(59, 130, 246, 0.08)' : 'var(--bg-surface)';
                const avgText = (c.avg_rating !== null && c.avg_rating !== undefined) ? ` <span style="opacity: 0.85; font-size: 0.72rem; font-weight: normal;">(avg ${c.avg_rating})</span>` : '';
                const c1200 = c.count_1200 || 0;
                const isChecked = previouslyChecked.has(c.key);
                const playingNow = c.playing_now || 0;
                const playingEst = c.playing_established || 0;
                const playedToday = c.played_today || 0;

                const isUnratedActive = Boolean(c.unrated_placement);
                const switchTitle = !isRoot
                    ? `Restricted: Only jeffb can toggle rating placement switches.`
                    : (isUnratedActive
                        ? `10-Round Zero-Change Equilibrium Est. policy is ACTIVE for ${c.label}. Toggle OFF to return to Start at 1200.`
                        : `Start at 1200 active for ${c.label}. Toggle ON to enact transfer over to 10-Round Zero-Change Equilibrium Est.`);

                html += `
                    <div class="rating-cfg-card" style="display: flex; flex-direction: column; gap: 7px; padding: 10px 12px; border-radius: 7px; border: 1px solid ${cardBorder}; background: ${cardBg}; user-select: none; transition: border-color 0.15s ease;">
                        <!-- Row 1: Checkbox & Parameter Title with Live Activity Counts Right Next to It -->
                        <div style="display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;">
                            <label style="display: flex; align-items: center; gap: 8px; overflow: hidden; flex: 1 1 auto; min-width: 110px; cursor: pointer; margin: 0;">
                                <input type="checkbox" class="rating-cfg-checkbox" value="${c.key}" data-users="${estCount}" ${isChecked ? 'checked' : ''} style="cursor: pointer; width: 16px; height: 16px; margin: 0; flex-shrink: 0;">
                                <span style="font-size: 0.86rem; font-weight: 700; color: var(--text-primary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;" title="${c.label}">${c.label}</span>
                            </label>
                            <!-- Activity Badges right next to parameters -->
                            <div style="display: flex; align-items: center; gap: 5px; flex-shrink: 0; font-size: 0.72rem;">
                                <span style="display: inline-flex; align-items: center; gap: 4px; padding: 2px 7px; border-radius: 10px; font-weight: 600; background: ${playingNow > 0 ? 'rgba(34, 197, 94, 0.18)' : 'rgba(255, 255, 255, 0.05)'}; color: ${playingNow > 0 ? '#22c55e' : 'var(--text-secondary)'}; border: 1px solid ${playingNow > 0 ? 'rgba(34, 197, 94, 0.4)' : 'rgba(255, 255, 255, 0.1)'};" title="${playingNow} user${playingNow === 1 ? '' : 's'} playing currently in these parameters (${playingEst} established)">
                                    <span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: ${playingNow > 0 ? '#22c55e' : 'var(--text-40)'}; ${playingNow > 0 ? 'box-shadow: 0 0 6px rgba(34, 197, 94, 0.6);' : ''}"></span>
                                    ${playingNow} playing${playingNow > 0 ? ` (${playingEst} est.)` : ''}
                                </span>
                                <span style="display: inline-flex; align-items: center; padding: 2px 7px; border-radius: 10px; font-weight: 600; background: ${playedToday > 0 ? 'rgba(56, 189, 248, 0.18)' : 'rgba(255, 255, 255, 0.05)'}; color: ${playedToday > 0 ? '#38bdf8' : 'var(--text-secondary)'}; border: 1px solid ${playedToday > 0 ? 'rgba(56, 189, 248, 0.4)' : 'rgba(255, 255, 255, 0.1)'};" title="${playedToday} user${playedToday === 1 ? '' : 's'} have played in these parameters total today">
                                    📅 ${playedToday} today
                                </span>
                            </div>
                        </div>

                        <!-- Row 2: Full Width Dedicated Rating Counts -->
                        <div style="display: flex; align-items: center; justify-content: space-between; font-size: 0.75rem; padding-left: 24px; color: var(--text-secondary); line-height: 1.3;">
                            <span style="color: ${hasUsers ? '#60a5fa' : 'inherit'}; font-weight: ${hasUsers ? '600' : 'normal'};">
                                ${estCount} established${avgText}
                            </span>
                            <span style="color: ${c1200 > 0 ? '#c084fc' : 'inherit'}; font-weight: ${c1200 > 0 ? '600' : 'normal'}; flex-shrink: 0;" title="${c.unestablished_1200 || 0} provisional (<50 multiplayer games), ${c.established_1200 || 0} established (≥50 multiplayer games)">
                                ${c1200} @ 1200
                            </span>
                        </div>

                        <!-- Row 3: Toggle Switch with Transfer Status -->
                        <div style="display: flex; align-items: center; justify-content: space-between; font-size: 0.73rem; padding-left: 24px; padding-top: 4px; border-top: 1px solid rgba(128, 128, 128, 0.18); gap: 6px;">
                            <span style="color: ${isUnratedActive ? '#10b981' : 'var(--text-secondary)'}; font-weight: 600; line-height: 1.25;">
                                ${isUnratedActive ? '⚡ 10-Round Zero-Change Equilibrium Est.' : 'Start at 1200'}
                            </span>
                            <div style="display: inline-flex; align-items: center; gap: 6px; flex-shrink: 0;">
                                <span style="font-size: 0.68rem; font-weight: 800; letter-spacing: 0.5px; color: ${isUnratedActive ? '#10b981' : '#64748b'};">${isUnratedActive ? 'ON' : 'OFF'}</span>
                                <label class="mod-toggle-switch" style="position: relative; display: inline-block; width: 38px; height: 20px; flex-shrink: 0; margin: 0; cursor: ${isRoot ? 'pointer' : 'not-allowed'}; opacity: ${isRoot ? '1' : '0.45'};" title="${switchTitle}">
                                    <input type="checkbox" class="mod-policy-toggle-input" data-key="${c.key}" ${isUnratedActive ? 'checked' : ''} ${!isRoot ? 'disabled' : ''} onchange="window.toggleSingleRatingPolicy && window.toggleSingleRatingPolicy('${c.key}', this.checked); event.stopPropagation();" style="opacity: 0; width: 0; height: 0; margin: 0; position: absolute;">
                                    <span class="mod-toggle-slider" style="position: absolute; top: 0; left: 0; right: 0; bottom: 0; border-radius: 20px; transition: all .2s ease; background-color: ${isUnratedActive ? '#10b981' : '#64748b'}; border: 1px solid ${isUnratedActive ? '#059669' : '#475569'}; box-shadow: inset 0 1px 2px rgba(0,0,0,0.25);">
                                        <span style="position: absolute; content: ''; height: 14px; width: 14px; left: 2px; top: 2px; background-color: #ffffff; border-radius: 50%; transition: all .2s ease; transform: ${isUnratedActive ? 'translateX(18px)' : 'translateX(0px)'}; box-shadow: 0 1px 3px rgba(0,0,0,0.45);"></span>
                                    </span>
                                </label>
                            </div>
                        </div>
                    </div>
                `;
            });

            html += `
                    </div>
                </div>
            `;
        }

        container.innerHTML = html;

        // Bind checkbox change listeners
        container.querySelectorAll('.rating-cfg-checkbox').forEach(cb => {
            cb.addEventListener('change', updateRatingSelectionSummary);
        });

        updateRatingSelectionSummary();
    } catch (err) {
        console.error("Error loading rating configs:", err);
        container.innerHTML = `<div style="padding: 15px; color: #ef4444; text-align: center;">Error loading configurations</div>`;
    }
}

function updateRatingSelectionSummary() {
    const checkboxes = document.querySelectorAll('.rating-cfg-checkbox:checked');
    const summaryEl = document.getElementById('rating-selection-summary');
    if (!summaryEl) return;

    let totalUsers = 0;
    checkboxes.forEach(cb => {
        totalUsers += parseInt(cb.dataset.users || '0', 10);
    });

    summaryEl.textContent = `Selected: ${checkboxes.length} configuration${checkboxes.length === 1 ? '' : 's'} (${totalUsers} firmly established rating${totalUsers === 1 ? '' : 's'})`;
}

async function loadRatingAdjHistory() {
    const container = document.getElementById('rating-adj-history-container');
    if (!container) return;

    try {
        const res = await fetch('/api/mods/rating-adjustments/history');
        if (!res.ok) return;
        const data = await res.json();
        const history = data.history || [];

        if (history.length === 0) {
            container.innerHTML = '<div style="padding: 12px; text-align: center; opacity: 0.6;">No adjustments recorded yet.</div>';
            return;
        }

        container.innerHTML = history.map(item => {
            const isPos = item.delta > 0;
            const deltaBadge = `<span style="font-weight: 700; color: ${isPos ? '#10b981' : '#ef4444'};">${isPos ? '+' : ''}${item.delta}</span>`;
            
            const cfgLabels = (item.configs || []).map(cfg => {
                const found = _ratingConfigsCache.find(c => c.key === cfg);
                return found ? found.label : cfg;
            });
            const cfgSummary = cfgLabels.length <= 3 
                ? cfgLabels.join(', ') 
                : `${cfgLabels.slice(0, 3).join(', ')} +${cfgLabels.length - 3} more`;

            const dateStr = item.timestamp ? new Date(item.timestamp).toLocaleString() : 'Recently';

            return `
                <div style="padding: 8px 10px; border-bottom: 1px solid rgba(255, 255, 255, 0.08); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px;">
                    <div>
                        <span style="font-weight: 600; color: var(--text-primary);">${item.admin_username || 'Admin'}</span>
                        <span style="opacity: 0.7;"> adjusted ratings by </span>
                        ${deltaBadge}
                        <span style="opacity: 0.7;"> on </span>
                        <span style="font-weight: 600;" title="${cfgLabels.join(', ')}">${cfgSummary}</span>
                    </div>
                    <div style="font-size: 0.75rem; opacity: 0.6; white-space: nowrap;">
                        <span>${item.users_affected || 0} users updated</span> • <span>${dateStr}</span>
                    </div>
                </div>
            `;
        }).join('');
    } catch (err) {
        console.error("Error loading rating adj history:", err);
    }
}

async function applyRatingAdjustment() {
    if (window._isApplyingRatingAdj) return;
    window._isApplyingRatingAdj = true;
    try {
        const deltaInput = document.getElementById('rating-adj-delta');
        const delta = parseInt(deltaInput ? deltaInput.value : '0', 10);
        if (isNaN(delta) || delta === 0) {
            showModStatus("Please enter a valid non-zero integer point value (e.g. 1, 25, or -25).", true, 'rating-adj-status-area');
            return;
        }

        const checkedBoxes = Array.from(document.querySelectorAll('.rating-cfg-checkbox:checked'));
        if (checkedBoxes.length === 0) {
            showModStatus("Please select at least one configuration to adjust.", true, 'rating-adj-status-area');
            return;
        }

        const configs = checkedBoxes.map(cb => cb.value);
        let totalUsers = 0;
        checkedBoxes.forEach(cb => {
            totalUsers += parseInt(cb.dataset.users || '0', 10);
        });

        const actionWord = delta > 0 ? 'INCREASE' : 'REDUCE';
        const confirmMsg = `ATTENTION: You are about to ${actionWord} ratings by ${Math.abs(delta)} point${Math.abs(delta) === 1 ? '' : 's'} for ALL users in ${configs.length} constant parameter configuration(s).\n\n` +
                           `Selected configurations: ${configs.length}\n` +
                           `Users currently affected: ${totalUsers}\n` +
                           `Active game rooms: Live players will be updated immediately.\n\n` +
                           `Are you sure you want to proceed?`;

        if (!window.confirm(confirmMsg)) {
            return;
        }

        const applyBtn = document.getElementById('apply-rating-adj-btn');
        if (applyBtn) {
            applyBtn.disabled = true;
            applyBtn.textContent = 'Applying Adjustment...';
        }

        try {
            const res = await fetch('/api/mods/adjust-ratings', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ delta, configs })
            });
            const data = await res.json();
            if (data.success) {
                const sign = delta > 0 ? '+' : '';
                showModStatus(`Successfully adjusted ratings by ${sign}${delta} across ${data.configs.length} configuration(s)! ${data.users_affected} database record(s) and ${data.active_rooms_updated || 0} active room(s) updated immediately.`, false, 'rating-adj-status-area');
                if (deltaInput) deltaInput.value = '';
                loadRatingConfigs();
                loadRatingAdjHistory();
            } else {
                showModStatus(data.error || "Failed to adjust ratings.", true, 'rating-adj-status-area');
            }
        } catch (err) {
            console.error("Error applying rating adjustment:", err);
            showModStatus("Network error while applying rating adjustment.", true, 'rating-adj-status-area');
        } finally {
            if (applyBtn) {
                applyBtn.disabled = false;
                applyBtn.textContent = '🚀 Apply Rating Adjustment';
            }
        }
    } finally {
        window._isApplyingRatingAdj = false;
    }
}

window.toggleSingleRatingPolicy = async function (configKey, enable) {
    const actionDesc = enable ? "enact" : "revoke";
    try {
        const res = await fetch('/api/mods/toggle-unrated-placement', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ configs: [configKey], enabled: enable })
        });
        const data = await res.json();
        if (res.ok && data.success) {
            showModStatus(`Successfully ${enable ? 'enacted' : 'revoked'} transfer over to 10-Round Zero-Change Equilibrium Est. for ${configKey}.`, false, 'rating-adj-status-area');
            await loadRatingConfigs();
        } else {
            showModStatus(data.error || `Failed to ${actionDesc} 10-Round Zero-Change Equilibrium Est. policy.`, true, 'rating-adj-status-area');
            await loadRatingConfigs();
        }
    } catch (err) {
        console.error("Error toggling rating policy:", err);
        showModStatus("Network error while updating rating policy.", true, 'rating-adj-status-area');
        await loadRatingConfigs();
    }
};

window.batchToggleRatingPolicy = async function (enable) {
    if (window._isBatchTogglingRatingPolicy) return;
    window._isBatchTogglingRatingPolicy = true;
    try {
        const checkedBoxes = Array.from(document.querySelectorAll('.rating-cfg-checkbox:checked'));
        if (checkedBoxes.length === 0) {
            showModStatus(`Please select at least one configuration to ${enable ? 'enact' : 'revoke'} 10-Round Zero-Change Equilibrium Est. policy.`, true, 'rating-adj-status-area');
            return;
        }
        const configs = checkedBoxes.map(cb => cb.value);
        const actionDesc = enable ? "enacting" : "revoking";
        const res = await fetch('/api/mods/toggle-unrated-placement', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ configs: configs, enabled: enable })
        });
        const data = await res.json();
        if (res.ok && data.success) {
            const count = (data.configs || []).length;
            showModStatus(`Successfully ${enable ? 'enacted' : 'revoked'} transfer over to 10-Round Zero-Change Equilibrium Est. for ${count} configuration(s)! New users henceforth will ${enable ? 'start unrated with a white square for 10 rounds, establishing their rating at round 10' : 'Start at 1200'}.`, false, 'rating-adj-status-area');
            await loadRatingConfigs();
        } else {
            showModStatus(data.error || `Failed while ${actionDesc} 10-Round Zero-Change Equilibrium Est. policy.`, true, 'rating-adj-status-area');
        }
    } catch (err) {
        console.error("Error batch toggling rating policy:", err);
        showModStatus("Network error while updating rating policy.", true, 'rating-adj-status-area');
    } finally {
        window._isBatchTogglingRatingPolicy = false;
    }
};

function setupRatingAdjHandlers() {
    // Delta preset buttons
    document.querySelectorAll('.mod-rating-preset-btn').forEach(btn => {
        btn.onclick = () => {
            const deltaInput = document.getElementById('rating-adj-delta');
            if (deltaInput) {
                deltaInput.value = btn.dataset.val;
            }
        };
    });

    // Select All
    const selectAllBtn = document.getElementById('rating-adj-select-all');
    if (selectAllBtn) {
        selectAllBtn.onclick = () => {
            document.querySelectorAll('.rating-cfg-checkbox').forEach(cb => { cb.checked = true; });
            updateRatingSelectionSummary();
        };
    }

    // Deselect All
    const deselectAllBtn = document.getElementById('rating-adj-deselect-all');
    if (deselectAllBtn) {
        deselectAllBtn.onclick = () => {
            document.querySelectorAll('.rating-cfg-checkbox').forEach(cb => { cb.checked = false; });
            updateRatingSelectionSummary();
        };
    }

    // Batch Enact Unrated
    const enactBtn = document.getElementById('rating-enact-unrated-btn');
    if (enactBtn) {
        enactBtn.onclick = () => window.batchToggleRatingPolicy(true);
    }

    // Batch Revoke Unrated
    const revokeBtn = document.getElementById('rating-revoke-unrated-btn');
    if (revokeBtn) {
        revokeBtn.onclick = () => window.batchToggleRatingPolicy(false);
    }

    // Apply Button
    const applyBtn = document.getElementById('apply-rating-adj-btn');
    if (applyBtn) {
        applyBtn.onclick = applyRatingAdjustment;
    }

    // Refresh history
    const refreshHistoryBtn = document.getElementById('refresh-rating-adj-history-btn');
    if (refreshHistoryBtn) {
        refreshHistoryBtn.onclick = loadRatingAdjHistory;
    }
}

// ---------------------------------------------------------------------------
// TALLY DIVISIONS BOARD HARDNESS CONTROLLER
// ---------------------------------------------------------------------------
window._tallyDivisionsState = false;
window._tallyDivisionsIsJeffb = false;

async function loadTallyDivisionsStatus() {
    try {
        const u = localStorage.getItem('morpheme_username') || '';
        const headers = u ? { 'X-Username': u } : {};
        const res = await fetch('/api/mods/tally-divisions/status', { headers });
        if (!res.ok) return;
        const data = await res.json();
        window._tallyDivisionsState = !!data.use_tally_divisions;
        window._tallyDivisionsIsJeffb = !!data.is_jeffb;

        const badge = document.getElementById('tally-divisions-status-badge');
        const toggleInput = document.getElementById('tally-divisions-toggle-input');
        const btn = document.getElementById('tally-divisions-toggle-btn');

        if (badge) {
            if (window._tallyDivisionsState) {
                badge.textContent = 'ACTIVE (Live Tally Divisions)';
                badge.style.background = '#10b981';
                badge.style.color = '#fff';
            } else {
                badge.textContent = 'INACTIVE (uniqueNWL)';
                badge.style.background = '#64748b';
                badge.style.color = '#fff';
            }
        }

        if (toggleInput) {
            toggleInput.checked = window._tallyDivisionsState;
            if (!window._tallyDivisionsIsJeffb) {
                toggleInput.title = 'Only jeffb can toggle this switch';
                toggleInput.style.cursor = 'not-allowed';
            } else {
                toggleInput.title = 'Toggle Tally Divisions Mode';
                toggleInput.style.cursor = 'pointer';
            }
        }

        if (btn) {
            if (window._tallyDivisionsState) {
                btn.textContent = 'Revert to uniqueNWL';
                btn.style.background = '#ef4444';
                btn.style.borderColor = '#dc2626';
                btn.style.color = '#fff';
            } else {
                btn.textContent = 'Enable Tally Mode';
                btn.style.background = '#0284c7';
                btn.style.borderColor = '#0369a1';
                btn.style.color = '#fff';
            }
            if (!window._tallyDivisionsIsJeffb) {
                btn.title = 'Only jeffb can toggle this switch';
                btn.style.opacity = '0.6';
            } else {
                btn.title = 'Click to toggle';
                btn.style.opacity = '1';
            }
        }

        // Populate threshold selectors
        if (data.hard_thresholds) {
            ['5', '6', '7', '8', '9'].forEach(len => {
                const sel = document.getElementById(`tally-thresh-${len}`);
                if (sel && data.hard_thresholds[len] !== undefined) {
                    sel.value = String(data.hard_thresholds[len]);
                }
            });
        }
        // Populate Word List bonus inputs
        if (data.list_bonuses) {
            const cswInp = document.getElementById('tally-bonus-csw-only');
            const awInp = document.getElementById('tally-bonus-aw');
            if (cswInp && data.list_bonuses.CSW_ONLY !== undefined) {
                cswInp.value = String(data.list_bonuses.CSW_ONLY);
            }
            if (awInp && data.list_bonuses.AW !== undefined) {
                awInp.value = String(data.list_bonuses.AW);
            }
        }
    } catch (e) {
        console.error('[TallyDivisions] Error loading status:', e);
    }
}

async function toggleTallyDivisions(e) {
    const toggleInput = document.getElementById('tally-divisions-toggle-input');
    const btn = document.getElementById('tally-divisions-toggle-btn');

    if (!window._tallyDivisionsIsJeffb) {
        if (e && typeof e.preventDefault === 'function') e.preventDefault();
        if (toggleInput) toggleInput.checked = window._tallyDivisionsState;
        showTallyStatus('⚠️ Unauthorized: Only jeffb can toggle the Tally Divisions switch.', '#ef4444');
        return;
    }

    if (toggleInput) toggleInput.disabled = true;
    if (btn) btn.disabled = true;

    try {
        const nextState = toggleInput ? toggleInput.checked : !window._tallyDivisionsState;
        const u = localStorage.getItem('morpheme_username') || '';
        const headers = { 'Content-Type': 'application/json' };
        if (u) headers['X-Username'] = u;
        const res = await fetch('/api/mods/tally-divisions/toggle', {
            method: 'POST',
            headers,
            body: JSON.stringify({ enabled: nextState })
        });
        const data = await res.json();
        if (data.success) {
            showTallyStatus(`✓ Board hardness now using ${nextState ? 'Live Tally Divisions' : 'uniqueNWL.txt'}.`, '#10b981');
            await loadTallyDivisionsStatus();
        } else {
            showTallyStatus(`⚠️ Error: ${data.error || 'Failed to toggle'}`, '#ef4444');
            if (toggleInput) toggleInput.checked = window._tallyDivisionsState;
        }
    } catch (e) {
        showTallyStatus(`⚠️ Network error: ${e.message}`, '#ef4444');
        if (toggleInput) toggleInput.checked = window._tallyDivisionsState;
    } finally {
        if (toggleInput) toggleInput.disabled = false;
        if (btn) btn.disabled = false;
    }
}

async function saveTallyThresholds() {
    if (!window._tallyDivisionsIsJeffb) {
        showTallyStatus('⚠️ Unauthorized: Only jeffb can modify thresholds.', '#ef4444');
        return;
    }

    const saveBtn = document.getElementById('tally-save-thresholds-btn');
    if (saveBtn) saveBtn.disabled = true;

    const thresholds = {};
    ['5', '6', '7', '8', '9'].forEach(len => {
        const sel = document.getElementById(`tally-thresh-${len}`);
        if (sel) thresholds[len] = parseInt(sel.value, 10);
    });

    const cswInp = document.getElementById('tally-bonus-csw-only');
    const awInp = document.getElementById('tally-bonus-aw');
    const list_bonuses = {
        NWL: 0,
        CSW_ONLY: cswInp ? Math.max(0, parseInt(cswInp.value, 10) || 0) : 1,
        AW: awInp ? Math.max(0, parseInt(awInp.value, 10) || 0) : 2
    };

    try {
        const u = localStorage.getItem('morpheme_username') || '';
        const headers = { 'Content-Type': 'application/json' };
        if (u) headers['X-Username'] = u;
        const res = await fetch('/api/mods/tally-divisions/thresholds', {
            method: 'POST',
            headers,
            body: JSON.stringify({ hard_thresholds: thresholds, list_bonuses })
        });
        const data = await res.json();
        if (data.success) {
            showTallyStatus('✓ Division thresholds & Word List bonuses saved.', '#10b981');
            window._tallyDivisionsExamplesCache = {};
            if (window._wordChartCacheByDict) window._wordChartCacheByDict = {};
            loadTallyDivisionsExamples(true);
        } else {
            showTallyStatus(`⚠️ Error: ${data.error || 'Failed to save'}`, '#ef4444');
        }
    } catch (e) {
        showTallyStatus(`⚠️ Network error: ${e.message}`, '#ef4444');
    } finally {
        if (saveBtn) saveBtn.disabled = false;
    }
}

window._tallyDivisionsExamplesCache = window._tallyDivisionsExamplesCache || {};
window._tallyDivisionsPrefetchPromise = null;

window.prefetchTallyDivisions = function() {
    if (!window.currentUserIsMod) return;
    if (!window._tallyDivisionsStatusLoaded) {
        loadTallyDivisionsStatus();
    }
    if (!window._tallyDivisionsExamplesCache['ALL'] && !window._tallyDivisionsPrefetchPromise) {
        const u = localStorage.getItem('morpheme_username') || '';
        const headers = u ? { 'X-Username': u } : {};
        window._tallyDivisionsPrefetchPromise = fetch('/api/mods/tally-divisions/examples?dict=ALL', { headers })
            .then(res => res.ok ? res.json() : null)
            .then(data => {
                if (data && data.success && data.examples) {
                    window._tallyDivisionsExamplesCache['ALL'] = data;
                }
                return data;
            })
            .catch(() => null)
            .finally(() => {
                window._tallyDivisionsPrefetchPromise = null;
            });
    }
};

function renderTallyDivisionsExamples(container, examples) {
    let html = '';

    ['5', '6', '7', '8', '9'].forEach(lenStr => {
        const lData = examples[lenStr];
        if (!lData) return;

        const len = lData.length;
        const maxDivs = lData.max_divisions;
        const basePts = lData.base_points;
        const maxFinds = lData.max_count;
        const thresh = lData.threshold;

        html += `
        <div style="background: var(--bg-card); border: 1px solid var(--input-border); border-radius: 8px; padding: 14px; margin-bottom: 4px;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; border-bottom: 1px solid rgba(255,255,255,0.08); padding-bottom: 8px;">
                <div>
                    <span style="font-weight: 800; font-size: 1.05rem; color: #38bdf8;">${len}-Letter Words</span>
                    <span style="font-size: 0.82rem; opacity: 0.75; margin-left: 8px;">(${maxDivs} Divisions | Base: ${basePts} pts | Top Find Count: ${maxFinds})</span>
                </div>
                <span style="font-size: 0.78rem; font-weight: 700; padding: 2px 8px; border-radius: 4px; background: rgba(168, 85, 247, 0.2); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.35);">
                    Hard Threshold: ≥ Div ${thresh}
                </span>
            </div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px;">
        `;

        for (let d = 1; d <= maxDivs; d++) {
            const dData = lData.divisions[String(d)] || { points: basePts + (d - 1), range_str: '', words: [] };
            const isHard = d >= thresh;
            const badgeColor = isHard ? '#ef4444' : '#10b981';
            const cardBorder = isHard ? 'rgba(239, 68, 68, 0.3)' : 'rgba(16, 185, 129, 0.25)';
            const wcNum = (typeof dData.word_count === 'number') ? dData.word_count : null;
            const wcLabel = wcNum !== null ? `${wcNum.toLocaleString()} word${wcNum === 1 ? '' : 's'}` : '';

            html += `
                <div style="background: var(--bg-surface); border: 1px solid ${cardBorder}; border-radius: 6px; padding: 10px; box-sizing: border-box;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; flex-wrap: wrap; gap: 4px;">
                        <span style="font-weight: 700; font-size: 0.85rem; color: ${badgeColor};">
                            Div ${d} (${dData.points} pts)${wcLabel ? ` <span style="opacity: 0.85; font-weight: 600;">— ${wcLabel}</span>` : ''} ${isHard ? '🔥 Hard' : ''}
                        </span>
                        <span style="font-size: 0.74rem; opacity: 0.7;">${dData.range_str}</span>
                    </div>
                    <div style="display: flex; flex-wrap: wrap; gap: 5px;">
            `;

            if (dData.words && dData.words.length > 0) {
                dData.words.forEach(item => {
                    const wSafe = item.word.replace(/'/g, "\\'");
                    html += `
                        <span class="clickable-word-link" onclick="if(window.lookupWord){window.lookupWord('${wSafe}',event);}else if(window.fetchDefinition){window.fetchDefinition('${wSafe}');}" 
                              title="Click to view definition for ${item.word}" 
                              style="display: inline-block; padding: 3px 7px; font-size: 0.78rem; font-weight: 700; border-radius: 4px; background: rgba(56, 189, 248, 0.12); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.3); cursor: pointer;">
                            ${item.word} <span style="font-size: 0.68rem; opacity: 0.75;">(${item.count})</span>
                        </span>
                    `;
                });
            } else {
                html += `<span style="font-size: 0.75rem; opacity: 0.5; font-style: italic;">No words in this count range yet</span>`;
            }

            html += `
                    </div>
                </div>
            `;
        }

        html += `
            </div>
        </div>
        `;
    });

    container.innerHTML = html;
    window._tallyDivisionsExamplesLoaded = true;
}

async function loadTallyDivisionsExamples(isRepopulate = false) {
    const container = document.getElementById('tally-examples-container');
    const btn = document.getElementById('tally-repopulate-examples-btn');
    if (!container) return;

    const dictSelect = document.getElementById('tally-examples-dict');
    const dictVal = dictSelect ? dictSelect.value : 'ALL';

    if (!isRepopulate && window._tallyDivisionsExamplesCache[dictVal]) {
        renderTallyDivisionsExamples(container, window._tallyDivisionsExamplesCache[dictVal].examples);
        return;
    }

    if (btn) {
        btn.disabled = true;
        btn.innerHTML = '⏳ Sampling...';
    }

    try {
        let data = null;
        if (!isRepopulate && dictVal === 'ALL' && window._tallyDivisionsPrefetchPromise) {
            data = await window._tallyDivisionsPrefetchPromise;
        }
        if (!data) {
            const u = localStorage.getItem('morpheme_username') || '';
            const headers = u ? { 'X-Username': u } : {};
            const res = await fetch(`/api/mods/tally-divisions/examples?dict=${encodeURIComponent(dictVal)}`, { headers });
            data = await res.json();
        }
        if (!data || !data.success || !data.examples) {
            container.innerHTML = '<div style="color: #ef4444; padding: 12px;">Failed to load division examples.</div>';
            return;
        }

        window._tallyDivisionsExamplesCache[dictVal] = data;
        renderTallyDivisionsExamples(container, data.examples);
        if (isRepopulate) {
            showTallyStatus('✓ Division examples repopulated.', '#38bdf8');
        }
    } catch (e) {
        container.innerHTML = `<div style="color: #ef4444; padding: 12px;">Error: ${e.message}</div>`;
    } finally {
        if (btn) {
            btn.disabled = false;
            btn.innerHTML = '🔄 Repopulate Examples';
        }
    }
}

function showTallyStatus(msg, color) {
    const area = document.getElementById('tally-div-status-area');
    if (area) {
        area.innerHTML = `<span style="color: ${color};">${msg}</span>`;
        setTimeout(() => {
            if (area.innerHTML.includes(msg)) area.innerHTML = '';
        }, 5000);
    }
}

function setupTallyDivisionsHandlers() {
    const toggleInput = document.getElementById('tally-divisions-toggle-input');
    if (toggleInput) toggleInput.onchange = (e) => toggleTallyDivisions(e);

    const toggleBtn = document.getElementById('tally-divisions-toggle-btn');
    if (toggleBtn) toggleBtn.onclick = toggleTallyDivisions;

    const saveBtn = document.getElementById('tally-save-thresholds-btn');
    if (saveBtn) saveBtn.onclick = saveTallyThresholds;

    const repopBtn = document.getElementById('tally-repopulate-examples-btn');
    if (repopBtn) repopBtn.onclick = () => loadTallyDivisionsExamples(true);
}

window.loadTallyDivisionsStatus = loadTallyDivisionsStatus;
window.toggleTallyDivisions = toggleTallyDivisions;
window.saveTallyThresholds = saveTallyThresholds;
window.loadTallyDivisionsExamples = loadTallyDivisionsExamples;
window.setupTallyDivisionsHandlers = setupTallyDivisionsHandlers;

window.loadRatingConfigs = loadRatingConfigs;
window.updateRatingSelectionSummary = updateRatingSelectionSummary;
window.loadRatingAdjHistory = loadRatingAdjHistory;
window.applyRatingAdjustment = applyRatingAdjustment;
window.setupRatingAdjHandlers = setupRatingAdjHandlers;
window.checkRatingAdjAuth = checkRatingAdjAuth;

// --- FORUM THREAD MAINTENANCE ---
let _forumMaintenanceData = null;
let _forumSelectedCategoryIds = new Set();
let _forumCategoryLimits = {};

function initForumCategoryLimits() {
    try {
        const saved = localStorage.getItem('morpheme_forum_category_limits');
        if (saved) {
            const parsed = JSON.parse(saved);
            if (parsed && typeof parsed === 'object') {
                _forumCategoryLimits = parsed;
            }
        }
    } catch (e) {
        console.warn('Failed to load forum category limits from localStorage', e);
    }
}
initForumCategoryLimits();

function saveForumCategoryLimits() {
    try {
        localStorage.setItem('morpheme_forum_category_limits', JSON.stringify(_forumCategoryLimits));
    } catch (e) {}
}

function getBulkForumThreadsLimit() {
    const input = document.getElementById('forum-thread-keep-limit-input');
    if (!input) return 300;
    let val = parseInt(input.value, 10);
    if (isNaN(val) || val < 1) val = 300;
    return val;
}

function getCategoryLimit(catId) {
    const cid = String(catId);
    if (_forumCategoryLimits[cid] !== undefined) {
        const val = parseInt(_forumCategoryLimits[cid], 10);
        if (!isNaN(val) && val >= 1) return val;
    }
    return getBulkForumThreadsLimit();
}

function setCategoryLimit(catId, limit) {
    const cid = String(catId);
    let val = parseInt(limit, 10);
    if (isNaN(val) || val < 1) val = 300;
    _forumCategoryLimits[cid] = val;
    saveForumCategoryLimits();
}

function updateForumMaintenanceSummary() {
    if (!_forumMaintenanceData || !_forumMaintenanceData.categories) return;

    const categories = _forumMaintenanceData.categories;
    const totalCategories = categories.length;
    const selectedCount = _forumSelectedCategoryIds.size;
    const summaryBadge = document.getElementById('forum-total-summary-badge');
    const selectionSummary = document.getElementById('forum-selection-summary');
    const pruneBtn = document.getElementById('prune-forum-threads-btn');
    const bulkApplyBtn = document.getElementById('forum-apply-bulk-limit-btn');

    if (selectionSummary) {
        if (selectedCount > 0) {
            selectionSummary.textContent = `(${selectedCount} of ${totalCategories} selected)`;
            selectionSummary.style.color = '#ef4444';
            selectionSummary.style.fontWeight = '600';
        } else {
            selectionSummary.textContent = `(0 selected - affects all)`;
            selectionSummary.style.color = 'var(--text-secondary)';
            selectionSummary.style.fontWeight = 'normal';
        }
    }

    if (bulkApplyBtn) {
        if (selectedCount > 0) {
            bulkApplyBtn.textContent = `Apply to Selected (${selectedCount})`;
        } else {
            bulkApplyBtn.textContent = `Apply to All`;
        }
    }

    let totalThreads = 0;
    let totalPrunableAll = 0;
    let targetPrunable = 0;
    let targetThreadCount = 0;

    categories.forEach(cat => {
        const limit = getCategoryLimit(cat.category_id);
        const count = cat.thread_count || 0;
        const prunable = Math.max(0, count - limit);
        totalThreads += count;
        totalPrunableAll += prunable;

        const isTarget = (selectedCount === 0 || _forumSelectedCategoryIds.has(cat.category_id));
        if (isTarget) {
            targetPrunable += prunable;
            targetThreadCount += count;
        }
    });

    if (summaryBadge) {
        if (selectedCount > 0) {
            if (targetPrunable > 0) {
                summaryBadge.innerHTML = `<span style="color: #ef4444; font-weight: 700;">Selected: ${targetPrunable} to prune (${targetThreadCount} threads)</span> &bull; <span style="color: var(--text-secondary);">Overall: ${totalPrunableAll} prunable</span>`;
            } else {
                summaryBadge.innerHTML = `<span style="color: #10b981; font-weight: 700;">Selected: All within limit (${targetThreadCount} threads)</span> &bull; <span style="color: var(--text-secondary);">Overall: ${totalPrunableAll} prunable</span>`;
            }
        } else {
            if (totalPrunableAll > 0) {
                summaryBadge.innerHTML = `<span style="color: #ef4444; font-weight: 700;">${totalThreads} threads across ${totalCategories} categories &bull; ${totalPrunableAll} to prune</span>`;
            } else {
                summaryBadge.innerHTML = `<span style="color: #10b981; font-weight: 700;">${totalThreads} total threads &bull; All categories within limits</span>`;
            }
        }
    }

    if (pruneBtn) {
        if (selectedCount > 1) {
            pruneBtn.innerHTML = `✂️ Prune ${selectedCount} Selected Categories (${targetPrunable} to prune)`;
        } else if (selectedCount === 1) {
            const singleCatId = Array.from(_forumSelectedCategoryIds)[0];
            const catObj = categories.find(c => c.category_id === singleCatId);
            const catName = catObj ? catObj.category_name : 'Selected';
            pruneBtn.innerHTML = `✂️ Prune "${escapeHtml(catName)}" (${targetPrunable} to prune)`;
        } else {
            pruneBtn.innerHTML = `✂️ Prune All Categories (${totalPrunableAll} to prune)`;
        }
    }
}

function attachForumCategoryItemHandlers() {
    const listContainer = document.getElementById('forum-categories-list-container');
    if (!listContainer) return;

    // Checkbox toggles
    listContainer.querySelectorAll('.forum-cat-checkbox').forEach(cb => {
        cb.onchange = (e) => {
            const catId = parseInt(e.target.dataset.catId, 10);
            if (e.target.checked) {
                _forumSelectedCategoryIds.add(catId);
            } else {
                _forumSelectedCategoryIds.delete(catId);
            }
            const row = listContainer.querySelector(`.forum-cat-row[data-cat-id="${catId}"]`);
            if (row) {
                row.classList.toggle('is-selected', e.target.checked);
            }
            const outer = listContainer.querySelector(`.forum-cat-box-outer[data-cat-id="${catId}"]`);
            if (outer) {
                outer.classList.toggle('is-selected', e.target.checked);
            }
            updateForumMaintenanceSummary();
        };
    });

    // Individual Category Limit inputs
    listContainer.querySelectorAll('.forum-cat-limit-input').forEach(input => {
        input.oninput = (e) => {
            const catId = parseInt(e.target.dataset.catId, 10);
            let val = parseInt(e.target.value, 10);
            if (isNaN(val) || val < 1) val = 1;
            setCategoryLimit(catId, val);

            if (_forumMaintenanceData && _forumMaintenanceData.categories) {
                const catObj = _forumMaintenanceData.categories.find(c => c.category_id === catId);
                if (catObj) {
                    const count = catObj.thread_count || 0;
                    const prunable = Math.max(0, count - val);
                    const keep = Math.min(count, val);
                    const isOverLimit = prunable > 0;

                    const statsEl = listContainer.querySelector(`.forum-cat-stats-label[data-cat-id="${catId}"]`);
                    if (statsEl) {
                        statsEl.innerHTML = `Total: <strong>${count}</strong> threads &bull; Keep: <strong>${keep}</strong> &bull; Excess: <strong>${prunable}</strong>`;
                    }

                    const badgeContainer = listContainer.querySelector(`.forum-cat-badge-container[data-cat-id="${catId}"]`);
                    if (badgeContainer) {
                        badgeContainer.innerHTML = isOverLimit
                            ? `<span class="forum-cat-badge is-over-limit">✂️ ${prunable} to prune</span>`
                            : `<span class="forum-cat-badge is-within-limit">✓ ≤ ${val} (${count})</span>`;
                    }
                }
            }
            updateForumMaintenanceSummary();
        };
    });

    // Single category prune button
    listContainer.querySelectorAll('.forum-cat-single-prune-btn').forEach(btn => {
        btn.onclick = (e) => {
            const catId = parseInt(e.target.dataset.catId, 10);
            const catName = e.target.dataset.catName || 'this category';
            pruneSingleCategory(catId, catName);
        };
    });
}

function renderForumCategoriesList() {
    const listContainer = document.getElementById('forum-categories-list-container');
    if (!listContainer || !_forumMaintenanceData) return;

    const categories = _forumMaintenanceData.categories;
    if (!categories || categories.length === 0) {
        listContainer.innerHTML = `<div class="forum-maint-empty">No categories found.</div>`;
        updateForumMaintenanceSummary();
        return;
    }

    let html = '';
    categories.forEach(cat => {
        const catId = cat.category_id;
        const isSelected = _forumSelectedCategoryIds.has(catId);
        const limit = getCategoryLimit(catId);
        const count = cat.thread_count || 0;
        const prunable = Math.max(0, count - limit);
        const keep = Math.min(count, limit);
        const isOverLimit = prunable > 0;

        const badgeHtml = isOverLimit
            ? `<span class="forum-cat-badge is-over-limit">✂️ ${prunable} to prune</span>`
            : `<span class="forum-cat-badge is-within-limit">✓ ≤ ${limit} (${count})</span>`;

        html += `
            <div class="forum-cat-box-outer ${isSelected ? 'is-selected' : ''}" data-cat-id="${catId}">
                <div class="forum-cat-row ${isSelected ? 'is-selected' : ''}" data-cat-id="${catId}">
                    <div class="forum-cat-main-col">
                        <div class="forum-cat-header-row">
                            <label class="forum-cat-name-label" for="forum-cat-cb-${catId}">
                                <input type="checkbox" id="forum-cat-cb-${catId}" class="forum-cat-checkbox" data-cat-id="${catId}" ${isSelected ? 'checked' : ''} title="Select this category">
                                <span class="forum-cat-name-text">${escapeHtml(cat.category_name)}</span>
                            </label>
                            <div class="forum-cat-badge-container" data-cat-id="${catId}">
                                ${badgeHtml}
                            </div>
                        </div>
                        <div class="forum-cat-stats-label" data-cat-id="${catId}">
                            Total: <strong>${count}</strong> threads &bull; Keep: <strong>${keep}</strong> &bull; Excess: <strong>${prunable}</strong>
                        </div>
                    </div>
                    <div class="forum-cat-actions-row">
                        <div class="forum-cat-limit-group">
                            <label for="forum-cat-limit-${catId}">Limit:</label>
                            <input type="number" id="forum-cat-limit-${catId}" class="forum-cat-limit-input" data-cat-id="${catId}" value="${limit}" min="1" max="10000" step="10" title="Thread limit for this category">
                        </div>
                        <button type="button" class="forum-cat-single-prune-btn" data-cat-id="${catId}" data-cat-name="${escapeHtml(cat.category_name)}" title="Prune this category only">
                            ✂️ Prune
                        </button>
                    </div>
                </div>
            </div>
        `;
    });

    listContainer.innerHTML = html;
    attachForumCategoryItemHandlers();
    updateForumMaintenanceSummary();
}

async function loadForumThreadsStatus() {
    const listContainer = document.getElementById('forum-categories-list-container');
    const refreshBtn = document.getElementById('refresh-forum-threads-btn');

    if (refreshBtn) refreshBtn.disabled = true;

    try {
        const response = await fetch(`/api/mods/forum/threads_status`);
        const data = await response.json();
        
        if (!data.success) {
            showModStatus(data.error || 'Failed to fetch forum status.', true, 'forum-prune-status-area');
            if (listContainer) {
                listContainer.innerHTML = `<div style="text-align: center; color: #ef4444; padding: 16px;">Failed to load forum status: ${escapeHtml(data.error || 'Unknown error')}</div>`;
            }
            return;
        }

        _forumMaintenanceData = data;
        renderForumCategoriesList();
    } catch (err) {
        console.error('Error fetching forum thread status:', err);
        showModStatus('Network error fetching forum status.', true, 'forum-prune-status-area');
    } finally {
        if (refreshBtn) refreshBtn.disabled = false;
    }
}

async function pruneSingleCategory(catId, catName) {
    const limit = getCategoryLimit(catId);
    let catObj = null;
    if (_forumMaintenanceData && _forumMaintenanceData.categories) {
        catObj = _forumMaintenanceData.categories.find(c => c.category_id === catId);
    }
    const count = catObj ? (catObj.thread_count || 0) : 0;
    const prunable = Math.max(0, count - limit);

    let confirmMsg = `Are you sure you want to prune category "${catName}" down to the ${limit} most active threads?`;
    if (prunable > 0) {
        confirmMsg = `Are you sure you want to prune category "${catName}" down to the ${limit} most active threads?\n\nThis will permanently delete ${prunable} excess thread(s) along with all replies, reactions, and bookmarks.\n\nThis action cannot be undone.`;
    } else {
        confirmMsg = `Category "${catName}" currently has ${count} thread(s), which is already within its limit of ${limit}.\n\nDo you still want to run the verification and pruning process?`;
    }

    if (!confirm(confirmMsg)) return;

    showModStatus(`Pruning category "${catName}" (limit: ${limit})...`, false, 'forum-prune-status-area');

    try {
        const response = await fetch('/api/mods/forum/prune_threads', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                category_ids: [catId],
                category_limits: { [catId]: limit },
                limit: limit
            })
        });
        const data = await response.json();
        if (data.success) {
            showModStatus(data.message, false, 'forum-prune-status-area');
            alert(data.message);
            await loadForumThreadsStatus();
        } else {
            showModStatus(data.error || 'Failed to prune category.', true, 'forum-prune-status-area');
            alert('Error: ' + (data.error || 'Failed to prune category.'));
        }
    } catch (err) {
        console.error('Error pruning single category:', err);
        showModStatus('Network error while pruning category.', true, 'forum-prune-status-area');
        alert('Network error while pruning category.');
    }
}

async function pruneForumThreads() {
    if (!_forumMaintenanceData || !_forumMaintenanceData.categories) {
        alert('Forum categories have not loaded yet. Please wait or click Refresh.');
        return;
    }

    const categories = _forumMaintenanceData.categories;
    const selectedCount = _forumSelectedCategoryIds.size;
    const isFiltered = (selectedCount > 0);

    const targetCategories = isFiltered
        ? categories.filter(c => _forumSelectedCategoryIds.has(c.category_id))
        : categories;

    if (targetCategories.length === 0) {
        alert('Please select at least one category to prune, or click Select All.');
        return;
    }

    let targetPrunable = 0;
    const catLimitsMap = {};
    const catBreakdownLines = [];

    targetCategories.forEach(cat => {
        const limit = getCategoryLimit(cat.category_id);
        const count = cat.thread_count || 0;
        const prunable = Math.max(0, count - limit);
        targetPrunable += prunable;
        catLimitsMap[cat.category_id] = limit;
        catBreakdownLines.push(`• ${cat.category_name}: Limit ${limit} (Total: ${count}${prunable > 0 ? `, ✂️ ${prunable} will be deleted` : ', ✓ 0 to prune'})`);
    });

    let confirmMsg = '';
    const scopeLabel = isFiltered ? `${targetCategories.length} selected Category/Categories` : `ALL ${targetCategories.length} Categories`;

    if (targetPrunable > 0) {
        confirmMsg = `Are you sure you want to prune ${scopeLabel}?\n\n` +
            catBreakdownLines.join('\n') +
            `\n\nTotal threads to permanently delete: ${targetPrunable}\n\nThis will permanently remove threads beyond each category limit along with all their replies, reactions, and bookmarks.\n\nThis action cannot be undone.`;
    } else {
        confirmMsg = `All ${scopeLabel} are currently within their respective limits:\n\n` +
            catBreakdownLines.join('\n') +
            `\n\nDo you still want to run the verification and pruning process?`;
    }

    if (!confirm(confirmMsg)) return;

    const pruneBtn = document.getElementById('prune-forum-threads-btn');
    if (pruneBtn) {
        pruneBtn.disabled = true;
        pruneBtn.innerHTML = `✂️ Pruning ${scopeLabel}...`;
    }

    showModStatus(`Pruning ${scopeLabel}...`, false, 'forum-prune-status-area');

    try {
        const payload = {
            limit: getBulkForumThreadsLimit(),
            category_limits: catLimitsMap
        };
        if (isFiltered) {
            payload.category_ids = targetCategories.map(c => c.category_id);
        }

        const response = await fetch('/api/mods/forum/prune_threads', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await response.json();

        if (data.success) {
            showModStatus(data.message, false, 'forum-prune-status-area');
            alert(data.message);
            await loadForumThreadsStatus();
        } else {
            showModStatus(data.error || 'Failed to prune forum threads.', true, 'forum-prune-status-area');
            alert('Error: ' + (data.error || 'Failed to prune forum threads.'));
        }
    } catch (err) {
        console.error('Error pruning forum threads:', err);
        showModStatus('Network error while pruning threads.', true, 'forum-prune-status-area');
        alert('Network error while pruning threads.');
    } finally {
        if (pruneBtn) {
            pruneBtn.disabled = false;
        }
        updateForumMaintenanceSummary();
    }
}

function setupForumMaintenanceHandlers() {
    const pruneBtn = document.getElementById('prune-forum-threads-btn');
    if (pruneBtn) {
        pruneBtn.onclick = pruneForumThreads;
    }
    const refreshBtn = document.getElementById('refresh-forum-threads-btn');
    if (refreshBtn) {
        refreshBtn.onclick = () => loadForumThreadsStatus();
    }
    const bulkApplyBtn = document.getElementById('forum-apply-bulk-limit-btn');
    if (bulkApplyBtn) {
        bulkApplyBtn.onclick = () => {
            const val = getBulkForumThreadsLimit();
            if (!_forumMaintenanceData || !_forumMaintenanceData.categories) return;

            const targetCats = _forumSelectedCategoryIds.size > 0
                ? _forumMaintenanceData.categories.filter(c => _forumSelectedCategoryIds.has(c.category_id))
                : _forumMaintenanceData.categories;

            targetCats.forEach(cat => {
                setCategoryLimit(cat.category_id, val);
            });

            renderForumCategoriesList();
            showModStatus(`Applied limit of ${val} to ${targetCats.length} category/categories.`, false, 'forum-prune-status-area');
        };
    }
    const selectAllBtn = document.getElementById('forum-select-all-btn');
    if (selectAllBtn) {
        selectAllBtn.onclick = () => {
            if (!_forumMaintenanceData || !_forumMaintenanceData.categories) return;
            _forumMaintenanceData.categories.forEach(cat => {
                _forumSelectedCategoryIds.add(cat.category_id);
            });
            renderForumCategoriesList();
        };
    }
    const deselectAllBtn = document.getElementById('forum-deselect-all-btn');
    if (deselectAllBtn) {
        deselectAllBtn.onclick = () => {
            _forumSelectedCategoryIds.clear();
            renderForumCategoriesList();
        };
    }
    const limitInput = document.getElementById('forum-thread-keep-limit-input');
    if (limitInput) {
        limitInput.addEventListener('input', () => {
            updateForumMaintenanceSummary();
        });
    }
}

window.loadForumThreadsStatus = loadForumThreadsStatus;
window.pruneForumThreads = pruneForumThreads;
window.pruneSingleCategory = pruneSingleCategory;
window.setupForumMaintenanceHandlers = setupForumMaintenanceHandlers;

// Initialize setupModsNavigation and handlers when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => {
        setupModsNavigation();
        setupForumMaintenanceHandlers();
    });
} else {
    setupModsNavigation();
    setupForumMaintenanceHandlers();
}


