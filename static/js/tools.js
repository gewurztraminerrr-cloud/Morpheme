var _steadyLoaderRafId = null;
var _fullListAllWords = [];
var _fullListRenderedStart = 0;
var _fullListRenderedEnd = 0;
var _virtualProgressCount = 0;
window._cachedFullWordLists = window._cachedFullWordLists || {};

function initToolsModules() {
    const inits = [
        setupToolsNavigation, setupProfileTool, setupComboChecker, setupListsTool,
        setupWordsToWorkOnTool,
        setupSequenceTool, setupManualTool, setupRandomWordTool, setupWotdTool,
        setupSubanagramsTool, setupIsValidTool, setupPrivateMessaging, setupMiniProfileModal,
        setupImageLightbox, setupUnscrambleTool, setupFindCountTool, setupPersonalTimer,
        setupReverseDictionaryTool
    ];
    inits.forEach(fn => {
        try {
            if (typeof fn === 'function') fn();
        } catch (e) {
            console.error('[Tools Init Error]', fn.name, e);
        }
    });
}

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initToolsModules);
} else {
    initToolsModules();
}

// NEW: Global UTC Timestamp Parser to prevent local timezone offsets
window.parseUTCTimestamp = function(isoStr) {
    if (!isoStr) return new Date();
    if (typeof isoStr === 'number') return new Date(isoStr);
    const dateStr = isoStr.includes('Z') || isoStr.includes('+') ? isoStr.replace(' ', 'T') : isoStr.replace(' ', 'T') + 'Z';
    return new Date(dateStr);
};

// NEW: Dynamic Text Size Calibrator for Sequences and Words in Tools
window.applyDynamicSequenceStyle = function(el, textOrLength) {
    if (!el) return;

    // Determine the text representation for measurement
    let text = '';
    if (typeof textOrLength === 'string' && textOrLength.trim() !== '' && textOrLength.trim() !== '...' && !textOrLength.trim().toLowerCase().includes('load')) {
        text = textOrLength.trim().toUpperCase();
    } else if (el.textContent && el.textContent.trim() !== '' && el.textContent.trim() !== '...' && !el.textContent.trim().toLowerCase().includes('load')) {
        text = el.textContent.trim().toUpperCase();
    }

    const len = text ? text.length : (typeof textOrLength === 'number' ? textOrLength : (parseInt(textOrLength, 10) || 7));
    if (!len) return;

    if (!text || text.length !== len) {
        text = 'W'.repeat(Math.max(1, len));
    }

    // Measure available width from container
    const container = el.closest('.unscramble-game-area') || el.closest('.subanagrams-game-area') || el.closest('.random-word-container') || el.parentElement || el;
    let availWidth = 0;
    if (container && container.clientWidth > 0) {
        const containerCs = window.getComputedStyle(container);
        const pad = parseFloat(containerCs.paddingLeft || 0) + parseFloat(containerCs.paddingRight || 0);
        availWidth = Math.max(container.clientWidth - pad - 24, 60);
    }
    if (!availWidth || availWidth < 100) {
        availWidth = Math.max(Math.min(window.innerWidth - 60, 560), 240);
    }

    // Determine initial letter-spacing (px)
    let letterSpacing = 2;
    if (len <= 6) {
        letterSpacing = 8;
    } else if (len <= 8) {
        letterSpacing = 6;
    } else if (len <= 10) {
        letterSpacing = 4;
    } else if (len <= 12) {
        letterSpacing = 3;
    } else if (len <= 15) {
        letterSpacing = 2;
    } else {
        letterSpacing = 1;
    }

    const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    let maxCeiling = isMobile ? 44 : 64;
    if (len <= 6) {
        maxCeiling = isMobile ? 48 : 72;
    } else if (len <= 8) {
        maxCeiling = isMobile ? 42 : 60;
    } else if (len <= 10) {
        maxCeiling = isMobile ? 36 : 50;
    } else if (len <= 12) {
        maxCeiling = isMobile ? 30 : 42;
    } else if (len <= 15) {
        maxCeiling = isMobile ? 26 : 36;
    } else {
        maxCeiling = isMobile ? 22 : 30;
    }

    // Off-screen measurement probe
    const probe = document.createElement('span');
    probe.style.cssText = [
        'position:fixed',
        'top:-9999px',
        'left:-9999px',
        'white-space:nowrap',
        'visibility:hidden',
        'font-family:' + (window.getComputedStyle(el).fontFamily || "'Outfit', sans-serif"),
        'font-weight:900',
        'letter-spacing:' + letterSpacing + 'px',
        'text-transform:uppercase',
        'pointer-events:none'
    ].join(';');
    probe.textContent = text;
    document.body.appendChild(probe);

    let lo = 12, hi = maxCeiling, best = lo;
    for (let i = 0; i < 20; i++) {
        const mid = (lo + hi) / 2;
        probe.style.fontSize = mid + 'px';
        if (probe.scrollWidth <= availWidth) {
            best = mid;
            lo = mid + 0.25;
        } else {
            hi = mid - 0.25;
        }
    }

    // If still slightly overflowing even at lower bound or if container is narrow, reduce letter-spacing
    if (probe.scrollWidth > availWidth && letterSpacing > 1) {
        letterSpacing = 1;
        probe.style.letterSpacing = '1px';
        lo = 10;
        hi = maxCeiling;
        for (let i = 0; i < 20; i++) {
            const mid = (lo + hi) / 2;
            probe.style.fontSize = mid + 'px';
            if (probe.scrollWidth <= availWidth) {
                best = mid;
                lo = mid + 0.25;
            } else {
                hi = mid - 0.25;
            }
        }
    }

    document.body.removeChild(probe);

    el.style.setProperty('font-size', best + 'px', 'important');
    el.style.setProperty('letter-spacing', letterSpacing + 'px', 'important');
    el.style.setProperty('white-space', 'nowrap', 'important');
    el.style.setProperty('word-break', 'keep-all', 'important');
    el.style.setProperty('overflow-wrap', 'normal', 'important');
    el.style.setProperty('max-width', '100%', 'important');
    el.style.setProperty('width', '100%', 'important');
    el.style.setProperty('box-sizing', 'border-box', 'important');
    el.style.setProperty('text-align', 'center', 'important');
    el.style.setProperty('line-height', '1.25', 'important');
};

window.applyDynamicValidationStyle = function(el, wordOrText) {
    if (!el) return;
    const str = wordOrText ? String(wordOrText).trim() : '';
    if (!str) return;

    const wordEl = el.querySelector('.valid-word-val') || el;

    // --- Measure available width from the panel container ---
    // Walk up to the results container to get the true rendered panel width
    const panel = el.closest('.random-word-container') || el.closest('.wotd-container') || el.parentElement || el;
    const panelCs = window.getComputedStyle(panel);
    const panelPad = parseFloat(panelCs.paddingLeft || 0) + parseFloat(panelCs.paddingRight || 0);
    const availWidth = Math.max((panel.clientWidth || 600) - panelPad - 24, 60); // 12px each side

    // --- Create an off-screen probe element to measure text at each font size ---
    const probe = document.createElement('span');
    probe.style.cssText = [
        'position:fixed',
        'top:-9999px',
        'left:-9999px',
        'white-space:nowrap',
        'visibility:hidden',
        'font-family:' + (window.getComputedStyle(wordEl).fontFamily || 'inherit'),
        'font-weight:900',
        'letter-spacing:2px',
        'pointer-events:none'
    ].join(';');
    probe.textContent = str;
    document.body.appendChild(probe);

    // Dynamic max ceiling so short words don't balloon vertically and cut off status text
    const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    const isWotd = el.id === 'wotd-display' || el.classList.contains('wotd-gold-showy') || (el.closest && el.closest('.wotd-container'));
    const maxCeiling = isMobile ? (isWotd ? 52 : 48) : (isWotd ? 88 : 68);

    // Binary-search: largest font-size (px) where probe.scrollWidth <= availWidth
    let lo = 10, hi = maxCeiling, best = lo;
    for (let i = 0; i < 18; i++) {
        const mid = (lo + hi) / 2;
        probe.style.fontSize = mid + 'px';
        if (probe.scrollWidth <= availWidth) {
            best = mid;
            lo = mid + 0.25;
        } else {
            hi = mid - 0.25;
        }
    }

    document.body.removeChild(probe);

    // Apply best-fit size to the real word element
    wordEl.style.setProperty('font-size', best + 'px', 'important');
    wordEl.style.setProperty('font-weight', '900', 'important');
    wordEl.style.setProperty('letter-spacing', '2px', 'important');
    wordEl.style.setProperty('white-space', 'nowrap', 'important');
    wordEl.style.setProperty('overflow-wrap', 'normal', 'important');
    wordEl.style.setProperty('word-break', 'keep-all', 'important');
    wordEl.style.setProperty('display', 'block', 'important');
    wordEl.style.setProperty('width', '100%', 'important');
    wordEl.style.setProperty('box-sizing', 'border-box', 'important');
    wordEl.style.setProperty('text-align', 'center', 'important');
    wordEl.style.setProperty('line-height', '1.25', 'important');
    wordEl.style.setProperty('overflow', 'visible', 'important');
    wordEl.style.setProperty('max-width', 'none', 'important');
    wordEl.style.setProperty('flex-shrink', '0', 'important');

    const statusEl = el.querySelector('.valid-status-val');
    if (statusEl) {
        statusEl.style.setProperty('flex-shrink', '0', 'important');
        statusEl.style.setProperty('line-height', '1.35', 'important');
        statusEl.style.setProperty('padding-bottom', '2px', 'important');
    }
};

// NEW: Global Tool Switcher Helper
window.showTool = function(toolId) {
    if (toolId === 'player-stats') toolId = 'new-users';
    if (toolId === 'key-word-in-definition') toolId = 'reverse-dictionary';
    if (window._toolsSlideTimeout) {
        clearTimeout(window._toolsSlideTimeout);
        window._toolsSlideTimeout = null;
    }
    // Save scroll position of currently active tool before switching
    if (typeof window.hideGoodAtFriendsDropdown === 'function') {
        window.hideGoodAtFriendsDropdown();
    }
    const currentActivePane = document.querySelector('.tool-pane.active');
    if (currentActivePane) {
        const curId = currentActivePane.id.replace('tool-', '');
        window._savedToolScrollPositions = window._savedToolScrollPositions || {};
        window._savedToolScrollPositions[curId] = currentActivePane.scrollTop;

        if (curId === 'lists') {
            const listScrollArea = document.getElementById('main-list-results');
            if (listScrollArea) {
                window._savedListsScrollTop = listScrollArea.scrollTop;
            }
        } else if (curId === 'work-on') {
            const workOnScroll = document.getElementById('work-on-table-scroll');
            if (workOnScroll) {
                window._savedWorkOnScrollTop = workOnScroll.scrollTop;
            }
        } else if (curId === 'combo') {
            const comboScroll = document.getElementById('combo-scroll-container');
            if (comboScroll) {
                window._savedComboScrollTop = comboScroll.scrollTop;
            }
        } else if (curId === 'reverse-dictionary') {
            const rdScroll = document.getElementById('reverse-dict-table-scroll');
            if (rdScroll) {
                window._savedReverseDictScrollTop = rdScroll.scrollTop;
            }
        }
    }

    const sidebar = document.querySelector('#page-tools .tools-sidebar');
    const content = document.querySelector('#page-tools .tools-content');
    const titleHeader = document.querySelector('#page-tools .page-title-header');
    let tabTitle = '';
    const activeBtn = sidebar ? sidebar.querySelector(`.tool-nav-btn[data-tool="${toolId}"]`) : null;
    if (activeBtn) {
        const titleEl = activeBtn.querySelector('.tool-btn-title');
        if (titleEl) tabTitle = titleEl.textContent.trim();
    }
    if (!tabTitle && content) {
        const paneTitle = content.querySelector(`#tool-${toolId} .tool-header h2`);
        if (paneTitle) tabTitle = paneTitle.textContent.trim();
    }
    const fullTitle = tabTitle ? `Tools - ${tabTitle}` : 'Tools';
    const descEl = content ? content.querySelector(`#tool-${toolId} .tool-header p`) : null;
    const toolDesc = (window.TITLE_HELP_DESCRIPTIONS && window.TITLE_HELP_DESCRIPTIONS[fullTitle]) ? window.TITLE_HELP_DESCRIPTIONS[fullTitle] : (descEl ? descEl.textContent.trim() : '');
    if (typeof window.updatePageTitleWithHelp === 'function') {
        window.updatePageTitleWithHelp('page-tools', fullTitle, toolDesc);
    } else if (titleHeader) {
        titleHeader.innerHTML = `<span class="page-title-text">${fullTitle}</span> <button class="title-help-btn" type="button" data-title="${fullTitle}" data-desc="${toolDesc}">?</button>`;
        titleHeader.classList.remove('title-hidden');
    }
    
    // Update active class on buttons
    if (sidebar) {
        sidebar.querySelectorAll('.tool-nav-btn').forEach(b => {
            if (b.dataset.tool === toolId) b.classList.add('active');
            else b.classList.remove('active');
        });
    }

    // Update active class on panes
    if (content) {
        content.querySelectorAll('.tool-pane').forEach(p => {
            if (p.id === `tool-${toolId}`) {
                p.classList.add('active');
                p.style.display = '';
            } else {
                p.classList.remove('active');
                p.style.display = 'none';
            }
        });
        const changeAccPane = document.getElementById('tool-change-account');
        if (changeAccPane) {
            const accInputs = changeAccPane.querySelectorAll('input, button[type="submit"]');
            accInputs.forEach(el => el.disabled = (toolId !== 'change-account'));
        }
        if (toolId === 'sequence' || toolId === 'subanagrams' || toolId === 'unscramble' || toolId === 'lists' || toolId === 'combo' || toolId === 'work-on' || toolId === 'store' || toolId === 'reverse-dictionary' || toolId === 'word-chart' || toolId === 'good-at') {
            content.classList.add('no-outer-scroll');
        } else {
            content.classList.remove('no-outer-scroll');
        }
        if (toolId === 'good-at') {
            content.classList.add('has-good-at-active');
            if (typeof initCustomScrollbarForElement === 'function') {
                initCustomScrollbarForElement('good-at-results-wrapper', 'good-at-scrollbar-track', 'good-at-scrollbar-thumb');
                requestAnimationFrame(() => {
                    initCustomScrollbarForElement('good-at-results-wrapper', 'good-at-scrollbar-track', 'good-at-scrollbar-thumb');
                });
            }
        } else {
            content.classList.remove('has-good-at-active');
        }
        if (toolId === 'reverse-dictionary') {
            content.classList.add('has-reverse-dictionary-active');
            if (typeof initCustomScrollbarForElement === 'function') {
                initCustomScrollbarForElement('reverse-dict-table-scroll', 'reverse-dict-scrollbar-track', 'reverse-dict-scrollbar-thumb');
            }
            const inp = document.getElementById('reverse-dict-input');
            const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
            if (inp && !isMobile) setTimeout(() => inp.focus(), 80);
        } else {
            content.classList.remove('has-reverse-dictionary-active');
        }
        if (toolId === 'lists') {
            content.classList.add('has-lists-active');
            if (typeof initCustomScrollbarForElement === 'function') {
                initCustomScrollbarForElement('main-list-results', 'list-scrollbar-track', 'list-scrollbar-thumb');
            }
        } else {
            content.classList.remove('has-lists-active');
        }
        if (toolId === 'sequence') {
            content.classList.add('has-sequence-active');
            if (typeof initCustomScrollbarForElement === 'function') {
                initCustomScrollbarForElement('seq-list-results', 'seq-scrollbar-track', 'seq-scrollbar-thumb');
            }
        } else {
            content.classList.remove('has-sequence-active');
        }
        if (toolId === 'work-on') {
            content.classList.add('has-work-on-active');
            if (typeof initCustomScrollbarForElement === 'function') {
                initCustomScrollbarForElement('work-on-table-scroll', 'work-on-scrollbar-track', 'work-on-scrollbar-thumb');
            }
        } else {
            content.classList.remove('has-work-on-active');
        }
        if (toolId === 'subanagrams') {
            if (typeof initCustomScrollbarForElement === 'function') {
                initCustomScrollbarForElement('sub-list-results', 'sub-scrollbar-track', 'sub-scrollbar-thumb');
            }
        }
        if (toolId === 'unscramble') {
            if (typeof initCustomScrollbarForElement === 'function') {
                initCustomScrollbarForElement('unscramble-found-list', 'unscramble-scrollbar-track', 'unscramble-scrollbar-thumb');
            }
        }
        if (toolId === 'new-users') {
            content.classList.add('has-new-users-active');
            if (typeof initCustomScrollbarForElement === 'function') {
                initCustomScrollbarForElement('new-users-table-scroll', 'new-users-scrollbar-track', 'new-users-scrollbar-thumb');
            }
        } else {
            content.classList.remove('has-new-users-active');
        }
        if (toolId === 'combo') {
            content.classList.add('has-combo-active');
        } else {
            content.classList.remove('has-combo-active');
        }
        if (toolId === 'store') {
            content.classList.add('has-store-active');
            if (typeof window.renderMorphemeStore === 'function') {
                window.renderMorphemeStore();
            }
            if (typeof initCustomScrollbarForElement === 'function') {
                initCustomScrollbarForElement('store-scroll-container', 'store-scrollbar-track', 'store-scrollbar-thumb');
            }
        } else {
            content.classList.remove('has-store-active');
        }
        if (toolId === 'word-chart') {
            content.classList.add('has-word-chart-active');
            if (typeof window.updateWordChartScrollbars === 'function') {
                window.updateWordChartScrollbars();
            }
        } else {
            content.classList.remove('has-word-chart-active');
        }
    }

    // Trigger lazy loads & dynamic style refreshes
    if (toolId === 'combo') {
        if (typeof window.switchComboMainTab === 'function') {
            window.switchComboMainTab('manual');
        }
        if (typeof window.switchComboTab === 'function') {
            const curActiveTab = document.querySelector('.combo-tab-btn.active');
            if (!curActiveTab) {
                window.switchComboTab('mp');
            }
        }
        if (typeof initCustomScrollbarForElement === 'function') {
            initCustomScrollbarForElement('combo-scroll-container', 'combo-scrollbar-track', 'combo-scrollbar-thumb');
        }
        const comboScroll = document.getElementById('combo-scroll-container');
        if (comboScroll && typeof comboScroll._updateCustomScrollbar === 'function') {
            comboScroll._updateCustomScrollbar();
            setTimeout(() => { if (comboScroll._updateCustomScrollbar) comboScroll._updateCustomScrollbar(); }, 80);
            setTimeout(() => { if (comboScroll._updateCustomScrollbar) comboScroll._updateCustomScrollbar(); }, 200);
        }
        const expInput = document.getElementById('combo-explorer-input-list');
        if (expInput && typeof expInput._updateCustomScrollbar === 'function') {
            expInput._updateCustomScrollbar();
        } else if (typeof initCustomScrollbarForElement === 'function') {
            initCustomScrollbarForElement('combo-explorer-input-list', 'combo-explorer-input-track', 'combo-explorer-input-thumb');
        }
        const expResp = document.getElementById('combo-explorer-response-list');
        if (expResp && typeof expResp._updateCustomScrollbar === 'function') {
            expResp._updateCustomScrollbar();
        } else if (typeof initCustomScrollbarForElement === 'function') {
            initCustomScrollbarForElement('combo-explorer-response-list', 'combo-explorer-response-track', 'combo-explorer-response-thumb');
        }
    }
    if (toolId === 'profile') {
        if (typeof refreshProfileTool === 'function') refreshProfileTool();
    }
    if (toolId === 'lists') {
        if (!listsDataLoaded) {
            if (typeof fetchListsData === 'function') fetchListsData();
        } else {
            // Keep the loaded list present and restore saved scroll position
            const listScrollArea = document.getElementById('main-list-results');
            if (listScrollArea && typeof window._savedListsScrollTop === 'number') {
                setTimeout(() => {
                    listScrollArea.scrollTop = window._savedListsScrollTop;
                }, 30);
            }
        }
    }
    if (toolId === 'wotd') {
        if (typeof updateWotd === 'function') updateWotd();
        const displayEl = document.getElementById('wotd-display');
        if (displayEl && displayEl.innerText && displayEl.innerText.trim() !== 'Loading...') {
            requestAnimationFrame(() => {
                window.applyDynamicValidationStyle(displayEl, displayEl.innerText.trim());
            });
            setTimeout(() => {
                window.applyDynamicValidationStyle(displayEl, displayEl.innerText.trim());
            }, 60);
        }
    }
    if (toolId === 'work-on') {
        if (typeof renderWordsToWorkOnTable === 'function') {
            renderWordsToWorkOnTable();
        }
        if (typeof restoreWordsToWorkOnPosition === 'function') {
            restoreWordsToWorkOnPosition();
        }
    }
    if (toolId === 'combo') {
        const comboScroll = document.getElementById('combo-scroll-container');
        if (comboScroll && typeof window._savedComboScrollTop === 'number') {
            setTimeout(() => {
                comboScroll.scrollTop = window._savedComboScrollTop;
            }, 30);
        }
    }
    if (toolId === 'sequence') {
        if (typeof window.restoreSequencePosition === 'function') {
            window.restoreSequencePosition();
        }
    }
    if (toolId === 'reverse-dictionary') {
        const rdScroll = document.getElementById('reverse-dict-table-scroll');
        if (rdScroll && typeof window._savedReverseDictScrollTop === 'number') {
            setTimeout(() => {
                rdScroll.scrollTop = window._savedReverseDictScrollTop;
            }, 30);
        }
    }
    if (window._savedToolScrollPositions && typeof window._savedToolScrollPositions[toolId] === 'number') {
        const targetPaneEl = document.getElementById(`tool-${toolId}`);
        if (targetPaneEl) {
            setTimeout(() => {
                targetPaneEl.scrollTop = window._savedToolScrollPositions[toolId];
            }, 30);
        }
    }
    if (toolId === 'random') {
        const displayEl = document.getElementById('random-word-display');
        if (displayEl && displayEl.innerText && displayEl.innerText.trim() !== 'Loading...') {
            window.applyDynamicSequenceStyle(displayEl, displayEl.innerText.trim());
        }
    }
    if (toolId === 'manual') {
        fetch('/api/tools/flag_manual', { method: 'POST' }).catch(e => console.error(e));
    }
    if (toolId === 'find-count') {
        if (typeof loadRandomSuggestedWords === 'function') loadRandomSuggestedWords(false);
    }
    if (toolId === 'good-at') {
        if (typeof window.refreshGoodAtFriends === 'function') window.refreshGoodAtFriends(false);
        if (typeof window.loadWordsGoodAtTool === 'function') window.loadWordsGoodAtTool();
    }
    if (toolId === 'new-users') {
        if (typeof window.loadNewUsersTool === 'function') window.loadNewUsersTool();
    }
    if (toolId === 'word-chart') {
        if (typeof window.loadWordChartTool === 'function') window.loadWordChartTool();
    }
    if (toolId === 'change-account') {
        if (typeof loadAccountCredentialsInfo === 'function') loadAccountCredentialsInfo();
    }
    if (toolId === 'unscramble') {
        unscrambleState.history = [];
        try { localStorage.removeItem('morpheme_unscramble_history'); } catch(e) {}
        if (!unscrambleState.jumbled && !unscrambleState.isLoading) {
            if (typeof startNewUnscramble === 'function') {
                startNewUnscramble();
            }
        } else {
            renderUnscrambleFound();
            const display = document.getElementById('unscramble-jumbled');
            if (display && unscrambleState.jumbled) {
                window.applyDynamicSequenceStyle(display, unscrambleState.jumbled);
            }
        }
    }
    if (toolId === 'subanagrams') {
        if (!_subCurrentLetters && !_isSubLoading) {
            const lengthSelect = document.getElementById('sub-length');
            const modeSelect = document.getElementById('sub-gen-mode');
            const dictSelect = document.getElementById('sub-dict-random');
            const minLenSelect = document.getElementById('sub-min-len-random');
            const len = lengthSelect ? parseInt(lengthSelect.value) || 8 : 8;
            const dict = dictSelect ? dictSelect.value : 'CSW';
            const mode = modeSelect ? modeSelect.value : 'word';
            const minLen = minLenSelect ? parseInt(minLenSelect.value) || 2 : 2;
            generateRandomSubanagrams(len, dict, mode, false, minLen);
        } else {
            const lettersDisplay = document.getElementById('sub-letters-display');
            if (lettersDisplay && _subCurrentLetters) {
                window.applyDynamicSequenceStyle(lettersDisplay, _subCurrentLetters);
            }
        }
    }
    if (toolId === 'is-valid') {
        const displayEl = document.getElementById('valid-result-display');
        if (displayEl && displayEl.querySelector('.valid-word-val')) {
            const word = displayEl.querySelector('.valid-word-val').textContent.trim();
            if (word) {
                // Re-fit the word text to the (possibly resized) container
                requestAnimationFrame(() => {
                    window.applyDynamicValidationStyle(displayEl, word);
                });
            }
        }
    }

    // Scroll tools content into view horizontally to the right pane on mobile with smooth sliding

    const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    if (isMobile) {
        const layoutEl = document.querySelector('#page-tools .tools-split-layout');
        if (layoutEl) {
            layoutEl.scrollTo({ left: layoutEl.clientWidth || layoutEl.scrollWidth, behavior: 'smooth' });
        }
    }
};

window.setDefBackNavVisibility = function(visible) {
    const bottomNav = document.querySelector('#page-tools .tools-bottom-nav');
    if (bottomNav) {
        if (visible) bottomNav.classList.add('show-def-back');
        else bottomNav.classList.remove('show-def-back');
    }
};

window.resetToolsTab = function(immediate = false) {
    if (window._navigatingViaDefPopup) {
        return;
    }
    window._defPopupNavStack = [];
    window._navigatedFromDefPopup = false;
    window._defPopupOriginTool = null;
    window._defPopupOriginPage = null;
    if (typeof window.setDefBackNavVisibility === 'function') {
        window.setDefBackNavVisibility(false);
    }
    if (window._toolsSlideTimeout) {
        clearTimeout(window._toolsSlideTimeout);
        window._toolsSlideTimeout = null;
    }
    const layoutEl = document.querySelector('#page-tools .tools-split-layout');
    const sidebar = document.querySelector('#page-tools .tools-sidebar');
    const content = document.querySelector('#page-tools .tools-content');
    const titleHeader = document.querySelector('#page-tools .page-title-header');
    if (typeof window.updatePageTitleWithHelp === 'function') {
        window.updatePageTitleWithHelp('page-tools', 'Tools', "Browse Morpheme's word study, validation, and analytics tools.");
    } else if (titleHeader) {
        titleHeader.innerHTML = '<span class="page-title-text">Tools</span> <button class="title-help-btn" type="button" data-title="Tools" data-desc="Browse Morpheme\'s word study, validation, and analytics tools.">?</button>';
        titleHeader.classList.remove('title-hidden');
    }

    if (immediate) {
        if (layoutEl) layoutEl.scrollLeft = 0;
        if (sidebar) sidebar.querySelectorAll('.tool-nav-btn').forEach(btn => btn.classList.remove('active'));
        if (content) {
            content.querySelectorAll('.tool-pane').forEach(pane => {
                pane.classList.remove('active');
                pane.style.display = 'none';
            });
            content.classList.remove('no-outer-scroll');
            content.classList.remove('has-lists-active');
            content.classList.remove('has-sequence-active');
            content.classList.remove('has-good-at-active');
        }
        return;
    }

    if (layoutEl) {
        layoutEl.scrollTo({ left: 0, behavior: 'smooth' });
    }

    window._toolsSlideTimeout = setTimeout(() => {
        if (sidebar) sidebar.querySelectorAll('.tool-nav-btn').forEach(btn => btn.classList.remove('active'));
        if (content) {
            content.querySelectorAll('.tool-pane').forEach(pane => {
                pane.classList.remove('active');
                pane.style.display = 'none';
            });
            content.classList.remove('no-outer-scroll');
            content.classList.remove('has-lists-active');
            content.classList.remove('has-sequence-active');
            content.classList.remove('has-good-at-active');
        }
        window._toolsSlideTimeout = null;
    }, 320);
};

window.toolsGoBack = function() {
    if (window._defPopupNavStack && window._defPopupNavStack.length > 0) {
        const navEntry = window._defPopupNavStack.pop();

        if (window._defPopupNavStack.length === 0) {
            window._navigatedFromDefPopup = false;
            window._defPopupOriginTool = null;
            window._defPopupOriginPage = null;
            window._wasFullListModalOpen = false;
            if (typeof window.setDefBackNavVisibility === 'function') {
                window.setDefBackNavVisibility(false);
            }
        } else {
            window._navigatedFromDefPopup = true;
            const topEntry = window._defPopupNavStack[window._defPopupNavStack.length - 1];
            window._defPopupOriginTool = topEntry.originTool;
            window._defPopupOriginPage = topEntry.originPage;
            window._wasFullListModalOpen = !!topEntry.wasFullListModalOpen;
            if (typeof window.setDefBackNavVisibility === 'function') {
                window.setDefBackNavVisibility(true);
            }
        }

        // Return to originating page outside Tools (Play, Lobby, Forum, Profile, Mods, Settings, etc.)
        if (navEntry.originPage && navEntry.originPage !== 'page-tools') {
            window._navigatingViaDefPopup = true;
            if (typeof window.showPage === 'function') {
                window.showPage(navEntry.originPage);
            }
            const targetPageName = navEntry.originPage.replace('page-', '');
            const navBtn = document.querySelector(`.nav-btn[data-page="${targetPageName}"]`);
            if (navBtn && typeof window.updateActiveNav === 'function') {
                window.updateActiveNav(navBtn);
            }
            if (navEntry.originPage === 'page-play') {
                const isDesktop = (window.innerWidth > 900) && !(/Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent));
                if (isDesktop) {
                    const scrollPlayToBottomDesktop = () => {
                        if (typeof window.scrollGameRoomToBottomDesktop === 'function') {
                            window.scrollGameRoomToBottomDesktop(true);
                        } else {
                            const playPage = document.getElementById('page-play');
                            const topBar = document.getElementById('top-menu-bar') || document.querySelector('.header');
                            const headerH = topBar ? topBar.offsetHeight : (playPage ? playPage.offsetTop : 60);
                            const target = Math.max(
                                headerH,
                                (document.documentElement ? document.documentElement.scrollHeight : 0) - window.innerHeight,
                                (document.body ? document.body.scrollHeight : 0) - window.innerHeight,
                                headerH
                            );
                            window.scrollTo(0, target);
                            if (document.documentElement) document.documentElement.scrollTop = target;
                            if (document.body) document.body.scrollTop = target;
                        }
                    };
                    scrollPlayToBottomDesktop();
                    requestAnimationFrame(scrollPlayToBottomDesktop);
                    setTimeout(scrollPlayToBottomDesktop, 50);
                    setTimeout(scrollPlayToBottomDesktop, 120);
                    setTimeout(scrollPlayToBottomDesktop, 250);
                    setTimeout(scrollPlayToBottomDesktop, 450);
                }
            } else if (navEntry.originPage === 'page-mods') {
                const targetModTab = navEntry.originSubtab || 'tally-divisions';
                const restoreMod = () => {
                    if (typeof window.showModTab === 'function') {
                        window.showModTab(targetModTab);
                    } else if (typeof window.switchModTab === 'function') {
                        window.switchModTab(targetModTab);
                    }
                    if (typeof navEntry.savedSubtabScrollTop === 'number') {
                        const modContent = document.querySelector('#page-mods .tools-content');
                        if (modContent) modContent.scrollTop = navEntry.savedSubtabScrollTop;
                    }
                };
                restoreMod();
                requestAnimationFrame(restoreMod);
                setTimeout(restoreMod, 60);
            } else if (navEntry.originPage === 'page-settings') {
                const targetSettingsTab = navEntry.originSubtab || 'profile';
                const restoreSetting = () => {
                    if (typeof window.showSettingTab === 'function') {
                        window.showSettingTab(targetSettingsTab);
                    } else if (typeof window.switchSettingsTab === 'function') {
                        window.switchSettingsTab(targetSettingsTab);
                    }
                    if (typeof navEntry.savedSubtabScrollTop === 'number') {
                        const settingsContent = document.querySelector('#page-settings .tools-content');
                        if (settingsContent) settingsContent.scrollTop = navEntry.savedSubtabScrollTop;
                    }
                };
                restoreSetting();
                requestAnimationFrame(restoreSetting);
                setTimeout(restoreSetting, 60);
            } else if (navEntry.originPage === 'page-profile') {
                if (navEntry.profileUsername) {
                    const curProfEl = document.getElementById('profile-username');
                    const curProfName = curProfEl ? curProfEl.textContent.trim() : '';
                    if (curProfName.toLowerCase() !== String(navEntry.profileUsername).toLowerCase() && typeof window.performProfileSearch === 'function') {
                        window.performProfileSearch(navEntry.profileUsername, navEntry.wasHistoryReviewOpen ? 'history' : null);
                    }
                }
                if (navEntry.wasHistoryReviewOpen) {
                    const overlay = document.getElementById('history-review-overlay');
                    if (overlay) {
                        overlay.classList.add('forced-show');
                        overlay.classList.remove('hidden');
                        document.body.classList.add('replay-overlay-open');
                        document.documentElement.classList.add('replay-overlay-open');
                        if (typeof window.updateReplayScroller === 'function') {
                            requestAnimationFrame(() => window.updateReplayScroller());
                        }
                    }
                }
            }
            setTimeout(() => {
                window._navigatingViaDefPopup = false;
            }, 500);
            return;
        }

        // Return to originating tool within Tools page
        const originTool = navEntry.originTool || 'lists';
        if (typeof window.showTool === 'function') {
            window.showTool(originTool);
        }

        if (originTool === 'combo') {
            if (navEntry.comboMainTab && typeof window.switchComboMainTab === 'function') {
                window.switchComboMainTab(navEntry.comboMainTab);
            }
            if (navEntry.comboWord || navEntry.comboDict) {
                const comboDict = document.getElementById('combo-dict');
                if (navEntry.comboDict && comboDict) {
                    comboDict.value = navEntry.comboDict;
                    try { comboDict.dispatchEvent(new Event('change', { bubbles: true })); } catch (err) {}
                }
                if (navEntry.comboWord) {
                    const comboInput = document.getElementById('combo-input');
                    if (comboInput) {
                        comboInput.value = navEntry.comboWord;
                        if (typeof runComboSearch === 'function') runComboSearch();
                    }
                }
                if (navEntry.comboSubtab && typeof window.switchComboTab === 'function') {
                    window.switchComboTab(navEntry.comboSubtab);
                }
            }
        } else if (originTool === 'find-count' && navEntry.findCountWord) {
            const fcInput = document.getElementById('find-count-input');
            if (fcInput) {
                fcInput.value = navEntry.findCountWord;
                if (typeof runFindCountSearch === 'function') runFindCountSearch();
            }
        } else if (originTool === 'lists') {
            if (navEntry.wasFullListModalOpen && typeof window.openFullListModal === 'function') {
                window.openFullListModal();
            } else {
                const listScrollArea = document.getElementById('main-list-results');
                if (listScrollArea && typeof navEntry.savedListsScrollTop === 'number') {
                    listScrollArea.scrollTop = navEntry.savedListsScrollTop;
                }
            }
        } else if (originTool === 'work-on') {
            const workOnScroll = document.getElementById('work-on-table-scroll');
            if (workOnScroll && typeof navEntry.savedWorkOnScrollTop === 'number') {
                workOnScroll.scrollTop = navEntry.savedWorkOnScrollTop;
            }
        } else if (originTool === 'sequence') {
            if (typeof window.restoreSequencePosition === 'function') {
                window.restoreSequencePosition();
            } else {
                const seqScroll = document.getElementById('seq-list-results');
                if (seqScroll && typeof navEntry.savedSequenceScrollTop === 'number') {
                    seqScroll.scrollTop = navEntry.savedSequenceScrollTop;
                }
                const toolsContent = document.querySelector('#page-tools .tools-content');
                if (toolsContent && typeof navEntry.savedSequenceToolsContentScrollTop === 'number') {
                    toolsContent.scrollTop = navEntry.savedSequenceToolsContentScrollTop;
                }
            }
        }
        return;
    }

    if (window._navigatedFromDefPopup && (window._defPopupOriginTool || window._defPopupOriginPage)) {
        const originTool = window._defPopupOriginTool;
        const originPage = window._defPopupOriginPage;
        const wasFullList = !!window._wasFullListModalOpen;

        window._navigatedFromDefPopup = false;
        window._defPopupOriginTool = null;
        window._defPopupOriginPage = null;
        window._wasFullListModalOpen = false;
        if (typeof window.setDefBackNavVisibility === 'function') {
            window.setDefBackNavVisibility(false);
        }

        if (originPage && originPage !== 'page-tools') {
            window._navigatingViaDefPopup = true;
            if (typeof window.showPage === 'function') {
                window.showPage(originPage);
            }
            const targetPageName = originPage.replace('page-', '');
            const navBtn = document.querySelector(`.nav-btn[data-page="${targetPageName}"]`);
            if (navBtn && typeof window.updateActiveNav === 'function') {
                window.updateActiveNav(navBtn);
            }
            if (originPage === 'page-mods') {
                const targetModTab = window._defPopupOriginSubtab || 'tally-divisions';
                const restoreMod = () => {
                    if (typeof window.showModTab === 'function') {
                        window.showModTab(targetModTab);
                    } else if (typeof window.switchModTab === 'function') {
                        window.switchModTab(targetModTab);
                    }
                    if (typeof window._defPopupSavedSubtabScrollTop === 'number') {
                        const modContent = document.querySelector('#page-mods .tools-content');
                        if (modContent) modContent.scrollTop = window._defPopupSavedSubtabScrollTop;
                    }
                };
                restoreMod();
                requestAnimationFrame(restoreMod);
                setTimeout(restoreMod, 60);
            } else if (originPage === 'page-settings') {
                const targetSettingsTab = window._defPopupOriginSubtab || 'profile';
                const restoreSetting = () => {
                    if (typeof window.showSettingTab === 'function') {
                        window.showSettingTab(targetSettingsTab);
                    } else if (typeof window.switchSettingsTab === 'function') {
                        window.switchSettingsTab(targetSettingsTab);
                    }
                    if (typeof window._defPopupSavedSubtabScrollTop === 'number') {
                        const settingsContent = document.querySelector('#page-settings .tools-content');
                        if (settingsContent) settingsContent.scrollTop = window._defPopupSavedSubtabScrollTop;
                    }
                };
                restoreSetting();
                requestAnimationFrame(restoreSetting);
                setTimeout(restoreSetting, 60);
            } else if (navEntry.originPage === 'page-profile') {
                if (navEntry.profileUsername) {
                    const curProfEl = document.getElementById('profile-username');
                    const curProfName = curProfEl ? curProfEl.textContent.trim() : '';
                    if (curProfName.toLowerCase() !== String(navEntry.profileUsername).toLowerCase() && typeof window.performProfileSearch === 'function') {
                        window.performProfileSearch(navEntry.profileUsername, navEntry.wasHistoryReviewOpen ? 'history' : null);
                    }
                }
                if (navEntry.wasHistoryReviewOpen) {
                    const overlay = document.getElementById('history-review-overlay');
                    if (overlay) {
                        overlay.classList.add('forced-show');
                        overlay.classList.remove('hidden');
                        document.body.classList.add('replay-overlay-open');
                        document.documentElement.classList.add('replay-overlay-open');
                        if (typeof window.updateReplayScroller === 'function') {
                            requestAnimationFrame(() => window.updateReplayScroller());
                        }
                    }
                }
            }
            setTimeout(() => {
                window._navigatingViaDefPopup = false;
            }, 400);
            return;
        }

        if (typeof window.showTool === 'function' && originTool) {
            window.showTool(originTool);
        }

        if (originTool === 'lists') {
            if (wasFullList && typeof window.openFullListModal === 'function') {
                window.openFullListModal();
            } else {
                const listScrollArea = document.getElementById('main-list-results');
                if (listScrollArea && typeof window._savedListsScrollTop === 'number') {
                    listScrollArea.scrollTop = window._savedListsScrollTop;
                }
            }
        } else if (originTool === 'work-on') {
            const workOnScroll = document.getElementById('work-on-table-scroll');
            if (workOnScroll && typeof window._savedWorkOnScrollTop === 'number') {
                workOnScroll.scrollTop = window._savedWorkOnScrollTop;
            }
        } else if (originTool === 'sequence') {
            if (typeof window.restoreSequencePosition === 'function') {
                window.restoreSequencePosition();
            }
        }
        return;
    }

    if (typeof window.setDefBackNavVisibility === 'function') {
        window.setDefBackNavVisibility(false);
    }
    const currentActivePane = document.querySelector('#page-tools .tool-pane.active');
    if (currentActivePane) {
        const curId = currentActivePane.id.replace('tool-', '');
        if (curId === 'work-on') {
            const workOnScroll = document.getElementById('work-on-table-scroll');
            if (workOnScroll) window._savedWorkOnScrollTop = workOnScroll.scrollTop;
        } else if (curId === 'lists') {
            const listScrollArea = document.getElementById('main-list-results');
            if (listScrollArea) window._savedListsScrollTop = listScrollArea.scrollTop;
        } else if (curId === 'sequence') {
            const seqScroll = document.getElementById('seq-list-results');
            if (seqScroll) window._savedSequenceScrollTop = seqScroll.scrollTop;
            const toolsContent = document.querySelector('#page-tools .tools-content');
            if (toolsContent) window._savedSequenceToolsContentScrollTop = toolsContent.scrollTop;
        }
    }
    if (typeof window.resetToolsTab === 'function') {
        window.resetToolsTab(false);
    } else {
        const layoutEl = document.querySelector('#page-tools .tools-split-layout');
        if (layoutEl) {
            layoutEl.scrollTo({ left: 0, behavior: 'smooth' });
        }
    }
};

function setupToolsNavigation() {
    const sidebar = document.querySelector('#page-tools .tools-sidebar');
    if (!sidebar) return;

    sidebar.addEventListener('click', (e) => {
        const btn = e.target.closest('.tool-nav-btn');
        if (!btn) return;

        window._defPopupNavStack = [];
        window._navigatedFromDefPopup = false;
        window._defPopupOriginTool = null;
        window._defPopupOriginPage = null;
        if (typeof window.setDefBackNavVisibility === 'function') {
            window.setDefBackNavVisibility(false);
        }

        const toolId = btn.dataset.tool;
        if (toolId) {
            window.showTool(toolId);
        }
    });

    // Mobile Back button inside tools content with smooth sliding effect
    const toolsBackBtn = document.getElementById('tools-mobile-back-btn');
    if (toolsBackBtn) {
        toolsBackBtn.addEventListener('click', () => {
            if (typeof window.toolsGoBack === 'function') {
                window.toolsGoBack();
            } else if (typeof window.resetToolsTab === 'function') {
                window.resetToolsTab(false);
            } else {
                const layoutEl = document.querySelector('#page-tools .tools-split-layout');
                if (layoutEl) {
                    layoutEl.scrollTo({ left: 0, behavior: 'smooth' });
                }
            }
        });
    }

    // Layout snapping and tab reset on navigation to Tools page (immediate reset on all devices)
    const toolsPage = document.getElementById('page-tools');
    if (toolsPage) {
        let wasActive = toolsPage.classList.contains('active');
        const observer = new MutationObserver(() => {
            const isActive = toolsPage.classList.contains('active');
            if (isActive && !wasActive) {
                if (window._navigatingViaDefPopup) {
                    wasActive = isActive;
                    return;
                }
                if (typeof window.resetToolsTab === 'function') {
                    window.resetToolsTab(true);
                }
            }
            wasActive = isActive;
        });
        observer.observe(toolsPage, {
            attributes: true,
            attributeFilter: ['class']
        });
    }

    // Mobile touch swipe handling for sliding back to tools list
    const toolsContent = document.querySelector('#page-tools .tools-content');
    const toolsSidebar = document.querySelector('#page-tools .tools-sidebar');
    if (toolsContent && toolsSidebar) {
        let touchStartX = 0;
        let touchStartY = 0;
        let startedInTable = false;
        
        toolsContent.addEventListener('touchstart', (e) => {
            if (e.changedTouches.length > 0) {
                touchStartX = e.changedTouches[0].screenX;
                touchStartY = e.changedTouches[0].screenY;
                startedInTable = !!e.target.closest('.horizontal-scroll-container, .word-chart-table-container, #subtab-pane-wc-points, #subtab-pane-wc-dicts, #tool-word-chart, #new-users-table-container, #new-users-table-scroll, #subtab-pane-new-users, [data-prevent-swipe-back="true"]');
            }
        }, { passive: true });
        
        toolsContent.addEventListener('touchend', (e) => {
            if (startedInTable || e.target.closest('.horizontal-scroll-container, .word-chart-table-container, #subtab-pane-wc-points, #subtab-pane-wc-dicts, #tool-word-chart, #new-users-table-container, #new-users-table-scroll, #subtab-pane-new-users, [data-prevent-swipe-back="true"]')) {
                return; // Ignore swipes that start or end inside the scrollable tables or Word Chart
            }
            
            const touchEndX = e.changedTouches[0].screenX;
            const touchEndY = e.changedTouches[0].screenY;
            const diffX = touchEndX - touchStartX;
            const diffY = touchEndY - touchStartY;
            
            // If swiped right (diffX > 80) and horizontal movement was dominant
            if (diffX > 80 && Math.abs(diffX) > Math.abs(diffY)) {
                if (typeof window.toolsGoBack === 'function') {
                    window.toolsGoBack();
                } else if (typeof window.resetToolsTab === 'function') {
                    window.resetToolsTab(false);
                } else {
                    const layoutEl = document.querySelector('#page-tools .tools-split-layout');
                    if (layoutEl) {
                        layoutEl.scrollTo({ left: 0, behavior: 'smooth' });
                    }
                }
            }
        }, { passive: true });
    }

    // Mobile swipe up on "Tools" title to make it disappear
    const titleHeader = document.querySelector('#page-tools .page-title-header');
    if (titleHeader) {
        let titleTouchStartY = 0;
        let titleTouchStartX = 0;
        let isTitleTracking = false;

        titleHeader.addEventListener('touchstart', (e) => {
            const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
            if (!isMobile) return;

            // Only enable swipe-up to disappear when a tab is selected
            const activeBtn = document.querySelector('#page-tools .tools-sidebar .tool-nav-btn.active');
            const activePane = document.querySelector('#page-tools .tools-content .tool-pane.active');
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

    // Mobile swipe down from the top edge to restore "Tools" title if hidden
    if (toolsPage) {
        let pageTouchStartY = 0;
        let pageTouchStartX = 0;
        let isPageTopTracking = false;

        toolsPage.addEventListener('touchstart', (e) => {
            const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
            if (!isMobile) return;

            const th = document.querySelector('#page-tools .page-title-header');
            if (!th || !th.classList.contains('title-hidden')) return;

            if (e.touches && e.touches.length === 1) {
                const touchY = e.touches[0].clientY;
                const pageRect = toolsPage.getBoundingClientRect();
                if (touchY - pageRect.top <= 70) {
                    pageTouchStartY = touchY;
                    pageTouchStartX = e.touches[0].clientX;
                    isPageTopTracking = true;
                }
            }
        }, { passive: true });

        toolsPage.addEventListener('touchmove', (e) => {
            if (!isPageTopTracking) return;
            if (!e.touches || e.touches.length !== 1) return;

            const diffY = e.touches[0].clientY - pageTouchStartY;
            const diffX = Math.abs(e.touches[0].clientX - pageTouchStartX);

            // Swiping down (diffY > 15px) restores the title
            if (diffY > 15 && diffY > diffX) {
                isPageTopTracking = false;
                const th = document.querySelector('#page-tools .page-title-header');
                if (th) th.classList.remove('title-hidden');
            }
        }, { passive: true });

        toolsPage.addEventListener('touchend', () => {
            isPageTopTracking = false;
        }, { passive: true });
    }
}

// Global snap enforcement on resize for all tools/settings/mods split layouts
(function _setupToolsSplitSnapTracker() {
    function enforceSnapForLayout(layoutEl) {
        if (!layoutEl) return;
        const w = layoutEl.clientWidth;
        if (!w || w <= 0) return;
        const currentLeft = layoutEl.scrollLeft;
        const activePane = layoutEl.querySelector('.tools-content .tool-pane.active');
        const targetLeft = (activePane && currentLeft > w * 0.25) ? w : (currentLeft >= w * 0.5 ? w : 0);
        if (Math.abs(currentLeft - targetLeft) > 1) {
            layoutEl.scrollLeft = targetLeft;
        }
    }

    function _attachSnapListeners() {
        window.addEventListener('resize', () => {
            if (document.activeElement && (document.activeElement.tagName === 'INPUT' || document.activeElement.tagName === 'TEXTAREA')) return;
            const isMobile = window.innerWidth <= 900 || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
            if (isMobile) {
                document.querySelectorAll('.tools-split-layout').forEach(layoutEl => {
                    requestAnimationFrame(() => enforceSnapForLayout(layoutEl));
                });
            }
            // Re-fit WOTD and Is Valid on resize/orientation change
            const wotdEl = document.getElementById('wotd-display');
            if (wotdEl && wotdEl.innerText && wotdEl.innerText.trim() !== '' && !wotdEl.innerText.includes('Loading')) {
                requestAnimationFrame(() => {
                    window.applyDynamicValidationStyle(wotdEl, wotdEl.innerText.trim());
                });
            }
            const validEl = document.getElementById('valid-result-display');
            if (validEl && validEl.querySelector('.valid-word-val')) {
                const word = validEl.querySelector('.valid-word-val').textContent.trim();
                if (word) {
                    requestAnimationFrame(() => {
                        window.applyDynamicValidationStyle(validEl, word);
                    });
                }
            }
            // Re-fit Unscramble, Subanagrams, and Random Word on resize/orientation change
            const unscrambleEl = document.getElementById('unscramble-jumbled');
            if (unscrambleEl && unscrambleEl.innerText && unscrambleEl.innerText.trim() !== '' && !unscrambleEl.innerText.includes('Loading')) {
                requestAnimationFrame(() => {
                    window.applyDynamicSequenceStyle(unscrambleEl, unscrambleEl.innerText.trim());
                });
            }
            const subLettersEl = document.getElementById('sub-letters-display');
            if (subLettersEl && subLettersEl.innerText && subLettersEl.innerText.trim() !== '' && !subLettersEl.innerText.includes('Loading') && subLettersEl.innerText.trim() !== '...') {
                requestAnimationFrame(() => {
                    window.applyDynamicSequenceStyle(subLettersEl, subLettersEl.innerText.trim());
                });
            }
            const randEl = document.getElementById('random-word-display');
            if (randEl && randEl.innerText && randEl.innerText.trim() !== '' && !randEl.innerText.includes('Loading')) {
                requestAnimationFrame(() => {
                    window.applyDynamicSequenceStyle(randEl, randEl.innerText.trim());
                });
            }
        });
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', _attachSnapListeners);
    } else {
        _attachSnapListeners();
    }
})();

// High-sensitivity kinetic scroll for mobile Tools category sidebars
(function setupSidebarFlickSensitivity() {
    function initSidebarSensitivity(sidebar) {
        if (!sidebar || sidebar._flickSensitivityInit) return;
        sidebar._flickSensitivityInit = true;

        let startY = 0;
        let lastY = 0;
        let lastTime = 0;
        let velocity = 0;
        let isTouching = false;

        sidebar.addEventListener('touchstart', (e) => {
            if (e.touches.length !== 1) return;
            isTouching = true;
            startY = e.touches[0].clientY;
            lastY = startY;
            lastTime = performance.now();
            velocity = 0;
        }, { passive: true });

        sidebar.addEventListener('touchmove', (e) => {
            if (!isTouching || e.touches.length !== 1) return;
            const currentY = e.touches[0].clientY;
            const currentTime = performance.now();
            const dt = currentTime - lastTime;
            if (dt > 8) {
                const dy = currentY - lastY;
                velocity = dy / dt; // px/ms
                lastY = currentY;
                lastTime = currentTime;
            }
        }, { passive: true });

        sidebar.addEventListener('touchend', () => {
            if (!isTouching) return;
            isTouching = false;
            
            // If user flicked with noticeable velocity (> 0.15 px/ms)
            if (Math.abs(velocity) > 0.15) {
                // Generous momentum multiplier so light flick glides to bottom
                const boost = velocity * 650;
                const targetScroll = Math.max(0, Math.min(sidebar.scrollHeight - sidebar.clientHeight, sidebar.scrollTop - boost));
                
                sidebar.scrollTo({
                    top: targetScroll,
                    behavior: 'smooth'
                });
            }
        }, { passive: true });
    }

    function _initAllSidebars() {
        document.querySelectorAll('.tools-sidebar').forEach(initSidebarSensitivity);
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', _initAllSidebars);
    } else {
        _initAllSidebars();
    }
})();


function _scrollComboInputIntoView(el) {
    if (!el || window.innerWidth > 900) return;
    const toolsContent = document.querySelector('#page-tools .tools-content');
    if (!toolsContent) return;

    const inputRect = el.getBoundingClientRect();
    const contentRect = toolsContent.getBoundingClientRect();
    const offsetTop = (inputRect.top - contentRect.top) + toolsContent.scrollTop;

    toolsContent.scrollTo({
        top: Math.max(0, offsetTop - 12),
        behavior: 'smooth'
    });
}
window._scrollComboInputIntoView = _scrollComboInputIntoView;

function _handleComboInputFocus(el) {
    if (!el || window.innerWidth > 900) return;
    if (document.fullscreenElement || document.webkitFullscreenElement) {
        try {
            if (document.exitFullscreen) document.exitFullscreen().catch(() => {});
            else if (document.webkitExitFullscreen) document.webkitExitFullscreen().catch(() => {});
        } catch (e) {}
    }
    _scrollComboInputIntoView(el);
    setTimeout(() => {
        if (document.activeElement === el) {
            _scrollComboInputIntoView(el);
        }
    }, 280);
}
window._handleComboInputFocus = _handleComboInputFocus;

if (window.visualViewport) {
    window.visualViewport.addEventListener('resize', () => {
        if (window.innerWidth > 900) return;
        const active = document.activeElement;
        if (active && (active.id === 'combo-input' || active.id === 'combo-explorer-filter')) {
            _scrollComboInputIntoView(active);
        }
    });
}

window._activeComboMainTab = 'manual';
window._activeComboTab = 'mp';

window.switchComboMainTab = function(tabName) {
    const isExplorer = (tabName === 'explorer');
    window._activeComboMainTab = isExplorer ? 'explorer' : 'manual';

    const manualBtn = document.getElementById('combo-main-tab-btn-manual');
    const explorerBtn = document.getElementById('combo-main-tab-btn-explorer');
    const manualPane = document.getElementById('combo-main-pane-manual');
    const explorerPane = document.getElementById('combo-main-pane-explorer');

    if (manualBtn) manualBtn.classList.toggle('active', !isExplorer);
    if (explorerBtn) explorerBtn.classList.toggle('active', isExplorer);

    if (manualPane) {
        manualPane.classList.toggle('active', !isExplorer);
        manualPane.style.display = isExplorer ? 'none' : 'block';
    }
    if (explorerPane) {
        explorerPane.classList.toggle('active', isExplorer);
        explorerPane.style.display = isExplorer ? 'block' : 'none';
    }

    if (isExplorer) {
        if (typeof syncComboExplorerFilterPlacement === 'function') {
            syncComboExplorerFilterPlacement();
        }
        const inputList = document.getElementById('combo-explorer-input-list');
        if (inputList && typeof inputList._updateCustomScrollbar === 'function') {
            inputList._updateCustomScrollbar();
        }
        const respList = document.getElementById('combo-explorer-response-list');
        if (respList && typeof respList._updateCustomScrollbar === 'function') {
            respList._updateCustomScrollbar();
        }
    }

    const comboScroll = document.getElementById('combo-scroll-container');
    if (comboScroll && typeof comboScroll._updateCustomScrollbar === 'function') {
        comboScroll._updateCustomScrollbar();
        setTimeout(() => { if (comboScroll._updateCustomScrollbar) comboScroll._updateCustomScrollbar(); }, 50);
    }
};

window.switchComboTab = function(tabName) {
    const isLic = (tabName === 'lic');
    window._activeComboTab = isLic ? 'lic' : 'mp';
    const mpBtn = document.getElementById('combo-tab-btn-mp');
    const licBtn = document.getElementById('combo-tab-btn-lic');
    const mpPane = document.getElementById('combo-pane-mp');
    const licPane = document.getElementById('combo-pane-lic');

    if (mpBtn) mpBtn.classList.toggle('active', !isLic);
    if (licBtn) licBtn.classList.toggle('active', isLic);

    if (mpPane) {
        mpPane.classList.toggle('active', !isLic);
        mpPane.style.display = isLic ? 'none' : 'block';
    }
    if (licPane) {
        licPane.classList.toggle('active', isLic);
        licPane.style.display = isLic ? 'block' : 'none';
    }

    const comboScroll = document.getElementById('combo-scroll-container');
    if (comboScroll && typeof comboScroll._updateCustomScrollbar === 'function') {
        comboScroll._updateCustomScrollbar();
        setTimeout(() => { if (comboScroll._updateCustomScrollbar) comboScroll._updateCustomScrollbar(); }, 50);
    }
};

function setupComboChecker() {
    if (typeof window.switchComboMainTab === 'function') {
        window.switchComboMainTab('manual');
    }
    if (typeof window.switchComboTab === 'function') {
        window.switchComboTab('mp');
    }

    const searchBtn = document.getElementById('combo-search-btn');
    const input = document.getElementById('combo-input');

    if (searchBtn) {
        searchBtn.addEventListener('click', runComboSearch);
    }

    if (input) {
        input.addEventListener('focus', () => _handleComboInputFocus(input));
        input.addEventListener('pointerdown', () => _handleComboInputFocus(input));
        input.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') runComboSearch();
        });
    }

    if (typeof initCustomScrollbarForElement === 'function') {
        initCustomScrollbarForElement('combo-scroll-container', 'combo-scrollbar-track', 'combo-scrollbar-thumb');
    }

    // Prevent horizontal scroll/swipe chaining to the parent .tools-split-layout and enable direct touch dragging across tables
    const containers = [document.getElementById('mp-container'), document.getElementById('lic-container')];
    containers.forEach(container => {
        if (typeof window.attachHorizontalScrollChainingPrevention === 'function') {
            window.attachHorizontalScrollChainingPrevention(container);
        }
    });

    setupComboExplorer();
}

// Global Helper: Prevent horizontal scroll/swipe chaining to parent .tools-split-layout
window.attachHorizontalScrollChainingPrevention = function(container) {
    if (!container || container._chainingPreventionAttached) return;
    container._chainingPreventionAttached = true;

    let startX = 0;
    let startY = 0;
    let startScrollLeft = 0;
    let isHorizontalSwipe = false;
    let touchIdentified = false;

    container.addEventListener('touchstart', (e) => {
        if (e.touches.length > 0) {
            startX = e.touches[0].clientX;
            startY = e.touches[0].clientY;
            startScrollLeft = container.scrollLeft;
            isHorizontalSwipe = false;
            touchIdentified = false;
        }
    }, { passive: true });

    container.addEventListener('touchmove', (e) => {
        if (e.touches.length > 0) {
            const currentX = e.touches[0].clientX;
            const currentY = e.touches[0].clientY;
            const diffX = startX - currentX;
            const diffY = Math.abs(currentY - startY);

            if (!touchIdentified) {
                if (Math.abs(diffX) > 5 || diffY > 5) {
                    isHorizontalSwipe = Math.abs(diffX) > diffY;
                    touchIdentified = true;
                }
            }

            if (isHorizontalSwipe) {
                container.scrollLeft = startScrollLeft + diffX;
                e.stopPropagation();
                if (e.cancelable) e.preventDefault();
            }
        }
    }, { passive: false });

    container.addEventListener('wheel', (e) => {
        if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
            e.stopPropagation();
        }
    }, { passive: true });
};

// --- Combo Explorer Logic ---

let _comboExplorerWords = [];          // Complete list of verified input words
let _comboExplorerDisplayWords = [];   // Words currently filtered / ordered
let _comboExplorerRenderedCount = 0;
let _comboExplorerSelectedWord = null;
let _comboExplorerMatches = [];
let _comboExplorerDisplayMatches = [];
let _comboExplorerIsRandom = false;
let _comboExplorerLoading = false;
let _comboExplorerWordsRequestId = 0;
const _comboExplorerWordsCache = new Map();
const _comboExplorerMatchesCache = new Map();

function _comboExplorerShuffle(arr) {
    const a = arr.slice();
    for (let i = a.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
}

function _sortMatchesByLength(matches, isRandom, selectedWord = _comboExplorerSelectedWord) {
    if (!matches || matches.length === 0) return [];
    const selLen = selectedWord ? selectedWord.length : 0;
    const getDiff = (w) => (selLen ? Math.abs(w.length - selLen) : 0);

    if (!isRandom) {
        return [...matches].sort((a, b) => {
            const diffA = getDiff(a);
            const diffB = getDiff(b);
            if (diffA !== diffB) return diffA - diffB; // Smaller difference first (0, 1, 2, 3)
            if (b.length !== a.length) return b.length - a.length; // Longer matches first within same difference
            return a.localeCompare(b);
        });
    }

    const groups = new Map();
    matches.forEach(m => {
        const diff = getDiff(m);
        const key = `${diff}_${m.length}`;
        if (!groups.has(key)) groups.set(key, { diff, len: m.length, words: [] });
        groups.get(key).words.push(m);
    });

    const sortedGroupKeys = Array.from(groups.values()).sort((a, b) => {
        if (a.diff !== b.diff) return a.diff - b.diff;
        return b.len - a.len;
    });

    const result = [];
    sortedGroupKeys.forEach(g => {
        result.push(..._comboExplorerShuffle(g.words));
    });
    return result;
}

function syncComboExplorerFilterPlacement() {
    const filterBar = document.getElementById('combo-explorer-filter-bar');
    const inputCard = document.getElementById('combo-explorer-input-card');
    const mobileSlot = document.getElementById('combo-explorer-mobile-filter-slot');
    if (!filterBar || !inputCard || !mobileSlot) return;

    const isMobile = (window.innerWidth <= 900) || (document.body && document.body.classList.contains('is-mobile')) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    if (isMobile) {
        if (filterBar.parentElement !== mobileSlot) {
            mobileSlot.appendChild(filterBar);
        }
    } else {
        const inputHeader = inputCard.querySelector('.combo-explorer-card-header');
        if (inputHeader && filterBar.parentElement !== inputCard) {
            inputHeader.insertAdjacentElement('afterend', filterBar);
        }
    }
}
window.syncComboExplorerFilterPlacement = syncComboExplorerFilterPlacement;

function setupComboExplorer() {
    syncComboExplorerFilterPlacement();
    window.addEventListener('resize', syncComboExplorerFilterPlacement);
    window.addEventListener('orientationchange', syncComboExplorerFilterPlacement);

    const lengthSelect = document.getElementById('combo-explorer-length');
    const mpSelect = document.getElementById('combo-explorer-mp');
    const diffSelect = document.getElementById('combo-explorer-difference');
    const dirSelect = document.getElementById('combo-explorer-direction');
    const orderSelect = document.getElementById('combo-explorer-order');
    const maneuverSelect = document.getElementById('combo-explorer-maneuver');
    const maneuverCountSelect = document.getElementById('combo-explorer-maneuver-count');
    const maneuverCountLabel = document.getElementById('combo-explorer-maneuver-count-label');
    const randomBtn = document.getElementById('combo-explorer-random-btn');
    const azBtn = document.getElementById('combo-explorer-az-btn') || document.getElementById('combo-explorer-sort-btn');
    const expDictSelect = document.getElementById('combo-explorer-dict');
    const filterInput = document.getElementById('combo-explorer-filter');
    const inputList = document.getElementById('combo-explorer-input-list');

    if (!lengthSelect || !mpSelect) return;

    const exploreBtn = document.getElementById('combo-explorer-explore-btn');

    if (diffSelect) {
        diffSelect.addEventListener('change', () => {
            _comboExplorerWordsCache.clear();
            _comboExplorerMatchesCache.clear();
        });
    }

    if (dirSelect) {
        dirSelect.addEventListener('change', () => {
            _comboExplorerWordsCache.clear();
            _comboExplorerMatchesCache.clear();
        });
    }

    const syncManeuverCountDropdown = () => {
        if (!maneuverCountSelect || !maneuverCountLabel) return;
        const mVal = maneuverSelect ? maneuverSelect.value : 'all';
        const mpVal = mpSelect ? mpSelect.value : 'all';
        const enabled = (mVal !== 'all' && mVal !== 'already_present' && mpVal !== '0');
        maneuverCountLabel.style.display = '';
        maneuverCountLabel.style.opacity = enabled ? '1' : '0.45';
        maneuverCountSelect.disabled = !enabled;
        if (!enabled) {
            maneuverCountSelect.value = 'all';
            return;
        }
        const maxMp = (mpVal === '1' || mpVal === '2' || mpVal === '3') ? parseInt(mpVal, 10) : 3;
        Array.from(maneuverCountSelect.options).forEach(opt => {
            if (opt.value === 'all') {
                opt.hidden = false;
                opt.disabled = false;
            } else {
                const n = parseInt(opt.value, 10);
                const allowed = n <= maxMp;
                opt.hidden = !allowed;
                opt.disabled = !allowed;
            }
        });
        if (maneuverCountSelect.value !== 'all' && parseInt(maneuverCountSelect.value, 10) > maxMp) {
            maneuverCountSelect.value = 'all';
        }
    };

    if (maneuverSelect) {
        maneuverSelect.addEventListener('change', () => {
            syncManeuverCountDropdown();
            _comboExplorerWordsCache.clear();
            _comboExplorerMatchesCache.clear();
        });
    }
    if (mpSelect) {
        mpSelect.addEventListener('change', () => {
            syncManeuverCountDropdown();
            _comboExplorerWordsCache.clear();
            _comboExplorerMatchesCache.clear();
        });
    }
    if (maneuverCountSelect) {
        maneuverCountSelect.addEventListener('change', () => {
            _comboExplorerWordsCache.clear();
            _comboExplorerMatchesCache.clear();
        });
    }
    syncManeuverCountDropdown();

    if (orderSelect) {
        orderSelect.addEventListener('change', () => {
            _comboExplorerIsRandom = (orderSelect.value === 'random');
            applyComboExplorerOrdering();
        });
    }

    if (expDictSelect) {
        expDictSelect.addEventListener('change', () => {
            _comboExplorerWordsCache.clear();
            _comboExplorerMatchesCache.clear();
        });
    }

    if (exploreBtn) {
        exploreBtn.addEventListener('click', () => {
            loadComboExplorerWords();
        });
    }

    if (randomBtn) {
        randomBtn.addEventListener('click', () => {
            _comboExplorerIsRandom = true;
            randomBtn.classList.add('active');
            if (azBtn) azBtn.classList.remove('active');
            if (orderSelect) orderSelect.value = 'random';
            applyComboExplorerOrdering();
        });
    }

    if (azBtn) {
        azBtn.addEventListener('click', () => {
            _comboExplorerIsRandom = false;
            azBtn.classList.add('active');
            if (randomBtn) randomBtn.classList.remove('active');
            if (orderSelect) orderSelect.value = 'az';
            applyComboExplorerOrdering();
        });
    }

    if (filterInput) {
        filterInput.addEventListener('focus', () => _handleComboInputFocus(filterInput));
        filterInput.addEventListener('pointerdown', () => _handleComboInputFocus(filterInput));
        filterInput.addEventListener('input', () => {
            applyComboExplorerFilter();
        });
    }

    if (inputList) {
        inputList.addEventListener('click', (e) => {
            const item = e.target.closest('.combo-explorer-word-item');
            if (item && item.dataset.word) {
                window.selectComboExplorerWord(item.dataset.word);
            }
        });
    }

    if (typeof initCustomScrollbarForElement === 'function') {
        initCustomScrollbarForElement('combo-explorer-input-list', 'combo-explorer-input-track', 'combo-explorer-input-thumb');
        initCustomScrollbarForElement('combo-explorer-response-list', 'combo-explorer-response-track', 'combo-explorer-response-thumb');
    }

    if (inputList) {
        inputList.innerHTML = '<div class="combo-explorer-placeholder" style="padding: 24px; text-align: center; color: #64748b; font-size: 0.85rem; font-style: italic;">Choose your options above and click <strong>Explore</strong> to load words.</div>';
    }
    const inputCount = document.getElementById('combo-explorer-input-count');
    if (inputCount) inputCount.textContent = '0';
}

function applyComboExplorerFilter() {
    const filterInput = document.getElementById('combo-explorer-filter');
    const filterText = filterInput ? filterInput.value.trim().toUpperCase() : '';
    
    let base = _comboExplorerWords;
    if (filterText) {
        base = base.filter(w => w.includes(filterText));
    }
    
    if (_comboExplorerIsRandom) {
        _comboExplorerDisplayWords = _comboExplorerShuffle(base);
    } else {
        _comboExplorerDisplayWords = [...base].sort();
    }
    
    const countBadge = document.getElementById('combo-explorer-input-count');
    if (countBadge) countBadge.textContent = _comboExplorerDisplayWords.length.toLocaleString();

    const exactMatch = _comboExplorerDisplayWords.find(w => w === filterText);
    if (exactMatch) {
        _comboExplorerSelectedWord = exactMatch;
        window.selectComboExplorerWord(exactMatch);
    } else if (_comboExplorerDisplayWords.length === 1 && filterText.length >= 3) {
        _comboExplorerSelectedWord = _comboExplorerDisplayWords[0];
        window.selectComboExplorerWord(_comboExplorerDisplayWords[0]);
    } else if (_comboExplorerSelectedWord && !_comboExplorerDisplayWords.includes(_comboExplorerSelectedWord)) {
        _comboExplorerSelectedWord = null;
        const respTitle = document.getElementById('combo-explorer-response-title');
        const respList = document.getElementById('combo-explorer-response-list');
        const respCount = document.getElementById('combo-explorer-response-count');
        if (respTitle) respTitle.textContent = 'MP Connections';
        if (respCount) respCount.textContent = '0';
        if (respList) {
            respList.innerHTML = `
                <div style="padding: 24px; text-align: center; color: #64748b; font-size: 0.85rem; font-style: italic;">
                    Select an input word <span class="combo-explorer-dir-desktop">on the left</span><span class="combo-explorer-dir-mobile">above</span> to display its matching MP words.
                </div>`;
        }
        _comboExplorerMatches = [];
        _comboExplorerDisplayMatches = [];
    }
    
    renderComboExplorerInputWords(true);
}

function applyComboExplorerOrdering() {
    const filterInput = document.getElementById('combo-explorer-filter');
    const filterText = filterInput ? filterInput.value.trim().toUpperCase() : '';
    let base = _comboExplorerWords;
    if (filterText) {
        base = base.filter(w => w.includes(filterText));
    }

    if (_comboExplorerIsRandom) {
        _comboExplorerDisplayWords = _comboExplorerShuffle(base);
    } else {
        _comboExplorerDisplayWords = [...base].sort();
    }
    if (_comboExplorerMatches && _comboExplorerMatches.length > 0) {
        _comboExplorerDisplayMatches = _sortMatchesByLength(_comboExplorerMatches, _comboExplorerIsRandom, _comboExplorerSelectedWord);
    }

    renderComboExplorerInputWords(true);
    renderComboExplorerMatches();
}

async function loadComboExplorerWords(preserveWord = null) {
    const lengthSelect = document.getElementById('combo-explorer-length');
    const mpSelect = document.getElementById('combo-explorer-mp');
    const diffSelect = document.getElementById('combo-explorer-difference');
    const expDictSelect = document.getElementById('combo-explorer-dict') || document.getElementById('combo-dict');
    const inputList = document.getElementById('combo-explorer-input-list');
    const inputCount = document.getElementById('combo-explorer-input-count');
    const inputTitle = document.getElementById('combo-explorer-input-title');
    const filterInput = document.getElementById('combo-explorer-filter');
    const respTitle = document.getElementById('combo-explorer-response-title');
    const respList = document.getElementById('combo-explorer-response-list');
    const respCount = document.getElementById('combo-explorer-response-count');

    if (!lengthSelect || !mpSelect || !inputList) return;

    const myReqId = ++_comboExplorerWordsRequestId;

    const length = parseInt(lengthSelect.value, 10) || 7;
    const mpVal = mpSelect ? mpSelect.value : '0';
    const mpLabel = (mpVal === 'all') ? 'ALL MP' : `${mpVal}MP`;
    const dictionary = expDictSelect ? expDictSelect.value : 'CSW';
    const dirSelect = document.getElementById('combo-explorer-direction');
    const direction = dirSelect ? dirSelect.value : 'both';
    const difference = diffSelect ? diffSelect.value : 'all';
    const maneuverSelect = document.getElementById('combo-explorer-maneuver');
    const maneuver = maneuverSelect ? maneuverSelect.value : 'all';
    const maneuverCountSelect = document.getElementById('combo-explorer-maneuver-count');
    const maneuverCount = (maneuver !== 'all' && maneuver !== 'already_present' && maneuverCountSelect) ? maneuverCountSelect.value : 'all';

    const diffTitle = (difference !== 'all') ? `, DIFF ${difference}` : '';
    const dirTitle = (direction === 'forwards') ? ' (FORWARDS)' : ((direction === 'backwards') ? ' (BACKWARDS)' : '');
    if (inputTitle) inputTitle.textContent = `${length}-LETTER WORDS (${mpLabel}${diffTitle}${dirTitle})`;
    if (inputCount) inputCount.textContent = '...';
    inputList.innerHTML = '<div style="padding: 20px; text-align: center; color: #64748b; font-size: 0.85rem;">Loading words...</div>';

    const prevWord = (preserveWord !== null)
        ? preserveWord
        : (_comboExplorerSelectedWord || (filterInput ? filterInput.value.trim().toUpperCase() : ''));

    const diffLabel = (difference !== 'all') ? ` (DIFF ${difference})` : '';
    if (prevWord) {
        if (respTitle) {
            respTitle.innerHTML = `${mpLabel}${diffLabel} FROM <span class="clickable-word-link combo-explorer-title-word" onclick="window.lookupWord('${prevWord}', event)" title="Click to view definition">${prevWord}</span>`;
        }
        if (respCount) respCount.textContent = '...';
        if (respList) {
            respList.innerHTML = '<div style="padding: 20px; text-align: center; color: #64748b; font-size: 0.85rem;">Loading matches...</div>';
        }
    } else {
        _comboExplorerSelectedWord = null;
        _comboExplorerMatches = [];
        _comboExplorerDisplayMatches = [];
        if (respTitle) respTitle.textContent = 'MP Connections';
        if (respCount) respCount.textContent = '0';
        if (respList) {
            respList.innerHTML = `
                <div style="padding: 24px; text-align: center; color: #64748b; font-size: 0.85rem; font-style: italic;">
                    Select an input word <span class="combo-explorer-dir-desktop">on the left</span><span class="combo-explorer-dir-mobile">above</span> to display its matching MP words.
                </div>`;
        }
    }

    let words = [];

    if (dictionary === 'words_to_work_on') {
        const rawList = (typeof getWordsToWorkOn === 'function') ? getWordsToWorkOn() : [];
        const workOnWords = rawList
            .map(it => (typeof it === 'object' && it !== null ? it.word : it))
            .filter(w => typeof w === 'string' && w.trim().length > 0)
            .map(w => w.trim().toUpperCase());
        const uniqueWorkOn = Array.from(new Set(workOnWords));

        if (uniqueWorkOn.length === 0) {
            if (myReqId !== _comboExplorerWordsRequestId) return;
            inputList.innerHTML = '<div style="padding: 20px; text-align: center; color: #64748b; font-size: 0.85rem;">Your "Words to Work on" list is empty. Add words to your list first!</div>';
            if (inputCount) inputCount.textContent = '0';
            _comboExplorerWords = [];
            _comboExplorerDisplayWords = [];
            return;
        }

        const eligibleOfLen = uniqueWorkOn.filter(w => w.length === length);
        if (eligibleOfLen.length === 0) {
            if (myReqId !== _comboExplorerWordsRequestId) return;
            const availableLens = Array.from(new Set(uniqueWorkOn.map(w => w.length))).sort((a, b) => a - b);
            inputList.innerHTML = `<div style="padding: 20px; text-align: center; color: #64748b; font-size: 0.85rem;">No words of length ${length} found in "Words to Work on".<br><span style="font-size:0.75rem;opacity:0.8;">Available lengths: ${availableLens.join(', ')}</span></div>`;
            if (inputCount) inputCount.textContent = '0';
            _comboExplorerWords = [];
            _comboExplorerDisplayWords = [];
            return;
        }

        _comboExplorerLoading = true;
        try {
            const resp = await fetch('/api/tools/combo/explorer', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    dictionary: dictionary,
                    length: length,
                    mp: mpVal,
                    direction: direction,
                    difference: difference,
                    maneuver: maneuver,
                    maneuver_count: maneuverCount,
                    custom_words: eligibleOfLen
                })
            });
            const data = await resp.json();
            if (myReqId !== _comboExplorerWordsRequestId) return;
            words = data.words || [];
        } catch (err) {
            if (myReqId !== _comboExplorerWordsRequestId) return;
            console.error('[Combo Explorer Load Error]', err);
            inputList.innerHTML = '<div style="padding: 20px; text-align: center; color: #f43f5e; font-size: 0.85rem;">Failed to load words.</div>';
            return;
        } finally {
            if (myReqId === _comboExplorerWordsRequestId) {
                _comboExplorerLoading = false;
            }
        }
    } else {
        const cacheKey = `${dictionary}_${length}_${mpVal}_${direction}_${difference}_${maneuver}_${maneuverCount}`;
        if (_comboExplorerWordsCache.has(cacheKey)) {
            words = _comboExplorerWordsCache.get(cacheKey);
        } else {
            _comboExplorerLoading = true;
            try {
                const resp = await fetch('/api/tools/combo/explorer', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        dictionary: dictionary,
                        length: length,
                        mp: mpVal,
                        direction: direction,
                        difference: difference,
                        maneuver: maneuver,
                        maneuver_count: maneuverCount
                    })
                });
                const data = await resp.json();
                if (myReqId !== _comboExplorerWordsRequestId) return;
                words = data.words || [];
                _comboExplorerWordsCache.set(cacheKey, words);
            } catch (err) {
                if (myReqId !== _comboExplorerWordsRequestId) return;
                console.error('[Combo Explorer Load Error]', err);
                inputList.innerHTML = '<div style="padding: 20px; text-align: center; color: #f43f5e; font-size: 0.85rem;">Failed to load words.</div>';
                return;
            } finally {
                if (myReqId === _comboExplorerWordsRequestId) {
                    _comboExplorerLoading = false;
                }
            }
        }
    }

    if (myReqId !== _comboExplorerWordsRequestId) return;

    _comboExplorerWords = words;

    applyComboExplorerOrdering();

    if (prevWord && _comboExplorerWords.includes(prevWord)) {
        _comboExplorerSelectedWord = prevWord;
        window.selectComboExplorerWord(prevWord);
    } else if (_comboExplorerDisplayWords.length > 0) {
        _comboExplorerSelectedWord = _comboExplorerDisplayWords[0];
        window.selectComboExplorerWord(_comboExplorerDisplayWords[0]);
    } else {
        _comboExplorerSelectedWord = null;
        if (respTitle) respTitle.textContent = 'MP Connections';
        if (respCount) respCount.textContent = '0';
        if (respList) {
            respList.innerHTML = `
                <div style="padding: 24px; text-align: center; color: #64748b; font-size: 0.85rem; font-style: italic;">
                    Select an input word <span class="combo-explorer-dir-desktop">on the left</span><span class="combo-explorer-dir-mobile">above</span> to display its matching MP words.
                </div>`;
        }
    }
}
window.loadComboExplorerWords = loadComboExplorerWords;

function renderComboExplorerInputWords(reset = true) {
    const listEl = document.getElementById('combo-explorer-input-list');
    const countBadge = document.getElementById('combo-explorer-input-count');
    if (!listEl) return;

    if (countBadge) {
        countBadge.textContent = _comboExplorerDisplayWords.length.toLocaleString();
    }

    if (!_comboExplorerDisplayWords || _comboExplorerDisplayWords.length === 0) {
        listEl.innerHTML = '<div style="padding: 20px; text-align: center; color: #64748b; font-size: 0.85rem;">No matching words found.</div>';
        return;
    }

    let html = '';
    const sel = _comboExplorerSelectedWord;
    const len = _comboExplorerDisplayWords.length;
    for (let i = 0; i < len; i++) {
        const w = _comboExplorerDisplayWords[i];
        html += `<div class="combo-explorer-word-item${w === sel ? ' selected' : ''}" data-word="${w}">${w}</div>`;
    }
    listEl.innerHTML = html;
    if (reset) {
        listEl.scrollTop = 0;
    }
    if (typeof listEl._updateCustomScrollbar === 'function') {
        listEl._updateCustomScrollbar();
    }
}

window.selectComboExplorerWord = async function(word) {
    if (!word) return;
    _comboExplorerSelectedWord = word;

    const listEl = document.getElementById('combo-explorer-input-list');
    if (listEl) {
        listEl.querySelectorAll('.combo-explorer-word-item.selected').forEach(el => el.classList.remove('selected'));
        const newSelected = listEl.querySelector(`.combo-explorer-word-item[data-word="${word}"]`);
        if (newSelected) newSelected.classList.add('selected');
    }

    const lengthSelect = document.getElementById('combo-explorer-length');
    const mpSelect = document.getElementById('combo-explorer-mp');
    const diffSelect = document.getElementById('combo-explorer-difference');
    const expDictSelect = document.getElementById('combo-explorer-dict') || document.getElementById('combo-dict');
    const respTitle = document.getElementById('combo-explorer-response-title');
    const respList = document.getElementById('combo-explorer-response-list');
    const respCount = document.getElementById('combo-explorer-response-count');

    const length = lengthSelect ? parseInt(lengthSelect.value, 10) : 7;
    const mpVal = mpSelect ? mpSelect.value : '0';
    const mpLabel = (mpVal === 'all') ? 'ALL MP' : `${mpVal}MP`;
    const dictionary = expDictSelect ? expDictSelect.value : 'CSW';
    const dirSelect = document.getElementById('combo-explorer-direction');
    const direction = dirSelect ? dirSelect.value : 'both';
    const difference = diffSelect ? diffSelect.value : 'all';
    const maneuverSelect = document.getElementById('combo-explorer-maneuver');
    const maneuver = maneuverSelect ? maneuverSelect.value : 'all';
    const maneuverCountSelect = document.getElementById('combo-explorer-maneuver-count');
    const maneuverCount = (maneuver !== 'all' && maneuver !== 'already_present' && maneuverCountSelect) ? maneuverCountSelect.value : 'all';
    const safeWord = String(word).trim().toUpperCase();

    const diffLabel = (difference !== 'all') ? ` (DIFF ${difference})` : '';
    if (respTitle) {
        respTitle.innerHTML = `${mpLabel}${diffLabel} FROM <span class="clickable-word-link combo-explorer-title-word" onclick="window.lookupWord('${safeWord}', event)" title="Click to view definition">${safeWord}</span>`;
    }
    if (respCount) respCount.textContent = '...';
    if (respList) respList.innerHTML = '<div style="padding: 20px; text-align: center; color: #64748b; font-size: 0.85rem;">Loading matches...</div>';

    const cacheKey = `${dictionary}_${word}_${mpVal}_${direction}_${difference}_${maneuver}_${maneuverCount}`;
    let matches = [];

    if (_comboExplorerMatchesCache.has(cacheKey)) {
        matches = _comboExplorerMatchesCache.get(cacheKey);
    } else {
        try {
            const resp = await fetch('/api/tools/combo/explorer', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    dictionary: dictionary,
                    length: length,
                    mp: mpVal,
                    word: word,
                    direction: direction,
                    difference: difference,
                    maneuver: maneuver,
                    maneuver_count: maneuverCount
                })
            });
            const data = await resp.json();
            if (_comboExplorerSelectedWord !== word) return;
            matches = data.matches || [];
            _comboExplorerMatchesCache.set(cacheKey, matches);
        } catch (err) {
            if (_comboExplorerSelectedWord !== word) return;
            console.error('[Combo Explorer Matches Error]', err);
            if (respList) respList.innerHTML = '<div style="padding: 20px; text-align: center; color: #f43f5e; font-size: 0.85rem;">Failed to load matches.</div>';
            return;
        }
    }

    let validMatches = (matches || []).filter(m => m.length !== 4);
    if (difference !== 'all') {
        const d = parseInt(difference, 10);
        validMatches = validMatches.filter(m => Math.abs(m.length - word.length) === d);
    }
    _comboExplorerMatches = validMatches;
    _comboExplorerDisplayMatches = _sortMatchesByLength(_comboExplorerMatches, _comboExplorerIsRandom, word);

    // Prune words with 0 matches from the explorer table so empty words never remain in the list
    if (validMatches.length === 0 && _comboExplorerWords.includes(word)) {
        const idxAll = _comboExplorerWords.indexOf(word);
        if (idxAll !== -1) _comboExplorerWords.splice(idxAll, 1);
        const idxDisp = _comboExplorerDisplayWords.indexOf(word);
        if (idxDisp !== -1) {
            _comboExplorerDisplayWords.splice(idxDisp, 1);
            renderComboExplorerInputWords(false);
        }
        if (_comboExplorerDisplayWords.length > 0) {
            const nextWord = _comboExplorerDisplayWords[Math.min(idxDisp >= 0 ? idxDisp : 0, _comboExplorerDisplayWords.length - 1)];
            window.selectComboExplorerWord(nextWord);
            return;
        } else {
            _comboExplorerSelectedWord = null;
        }
    }

    renderComboExplorerMatches();
};

function renderComboExplorerMatches() {
    const listEl = document.getElementById('combo-explorer-response-list');
    const countBadge = document.getElementById('combo-explorer-response-count');
    const mpSelect = document.getElementById('combo-explorer-mp');
    const mpVal = mpSelect ? mpSelect.value : '0';
    const mpLabel = (mpVal === 'all') ? 'All MP' : `${mpVal}MP`;
    const dirSelect = document.getElementById('combo-explorer-direction');
    const direction = dirSelect ? dirSelect.value : 'both';
    const diffSelect = document.getElementById('combo-explorer-difference');
    const diffVal = diffSelect ? diffSelect.value : 'all';
    const dirPhrase = (direction === 'forwards') ? ' forward' : ((direction === 'backwards') ? ' backward' : '');
    const diffPhrase = (diffVal !== 'all') ? ` diff ${diffVal}` : '';

    if (!listEl) return;

    if (!_comboExplorerDisplayMatches || _comboExplorerDisplayMatches.length === 0) {
        const expEl = document.getElementById('combo-explorer-match-explanation');
        if (expEl) { expEl.style.display = 'none'; expEl.innerHTML = ''; }
        listEl.innerHTML = `
            <div style="padding: 24px; text-align: center; color: #64748b; font-size: 0.85rem;">
                ${_comboExplorerSelectedWord ? `No non-plural, non-inflection${dirPhrase}${diffPhrase} ${mpLabel} words found for <span class="clickable-word-link combo-explorer-title-word" onclick="window.lookupWord('${_comboExplorerSelectedWord}', event)" title="Click to view definition">${_comboExplorerSelectedWord}</span>.` : 'Select an input word <span class="combo-explorer-dir-desktop">on the left</span><span class="combo-explorer-dir-mobile">above</span> to display its matching MP words.'}
            </div>`;
        if (countBadge) countBadge.textContent = '0';
        if (typeof listEl._updateCustomScrollbar === 'function') {
            listEl._updateCustomScrollbar();
        }
        return;
    }

    if (countBadge) countBadge.textContent = _comboExplorerDisplayMatches.length.toLocaleString();

    const expEl = document.getElementById('combo-explorer-match-explanation');
    if (expEl) { expEl.style.display = 'none'; expEl.innerHTML = ''; }

    listEl.innerHTML = `
        <div class="combo-explorer-match-grid">
            ${_comboExplorerDisplayMatches.map(m => `
                <div class="combo-explorer-match-item" data-match="${m}" onclick="window.selectComboExplorerOutputWord('${m}', event)" title="Click to see why ${m} matches">
                    <span class="clickable-word-link">${m}</span>
                </div>
            `).join('')}
        </div>
    `;
    if (typeof listEl._updateCustomScrollbar === 'function') {
        listEl._updateCustomScrollbar();
    }
}

async function renderComboMatchExplanation(expEl, sourceWord, matchWord, payload) {
    if (!expEl || !sourceWord || !matchWord) return;
    expEl.style.display = 'flex';
    expEl.innerHTML = `<span style="opacity:0.7;">Analyzing ${sourceWord} → ${matchWord}...</span>`;

    const defLink = `<a href="#" class="clickable-word-link combo-explorer-define-link" onclick="window.lookupWord('${matchWord}', event); return false;" title="View definition of ${matchWord}">Definition</a>`;
    try {
        const resp = await fetch('/api/tools/combo/explain', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await resp.json();
        const reason = data.explanation || '';
        expEl.innerHTML = `<span><strong>${sourceWord} → ${matchWord}:</strong> ${reason}</span>${defLink}`;
    } catch (e) {
        expEl.innerHTML = `<span><strong>${sourceWord} → ${matchWord}:</strong> Matches selected parameters.</span>${defLink}`;
    }
}

window.selectComboExplorerOutputWord = function(matchWord, event) {
    if (event) event.stopPropagation();
    const listEl = document.getElementById('combo-explorer-response-list');
    if (listEl) {
        listEl.querySelectorAll('.combo-explorer-match-item').forEach(el => {
            el.classList.toggle('active', el.getAttribute('data-match') === matchWord);
        });
    }
    const expEl = document.getElementById('combo-explorer-match-explanation');
    if (!expEl || !_comboExplorerSelectedWord) return;

    const mpSelect = document.getElementById('combo-explorer-mp');
    const dirSelect = document.getElementById('combo-explorer-direction');
    const maneuverSelect = document.getElementById('combo-explorer-maneuver');
    const maneuverCountSelect = document.getElementById('combo-explorer-maneuver-count');
    const mpVal = mpSelect ? mpSelect.value : 'all';
    const direction = dirSelect ? dirSelect.value : 'both';
    const maneuver = maneuverSelect ? maneuverSelect.value : 'all';
    const maneuverCount = (maneuver !== 'all' && maneuver !== 'already_present' && maneuverCountSelect) ? maneuverCountSelect.value : 'all';

    renderComboMatchExplanation(expEl, _comboExplorerSelectedWord, matchWord, {
        word: _comboExplorerSelectedWord,
        match: matchWord,
        mp: mpVal,
        direction: direction,
        maneuver: maneuver,
        maneuver_count: maneuverCount
    });
};

window.selectComboManualOutputWord = function(matchWord, mpVal, event) {
    if (event) event.stopPropagation();
    const mpContainer = document.getElementById('mp-container');
    if (mpContainer) {
        mpContainer.querySelectorAll('.group-row').forEach(el => {
            el.classList.toggle('active', el.getAttribute('data-match') === matchWord && el.getAttribute('data-mp') === String(mpVal));
        });
    }
    const expEl = document.getElementById('combo-manual-match-explanation');
    const sourceWord = window._comboManualSearchTerm;
    if (!expEl || !sourceWord) return;

    renderComboMatchExplanation(expEl, sourceWord, matchWord, {
        word: sourceWord,
        match: matchWord,
        mp: String(mpVal),
        direction: 'both',
        maneuver: 'all'
    });
};

window.scrollContainerLeft = function(containerId) {
    const el = document.getElementById(containerId);
    if (el) {
        el.scrollBy({ left: -220, behavior: 'smooth' });
    }
};

window.scrollContainerRight = function(containerId) {
    const el = document.getElementById(containerId);
    if (el) {
        el.scrollBy({ left: 220, behavior: 'smooth' });
    }
};

window._comboClientCache = window._comboClientCache || new Map();

async function runComboSearch() {
    window.runComboSearch = runComboSearch;
    const inputEl = document.getElementById('combo-input');
    const dictEl = document.getElementById('combo-dict');
    const resultsContainer = document.getElementById('combo-results');

    if (inputEl) inputEl.blur(); // Dismiss virtual keyboard before re-rendering results
    const searchTerm = inputEl.value.trim().toUpperCase();
    if (!searchTerm || searchTerm.length < 3) return;
    window._comboManualSearchTerm = searchTerm;
    const manualExpEl = document.getElementById('combo-manual-match-explanation');
    if (manualExpEl) { manualExpEl.style.display = 'none'; manualExpEl.innerHTML = ''; }

    const mpContainer = document.getElementById('mp-container');
    const licContainer = document.getElementById('lic-container');

    const cacheKey = `${searchTerm}_${dictEl.value}`;
    if (window._comboClientCache.has(cacheKey)) {
        const cachedData = window._comboClientCache.get(cacheKey);
        resultsContainer.classList.remove('hidden');
        if (mpContainer) mpContainer.innerHTML = '';
        if (licContainer) licContainer.innerHTML = '';
        renderGroups(cachedData.mp_groups, 'mp-container', 'MP');
        renderGroups(cachedData.lic_groups, 'lic-container', 'LIC');
        const comboScroll = document.getElementById('combo-scroll-container');
        if (comboScroll && typeof comboScroll._updateCustomScrollbar === 'function') {
            comboScroll._updateCustomScrollbar();
        }
        return;
    }

    if (mpContainer) mpContainer.innerHTML = '<div class="loading-spinner">Searching...</div>';
    if (licContainer) licContainer.innerHTML = '';

    resultsContainer.classList.remove('hidden');

    try {
        const response = await fetch('/api/tools/combo', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ search_term: searchTerm, dictionary: dictEl.value })
        });

        const data = await response.json();
        if (data.error) {
            alert(data.error);
            return;
        }

        window._comboClientCache.set(cacheKey, data);

        if (mpContainer) mpContainer.innerHTML = '';
        renderGroups(data.mp_groups, 'mp-container', 'MP');
        renderGroups(data.lic_groups, 'lic-container', 'LIC');

        const comboScroll = document.getElementById('combo-scroll-container');
        if (comboScroll && typeof comboScroll._updateCustomScrollbar === 'function') {
            comboScroll._updateCustomScrollbar();
            setTimeout(() => { if (comboScroll._updateCustomScrollbar) comboScroll._updateCustomScrollbar(); }, 100);
        }

    } catch (error) {
        console.error('Combo Search Error:', error);
        if (mpContainer) mpContainer.innerHTML = '<div class="error-msg">Search failed.</div>';
    }
}

function renderGroups(groupsData, containerId, type) {
    const container = document.getElementById(containerId);
    if (!container) return;

    const keys = Object.keys(groupsData).map(Number).sort((a, b) => a - b);
    let foundAny = false;

    keys.forEach(key => {
        const words = groupsData[key];
        if (!words || words.length === 0) return;
        foundAny = true;

        const label = type === 'MP' ? `${key}MP` : `${key}LIC`;
        const colId = `combo-${type.toLowerCase()}-${key}`;
        
        const initialBatch = words.slice(0, 100);
        let renderedCount = initialBatch.length;

        const makeRowHtml = (w) => type === 'MP'
            ? `<div class="group-row" data-match="${w}" data-mp="${key}" onclick="window.selectComboManualOutputWord('${w}', ${key}, event)" title="Click to see why ${w} is ${key}MP"><span class="clickable-word-link">${w}</span></div>`
            : `<div class="group-row"><span class="clickable-word-link" onclick="window.lookupWord('${w}', event)">${w}</span></div>`;

        const colDiv = document.createElement('div');
        colDiv.className = 'group-column';
        colDiv.innerHTML = `
            <div class="group-header">${label}</div>
            <div class="list-scroll-area-wrapper" style="position: relative; flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; width: 100%;">
                <div class="list-scroll-area group-table-container" id="${colId}-scroll" style="height: 100%; overflow-y: auto; padding: 5px 10px;">
                    <div class="group-word-list" id="${colId}-list">
                        ${initialBatch.map(makeRowHtml).join('')}
                    </div>
                </div>
                <div class="custom-scrollbar-track" id="${colId}-track">
                    <div class="custom-scrollbar-thumb" id="${colId}-thumb"></div>
                </div>
            </div>
        `;
        container.appendChild(colDiv);

        const scrollEl = colDiv.querySelector(`#${colId}-scroll`);
        const listEl = colDiv.querySelector(`#${colId}-list`);

        if (scrollEl && listEl && words.length > renderedCount) {
            scrollEl.addEventListener('scroll', () => {
                if (renderedCount < words.length && scrollEl.scrollTop + scrollEl.clientHeight >= scrollEl.scrollHeight - 350) {
                    const nextBatch = words.slice(renderedCount, renderedCount + 100);
                    renderedCount += nextBatch.length;
                    const html = nextBatch.map(makeRowHtml).join('');
                    listEl.insertAdjacentHTML('beforeend', html);
                }
            }, { passive: true });
        }

        initCustomScrollbarForElement(`${colId}-scroll`, `${colId}-track`, `${colId}-thumb`);
        requestAnimationFrame(() => {
            const el = document.getElementById(`${colId}-scroll`);
            if (el && typeof el._updateCustomScrollbar === 'function') {
                el._updateCustomScrollbar();
            }
        });
        setTimeout(() => {
            const el = document.getElementById(`${colId}-scroll`);
            if (el && typeof el._updateCustomScrollbar === 'function') {
                el._updateCustomScrollbar();
            }
        }, 120);
    });

    if (!foundAny) {
        container.innerHTML = `<div class="no-results">No ${type === 'MP' ? 'connections within 6MP' : 'letters in common'} found.</div>`;
    }
}

// --- Mini Profile Logic ---

function setupMiniProfileModal() {
    const modal = document.getElementById('mini-profile-modal');
    const closeBtn = document.getElementById('mini-profile-close');

    if (modal && closeBtn) {
        const closeModal = () => {
            modal.classList.add('hidden');
            modal.classList.remove('forced-show');
        };
        closeBtn.onclick = closeModal;
        modal.onclick = (e) => {
            if (e.target === modal) closeModal();
        };
    }
}

function formatLastVisited(lastVisitedStr, isOnline) {
    if (isOnline) {
        return 'Currently Online';
    }
    if (!lastVisitedStr) return '-';
    const visitedDate = new Date(lastVisitedStr.endsWith('Z') ? lastVisitedStr : lastVisitedStr + 'Z');
    if (isNaN(visitedDate.getTime())) return '-';
    const now = new Date();
    const diffMs = Math.max(0, now - visitedDate);
    const diffMins = Math.floor(diffMs / 60000);
    const diffHours = Math.floor(diffMs / 3600000);
    const diffDays = Math.floor(diffMs / 86400000);

    let durationStr = '';
    if (diffMins < 1) {
        durationStr = '< 1m';
    } else if (diffMins < 60) {
        durationStr = `${diffMins}m`;
    } else if (diffHours < 24) {
        durationStr = `${diffHours}h`;
    } else if (diffDays < 30) {
        durationStr = `${diffDays}d`;
    } else {
        const years = now.getFullYear() - visitedDate.getFullYear();
        const months = (now.getMonth() + 1) - (visitedDate.getMonth() + 1) + (years * 12);
        if (months >= 12) {
            const y = Math.floor(months / 12);
            const m = months % 12;
            durationStr = `${y}y${m > 0 ? ` ${m}m` : ''}`;
        } else {
            durationStr = months > 0 ? `${months}m` : `${diffDays}d`;
        }
    }

    const formattedDate = typeof window.formatAppDate === 'function' ? window.formatAppDate(visitedDate) : visitedDate.toLocaleDateString();
    return `${formattedDate} (${durationStr})`;
}

if (!window.TIMEZONE_LABELS) {
    window.TIMEZONE_LABELS = {
        'auto': 'Auto (Device)',
        'UTC': 'UTC (Universal Time)',
        'America/New_York': 'US Eastern Time (ET)',
        'America/Chicago': 'US Central Time (CT)',
        'America/Denver': 'US Mountain Time (MT)',
        'America/Phoenix': 'US Arizona (MST, no DST)',
        'America/Los_Angeles': 'US Pacific Time (PT)',
        'America/Anchorage': 'US Alaska Time (AKT)',
        'Pacific/Honolulu': 'US Hawaii Time (HST)',
        'America/Toronto': 'Canada Eastern (Toronto - ET)',
        'America/Winnipeg': 'Canada Central (Winnipeg - CT)',
        'America/Vancouver': 'Canada Pacific (Vancouver - PT)',
        'America/Sao_Paulo': 'Brazil (São Paulo - BRT)',
        'Europe/London': 'UK / Ireland (London - GMT/BST)',
        'Europe/Paris': 'Central Europe (Paris, Berlin - CET/CEST)',
        'Europe/Athens': 'Eastern Europe (Athens, Cairo - EET/EEST)',
        'Europe/Moscow': 'Russia (Moscow - MSK)',
        'Asia/Dubai': 'Gulf Standard Time (Dubai - GST)',
        'Asia/Kolkata': 'India Standard Time (IST)',
        'Asia/Bangkok': 'Indochina Time (Bangkok, Jakarta - ICT)',
        'Asia/Singapore': 'Singapore / Malaysia (SGT)',
        'Asia/Hong_Kong': 'Hong Kong (HKT)',
        'Asia/Shanghai': 'China Standard Time (Beijing - CST)',
        'Asia/Tokyo': 'Japan Standard Time (Tokyo - JST)',
        'Asia/Seoul': 'Korea Standard Time (Seoul - KST)',
        'Australia/Perth': 'Australia Western (Perth - AWST)',
        'Australia/Adelaide': 'Australia Central (Adelaide - ACST)',
        'Australia/Sydney': 'Australia Eastern (Sydney - AEST/AEDT)',
        'Pacific/Auckland': 'New Zealand (Auckland - NZST/NZDT)'
    };
}

window.getUserCurrentTime = function(tz) {
    try {
        const options = {
            hour: 'numeric',
            minute: '2-digit',
            hour12: true
        };
        const activeTz = (typeof window.getEffectiveTimezone === 'function')
            ? window.getEffectiveTimezone(tz)
            : (tz && tz !== 'auto'
                ? tz
                : (window.currentUserTimezone && window.currentUserTimezone !== 'auto'
                    ? window.currentUserTimezone
                    : (typeof localStorage !== 'undefined' && localStorage.getItem('morpheme_timezone') && localStorage.getItem('morpheme_timezone') !== 'auto'
                        ? localStorage.getItem('morpheme_timezone')
                        : undefined)));
        if (activeTz) {
            options.timeZone = activeTz;
        }
        return new Intl.DateTimeFormat('en-US', options).format(new Date());
    } catch (e) {
        return '';
    }
};

window.updateDisplayedProfileTimes = function() {};
if (window._profileTimeIntervalId) {
    try { clearInterval(window._profileTimeIntervalId); } catch (_) {}
    window._profileTimeIntervalId = null;
}

// Dynamic Stat Font Size Calibrator
// Scales down font size and tightens letter spacing as numbers grow into hundreds of thousands
// or millions (similar to how Is Valid in Tools scales large word entries), guaranteeing that
// astronomical numbers (200,000 games, multi-million points) fit completely without truncation.
function applyDynamicStatSize(el, str) {
    if (!el) return;
    const len = (str !== undefined && str !== null ? String(str) : (el.innerText || '')).trim().length;
    // On desktop/laptop (.profile-stats-grid with wide columns > 900px), numbers up to 8 characters fit comfortably at standard 1.15rem
    const isDesktopProfileGrid = el.closest && el.closest('.profile-stats-grid') && (window.innerWidth > 900 || !window.matchMedia('(max-width: 900px)').matches);
    if (isDesktopProfileGrid) {
        if (len <= 8) {
            el.style.fontSize = '';
            el.style.letterSpacing = '';
        } else if (len <= 10) {
            el.style.fontSize = '1rem';
            el.style.letterSpacing = '-0.3px';
        } else {
            el.style.fontSize = '0.85rem';
            el.style.letterSpacing = '-0.5px';
        }
        return;
    }
    if (len <= 5) {
        el.style.fontSize = '';
        el.style.letterSpacing = '';
    } else if (len <= 7) {
        el.style.fontSize = 'clamp(0.74rem, 2.5vw, 0.86rem)';
        el.style.letterSpacing = '-0.3px';
    } else if (len <= 9) {
        el.style.fontSize = 'clamp(0.66rem, 2.2vw, 0.76rem)';
        el.style.letterSpacing = '-0.5px';
    } else if (len <= 11) {
        el.style.fontSize = 'clamp(0.58rem, 1.9vw, 0.68rem)';
        el.style.letterSpacing = '-0.7px';
    } else {
        el.style.fontSize = 'clamp(0.50rem, 1.6vw, 0.60rem)';
        el.style.letterSpacing = '-0.9px';
    }
}
window.applyDynamicStatSize = applyDynamicStatSize;

window.applyDynamicMiniUsernameSize = function(el, usernameStr) {
    if (!el) return;
    const str = usernameStr ? String(usernameStr).trim() : '';
    if (!str) return;
    const row = el.closest('.mini-username-row') || el.parentElement;
    if (!row) return;
    const ratingEl = row.querySelector('#mini-profile-rating-val');
    const rowWidth = row.clientWidth || 0;
    if (rowWidth <= 0) return;
    const ratingWidth = (ratingEl && ratingEl.offsetParent !== null) ? (ratingEl.offsetWidth + 8) : 0;
    const availWidth = Math.max(rowWidth - ratingWidth - 6, 40);

    const probe = document.createElement('span');
    const cs = window.getComputedStyle(el);
    probe.style.cssText = [
        'position:fixed',
        'top:-9999px',
        'left:-9999px',
        'white-space:nowrap',
        'visibility:hidden',
        'font-family:' + (cs.fontFamily || 'inherit'),
        'font-weight:' + (cs.fontWeight || '800'),
        'letter-spacing:' + (cs.letterSpacing || '-0.5px'),
        'pointer-events:none'
    ].join(';');
    probe.textContent = str;
    document.body.appendChild(probe);

    const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    let lo = 13, hi = isMobile ? 34 : 38, best = lo;
    for (let i = 0; i < 18; i++) {
        const mid = (lo + hi) / 2;
        probe.style.fontSize = mid + 'px';
        if (probe.scrollWidth <= availWidth) {
            best = mid;
            lo = mid + 0.25;
        } else {
            hi = mid - 0.25;
        }
    }
    probe.style.fontSize = best + 'px';
    const fitsSingleLine = probe.scrollWidth <= availWidth;
    document.body.removeChild(probe);

    el.style.setProperty('font-size', best.toFixed(2) + 'px', 'important');
    el.style.setProperty('line-height', '1.1', 'important');
    if (fitsSingleLine) {
        el.style.setProperty('white-space', 'nowrap', 'important');
    } else {
        el.style.setProperty('white-space', 'normal', 'important');
        el.style.setProperty('overflow-wrap', 'anywhere', 'important');
    }
    el.style.setProperty('overflow', 'visible', 'important');
    el.style.setProperty('text-overflow', 'clip', 'important');
};

window.showMiniProfile = async function (username) {
    if (!username) return;
    if (window.getSelection) {
        try { window.getSelection().removeAllRanges(); } catch (e) {}
    }
    console.log(`[showMiniProfile] Attempting to open profile for: ${username}`);
    const modal = document.getElementById('mini-profile-modal');
    if (!modal) {
        console.error('[showMiniProfile] mini-profile-modal NOT FOUND in DOM!');
        return;
    }

    if (window._miniProfileAbortController) {
        try { window._miniProfileAbortController.abort(); } catch (e) {}
    }
    const controller = new AbortController();
    window._miniProfileAbortController = controller;
    const signal = controller.signal;
    const timeoutId = setTimeout(() => { try { controller.abort(); } catch (e) {} }, 10000);

    // Show modal immediately with cached data (if fresh) or loading state for instant tap feedback
    const cacheKey = String(username).toLowerCase();
    window._miniProfileCache = window._miniProfileCache || {};
    const cachedEntry = window._miniProfileCache[cacheKey];
    const hasFreshCache = cachedEntry && (Date.now() - cachedEntry.ts < 15000);
    const nameElQuick = document.getElementById('mini-profile-username');
    if (!hasFreshCache) {
        if (nameElQuick) nameElQuick.innerText = username;
        const quoteQuick = document.getElementById('mini-profile-quote');
        if (quoteQuick) quoteQuick.innerText = 'Loading...';
        modal.classList.add('forced-show');
        modal.classList.remove('hidden');
    }

    try {
        let data;
        if (hasFreshCache) {
            data = cachedEntry.data;
            clearTimeout(timeoutId);
        } else {
            const response = await fetch(`/api/profile/mini/${encodeURIComponent(username)}`, { signal });
            clearTimeout(timeoutId);
            data = await response.json();
            if (data && !data.error) {
                window._miniProfileCache[cacheKey] = { data, ts: Date.now() };
            }
        }
        console.log('[showMiniProfile] Data received:', data);

        if (data.error) {
            console.error('[showMiniProfile] API error:', data.error);
            return;
        }

        // Populate Modal Basic Info
        const miniStatusDot = document.getElementById('mini-profile-status-indicator');
        if (miniStatusDot) {
            const isOnlineNow = Boolean(data.status && data.status.is_online);
            miniStatusDot.className = `status-indicator ${isOnlineNow ? 'online' : 'offline'}`;
            miniStatusDot.title = isOnlineNow ? 'Online' : 'Offline';
        }
        const miniRatingVal = (data.rating !== undefined && data.rating !== null && data.rating > 0) ? Math.round(data.rating) : 1200;
        const miniRatingColor = window.getRatingColor ? window.getRatingColor(miniRatingVal) : '#0044ff';
        const miniRatingEl = document.getElementById('mini-profile-rating-val');
        if (miniRatingEl) {
            miniRatingEl.textContent = miniRatingVal;
            miniRatingEl.style.color = miniRatingColor;
            miniRatingEl.title = `Overall Average Rating: ${miniRatingVal}`;
        }
        const nameEl = document.getElementById('mini-profile-username');
        if (nameEl) {
            nameEl.innerText = data.username;
            nameEl.title = data.username;
        }
        const fullNEl = document.getElementById('mini-profile-fullname');
        if (fullNEl) {
            fullNEl.innerText = cleanProfileText(data.full_name);
            fullNEl.title = cleanProfileText(data.full_name);
        }

        // Stats: Games, Wins, Words, PT Sum, Avg WPM, Top 10
        const gamesEl = document.getElementById('mini-profile-games');
        if (gamesEl) {
            const gCount = (data.games_played || 0).toLocaleString();
            gamesEl.innerText = gCount;
            gamesEl.title = `Games: ${gCount}`;
            applyDynamicStatSize(gamesEl, gCount);
        }
        const winsEl = document.getElementById('mini-profile-wins');
        if (winsEl) {
            const wCount = (data.wins || 0).toLocaleString();
            winsEl.innerText = wCount;
            winsEl.title = `Wins: ${wCount}`;
            applyDynamicStatSize(winsEl, wCount);
        }

        const wordsEl = document.getElementById('mini-profile-words');
        if (wordsEl) {
            const wordsCount = (data.total_words || 0).toLocaleString();
            wordsEl.innerText = wordsCount;
            wordsEl.title = `Total Words Found: ${wordsCount}`;
            applyDynamicStatSize(wordsEl, wordsCount);
        }

        const ptSumEl = document.getElementById('mini-profile-pt-sum');
        if (ptSumEl) {
            const pts = (data.pt_sum || 0).toLocaleString();
            ptSumEl.innerText = pts;
            ptSumEl.title = `Total Points Sum: ${pts}`;
            applyDynamicStatSize(ptSumEl, pts);
        }

        const avgWpmEl = document.getElementById('mini-profile-avg-wpm');
        if (avgWpmEl) {
            const wpmStr = String(data.avg_wpm_300 || 0);
            avgWpmEl.innerText = wpmStr;
            avgWpmEl.title = "Average Words Per Minute in boards with 100+ potential words (requires finding 20+ words in a round)";
            applyDynamicStatSize(avgWpmEl, wpmStr);
        }

        const miniTop10El = document.getElementById('mini-profile-top-10') || document.getElementById('mini-profile-top-10-count') || document.getElementById('mini-profile-top-10-rate');
        if (miniTop10El) {
            const count = data.top_10_count || 0;
            const top10Str = count.toLocaleString();
            miniTop10El.innerText = top10Str;
            miniTop10El.title = `Finished within the top 10 placements in ${count} games with 20+ players (Accumulative)`;
            applyDynamicStatSize(miniTop10El, top10Str);
        }

        // Demographics: Age and Gender
        const demoEl = document.getElementById('mini-profile-demographics');
        if (demoEl) {
            const ageVal = cleanProfileText(data.age);
            const genderVal = cleanProfileText(data.gender);
            const ageStr = ageVal ? `Age: ${ageVal}` : 'Age: -';
            const genderStr = genderVal ? `Gender: ${genderVal}` : 'Gender: -';
            demoEl.innerText = `${ageStr} ${genderStr}`;
            demoEl.title = demoEl.innerText;
        }

        // Render Joined Date with Duration
        const joinedEl = document.getElementById('mini-profile-joined');
        if (joinedEl && data.created_at) {
            const rawJoined = String(data.created_at).trim();
            const joinedDate = new Date((rawJoined.endsWith('Z') || rawJoined.includes('+')) ? rawJoined : rawJoined.replace(' ', 'T') + 'Z');
            const now = new Date();
            const years = now.getFullYear() - joinedDate.getFullYear();
            const months = (now.getMonth() + 1) - (joinedDate.getMonth() + 1) + (years * 12);

            let durationStr = '';
            if (months >= 12) {
                const y = Math.floor(months / 12);
                const m = months % 12;
                durationStr = `${y}y${m > 0 ? ` ${m}m` : ''}`;
            } else {
                durationStr = months > 0 ? `${months}m` : '< 1m';
            }

            const formattedJoined = typeof window.formatAppDate === 'function' ? window.formatAppDate(joinedDate) : joinedDate.toLocaleDateString();
            joinedEl.innerText = `Registered: ${formattedJoined} (${durationStr})`;
            joinedEl.title = joinedEl.innerText;
        } else if (joinedEl) {
            joinedEl.innerText = "Registered: -";
            joinedEl.title = "Registered: -";
        }

        // Render Last Visited
        const lastVisitedEl = document.getElementById('mini-profile-last-visited');
        if (lastVisitedEl) {
            const isOnline = data.status && data.status.is_online;
            const lvStr = formatLastVisited(data.last_visited, isOnline);
            lastVisitedEl.innerText = `Last Visited: ${lvStr}`;
            lastVisitedEl.title = lastVisitedEl.innerText;
        }

        // Flag and Meta
        const flagEl = document.getElementById('mini-profile-flag');
        if (flagEl) flagEl.innerHTML = window.getFlagHtml ? window.getFlagHtml(data.country_flag, 'margin: 0 !important; width: 20px !important;') : (data.country_flag || '🏳️');

        // Country Name Lookup
        const flagEmoji = data.country_flag || '🏳️';
        const countryLookup = typeof ALL_FLAGS !== 'undefined' ? ALL_FLAGS.find(f => f.flag === flagEmoji) : null;
        const countryNameEl = document.getElementById('mini-profile-country-name');
        if (countryNameEl) {
            countryNameEl.innerText = countryLookup ? countryLookup.name : 'International';
            countryNameEl.title = countryNameEl.innerText;
        }

        // Forum Posts
        const miniForumPostsContainer = document.getElementById('mini-meta-forum-posts');
        const miniForumPostsVal = document.getElementById('mini-profile-forum-posts');
        const miniFpCount = (data.forum_posts_count !== undefined && data.forum_posts_count !== null) ? data.forum_posts_count : 0;
        if (miniForumPostsVal) {
            miniForumPostsVal.innerText = `Forum Posts: ${Number(miniFpCount).toLocaleString()}`;
        }
        if (miniForumPostsContainer) {
            miniForumPostsContainer.title = `View all forum posts by ${data.username} (${Number(miniFpCount).toLocaleString()})`;
            miniForumPostsContainer.onclick = (e) => {
                e.preventDefault();
                if (typeof window.navigateToForumUserPosts === 'function') {
                    window.navigateToForumUserPosts(data.username, {
                        originPage: window.currentPageId || 'page-lobby',
                        isMiniProfile: true,
                        username: data.username
                    });
                }
            };
            miniForumPostsContainer.onkeydown = (e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    miniForumPostsContainer.click();
                }
            };
        }

        // Input Method Breakdown
        const miniInputEl = document.getElementById('mini-profile-input-method');
        const miniInputContainer = document.getElementById('mini-meta-input-method');
        if (miniInputEl) {
            const imData = data.input_methods || {};
            const summary = imData.summary_text || data.input_method_summary || 'No data yet';
            miniInputEl.innerText = `Input: ${summary}`;
            
            if (imData.total_words > 0) {
                const details = [];
                if (imData.mouse_count > 0 || imData.mouse_pct > 0) details.push(`Mousing: ${imData.mouse_pct}% (${(imData.mouse_count || 0).toLocaleString()} words)`);
                if (imData.touch_count > 0 || imData.touch_pct > 0) details.push(`Swiping: ${imData.touch_pct}% (${(imData.touch_count || 0).toLocaleString()} words)`);
                if (imData.keyboard_count > 0 || imData.keyboard_pct > 0) details.push(`Typing: ${imData.keyboard_pct}% (${(imData.keyboard_count || 0).toLocaleString()} words)`);
                const titleStr = `Input Methods (${(imData.total_words || 0).toLocaleString()} words total):\n` + details.join('\n');
                if (miniInputContainer) miniInputContainer.title = titleStr;
                miniInputEl.title = titleStr;
            } else {
                const titleStr = 'Input Method: No input data recorded yet';
                if (miniInputContainer) miniInputContainer.title = titleStr;
                miniInputEl.title = titleStr;
            }
        }

        // Proof
        const proofEl = document.getElementById('mini-profile-proof');
        if (proofEl) {
            if (data.proof_url) {
                proofEl.innerHTML = `<a href="${data.proof_url}" target="_blank" style="color: #4facfe; text-decoration: none;">View Proof</a>`;
            } else {
                proofEl.innerText = 'Proof: -';
            }
        }

        // Description and Quote
        const quoteEl = document.getElementById('mini-profile-quote');
        const descEl = document.getElementById('mini-profile-description');
        if (quoteEl) quoteEl.innerText = data.quote ? `"${data.quote}"` : 'No personal quote available.';
        if (descEl) {
            descEl.innerText = data.description || 'No description provided.';
            setTimeout(() => {
                if (typeof initCustomScrollbarForElement === 'function') {
                    initCustomScrollbarForElement('mini-profile-description', 'mini-desc-scrollbar-track', 'mini-desc-scrollbar-thumb');
                }
            }, 50);
        }

        // Avatar
        const avatar = document.getElementById('mini-profile-avatar');
        const rating = data.rating || 0;
        if (avatar) {
            if (data.avatar_url) {
                avatar.classList.add('has-image');
                avatar.style.background = 'none';
                avatar.style.backgroundImage = `url('${data.avatar_url}')`;
                avatar.style.backgroundSize = 'cover';
                avatar.style.backgroundPosition = 'center';
                avatar.style.backgroundColor = 'rgba(0,0,0,0.05)';
                avatar.innerText = '';
                avatar.style.cursor = 'pointer';
                avatar.title = `${data.username}'s profile image (Click to enlarge)`;
                avatar.onclick = (e) => {
                    if (e) {
                        e.preventDefault();
                        e.stopPropagation();
                    }
                    showImageLightbox(data.avatar_url, `${data.username}'s Profile Image`);
                };
            } else {
                avatar.classList.remove('has-image');
                avatar.style.cursor = 'default';
                avatar.title = '';
                avatar.onclick = null;
                avatar.style.backgroundImage = 'none';
                const rColor = window.getRatingColor ? window.getRatingColor(rating) : '#fff';
                avatar.style.background = `linear-gradient(135deg, ${rColor}, #444)`;
                avatar.innerText = data.username.charAt(0).toUpperCase();
            }
        }

        // Setup Buttons: Navigation and Search
        const viewFullBtn = document.getElementById('mini-profile-view-full');
        if (viewFullBtn) {
            viewFullBtn.onclick = () => {
                modal.classList.add('hidden');
                modal.classList.remove('forced-show');
                const profileNavBtn = document.getElementById('nav-profile-btn');
                if (profileNavBtn) profileNavBtn.click();
                setTimeout(() => window.performProfileSearch(data.username), 50);
            };
        }

        const roundReviewsBtn = document.getElementById('mini-profile-round-reviews');
        if (roundReviewsBtn) {
            roundReviewsBtn.onclick = () => {
                modal.classList.add('hidden');
                modal.classList.remove('forced-show');
                const profileNavBtn = document.getElementById('nav-profile-btn');
                if (profileNavBtn) profileNavBtn.click();
                setTimeout(() => window.performProfileSearch(data.username, 'history'), 50);
            };
        }

        const msgBtn = document.getElementById('mini-profile-message');
        const globalUser = window.currentUser || (typeof currentUser !== 'undefined' ? currentUser : null);
        const currentName = (globalUser && typeof globalUser === 'object') ? globalUser.username : (globalUser || null);

        if (msgBtn) {
            const allowPm = data.allow_pm !== false;
            if (currentName && currentName.toLowerCase() !== data.username.toLowerCase() && allowPm) {
                msgBtn.classList.remove('hidden');
                msgBtn.onclick = () => {
                    modal.classList.add('hidden');
                    modal.classList.remove('forced-show');
                    window.openPrivateChat(data.username, false);
                };
                const friendBtn = document.getElementById('mini-profile-friend');
                if (friendBtn) {
                    friendBtn.classList.remove('hidden');
                    if (window.updateFriendButtonStatus) {
                        await window.updateFriendButtonStatus(data.username, friendBtn);
                    }
                    friendBtn.onclick = () => {
                        if (window.handleFriendAction) {
                            window.handleFriendAction(data.username, friendBtn);
                        }
                    };
                }
            } else {
                msgBtn.classList.add('hidden');
                const friendBtn = document.getElementById('mini-profile-friend');
                if (friendBtn) friendBtn.classList.add('hidden');
            }
        }

        // Setup Moderator Action Buttons (Visible strictly for authorized moderators, non-self, non-protected)
        const isMod = Boolean(window.currentUserIsMod);
        const modActions = document.getElementById('mini-profile-mod-actions');
        const isSelf = currentName && currentName.toLowerCase() === data.username.toLowerCase();
        const isProtected = ['jeffbabiak', 'jeffb', 'system'].includes(data.username.toLowerCase());

        if (modActions) {
            if (isMod && !isSelf && !isProtected) {
                modActions.classList.remove('hidden');
                const timeoutBtn = document.getElementById('mini-profile-timeout-btn');
                if (timeoutBtn) {
                    timeoutBtn.onclick = () => window.openModTimeoutModal(data.username);
                }
                const banBtn = document.getElementById('mini-profile-ban-btn');
                if (banBtn) {
                    banBtn.onclick = () => window.openModBanModal(data.username);
                }
            } else {
                modActions.classList.add('hidden');
            }
        }

        // Finally Show
        if (modal) {
            modal.classList.add('forced-show');
            modal.classList.remove('hidden');
            const card = modal.querySelector('.mini-profile-card');
            if (card) {
                card.scrollTop = 0;
            }
            if (nameEl && typeof window.applyDynamicMiniUsernameSize === 'function') {
                window.applyDynamicMiniUsernameSize(nameEl, data.username);
            }
        }

    } catch (err) {
        clearTimeout(timeoutId);
        if (err && err.name === 'AbortError') return;
        console.error("Mini profile fetch error:", err);
        const quoteQuick = document.getElementById('mini-profile-quote');
        if (quoteQuick && quoteQuick.innerText === 'Loading...') {
            quoteQuick.innerText = 'Could not load profile. Please try again.';
        }
    }
};

window.openModTimeoutModal = function(username) {
    if (!username || ['jeffbabiak', 'jeffb', 'system'].includes(username.toLowerCase())) {
        if (username && ['jeffbabiak', 'jeffb', 'system'].includes(username.toLowerCase())) {
            alert(`Action Prohibited: User '${username}' cannot be timed out.`);
        }
        return;
    }
    const modal = document.getElementById('mod-timeout-modal');
    const uEl = document.getElementById('mod-timeout-modal-username');
    const hInput = document.getElementById('mod-timeout-modal-hours');
    const rInput = document.getElementById('mod-timeout-modal-reason');
    const confirmBtn = document.getElementById('mod-timeout-modal-confirm-btn');

    if (uEl) uEl.textContent = username;
    if (hInput) hInput.value = '';
    if (rInput) rInput.value = '';

    if (confirmBtn) {
        confirmBtn.disabled = false;
        confirmBtn.textContent = '⏱️ Timeout User';
        confirmBtn.onclick = () => {
            if (['jeffbabiak', 'jeffb', 'system'].includes(username.toLowerCase())) {
                alert(`Action Prohibited: User '${username}' cannot be timed out.`);
                return;
            }
            const hoursVal = hInput ? hInput.value.trim() : '';
            const reasonVal = rInput ? rInput.value.trim() : '';

            const durationText = hoursVal ? `${hoursVal} hour(s)` : 'Automatic tier duration';
            const reasonText = reasonVal ? `"${reasonVal}"` : 'Moderator timeout';

            const warningMsg = `Are you certain you want to timeout "${username}"?\n\n• Duration: ${durationText}\n• Reason: ${reasonText}\n\nThis will immediately kick them from their active room and restrict them from playing across all rooms.`;

            const proceedWithTimeout = async () => {
                confirmBtn.disabled = true;
                confirmBtn.textContent = 'Processing...';

                try {
                    const response = await fetch('/api/mods/timeout_user', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            username: username,
                            reason: reasonVal || 'Moderator timeout',
                            hours: hoursVal || null
                        })
                    });
                    const data = await response.json();
                    if (data.success) {
                        window.closeModTimeoutModal();
                        const formattedUntil = (typeof window.formatTimeoutTimestamp === 'function')
                            ? window.formatTimeoutTimestamp(data.timeout_until)
                            : `${data.timeout_until} UTC`;
                        if (window.showAlertModal) {
                            window.showAlertModal('User Timed Out', `User "${username}" has been timed out for ${data.duration}.<br>Until: ${formattedUntil}`);
                        } else {
                            alert(`User "${username}" has been timed out for ${data.duration}.\nUntil: ${formattedUntil}`);
                        }
                    } else {
                        alert("Error: " + (data.error || "Failed to timeout user."));
                    }
                } catch (err) {
                    console.error("Error timing out user:", err);
                    alert("Network error timing out user.");
                } finally {
                    confirmBtn.disabled = false;
                    confirmBtn.textContent = '⏱️ Timeout User';
                }
            };

            if (window.showConfirmModal) {
                window.showConfirmModal(
                    '⚠️ Confirm User Timeout',
                    warningMsg,
                    proceedWithTimeout,
                    'Yes, Timeout',
                    'Cancel'
                );
            } else if (confirm(warningMsg)) {
                proceedWithTimeout();
            }
        };
    }

    if (modal) {
        modal.classList.add('forced-show');
        modal.classList.remove('hidden');
    }
};

window.closeModTimeoutModal = function() {
    const modal = document.getElementById('mod-timeout-modal');
    if (modal) {
        modal.classList.add('hidden');
        modal.classList.remove('forced-show');
    }
};

window.openModBanModal = function(username) {
    if (!username || ['jeffbabiak', 'jeffb', 'system'].includes(username.toLowerCase())) {
        if (username && ['jeffbabiak', 'jeffb', 'system'].includes(username.toLowerCase())) {
            alert(`Action Prohibited: User '${username}' cannot be banned.`);
        }
        return;
    }
    const modal = document.getElementById('mod-ban-modal');
    const uEl = document.getElementById('mod-ban-modal-username');
    const rInput = document.getElementById('mod-ban-modal-reason');
    const confirmBtn = document.getElementById('mod-ban-modal-confirm-btn');

    if (uEl) uEl.textContent = username;
    if (rInput) rInput.value = '';

    if (confirmBtn) {
        confirmBtn.disabled = false;
        confirmBtn.textContent = '🚫 Ban & Erase User';
        confirmBtn.onclick = () => {
            if (['jeffbabiak', 'jeffb', 'system'].includes(username.toLowerCase())) {
                alert(`Action Prohibited: User '${username}' cannot be banned.`);
                return;
            }
            const reasonVal = rInput ? rInput.value.trim() : '';
            const reasonText = reasonVal ? `"${reasonVal}"` : 'Permanent ban';

            const warningMsg = `Are you certain you want to permanently erase and ban "${username}"?\n\n• Reason: ${reasonText}\n\nCRITICAL: This permanently deletes their account, erases all stats and ratings, and blacklists their IP address.`;

            const proceedWithBan = async () => {
                confirmBtn.disabled = true;
                confirmBtn.textContent = 'Erasing & Banning...';

                try {
                    const response = await fetch('/api/mods/ban_user', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            username: username,
                            reason: reasonVal || 'Permanent ban'
                        })
                    });
                    const data = await response.json();
                    if (data.success) {
                        window.closeModBanModal();
                        const miniModal = document.getElementById('mini-profile-modal');
                        if (miniModal) {
                            miniModal.classList.add('hidden');
                            miniModal.classList.remove('forced-show');
                        }
                        if (typeof window.loadIpBans === 'function') {
                            window.loadIpBans();
                        }
                        if (window.showAlertModal) {
                            window.showAlertModal('User Erased & Banned', data.message || `User "${username}" has been permanently erased from the database.`);
                        } else {
                            alert(data.message || `User "${username}" has been permanently erased from the database.`);
                        }
                    } else {
                        alert("Error: " + (data.error || "Failed to ban user."));
                    }
                } catch (err) {
                    console.error("Error banning user:", err);
                    alert("Network error banning user.");
                } finally {
                    confirmBtn.disabled = false;
                    confirmBtn.textContent = '🚫 Ban & Erase User';
                }
            };

            if (window.showConfirmModal) {
                window.showConfirmModal(
                    '🚨 Confirm Permanent Ban',
                    warningMsg,
                    proceedWithBan,
                    'Yes, Permanently Ban',
                    'Cancel'
                );
            } else if (confirm(warningMsg)) {
                proceedWithBan();
            }
        };
    }

    if (modal) {
        modal.classList.add('forced-show');
        modal.classList.remove('hidden');
    }
};

window.closeModBanModal = function() {
    const modal = document.getElementById('mod-ban-modal');
    if (modal) {
        modal.classList.add('hidden');
        modal.classList.remove('forced-show');
    }
};

// --- Profile Tool Logic ---

function setupProfileTool() {
    const searchBtn = document.getElementById('profile-search-btn');
    const myProfileBtn = document.getElementById('profile-my-profile-btn');
    const input = document.getElementById('profile-search-input');

    if (searchBtn) {
        searchBtn.addEventListener('click', () => {
            if (input) performProfileSearch(input.value);
        });
    }

    if (myProfileBtn) {
        myProfileBtn.addEventListener('click', () => {
            const globalUser = window.currentUser || (typeof currentUser !== 'undefined' ? currentUser : null);
            if (globalUser) {
                const name = (typeof globalUser === 'object') ? globalUser.username : globalUser;
                if (name && !name.startsWith('Guest_')) {
                    if (input) input.value = name;
                    performProfileSearch(name);
                    return;
                }
            }
            if (typeof window.refreshProfileTool === 'function') {
                window.refreshProfileTool(true);
            }
        });
    }

    if (input) {
        input.addEventListener('input', () => {
            const errorEl = document.getElementById('profile-search-error');
            if (errorEl) {
                errorEl.style.display = 'none';
                errorEl.innerText = '';
            }
        });
    }

    // Friends Dropdown for Profile Username Search (matches Leaderboards)
    const profileDropdown = document.getElementById('profile-friends-dropdown');
    let profileFriendsCache = null;
    let isFetchingProfileFriends = false;
    let profileJustSelected = false;
    let profileDropdownState = { matches: [], selectedIndex: -1, query: '' };

    function escapeHtmlProfileDd(str) {
        if (!str) return '';
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }

    async function fetchProfileFriendsList(force = false) {
        if (profileFriendsCache !== null && !force) return profileFriendsCache;
        if (isFetchingProfileFriends) return profileFriendsCache || [];
        isFetchingProfileFriends = true;
        try {
            const res = await fetch('/api/friends/list');
            if (res.ok) {
                const data = await res.json();
                profileFriendsCache = data.friends || [];
                return profileFriendsCache;
            } else if (res.status === 401) {
                profileFriendsCache = null;
                return null;
            }
        } catch (e) {
            console.warn('[profile] Failed to fetch friends list:', e);
        } finally {
            isFetchingProfileFriends = false;
        }
        return profileFriendsCache || [];
    }

    function filterProfileFriends(friends, query) {
        if (friends === null) return null;
        if (!Array.isArray(friends)) return [];
        if (!query) return friends;
        const qLower = query.toLowerCase();
        return friends.filter(f => (f.username || '').toLowerCase().startsWith(qLower));
    }

    function hideProfileFriendsDropdown() {
        if (profileDropdown) {
            profileDropdown.classList.add('hidden');
            profileDropdown.innerHTML = '';
        }
        profileDropdownState.matches = [];
        profileDropdownState.selectedIndex = -1;
        profileDropdownState.query = '';
    }

    function renderProfileFriendsDropdown(friends, query, selectedIdx = 0) {
        if (!profileDropdown) return;
        const positionDropdown = () => {
            if (!input) return;
            const rect = input.getBoundingClientRect();
            const isMobile = window.innerWidth <= 900 || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
            const vw = window.innerWidth || document.documentElement.clientWidth;
            const vh = (typeof window.getEffectiveViewportHeight === 'function')
                ? window.getEffectiveViewportHeight()
                : (window.visualViewport ? window.visualViewport.height : window.innerHeight);
            const topPx = Math.max(8, rect.bottom + 6);
            let leftPx = rect.left;
            let widthPx = rect.width;
            if (isMobile) {
                const maxMobileW = Math.max(200, vw - 16);
                widthPx = Math.min(maxMobileW, Math.max(rect.width, Math.min(320, maxMobileW)));
                leftPx = Math.max(8, Math.min(rect.left, vw - widthPx - 8));
            }
            const maxH = Math.max(110, Math.min(250, vh - topPx - 12));
            profileDropdown.style.setProperty('position', 'fixed', 'important');
            profileDropdown.style.setProperty('top', topPx + 'px', 'important');
            profileDropdown.style.setProperty('left', leftPx + 'px', 'important');
            profileDropdown.style.setProperty('width', widthPx + 'px', 'important');
            profileDropdown.style.setProperty('min-width', widthPx + 'px', 'important');
            profileDropdown.style.setProperty('max-width', (vw - 16) + 'px', 'important');
            profileDropdown.style.setProperty('max-height', maxH + 'px', 'important');
            profileDropdown.style.setProperty('z-index', '99999', 'important');
        };
        if (friends === null) {
            profileDropdown.innerHTML = `<div class="friends-dropdown-empty">Please log in to view your friends list.</div>`;
            positionDropdown();
            profileDropdown.classList.remove('hidden');
            profileDropdownState.matches = [];
            profileDropdownState.selectedIndex = -1;
            return;
        }
        if (friends.length === 0) {
            const emptyMessage = query
                ? `No friends starting with "<strong>${escapeHtmlProfileDd(query)}</strong>"`
                : 'No friends found on your list.';
            profileDropdown.innerHTML = `
                <div class="friends-dropdown-header"><span>Friends (0)</span></div>
                <div class="friends-dropdown-empty">${emptyMessage}</div>
            `;
            positionDropdown();
            profileDropdown.classList.remove('hidden');
            profileDropdownState.matches = [];
            profileDropdownState.selectedIndex = -1;
            return;
        }

        profileDropdownState.matches = friends;
        profileDropdownState.selectedIndex = Math.max(0, Math.min(selectedIdx, friends.length - 1));
        profileDropdownState.query = query;

        const itemsHtml = friends.map((friend, idx) => {
            const uname = friend.username || '';
            const qLen = query ? query.length : 0;
            let nameHtml;
            if (qLen > 0 && uname.toLowerCase().startsWith(query.toLowerCase())) {
                nameHtml = `<strong>${escapeHtmlProfileDd(uname.slice(0, qLen))}</strong>${escapeHtmlProfileDd(uname.slice(qLen))}`;
            } else {
                nameHtml = escapeHtmlProfileDd(uname);
            }
            const initial = uname ? uname[0].toUpperCase() : '?';
            const avatarStyle = friend.avatar_url ? `style="background-image: url('${friend.avatar_url}');"` : '';
            const flagHtml = window.getFlagHtml ? window.getFlagHtml(friend.country_flag) : (friend.country_flag || '');
            const onlineDot = friend.is_online ? '<span class="friends-dropdown-online" title="Online"></span>' : '';

            return `
                <div class="friends-dropdown-item ${idx === profileDropdownState.selectedIndex ? 'active' : ''}" data-index="${idx}" role="option">
                    <div class="friends-dropdown-avatar" ${avatarStyle}>${friend.avatar_url ? '' : initial}</div>
                    ${flagHtml ? `<span class="friends-dropdown-flag">${flagHtml}</span>` : ''}
                    <span class="friends-dropdown-name">${nameHtml}</span>
                    ${onlineDot}
                </div>
            `;
        }).join('');

        profileDropdown.innerHTML = `
            <div class="friends-dropdown-header"><span>Friends (${friends.length})</span></div>
            <div class="friends-dropdown-list">${itemsHtml}</div>
        `;
        positionDropdown();
        profileDropdown.classList.remove('hidden');
    }

    function updateProfileDropdownSelection(newIdx) {
        if (!profileDropdown || profileDropdownState.matches.length === 0) return;
        const count = profileDropdownState.matches.length;
        const clamped = ((newIdx % count) + count) % count;
        profileDropdownState.selectedIndex = clamped;
        const items = profileDropdown.querySelectorAll('.friends-dropdown-item');
        items.forEach((el, i) => el.classList.toggle('active', i === clamped));
        const activeItem = items[clamped];
        if (activeItem) {
            const itemTop = activeItem.offsetTop;
            const itemBottom = itemTop + activeItem.offsetHeight;
            if (itemTop < profileDropdown.scrollTop) {
                profileDropdown.scrollTop = itemTop;
            } else if (itemBottom > profileDropdown.scrollTop + profileDropdown.clientHeight) {
                profileDropdown.scrollTop = itemBottom - profileDropdown.clientHeight;
            }
        }
    }

    function selectProfileFriendItem(friend) {
        if (!friend || !friend.username || !input) return;
        profileJustSelected = true;
        input.value = friend.username;
        hideProfileFriendsDropdown();
        performProfileSearch(friend.username);
    }

    async function showProfileDropdownWithMatches(forceFetch = false) {
        if (!input) return;
        const query = input.value.trim();
        const friends = await fetchProfileFriendsList(forceFetch);
        const filtered = filterProfileFriends(friends, query);
        renderProfileFriendsDropdown(filtered, query, 0);
    }

    if (input && profileDropdown) {
        input.addEventListener('focus', () => {
            if (profileJustSelected) {
                profileJustSelected = false;
                return;
            }
            showProfileDropdownWithMatches(true);
        });
        input.addEventListener('click', () => {
            if (profileJustSelected) {
                profileJustSelected = false;
                return;
            }
            showProfileDropdownWithMatches(true);
        });
        input.addEventListener('input', () => {
            profileJustSelected = false;
            showProfileDropdownWithMatches(false);
        });
        input.addEventListener('keydown', (e) => {
            if (profileDropdown.classList.contains('hidden')) {
                if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                    e.preventDefault();
                    showProfileDropdownWithMatches(true);
                } else if (e.key === 'Enter') {
                    e.preventDefault();
                    performProfileSearch(input.value);
                }
                return;
            }
            if (e.key === 'ArrowDown') {
                e.preventDefault();
                updateProfileDropdownSelection(profileDropdownState.selectedIndex + 1);
            } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                updateProfileDropdownSelection(profileDropdownState.selectedIndex - 1);
            } else if (e.key === 'Enter') {
                e.preventDefault();
                if (profileDropdownState.matches.length > 0 && profileDropdownState.selectedIndex >= 0) {
                    const sel = profileDropdownState.matches[profileDropdownState.selectedIndex];
                    if (sel) {
                        selectProfileFriendItem(sel);
                        return;
                    }
                }
                hideProfileFriendsDropdown();
                performProfileSearch(input.value);
            } else if (e.key === 'Escape') {
                e.preventDefault();
                hideProfileFriendsDropdown();
            } else if (e.key === 'Tab') {
                if (profileDropdownState.matches.length > 0 && profileDropdownState.selectedIndex >= 0) {
                    const sel = profileDropdownState.matches[profileDropdownState.selectedIndex];
                    if (sel) {
                        e.preventDefault();
                        selectProfileFriendItem(sel);
                    }
                } else {
                    hideProfileFriendsDropdown();
                }
            }
        });

        let profTouchStartY = 0;
        let profIsTouchScroll = false;
        profileDropdown.addEventListener('touchstart', (e) => {
            if (e.touches && e.touches[0]) {
                profTouchStartY = e.touches[0].clientY;
                profIsTouchScroll = false;
            }
        }, { passive: true });
        profileDropdown.addEventListener('touchmove', (e) => {
            if (e.touches && e.touches[0] && Math.abs(e.touches[0].clientY - profTouchStartY) > 8) {
                profIsTouchScroll = true;
            }
        }, { passive: true });
        profileDropdown.addEventListener('touchend', (e) => {
            if (profIsTouchScroll) return;
            const item = e.target.closest('.friends-dropdown-item');
            if (item) {
                const idx = parseInt(item.dataset.index, 10);
                if (!isNaN(idx) && profileDropdownState.matches[idx]) {
                    e.preventDefault();
                    selectProfileFriendItem(profileDropdownState.matches[idx]);
                }
            }
        });
        profileDropdown.addEventListener('click', (e) => {
            const item = e.target.closest('.friends-dropdown-item');
            if (item) {
                const idx = parseInt(item.dataset.index, 10);
                if (!isNaN(idx) && profileDropdownState.matches[idx]) {
                    selectProfileFriendItem(profileDropdownState.matches[idx]);
                }
            }
        });
        document.addEventListener('click', (e) => {
            if (!e.target.closest('.profile-search-input-wrap')) {
                hideProfileFriendsDropdown();
            }
        });
    }

    // Expose refresh function globally so app.js can trigger it
    window.refreshProfileTool = (force = false) => {
        const input = document.getElementById('profile-search-input');
        const globalUser = window.currentUser || (typeof currentUser !== 'undefined' ? currentUser : null);

        if (globalUser) {
            const name = (typeof globalUser === 'object') ? globalUser.username : globalUser;

            // Guests do not have profiles
            if (name && name.startsWith('Guest_')) {
                if (input) {
                    input.value = '';
                    input.placeholder = "Log In To View Profiles...";
                }
                document.getElementById('profile-display-container').classList.add('hidden');
                return;
            }

            if (name && input) {
                const currentDisplay = document.getElementById('profile-username').innerText;

                if (force || !currentDisplay || currentDisplay === 'Player' || currentDisplay !== name) {
                    input.value = name;
                    input.placeholder = "Enter Username...";
                    performProfileSearch(name);
                }
            }
        }
    };

    // Initial load attempts
    setTimeout(window.refreshProfileTool, 800);
    setTimeout(window.refreshProfileTool, 3000);

    // Avatar Upload Logic
    const avatarInput = document.getElementById('profile-avatar-input');
    const avatarTrigger = document.getElementById('profile-avatar-trigger');

    if (avatarInput) {
        avatarInput.addEventListener('change', async (e) => {
            if (e.target.files && e.target.files[0]) {
                await uploadAvatar(e.target.files[0]);
            }
        });
    }



    // Flag Selection Logic (Dropdown)
    const flagTrigger = document.getElementById('profile-flag');
    const flagDropdown = document.getElementById('flag-dropdown');
    const flagDropdownSearch = document.getElementById('flag-dropdown-search');

    if (flagTrigger && flagDropdown) {
        flagTrigger.addEventListener('click', (e) => {
            console.log("Flag clicked!");
            e.stopPropagation();

            const isActive = flagDropdown.classList.contains('active');

            // Close all other dropdowns
            document.querySelectorAll('.dropdown-menu').forEach(d => d.classList.remove('active'));

            if (!isActive) {
                console.log("Opening dropdown...");
                flagDropdown.classList.add('active');
                renderFlagDropdown();
                if (flagDropdownSearch) {
                    flagDropdownSearch.value = '';
                    if (window.innerWidth > 600) {
                        setTimeout(() => flagDropdownSearch.focus({ preventScroll: true }), 50);
                    }
                }
            } else {
                console.log("Closing dropdown...");
                flagDropdown.classList.remove('active');
            }
        });

        if (flagDropdownSearch) {
            flagDropdownSearch.addEventListener('input', (e) => {
                renderFlagDropdown(e.target.value);
            });
            // Stop propagation so clicking search doesn't close dropdown
            flagDropdownSearch.addEventListener('click', (e) => e.stopPropagation());
        }

        // Global click to close
        window.addEventListener('click', () => {
            flagDropdown.classList.remove('active');
        });
    }

    // Profile Tab Logic
    const tabToggles = document.querySelectorAll('.profile-tab-toggle');
    const tabPanes = document.querySelectorAll('.profile-tab-pane');

    tabToggles.forEach(toggle => {
        toggle.addEventListener('click', () => {
            const targetTab = toggle.dataset.tab;

            tabToggles.forEach(t => t.classList.remove('active'));
            tabPanes.forEach(p => p.classList.remove('active'));

            toggle.classList.add('active');
            const targetPane = document.getElementById(`profile-tab-${targetTab}`);
            if (targetPane) targetPane.classList.add('active');

            // Re-fetch friends if switching to friends tab
            if (targetTab === 'friends') {
                if (typeof fetchAndRenderFriends === 'function') {
                    fetchAndRenderFriends();
                }
            }
        });
    });

    const refreshBtn = document.getElementById('profile-refresh-btn');
    if (refreshBtn) {
        refreshBtn.onclick = async () => {
            if (refreshBtn.classList.contains('refreshing')) return;
            refreshBtn.classList.add('refreshing');

            const displayedUsername = document.getElementById('profile-username')?.innerText?.trim();
            const targetUser = (displayedUsername && displayedUsername !== 'Player')
                ? displayedUsername
                : null;

            try {
                if (!targetUser) {
                    await window.refreshProfileTool(true);
                } else {
                    console.log(`[Profile] Manual refresh for: ${targetUser}`);
                    await performProfileSearch(targetUser);
                }
            } catch (err) {
                console.error("[Profile] Error refreshing profile:", err);
            } finally {
                setTimeout(() => refreshBtn.classList.remove('refreshing'), 600);
            }
        };
    }
}

// Full Country Flag List (ISO 3166-1)
const ALL_FLAGS = window.ALL_FLAGS || [];

function renderFlagDropdown(filter = '') {
    const list = document.getElementById('flag-dropdown-list');
    if (!list) return;
    list.innerHTML = '';

    const flagsSource = window.ALL_FLAGS || ALL_FLAGS || [];
    const term = filter.toLowerCase().trim();

    const filtered = flagsSource.filter(f =>
        f.code !== 'ZZ' &&
        !f.name.toLowerCase().includes('none') &&
        (f.name.toLowerCase().includes(term) || f.code.toLowerCase().includes(term))
    );

    filtered.forEach(item => {
        const div = document.createElement('div');
        div.className = 'dropdown-item';

        div.innerHTML = `
            <span class="dropdown-item-flag">${window.getFlagHtml ? window.getFlagHtml(item.flag) : item.flag}</span>
            <span class="dropdown-item-text">${item.name}</span>
        `;

        div.onclick = (e) => {
            e.stopPropagation();
            updateFlag(item.flag);
        };

        list.appendChild(div);
    });
}

async function updateFlag(flag) {
    const displayedName = document.getElementById('profile-username').innerText;
    const globalUser = window.currentUser || (typeof currentUser !== 'undefined' ? currentUser : null);
    const currentName = (globalUser && typeof globalUser === 'object') ? globalUser.username : (globalUser || null);

    // Only allow saving if it matches current user (case-insensitive)
    if (!currentName || currentName.toLowerCase() !== displayedName.toLowerCase()) {
        alert("You can only change the flag on your own profile.");
        const dropdown = document.getElementById('flag-dropdown');
        if (dropdown) dropdown.classList.remove('active');
        return;
    }

    const flagEl = document.getElementById('profile-flag');
    const flagNameEl = document.getElementById('profile-flag-name');
    const dropdown = document.getElementById('flag-dropdown');

    // Optimistic UI
    flagEl.innerHTML = window.getFlagHtml ? window.getFlagHtml(flag) : flag;

    // Find country name
    const country = typeof ALL_FLAGS !== 'undefined' ? ALL_FLAGS.find(f => f.flag === flag) : null;
    if (country) {
        flagEl.title = country.name;
        if (flagNameEl) flagNameEl.innerText = country.name;
    } else {
        flagEl.title = "Unknown Location";
        if (flagNameEl) flagNameEl.innerText = "";
    }

    if (dropdown) dropdown.classList.remove('active');

    try {
        const response = await fetch('/api/profile/update_flag', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ flag: flag })
        });

        const data = await response.json();
        if (data.error) {
            alert("Failed to update flag: " + data.error);
        } else {
            window.currentUserFlag = flag;
            try { localStorage.setItem('morpheme_country_flag', flag); } catch (e) {}
            if (window.renderMorphemeStore) window.renderMorphemeStore();
        }
    } catch (err) {
        console.error("Flag update failed:", err);
        alert("Connection error updating flag.");
    }
}

function compressImage(file, maxDimension = 2048, quality = 0.95) {
    return new Promise((resolve) => {
        if (!file || !file.type || !file.type.startsWith('image/')) {
            return resolve(file);
        }
        // If it's a GIF or SVG, never re-encode to preserve animations and vectors
        if (file.type === 'image/gif' || file.type === 'image/svg+xml') {
            return resolve(file);
        }

        const isPng = file.type === 'image/png';
        const isWebp = file.type === 'image/webp';

        const processWithImage = (imgSrc, shouldRevoke) => {
            const img = new Image();
            img.onload = () => {
                if (shouldRevoke && typeof URL !== 'undefined' && URL.revokeObjectURL) {
                    try { URL.revokeObjectURL(imgSrc); } catch (e) {}
                }

                const origWidth = img.naturalWidth || img.width || 0;
                const origHeight = img.naturalHeight || img.height || 0;

                // If image is already within maxDimension and reasonable file size (under 8MB), keep original untouched!
                if (origWidth > 0 && origHeight > 0 && origWidth <= maxDimension && origHeight <= maxDimension && file.size <= 8 * 1024 * 1024) {
                    return resolve(file);
                }

                let width = origWidth;
                let height = origHeight;

                if (width > maxDimension || height > maxDimension) {
                    if (width > height) {
                        height = Math.round((height * maxDimension) / width);
                        width = maxDimension;
                    } else {
                        width = Math.round((width * maxDimension) / height);
                        height = maxDimension;
                    }
                }

                const canvas = document.createElement('canvas');
                canvas.width = width;
                canvas.height = height;
                const ctx = canvas.getContext('2d');
                if (ctx) {
                    ctx.imageSmoothingEnabled = true;
                    ctx.imageSmoothingQuality = 'high';
                    ctx.drawImage(img, 0, 0, width, height);
                }

                const outputType = isPng ? 'image/png' : (isWebp ? 'image/webp' : 'image/jpeg');
                const outputQuality = isPng ? undefined : quality;

                canvas.toBlob((blob) => {
                    if (blob) {
                        if (blob.size >= file.size && width === origWidth && height === origHeight) {
                            return resolve(file);
                        }
                        const ext = isPng ? '.png' : (isWebp ? '.webp' : '.jpg');
                        const baseName = (file.name && file.name.lastIndexOf('.') > 0)
                            ? file.name.substring(0, file.name.lastIndexOf('.'))
                            : (file.name || 'avatar');
                        const compressedFile = new File([blob], `${baseName}${ext}`, { type: outputType, lastModified: Date.now() });
                        resolve(compressedFile);
                    } else {
                        resolve(file);
                    }
                }, outputType, outputQuality);
            };
            img.onerror = () => {
                if (shouldRevoke && typeof URL !== 'undefined' && URL.revokeObjectURL) {
                    try { URL.revokeObjectURL(imgSrc); } catch (e) {}
                }
                resolve(file);
            };
            img.src = imgSrc;
        };

        if (typeof URL !== 'undefined' && URL.createObjectURL) {
            try {
                const blobUrl = URL.createObjectURL(file);
                processWithImage(blobUrl, true);
                return;
            } catch (e) {}
        }

        const reader = new FileReader();
        reader.onload = (event) => processWithImage(event.target.result, false);
        reader.onerror = () => resolve(file);
        try {
            reader.readAsDataURL(file);
        } catch (err) {
            resolve(file);
        }
    });
}
window.compressImage = compressImage;

async function uploadAvatar(file) {
    const avatarEl = document.querySelector('.profile-avatar');
    const originalContent = avatarEl ? avatarEl.innerHTML : '';

    // Optimistic UI
    if (avatarEl) {
        avatarEl.innerHTML = '<span style="font-size:12px">...</span>';
    }

    let processedFile = file;
    if (file && file.type !== 'image/gif') {
        try {
            processedFile = await compressImage(file, 2048, 0.95);
        } catch (e) {
            console.error("Avatar compression failed, uploading original:", e);
        }
    } else if (file && file.size > 2 * 1024 * 1024) {
        alert("GIF files must be under 2MB.");
        if (avatarEl) avatarEl.innerHTML = originalContent;
        return;
    }

    const formData = new FormData();
    formData.append('avatar', processedFile);

    try {
        const response = await fetch('/api/profile/upload_avatar', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            let errorMsg = "Upload failed";
            try {
                const errData = await response.json();
                if (errData && errData.error) errorMsg = errData.error;
            } catch (e) {
                if (response.status === 413) errorMsg = "Image file is too large to upload.";
                else if (response.status === 502) errorMsg = "Server is updating. Please try again in a moment.";
            }
            alert(errorMsg);
            if (avatarEl) avatarEl.innerHTML = originalContent;
            return;
        }

        const data = await response.json();

        if (data.error) {
            alert(data.error);
            if (avatarEl) avatarEl.innerHTML = originalContent;
            return;
        }

        if (data.avatar_url) {
            // Update UI with new image
            avatarEl.classList.add('has-image');
            avatarEl.style.backgroundImage = `url('${data.avatar_url}?t=${Date.now()}')`;
            avatarEl.style.backgroundSize = 'contain';
            avatarEl.style.backgroundRepeat = 'no-repeat';
            avatarEl.style.backgroundPosition = 'center';
            avatarEl.style.backgroundColor = 'rgba(0,0,0,0.05)';
            avatarEl.innerText = '';
            avatarEl.style.backgroundBlendMode = 'normal';
            avatarEl.style.boxShadow = 'none';
        }

    } catch (err) {
        console.error("Upload failed", err);
        alert("Upload failed. Please check your network and try again.");
        if (avatarEl) avatarEl.innerHTML = originalContent;
    }
}

let _currentProfileSearchSeq = 0;

async function performProfileSearch(username, activeTab = null, period = 'all') {
    const errorEl = document.getElementById('profile-search-error');
    if (errorEl) {
        errorEl.style.display = 'none';
        errorEl.innerText = '';
    }

    if (!username || !username.trim()) return;

    username = username.trim();
    const searchSeq = ++_currentProfileSearchSeq;
    const container = document.getElementById('profile-display-container');
    const input = document.getElementById('profile-search-input');
    if (input) input.value = username;

    // Guests do not have profiles
    if (username.startsWith('Guest_')) {
        if (container) container.classList.add('hidden');
        if (errorEl) {
            errorEl.innerText = "The username you entered does not exist.";
            errorEl.style.display = 'block';
        }
        return;
    }

    // Check if the current displayed user is different from the requested user
    const currentDisplayed = document.getElementById('profile-username')?.innerText || '';
    const isSameUser = currentDisplayed && currentDisplayed.toLowerCase() === username.toLowerCase();

    // Fast client-side profile cache for instant tab transitions and re-renders
    if (!window._profileMemoryCache) {
        window._profileMemoryCache = new Map();
    }
    const cacheKey = `${username.toLowerCase()}|${period}`;
    const cachedEntry = window._profileMemoryCache.get(cacheKey);
    const now = Date.now();

    if (cachedEntry && (now - cachedEntry.time < 30000)) {
        // Render instantly from cache (0ms latency)
        await renderProfile(cachedEntry.data);
        if (container) container.classList.remove('hidden');
    } else {
        // Immediately hide container if switching to a different user to prevent flashing previous user
        if (container && !isSameUser) {
            container.classList.add('hidden');
        }
    }

    try {
        const response = await fetch(`/api/profile/${encodeURIComponent(username)}?period=${period}&t=${Date.now()}`);
        const data = await response.json();

        // If another search was started while this fetch was in-flight, discard this result
        if (searchSeq !== _currentProfileSearchSeq) {
            return;
        }

        if (data.error) {
            // User not found, just don't show the profile
            if (container) container.classList.add('hidden');
            if (errorEl) {
                errorEl.innerText = "The username you entered does not exist.";
                errorEl.style.display = 'block';
            }
            return;
        }

        // Cache the fresh profile
        window._profileMemoryCache.set(cacheKey, { data, time: Date.now() });

        await renderProfile(data);
        if (container) container.classList.remove('hidden');

        // Activate specific tab if requested
        if (activeTab) {
            const tabToggle = document.querySelector(`.profile-tab-toggle[data-tab="${activeTab}"]`);
            if (tabToggle) {
                tabToggle.click();
                if (activeTab === 'history') {
                    setTimeout(() => {
                        const targetEl = document.querySelector('.profile-tabs-header') || document.getElementById('profile-tab-history');
                        if (targetEl) {
                            try {
                                targetEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
                            } catch (e) {
                                targetEl.scrollIntoView();
                            }
                            const profilePage = document.getElementById('page-profile');
                            if (profilePage && profilePage.scrollHeight > profilePage.clientHeight) {
                                const topPos = targetEl.offsetTop - 15;
                                profilePage.scrollTo({ top: Math.max(0, topPos), behavior: 'smooth' });
                            }
                            const mainContent = document.querySelector('.main-content');
                            if (mainContent && mainContent.scrollHeight > mainContent.clientHeight) {
                                const topPos = targetEl.offsetTop - 15;
                                mainContent.scrollTo({ top: Math.max(0, topPos), behavior: 'smooth' });
                            }
                        }
                    }, 120);
                }
            }
        }

    } catch (err) {
        console.error("Profile search error:", err);
    }
}
window.performProfileSearch = performProfileSearch;

// Placeholder hyphens (legacy saved value "-") are treated as empty so profile fields stay blank.
function cleanProfileText(v) {
    if (v === null || v === undefined) return '';
    const s = String(v).trim();
    return (s === '-' || s === '—' || s === '–') ? '' : s;
}
window.cleanProfileText = cleanProfileText;

async function renderProfile(user) {
    // Check Ownership for Editing
    const globalUser = window.currentUser || (typeof currentUser !== 'undefined' ? currentUser : null);
    const currentName = (globalUser && typeof globalUser === 'object') ? globalUser.username : (globalUser || null);
    const isOwner = currentName && currentName.toLowerCase() === user.username.toLowerCase();

    const usernameEl = document.getElementById('profile-username');
    if (usernameEl) usernameEl.innerText = user.username;

    // Full Name
    const fullNameEl = document.getElementById('profile-full-name');
    if (fullNameEl) fullNameEl.innerText = cleanProfileText(user.full_name);

    // PT SUM
    const ptSumEl = document.getElementById('profile-pt-sum');
    if (ptSumEl) {
        const val = (user.pt_sum || 0).toLocaleString();
        ptSumEl.innerText = val;
        applyDynamicStatSize(ptSumEl, val);
    }

    // Rating & Color (Global display removed, but we still need color for avatar theme)
    const avatar = document.querySelector('.profile-avatar.large');

    // Determine Color based on global rating
    const r = (user.rating !== undefined && user.rating !== null && user.rating > 0) ? Math.round(user.rating) : 1200;
    const color = window.getRatingColor ? window.getRatingColor(r) : '#b3b3b3';
    const profileRatingEl = document.getElementById('profile-rating-val');
    if (profileRatingEl) {
        profileRatingEl.textContent = r;
        profileRatingEl.style.color = color;
        profileRatingEl.title = `Overall Average Rating: ${r}`;
    }

    // Avatar Handling
    if (avatar) {
        if (user.avatar_url) {
            avatar.classList.add('has-image');
            avatar.style.backgroundColor = 'rgba(0,0,0,0.05)';
            avatar.style.backgroundImage = `url('${user.avatar_url}')`;
            avatar.style.backgroundSize = 'contain';
            avatar.style.backgroundRepeat = 'no-repeat';
            avatar.style.backgroundPosition = 'center';
            avatar.innerText = '';
            if (isOwner) {
                avatar.style.cursor = 'pointer';
                avatar.title = 'Click to upload photo';
                avatar.onclick = null;
            } else {
                avatar.style.cursor = 'pointer';
                avatar.title = `${user.username}'s profile image (Click to enlarge)`;
                avatar.onclick = (e) => {
                    if (e) {
                        e.preventDefault();
                        e.stopPropagation();
                    }
                    showImageLightbox(user.avatar_url, `${user.username}'s Profile Image`);
                };
            }
        } else {
            avatar.classList.remove('has-image');
            avatar.style.cursor = isOwner ? 'pointer' : 'default';
            avatar.title = isOwner ? 'Click to upload photo' : '';
            avatar.onclick = null;
            avatar.style.backgroundImage = 'none';
            avatar.style.background = `linear-gradient(135deg, ${color}, #444)`;
            avatar.innerText = user.username ? user.username.charAt(0).toUpperCase() : '?';
        }
        avatar.style.boxShadow = 'none';

        // Provide owner with an enlarge zoom button if an avatar is set
        const avatarContainer = avatar.closest('.profile-avatar-container');
        if (avatarContainer) {
            let ownerZoomBtn = avatarContainer.querySelector('.profile-owner-zoom-btn');
            if (isOwner && user.avatar_url) {
                if (!ownerZoomBtn) {
                    ownerZoomBtn = document.createElement('button');
                    ownerZoomBtn.type = 'button';
                    ownerZoomBtn.className = 'profile-owner-zoom-btn';
                    ownerZoomBtn.title = 'View enlarged photo';
                    ownerZoomBtn.innerHTML = '🔍';
                    ownerZoomBtn.style.cssText = 'position: absolute; bottom: 4px; right: 4px; z-index: 10; background: rgba(0,0,0,0.75); color: #fff; border: 1.5px solid rgba(255,255,255,0.6); border-radius: 50%; width: 28px; height: 28px; display: flex; align-items: center; justify-content: center; cursor: pointer; font-size: 13px; padding: 0; box-shadow: 0 2px 6px rgba(0,0,0,0.5);';
                    avatarContainer.appendChild(ownerZoomBtn);
                }
                ownerZoomBtn.onclick = (e) => {
                    if (e) {
                        e.preventDefault();
                        e.stopPropagation();
                    }
                    showImageLightbox(user.avatar_url, `${user.username}'s Profile Image`);
                };
                ownerZoomBtn.style.display = 'flex';
            } else if (ownerZoomBtn) {
                ownerZoomBtn.style.display = 'none';
            }
        }
    }

    // Flag Handling
    const flagEl = document.getElementById('profile-flag');
    const flagNameEl = document.getElementById('profile-flag-name');
    if (flagEl) {
        const flagEmoji = user.country_flag || '🏳️';
        flagEl.innerHTML = window.getFlagHtml ? window.getFlagHtml(flagEmoji) : flagEmoji;

        // Find country name
        const country = typeof ALL_FLAGS !== 'undefined' ? ALL_FLAGS.find(f => f.flag === flagEmoji) : null;
        if (country) {
            flagEl.title = country.name;
            if (flagNameEl) flagNameEl.innerText = country.name;
        } else {
            flagEl.title = "Unknown Location";
            if (flagNameEl) flagNameEl.innerText = "";
        }
    }

    // Stats: GAMES, WINS, WORDS, PT SUM
    const gamesEl = document.getElementById('profile-games');
    if (gamesEl) {
        const val = (user.games_played || 0).toLocaleString();
        gamesEl.innerText = val;
        applyDynamicStatSize(gamesEl, val);
    }

    const winsEl = document.getElementById('profile-wins');
    if (winsEl) {
        const val = (user.wins || 0).toLocaleString();
        winsEl.innerText = val;
        applyDynamicStatSize(winsEl, val);
    }

    const wordsEl = document.getElementById('profile-words');
    if (wordsEl) {
        const val = (user.total_words || 0).toLocaleString();
        wordsEl.innerText = val;
        applyDynamicStatSize(wordsEl, val);
    }

    const winRateEl = document.getElementById('profile-win-rate');
    if (winRateEl) {
        if (user.games_played > 0) {
            const wins = user.wins || 0;
            const rate = ((wins / user.games_played) * 100).toFixed(1);
            winRateEl.innerText = `${rate}%`;
        } else {
            winRateEl.innerText = '0%';
        }
    }

    const profileTop10El = document.getElementById('profile-top-10') || document.getElementById('profile-top-10-count') || document.getElementById('profile-top-10-rate');
    if (profileTop10El) {
        const count = user.top_10_count || 0;
        const val = count.toLocaleString();
        profileTop10El.innerText = val;
        profileTop10El.title = `Finished within the top 10 placements in ${count} games with 20+ players (Accumulative)`;
        applyDynamicStatSize(profileTop10El, val);
    }

    const wpmEl = document.getElementById('profile-avg-wpm');
    if (wpmEl) {
        const val = String(user.avg_wpm_300 || 0);
        wpmEl.innerText = val;
        wpmEl.title = "Average Words Per Minute in boards with 100+ potential words (requires finding 20+ words in a round)";
        applyDynamicStatSize(wpmEl, val);
    }

    // Profile Details
    const ageEl = document.getElementById('profile-age-val');
    const genderEl = document.getElementById('profile-gender-val');
    const quoteEl = document.getElementById('profile-quote-val');
    const descriptionEl = document.getElementById('profile-description-val');
    const locationEl = document.getElementById('profile-location-val');

    if (ageEl) ageEl.innerText = cleanProfileText(user.age);
    if (genderEl) genderEl.innerText = cleanProfileText(user.gender);
    // Location text comes from the selected flag (profile-flag-name); no separate value field.
    if (quoteEl) {
        quoteEl.innerText = user.quote || 'Enter a personal quote';
        if (!user.quote) quoteEl.classList.add('is-empty');
        else quoteEl.classList.remove('is-empty');
    }

    if (descriptionEl) {
        descriptionEl.innerText = user.description || 'Add a detailed description about yourself...';
        if (!user.description) descriptionEl.classList.add('is-empty');
        else descriptionEl.classList.remove('is-empty');
        setTimeout(() => {
            if (typeof initCustomScrollbarForElement === 'function') {
                initCustomScrollbarForElement('profile-description-val', 'profile-desc-scrollbar-track', 'profile-desc-scrollbar-thumb');
            }
        }, 50);
    }

    // Registration Date
    const joinedValEl = document.getElementById('profile-joined-val');
    if (joinedValEl && user.created_at) {
        const rawJoined = String(user.created_at).trim();
        const joinedDate = new Date((rawJoined.endsWith('Z') || rawJoined.includes('+')) ? rawJoined : rawJoined.replace(' ', 'T') + 'Z');
        const now = new Date();
        const years = now.getFullYear() - joinedDate.getFullYear();
        const months = (now.getMonth() + 1) - (joinedDate.getMonth() + 1) + (years * 12);

        let durationStr = '';
        if (months >= 12) {
            const y = Math.floor(months / 12);
            const m = months % 12;
            durationStr = `${y}y${m > 0 ? ` ${m}m` : ''}`;
        } else {
            durationStr = months > 0 ? `${months}m` : '< 1m';
        }

        const formattedJoined = typeof window.formatAppDate === 'function' ? window.formatAppDate(joinedDate) : joinedDate.toLocaleDateString();
        joinedValEl.innerText = `Registered: ${formattedJoined} (${durationStr})`;
    } else if (joinedValEl) {
        joinedValEl.innerText = 'Registered: -';
    }

    // Last Visited Date
    const lastVisitedValEl = document.getElementById('profile-last-visited-val');
    if (lastVisitedValEl) {
        const isOnline = user.status && user.status.is_online;
        const lvStr = formatLastVisited(user.last_visited, isOnline);
        lastVisitedValEl.innerText = `Last Visited: ${lvStr}`;
    }

    // Forum Posts Count Rendering
    const forumPostsContainer = document.getElementById('profile-forum-posts-container');
    const forumPostsValEl = document.getElementById('profile-forum-posts-val');
    const fpCount = (user.forum_posts_count !== undefined && user.forum_posts_count !== null) ? user.forum_posts_count : 0;
    if (forumPostsValEl) {
        forumPostsValEl.innerText = `Forum Posts: ${Number(fpCount).toLocaleString()}`;
    }
    if (forumPostsContainer) {
        forumPostsContainer.title = `View all forum posts by ${user.username} (${Number(fpCount).toLocaleString()})`;
        forumPostsContainer.onclick = (e) => {
            e.preventDefault();
            if (typeof window.navigateToForumUserPosts === 'function') {
                window.navigateToForumUserPosts(user.username, {
                    originPage: 'page-profile',
                    isMiniProfile: false,
                    username: user.username
                });
            }
        };
        forumPostsContainer.onkeydown = (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                forumPostsContainer.click();
            }
        };
    }

    // Proof of Legitimacy Rendering
    const proofLink = document.getElementById('profile-proof-link');
    const proofPlaceholder = document.getElementById('profile-proof-placeholder');
    const proofInput = document.getElementById('profile-proof-input');

    if (user.proof_url) {
        if (proofLink) {
            proofLink.href = user.proof_url;
            proofLink.classList.remove('hidden');
        }
        if (proofPlaceholder) proofPlaceholder.classList.add('hidden');
    } else {
        if (proofLink) proofLink.classList.add('hidden');
        if (proofPlaceholder) proofPlaceholder.classList.remove('hidden');
    }

    // Input Method Breakdown Rendering
    const profileInputEl = document.getElementById('profile-input-method-val');
    const profileInputContainer = document.getElementById('profile-meta-input-method');
    if (profileInputEl) {
        const imData = user.input_methods || {};
        const summary = imData.summary_text || user.input_method_summary || 'No data yet';
        profileInputEl.innerText = summary;
        
        if (imData.total_words > 0) {
            const details = [];
            if (imData.mouse_count > 0 || imData.mouse_pct > 0) details.push(`Mousing: ${imData.mouse_pct}% (${(imData.mouse_count || 0).toLocaleString()} words)`);
            if (imData.touch_count > 0 || imData.touch_pct > 0) details.push(`Swiping: ${imData.touch_pct}% (${(imData.touch_count || 0).toLocaleString()} words)`);
            if (imData.keyboard_count > 0 || imData.keyboard_pct > 0) details.push(`Typing: ${imData.keyboard_pct}% (${(imData.keyboard_count || 0).toLocaleString()} words)`);
            const titleStr = `Input Methods (${(imData.total_words || 0).toLocaleString()} words total):\n` + details.join('\n');
            if (profileInputContainer) profileInputContainer.title = titleStr;
            profileInputEl.title = titleStr;
        } else {
            const titleStr = 'Input Method: No input data recorded yet';
            if (profileInputContainer) profileInputContainer.title = titleStr;
            profileInputEl.title = titleStr;
        }
    }

    // Online Status & Follow Button
    const statusDot = document.getElementById('profile-status-indicator');
    const followBtn = document.getElementById('profile-follow-btn');
    const roomInput = document.getElementById('profile-current-room');

    // Check Ownership for Editing (already checked at the top of renderProfile)

    // Dynamically toggle disabled state, display, & cursor on avatar trigger based on ownership
    const avatarInput = document.getElementById('profile-avatar-input');
    const avatarTrigger = document.getElementById('profile-avatar-trigger');
    if (avatarInput) {
        if (isOwner) {
            avatarInput.disabled = false;
            avatarInput.style.pointerEvents = 'auto';
            avatarInput.style.cursor = 'pointer';
            if (avatarTrigger) {
                avatarTrigger.style.setProperty('cursor', 'pointer', 'important');
                avatarTrigger.title = "Click to upload photo";
            }
        } else {
            avatarInput.disabled = true;
            avatarInput.style.pointerEvents = 'none';
            avatarInput.style.cursor = 'default';
            if (avatarTrigger) {
                avatarTrigger.style.setProperty('cursor', 'default', 'important');
                avatarTrigger.title = "";
            }
        }
    }

    // Proof Editing
    if (isOwner && proofInput) {
        proofInput.classList.remove('hidden');
        proofInput.value = user.proof_url || '';
        // Add save listener
        const newProofInput = proofInput.cloneNode(true);
        proofInput.parentNode.replaceChild(newProofInput, proofInput);
        newProofInput.addEventListener('blur', () => saveProfileField('proof_url', newProofInput.value.trim()));
        newProofInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                newProofInput.blur();
            }
        });
    } else if (proofInput) {
        proofInput.classList.add('hidden');
    }

    if (statusDot) {
        if (user.status && user.status.is_online) {
            statusDot.className = 'status-indicator online';
            statusDot.title = 'Online';
        } else {
            statusDot.className = 'status-indicator offline';
            statusDot.title = 'Offline';
        }
    }

    if (followBtn && roomInput) {
        const currentRoom = (user.status && user.status.current_room) ? user.status.current_room : '';
        roomInput.value = currentRoom;

        // Only show follow button if online, in a room, and not viewing self
        if (currentRoom && !isOwner) {
            const isSpectating = Boolean(user.status && user.status.session && user.status.session.is_spectator);
            followBtn.textContent = isSpectating ? 'Follow (Spectating)' : 'Follow';
            followBtn.classList.remove('hidden');
        } else {
            followBtn.textContent = 'Follow';
            followBtn.classList.add('hidden');
        }
    }

    const messageBtn = document.getElementById('profile-message-btn');
    const friendBtn = document.getElementById('profile-friend-btn');

    if (messageBtn) {
        const allowPm = user.allow_pm !== false;
        if (currentName && !isOwner && allowPm) {
            messageBtn.classList.remove('hidden');
            const newMsgBtn = messageBtn.cloneNode(true);
            messageBtn.parentNode.replaceChild(newMsgBtn, messageBtn);
            newMsgBtn.addEventListener('click', () => {
                openPrivateChat(user.username, false);
            });
        } else {
            messageBtn.classList.add('hidden');
        }
    }

    if (friendBtn) {
        if (currentName && !isOwner) {
            friendBtn.classList.remove('hidden');

            // WE MUST CLONE FIRST to clear old listeners, THEN update status on the NEW element
            const newFriendBtn = friendBtn.cloneNode(true);
            friendBtn.parentNode.replaceChild(newFriendBtn, friendBtn);

            await updateFriendButtonStatus(user.username, newFriendBtn);

            newFriendBtn.addEventListener('click', () => {
                handleFriendAction(user.username, newFriendBtn);
            });
        } else {
            friendBtn.classList.add('hidden');
        }
    }

    // --- Friends Tab (Only for Owner) ---
    const friendsTabToggle = document.getElementById('profile-tab-toggle-friends');
    if (friendsTabToggle) {
        if (isOwner) {
            friendsTabToggle.classList.remove('hidden');
            fetchAndRenderFriends();
        } else {
            friendsTabToggle.classList.add('hidden');
            // If friends tab was active, switch back to rankings
            if (friendsTabToggle.classList.contains('active')) {
                document.querySelector('[data-tab="rankings"]').click();
            }
        }
    }

    // Helper for rendering a dense data row for a round
    window.renderRoundGridItem = (round) => {
        const gameTypeLabel = round.game_type === 'split' ? 'Split' :
            round.game_type === 'fcfs' ? 'FCFS' :
            round.game_type === '3d' ? 'Cube' : 'Acc';
        const typeClass = `history-type-${round.game_type}`;

        // Board dimension + time display (replaces mini board icon)
        const dims = round.dimensions || '?';
        const dur = round.round_duration || 0;
        const mins = Math.floor(dur / 60);
        const secs = dur % 60;
        const timeStr = mins > 0
            ? `${mins}:${String(secs).padStart(2, '0')}`
            : `0:${String(secs).padStart(2, '0')}`;

        // Date Formatting
        let dateStr = '-';
        if (round.timestamp) {
            dateStr = typeof window.formatAppDate === 'function' ? window.formatAppDate(round.timestamp, true) : String(round.timestamp);
        }

        return `
        <div class="history-grid-item" onclick="watchRoundHistory('${round.room_id}', ${round.round_number}, true, ${round.game_id || 'null'})" style="display: grid; grid-template-columns: repeat(7, 1fr); gap:8px; padding: 10px 15px; background: rgba(var(--text-primary-rgb), 0.08); border: 1px solid rgba(var(--text-primary-rgb), 0.14); border-radius: 10px; margin-bottom: 8px; align-items: center; transition: all 0.2s; cursor: pointer; position: relative; overflow: hidden; min-width: 620px;">
            <div class="history-mode-tag ${typeClass}" style="font-size: 0.65rem; padding: 3px 6px; border-radius: 6px; text-align: center; width: fit-content; font-weight: 800; text-transform: uppercase;">${gameTypeLabel}</div>

            <!-- Board: dimension + time -->
            <div style="display: flex; flex-direction: column; gap: 2px; align-items: flex-start; justify-content: center; text-align: left;">
                <span style="font-size: 0.78rem; font-weight: 800; color: var(--text-primary);">${dims}</span>
                <span style="font-size: 0.62rem; color: var(--text-60, rgba(var(--text-primary-rgb), 0.6)); font-weight: 600;">${timeStr}</span>
            </div>

            <div style="font-weight: 900; color: var(--text-primary); font-size: 0.95rem;">${round.total_score} <small style="font-size: 0.6rem; opacity: 0.6;">PTS</small></div>

            <div style="font-weight: 900; color: ${round.performance_value >= 140 ? '#3b82f6' : 'var(--text-40, rgba(var(--text-primary-rgb), 0.4))'}; font-size: 0.85rem;">${round.performance_value ? (round.performance_value / 100).toFixed(2) + 'x' : '-'}</div>
            <div style="display: flex; flex-direction: column; gap: 1px;">
                <span style="color: var(--text-primary); font-size: 0.7rem; font-weight: 700;">${round.num_words} words</span>
                <span style="color: var(--text-50, rgba(var(--text-primary-rgb), 0.5)); font-size: 0.6rem;">Avg: ${round.avg_len}</span>
            </div>
            <div style="color: #d97706; font-size: 0.7rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.5px;" title="${round.top_word}">${round.top_word}</div>

            <!-- Date Column -->
            <div style="font-size: 0.7rem; color: var(--text-70, rgba(var(--text-primary-rgb), 0.7)); font-weight: 600; text-align: right;">${dateStr}</div>
        </div>
        `;
    };
    window.roundGridHeader = `
        <div class="history-grid-header" style="display: grid; grid-template-columns: repeat(7, 1fr); gap:8px; padding: 12px 15px; background: rgba(var(--text-primary-rgb), 0.10); border: 1px solid rgba(var(--text-primary-rgb), 0.16); border-radius: 8px; margin-bottom: 12px; font-size: 0.7rem; color: var(--text-60, rgba(var(--text-primary-rgb), 0.6)); font-weight: 800; text-transform: uppercase; letter-spacing: 1px; min-width: 620px;">
            <div>Mode</div>
            <div style="text-align: left;">Board</div>
            <div>Score</div>
            <div>PE</div>
            <div>Stats</div>
            <div>Top Word</div>
            <div style="text-align: right;">Date</div>
        </div>
    `;

    window.renderBestWordGridItem = (w) => {
        const gameTypeLabel = w.game_type === 'split' ? 'Split' :
            w.game_type === 'fcfs' ? 'FCFS' :
            w.game_type === '3d' ? 'Cube' : 'Acc';
        const typeClass = `history-type-${w.game_type || 'accumulative'}`;
        const dims = w.dimensions || '?';
        let dateStr = '-';
        if (w.timestamp) {
            dateStr = typeof window.formatAppDate === 'function' ? window.formatAppDate(w.timestamp, true) : String(w.timestamp);
        }
        const safeWord = String(w.word || '').replace(/'/g, "\\'");
        return `
        <div class="history-grid-item" onclick="watchRoundHistory('${w.room_id}', ${w.round_number}, true, ${w.game_id || 'null'})" style="display: grid; grid-template-columns: 2fr 1fr 1fr 1fr 1fr 1.5fr; gap:8px; padding: 10px 15px; background: rgba(var(--text-primary-rgb), 0.08); border: 1px solid rgba(var(--text-primary-rgb), 0.14); border-radius: 10px; margin-bottom: 8px; align-items: center; transition: all 0.2s; cursor: pointer; position: relative; overflow: hidden; min-width: 620px;">
            <div style="font-weight: 800; font-size: 0.95rem; color: var(--text-primary); text-transform: uppercase; letter-spacing: 0.5px;">
                <span class="clickable-word-link" onclick="event.stopPropagation(); if(window.lookupWord){window.lookupWord('${safeWord}', event);}else if(window.showWordDefinitionPopup){window.showWordDefinitionPopup('${safeWord}', event);}" title="Click to view definition for ${w.word}">${w.word}</span>
            </div>
            <div style="font-weight: 800; color: #d97706; font-size: 0.9rem;">${w.points} <small style="font-size: 0.6rem; opacity: 0.7;">PTS</small></div>
            <div style="color: var(--text-60, rgba(var(--text-primary-rgb), 0.6)); font-size: 0.8rem; font-weight: 700;">${w.length || w.word.length} <small style="font-size: 0.6rem; opacity: 0.7;">LETTERS</small></div>
            <div class="history-mode-tag ${typeClass}" style="font-size: 0.65rem; padding: 3px 6px; border-radius: 6px; text-align: center; width: fit-content; font-weight: 800; text-transform: uppercase;">${gameTypeLabel}</div>
            <div style="font-size: 0.8rem; font-weight: 700; color: var(--text-primary);">${dims}</div>
            <div style="font-size: 0.7rem; color: var(--text-70, rgba(var(--text-primary-rgb), 0.7)); font-weight: 600; text-align: right;">${dateStr}</div>
        </div>
        `;
    };

    window.bestWordsGridHeader = `
        <div class="history-grid-header" style="display: grid; grid-template-columns: 2fr 1fr 1fr 1fr 1fr 1.5fr; gap:8px; padding: 12px 15px; background: rgba(var(--text-primary-rgb), 0.10); border: 1px solid rgba(var(--text-primary-rgb), 0.16); border-radius: 8px; margin-bottom: 12px; font-size: 0.7rem; color: var(--text-60, rgba(var(--text-primary-rgb), 0.6)); font-weight: 800; text-transform: uppercase; letter-spacing: 1px; min-width: 620px;">
            <div>Word</div>
            <div>Points</div>
            <div>Length</div>
            <div>Mode</div>
            <div>Board</div>
            <div style="text-align: right;">Date</div>
        </div>
    `;

    // --- Render Round History & Exceptional Rounds & Best Words ---
    const historyList = document.getElementById('profile-history-list');
    const exceptionalList = document.getElementById('profile-exceptional-list');
    const bestWordsList = document.getElementById('profile-bestwords-list');

    if (historyList) {
        if (!user.recent_rounds || user.recent_rounds.length === 0) {
            historyList.innerHTML = '<p class="placeholder">No recently tracked rounds.</p>';
        } else {
            const displayRounds = user.recent_rounds.slice(0, 50);
            historyList.innerHTML = window.roundGridHeader + displayRounds.map(r => window.renderRoundGridItem(r)).join('');
        }
    }

    if (exceptionalList) {
        if (!user.exceptional_rounds || user.exceptional_rounds.length === 0) {
            exceptionalList.innerHTML = '<p class="placeholder">No exceptional achievements recorded yet.</p>';
        } else {
            // Limits to 50 rows as requested
            const displayRounds = user.exceptional_rounds.slice(0, 50);
            const greatestPE = user.max_pe || 0;
            const peFormatted = greatestPE ? (greatestPE / 100).toFixed(2) + 'x' : '0.00x';
            const peHeader = `
                <div class="pe-summary-header" style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px; background: rgba(var(--text-primary-rgb), 0.09); border: 1px solid rgba(var(--text-primary-rgb), 0.15); padding: 12px 20px; border-radius: 8px;">
                    <span style="font-size: 0.85rem; font-weight: 700; color: var(--text-70, rgba(var(--text-primary-rgb), 0.7)); text-transform: uppercase; letter-spacing: 0.5px;">Exceptional Performances</span>
                    <span style="font-size: 0.9rem; font-weight: 800; color: #3b82f6;">Greatest PE: <span style="color: var(--text-primary);">${peFormatted}</span></span>
                </div>
            `;
            exceptionalList.innerHTML = peHeader + window.roundGridHeader + displayRounds.map(r => window.renderRoundGridItem(r)).join('');
        }
    }

    if (bestWordsList) {
        if (!user.best_words || user.best_words.length === 0) {
            bestWordsList.innerHTML = '<p class="placeholder">No exceptional word finds recorded yet.</p>';
        } else {
            const displayWords = user.best_words.slice(0, 200);
            const bwHeader = `
                <div class="bw-summary-header" style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px; background: rgba(var(--text-primary-rgb), 0.09); border: 1px solid rgba(var(--text-primary-rgb), 0.15); padding: 12px 20px; border-radius: 8px;">
                    <span style="font-size: 0.85rem; font-weight: 700; color: var(--text-70, rgba(var(--text-primary-rgb), 0.7)); text-transform: uppercase; letter-spacing: 0.5px;">Best Words (Relative Good Finds)</span>
                    <span style="font-size: 0.85rem; font-weight: 700; color: #ffd700;">Latest ${displayWords.length} Finds</span>
                </div>
            `;
            bestWordsList.innerHTML = bwHeader + window.bestWordsGridHeader + displayWords.map(w => window.renderBestWordGridItem(w)).join('');
        }
    }

    // Cache all rounds for review (recent, exceptional, and best words)
    window.lastRenderedRounds = [
        ...(user.recent_rounds || []),
        ...(user.exceptional_rounds || []),
        ...(user.best_words_rounds || [])
    ];

    // Render Ratings Grid (32 setups)
    renderRatingsGrid(user.config_ratings || {}, user);

    setupProfileEditing(isOwner);
}

// Helper: Find a valid Boggle path for a word on the current board
function findWordPath(board, word) {
    if (!board || !word) return null;
    const rows = board.length;
    const cols = (board[0] && Array.isArray(board[0])) ? board[0].length : 0;
    const is3D = rows === 6 && Array.isArray(board[0]) && Array.isArray(board[0][0]);

    if (is3D) {
        return findWordPathOnCube(word, board);
    }

    const targetWord = word.toUpperCase();
    function dfs(r, c, index, visited) {
        if (index >= targetWord.length) return [];
        const cellVal = board[r][c].toUpperCase();
        let matchLen = 0;
        const letters = cellVal.includes('/') ? cellVal.split('/') : [cellVal];
        let matchOptions = [];
        for (const opt of letters) {
            if (opt === 'Q' || opt === 'QU') {
                if (targetWord.substring(index, index + 2) === 'QU') {
                    matchOptions.push(2);
                    matchOptions.push(1);
                    break;
                } else if (targetWord[index] === 'Q') {
                    matchOptions.push(1);
                    break;
                }
            } else if (opt.length > 1) {
                if (targetWord.substring(index).startsWith(opt)) {
                    matchOptions.push(opt.length);
                    break;
                }
            } else if (targetWord[index] === opt) {
                matchOptions.push(1);
                break;
            }
        }
        if (matchOptions.length === 0) return null;

        visited.add(`${r},${c}`);
        for (const matchLen of matchOptions) {
            if (index + matchLen === targetWord.length) {
                visited.delete(`${r},${c}`);
                return [{ row: r, col: c }];
            }
            for (let dr = -1; dr <= 1; dr++) {
                for (let dc = -1; dc <= 1; dc++) {
                    if (dr === 0 && dc === 0) continue;
                    const nr = r + dr;
                    const nc = c + dc;
                    if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && !visited.has(`${nr},${nc}`)) {
                        const result = dfs(nr, nc, index + matchLen, visited);
                        if (result) {
                            visited.delete(`${r},${c}`);
                            return [{ row: r, col: c }, ...result];
                        }
                    }
                }
            }
        }
        visited.delete(`${r},${c}`);
        return null;
    }
    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            const path = dfs(r, c, 0, new Set());
            if (path) return path;
        }
    }
    return null;
}

function findWordPathOnCube(word, board) {
    if (!word || !board || board.length !== 6) return null;
    const upperWord = word.toUpperCase();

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

    function dfs(f, r, c, index, currentPath, visited) {
        if (index >= upperWord.length) return currentPath;
        if (visited.has(`${f},${r},${c}`)) return null;
        const cellValue = board[f][r][c].toUpperCase();
        const letters = cellValue.includes('/') ? cellValue.split('/') : [cellValue];
        let matchOptions = [];
        for (const opt of letters) {
            if (opt === 'Q' || opt === 'QU') {
                if (upperWord.substring(index, index + 2) === 'QU') {
                    matchOptions.push(2);
                    matchOptions.push(1);
                    break;
                } else if (upperWord[index] === 'Q') {
                    matchOptions.push(1);
                    break;
                }
            } else if (opt.length > 1) {
                if (upperWord.substring(index).startsWith(opt)) {
                    matchOptions.push(opt.length);
                    break;
                }
            } else if (upperWord[index] === opt) {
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
                const result = dfs(n.f, n.r, n.c, nextIndex, newPath, newVisited);
                if (result) return result;
            }
        }
        return null;
    }
    for (let f = 0; f < 6; f++) {
        for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
                const path = dfs(f, r, c, 0, [], new Set());
                if (path) return path;
            }
        }
    }
    return null;
}

// Global function to review a round (Legitimacy Walkthrough)
window.watchRoundHistory = async function (roomId, roundNum, isSnapshot = false, gameId = null, timestamp = null, word = null, username = null) {
    console.log(`Reviewing Round ${roundNum} from Room ${roomId} (GameID: ${gameId}, Timestamp: ${timestamp}, Word: ${word}, User: ${username})`);

    // 1. Find Round Data
    let rounds = window.lastRenderedRounds || [];
    let round = null;

    // Helper to check if a round candidate actually contains the word
    const roundContainsWord = (r, w) => {
        if (!r || !w) return true;
        const target = String(w).trim().toUpperCase();
        return (r.words || []).some(item => {
            const str = (typeof item === 'string' ? item : (item.word || '')).toUpperCase();
            return str === target;
        });
    };

    // PRIORITY: Tournament explicitly set replay
    if (roomId && String(roomId).startsWith('tournament_') && window.lastTournamentReplay && window.lastTournamentReplay.room_id === roomId && window.lastTournamentReplay.round_number == roundNum) {
        round = window.lastTournamentReplay;
    }

    // A) If an exact gameId is provided, use it to find the precise profile round.
    if (!round && gameId) {
        round = rounds.find(r => r.game_id == gameId);
        if (round && word && !roundContainsWord(round, word)) {
            round = null;
        }
    }

    // B) Prefer Lobby History when no gameId — it is definitively from the CURRENT session.
    //    Profile rounds are matched only by room_id+round_number and can span multiple sessions
    //    of the same room, returning stale data from a previous game.
    if (!round && !gameId && window.lastGameState && window.lastGameState.winners_history && window.lastGameState.room_id === roomId) {
        let foundInLobby = null;
        if (timestamp) {
            foundInLobby = window.lastGameState.winners_history.find(h => h.round == roundNum && Math.abs((h.timestamp || 0) - timestamp) < 5000);
        }
        if (!foundInLobby) {
            foundInLobby = window.lastGameState.winners_history.find(h => h.round == roundNum);
        }
        if (foundInLobby && foundInLobby.board) {
            console.log(`[Review] Using Round ${roundNum} from Lobby winners_history (current session)`);

            // Use the current player's words only if reviewing the currently concluding round,
            // otherwise use the snapshot's recorded words from that round to prevent using current round's words for older rounds!
            let wordsForReplay = foundInLobby.words || [];
            if (window.lastGameState && window.lastGameState.state === 'intermission' && window.lastGameState.current_round === roundNum) {
                if (window.lastGameState.players && window.lastGameState.your_username) {
                    const myUsername = window.lastGameState.your_username;
                    const myPlayer = window.lastGameState.players.find(p => p.username === myUsername);
                    if (myPlayer && myPlayer.submitted_words && myPlayer.submitted_words.length > 0) {
                        const visible = myPlayer.submitted_words.filter(w => w.word && !w.obfuscated && w.word.indexOf('?') === -1);
                        if (visible.length > 0) {
                            wordsForReplay = visible;
                            console.log(`[Review] Using ${wordsForReplay.length} of YOUR own words for current round replay`);
                        }
                    }
                }
            }

            round = {
                ...foundInLobby,
                room_id: roomId,
                round_number: foundInLobby.round,
                total_score: foundInLobby.score,
                game_type: foundInLobby.game_type || 'accumulative',
                words: wordsForReplay
            };
            if (round && word && !roundContainsWord(round, word)) {
                round = null;
            }
        }
    }

    // C) Fallback to Profile/Recent Rounds (cross-session, matched by room_id+round_number).
    //    Only used when lobby data isn't available and NO specific gameId was requested.
    if (!round && !gameId) {
        round = rounds.find(r => r.room_id == roomId && r.round_number == roundNum && (!word || roundContainsWord(r, word)));
    }

    if (!round) {
        // Fetch round details on-demand from server
        try {
            const params = new URLSearchParams();
            if (gameId) params.append('game_id', gameId);
            if (roomId) params.append('room_id', roomId);
            if (roundNum) params.append('round_number', roundNum);
            if (timestamp) params.append('timestamp', timestamp);
            if (word) params.append('word', word);
            if (username) params.append('username', username);
            const resp = await fetch(`/api/round-replay?${params.toString()}`);
            if (resp.ok) {
                const data = await resp.json();
                if (data && data.round) {
                    round = data.round;
                    if (!window.lastRenderedRounds) window.lastRenderedRounds = [];
                    window.lastRenderedRounds.push(round);
                }
            }
        } catch (e) {
            console.warn("[watchRoundHistory] API fetch failed:", e);
        }
    }

    if (!round) {
        alert("Round details not available for this find. This round occurred before replay data was recorded.");
        return;
    }

    // Normalize board if it's a dictionary
    if (round.board && typeof round.board === 'object' && !Array.isArray(round.board)) {
        round.board = round.board.board;
    }

    window.currentActiveReplayRound = round;

    // Helper to format game type name
    function getReplayGameTypeName(r) {
        if (!r) return 'Accumulative';
        const gt = String(r.game_type || r.mode || '').toLowerCase().trim();
        const dims = String(r.dimensions || r.board_dimensions || '').toUpperCase();
        const isCube = (gt === 'cube' || gt === '3d' || gt === 'solo_3d' || gt === '3d_cube' || gt === '3d cube' ||
                        dims.includes('CUBE') || dims.includes('3X3X3') || dims.includes('3D') ||
                        (Array.isArray(r.board) && r.board.length === 6 && Array.isArray(r.board[0]) && Array.isArray(r.board[0][0])));
        if (isCube) return 'Cube';
        if (gt === 'fcfs' || gt === 'solo_fcfs' || gt.includes('first_come') || gt.includes('first come')) return 'First Come First Serve';
        if (gt === 'split' || gt === 'solo_split' || gt.includes('split')) return 'Split Points';
        if (gt === 'tournament') return 'Tournament';
        if (gt === 'accumulative' || gt === 'acc' || gt === 'solo_accumulative') return 'Accumulative';
        if (gt) return gt.charAt(0).toUpperCase() + gt.slice(1);
        return 'Accumulative';
    }

    const gameTypeName = getReplayGameTypeName(round);

    // Update Game Type Display
    const gameTypeEl = document.getElementById('history-review-game-type');
    const intGameTypeEl = document.getElementById('integrated-history-review-game-type');
    if (gameTypeEl) gameTypeEl.innerText = gameTypeName;
    if (intGameTypeEl) intGameTypeEl.innerText = gameTypeName;

    // Update Date Display
    const dateEl = document.getElementById('history-review-date');
    const intDateEl = document.getElementById('integrated-history-review-date');
    let dateStr = '';
    if (round.timestamp) {
        dateStr = typeof window.formatAppDate === 'function' ? window.formatAppDate(round.timestamp, true) : String(round.timestamp);
    }
    if (dateEl) dateEl.innerText = dateStr;
    if (intDateEl) intDateEl.innerText = dateStr;

    // Try to find the Overlay first (preferred for a "window that appears")
    const overlay = document.getElementById('history-review-overlay');
    const integratedPanel = document.getElementById('integrated-replay-panel');

    // Choose IDs based on which UI is available
    const useOverlay = !!overlay;
    const prefix = useOverlay ? 'review' : 'integrated';
    const replayModal = overlay ? overlay.querySelector('.history-review-modal') : null;

    const closeReplay = () => {
        if (overlay) {
            overlay.classList.add('hidden');
            overlay.classList.remove('forced-show');
            document.body.classList.remove('replay-overlay-open');
            document.documentElement.classList.remove('replay-overlay-open');
        }
        if (replayModal) replayModal.classList.remove('replay-active');
        const wl = document.getElementById(`${prefix}-walkthrough-list`);
        if (wl) wl.classList.remove('collapsed-3');
        if (integratedPanel) {
            integratedPanel.classList.add('hidden');
        }
        if (window.replayInterval) {
            clearInterval(window.replayInterval);
            window.replayInterval = null;
        }
        const overlayTrack = document.querySelector('.m-scroller-track.m-scroller-track-overlay');
        if (overlayTrack) overlayTrack.style.display = 'none';
        if (typeof window.updateReplayScroller === 'function') {
            window.updateReplayScroller();
        }
        if (typeof window.hideWordDefinitionPopup === 'function') {
            window.hideWordDefinitionPopup();
        }
    };

    if (useOverlay) {
        overlay.classList.add('forced-show');
        overlay.classList.remove('hidden');
        document.body.classList.add('replay-overlay-open');
        document.documentElement.classList.add('replay-overlay-open');
        if (!overlay._touchBound) {
            overlay._touchBound = true;
            overlay.addEventListener('touchmove', (e) => {
                if (!e.target.closest('#review-walkthrough-list, .m-scroller-track')) {
                    if (e.cancelable) e.preventDefault();
                }
            }, { passive: false });
        }
        if (typeof window.updateReplayScroller === 'function') {
            setTimeout(window.updateReplayScroller, 50);
            setTimeout(window.updateReplayScroller, 250);
            setTimeout(window.updateReplayScroller, 600);
        }
        // Setup Close Handler
        const closeBtn = document.getElementById('close-history-review');
        if (closeBtn) {
            closeBtn.onclick = (e) => {
                e.stopPropagation();
                closeReplay();
            };
        }
        overlay.onclick = (e) => {
            if (e.target === overlay) {
                closeReplay();
            }
        };

        // ESC key support to close replay overlay
        const onEscReplay = (e) => {
            if (e.key === 'Escape') {
                closeReplay();
                window.removeEventListener('keydown', onEscReplay);
            }
        };
        window.addEventListener('keydown', onEscReplay);
    }

    // Setup close button handler for integrated replay panel
    const closeIntegratedBtn = document.getElementById('close-integrated-replay');
    if (closeIntegratedBtn) {
        closeIntegratedBtn.onclick = (e) => {
            e.stopPropagation();
            closeReplay();
        };
    }

    if (!useOverlay && integratedPanel) {
        integratedPanel.classList.remove('hidden');
        integratedPanel.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }

    // --- Cleanup any existing playback ---
    if (window.replayInterval) {
        clearInterval(window.replayInterval);
        window.replayInterval = null;
    }


    // 2. Reset Replay UI
    const startBtn = document.getElementById(useOverlay ? 'start-replay-btn' : 'integrated-start-btn');
    const skipBtn = document.getElementById(useOverlay ? 'skip-replay-btn' : 'integrated-skip-btn');
    const progressUI = document.getElementById(useOverlay ? 'replay-progress-container' : 'integrated-progress-ui');
    const walkthroughList = document.getElementById(`${prefix}-walkthrough-list`);
    const currentTimeEl = document.getElementById(useOverlay ? 'replay-current-time' : 'integrated-current-time');
    const progressBar = document.getElementById(useOverlay ? 'replay-progress-bar' : 'integrated-progress-bar');

    const updateStartBtnLabel = (label, icon = '▶') => {
        if (!startBtn) return;
        const labelEl = startBtn.querySelector('.replay-btn-label');
        const iconEl = startBtn.querySelector('.btn-icon');
        if (labelEl) {
            labelEl.textContent = label;
            if (iconEl && icon) iconEl.textContent = icon;
        } else {
            startBtn.innerHTML = `
                <span class="replay-btn-title">
                    <span class="btn-icon">${icon}</span> <span class="replay-btn-label">${label}</span>
                </span>
                <span class="replay-btn-subtext">Words recorded with millisecond precision</span>
            `;
        }
    };

    if (startBtn) {
        startBtn.classList.remove('hidden');
        startBtn.disabled = false;
        startBtn.classList.remove('disabled');
        startBtn.removeAttribute('aria-disabled');
        updateStartBtnLabel("Watch Replay", "▶");
    }
    if (skipBtn) skipBtn.classList.add('hidden');
    if (progressUI) progressUI.classList.add('hidden');
    if (progressBar) {
        progressBar.style.transition = 'none';
        progressBar.style.width = '0%';
        progressBar.offsetHeight; // Force reflow
        progressBar.style.transition = '';
    }
    if (walkthroughList) walkthroughList.innerHTML = '<p class="placeholder walkthrough-empty-placeholder" style="text-align:center; padding:40px; font-weight:700;">Ready to watch the walkthrough...</p>';

    // 3. Render Board with Dynamic Scaling
    const boardContainer = document.getElementById(`${prefix}-board-container`);
    if (boardContainer && round.board && round.board.length > 0) {
        // Board Orientation for Replay:
        // - On Mobile: orient so the longest side runs HORIZONTALLY (saves vertical space on mobile screens)
        // - On Desktop/Laptop: orient so the longest side runs VERTICALLY (gives more horizontal space to words found)
        try {
            if (Array.isArray(round.board) && Array.isArray(round.board[0])) {
                const isReplay3D = round.board.length === 6 && Array.isArray(round.board[0]) && Array.isArray(round.board[0][0]);
                if (!isReplay3D) {
                    if (!round.original_board) {
                        round.original_board = JSON.parse(JSON.stringify(round.board));
                    } else {
                        round.board = JSON.parse(JSON.stringify(round.original_board));
                    }

                    let rows = round.board.length;
                    let cols = round.board[0].length;
                    const isMobile = (window.innerWidth <= 900) || (typeof window.isMobileDevice === 'function' && window.isMobileDevice());

                    if (isMobile) {
                        // Mobile: transpose only when board is taller than wide (so longest side ends up horizontal)
                        if (rows > cols) {
                            const transposed = [];
                            for (let c = 0; c < cols; c++) {
                                transposed[c] = [];
                                for (let r = 0; r < rows; r++) {
                                    transposed[c][r] = (round.board[r] && round.board[r][c] !== undefined) ? round.board[r][c] : '';
                                }
                            }
                            round.board = transposed;
                        }
                    } else {
                        // Desktop & Laptop: transpose only when board is wider than tall (so longest side ends up vertical)
                        if (cols > rows) {
                            const transposed = [];
                            for (let c = 0; c < cols; c++) {
                                transposed[c] = [];
                                for (let r = 0; r < rows; r++) {
                                    transposed[c][r] = (round.board[r] && round.board[r][c] !== undefined) ? round.board[r][c] : '';
                                }
                            }
                            round.board = transposed;
                        }
                    }
                }
            }
        } catch (transpositionError) {
            console.error("[Replay] Transposition failed safely:", transpositionError);
        }

        const rows = round.board.length;
        const cols = round.board[0].length;

        // Use a small delay to ensure modal layout is stable
        setTimeout(() => {
            const layoutMain = document.querySelector('.history-review-layout') || document.getElementById('integrated-replay-panel');
            if (!layoutMain) return;

            let availWidth = boardContainer.parentElement.clientWidth * 0.6; // Board area usually gets ~60%
            let availHeight = layoutMain.clientHeight - 80; // Minus header/padding padding
            let gap = 12;

            if (window.innerWidth <= 900) {
                availWidth = boardContainer.parentElement.clientWidth - 40; // Full width of stacked area
                availHeight = 350; // Balanced vertical height on mobile
                gap = 6; // Compact gap on mobile
            }

            // Calculate max cell size to fit width and height constraints
            // On mobile devices, make 4x4 board demonstration tiles the same size as 4x6 demonstration
            const effectiveCols = (window.innerWidth <= 900 && rows === 4 && cols === 4) ? 6 : cols;
            const maxCellW = (availWidth - (effectiveCols - 1) * gap - 20) / effectiveCols;
            const maxCellH = (availHeight - (rows - 1) * gap - 20) / rows;

            // Optimal cell size (capped for aesthetics on 4x4)
            const cellSize = Math.floor(Math.min(maxCellW, maxCellH, 120));
            const fontSize = Math.floor(cellSize * 0.6) + 'px';


            const is3D = rows === 6 && (Array.isArray(round.board[0]) && Array.isArray(round.board[0][0]) || Array.isArray(round.board[0]) && round.board[0].length === 3);
            if (is3D) {
                // Always lay out 3 columns × 2 rows of faces (3 faces on top of 3 faces)
                const isMobile3D = window.innerWidth <= 900;
                const faceCols = 3;
                const faceGap = isMobile3D ? 8 : 20;
                const cellGap = isMobile3D ? 3 : 4;
                const pad = isMobile3D ? 10 : 20;
                const faceRows = 2;

                // Calculate non-cell overhead for accurate cell size
                // Horizontal: faceCols faces × 3 cells; faceGap between faces; cellGap within faces; pad on sides
                const nonCellW = (faceCols - 1) * faceGap + faceCols * 2 * cellGap + 2 * pad;
                const maxCellW3D = (availWidth - nonCellW) / (faceCols * 3);

                // Vertical: faceRows faces × 3 cells
                const nonCellH = (faceRows - 1) * faceGap + faceRows * 2 * cellGap + 2 * pad;
                const maxCellH3D = (availHeight - nonCellH) / (faceRows * 3);

                const cellSize3D = Math.max(18, Math.floor(Math.min(maxCellW3D, maxCellH3D, 50)));
                const fontSize3D = Math.floor(cellSize3D * 0.55) + 'px';

                // boardContainer = full-width block centering host (no background here)
                boardContainer.style.cssText = '';          // clear any stale inline styles
                boardContainer.style.display = 'block';
                boardContainer.style.textAlign = 'center';

                // Inner wrapper: inline-grid so it sizes to content → background hugs faces
                const innerGrid = document.createElement('div');
                innerGrid.className = 'cube-replay-grid';
                innerGrid.style.display = 'inline-grid';
                innerGrid.style.gridTemplateColumns = `repeat(${faceCols}, max-content)`;
                innerGrid.style.gap = `${faceGap}px`;
                innerGrid.style.padding = `${pad}px`;
                innerGrid.style.borderRadius = '15px';
                innerGrid.style.verticalAlign = 'top';

                innerGrid.innerHTML = round.board.map((face, fIdx) => {
                    let faceHTML = '';
                    for (let r = 0; r < 3; r++) {
                        for (let c = 0; c < 3; c++) {
                            const val = (face[r] && face[r][c] !== undefined) ? face[r][c] : '?';
                            const displayVal = val === 'Q' ? 'QU' : val;
                            faceHTML += `<div class="review-cell" style="width:${cellSize3D}px;height:${cellSize3D}px;font-size:${fontSize3D};border-radius:4px;display:flex;align-items:center;justify-content:center;flex-shrink:0;">${displayVal}</div>`;
                        }
                    }
                    return `
                        <div style="display:flex;flex-direction:column;align-items:center;gap:${isMobile3D ? 4 : 8}px;flex-shrink:0;">
                            <div class="cube-replay-face-label" style="font-size:0.6rem;font-weight:900;text-transform:uppercase;white-space:nowrap;">Face ${fIdx}</div>
                            <div style="display:grid;grid-template-columns:repeat(3,${cellSize3D}px);gap:${cellGap}px;flex-shrink:0;">
                                ${faceHTML}
                            </div>
                        </div>
                    `;
                }).join('');

                boardContainer.innerHTML = '';
                boardContainer.appendChild(innerGrid);
                return;
            }

            const flatBoard = round.board.flat();

            // Clear any stale inline styles from a previous 3D board render
            boardContainer.style.cssText = '';
            boardContainer.style.display = 'grid';
            boardContainer.style.gridTemplateColumns = `repeat(${cols}, ${cellSize}px)`;
            boardContainer.style.gridTemplateRows = `repeat(${rows}, ${cellSize}px)`;
            boardContainer.style.gap = `${gap}px`;

            boardContainer.innerHTML = flatBoard.map((letter, i) => {
                return `
                    <div class="review-cell" style="width: ${cellSize}px; height: ${cellSize}px; font-size: ${fontSize}">${letter}</div>
                `;
            }).join('');

            console.log(`[Replay] Scaled ${cols}x${rows} board to ${cellSize}px cells`);
        }, 50);
    }

    // 4. Playback Logic
    const rawWords = round.words || [];

    // Helper to format timestamps and durations into M:SS.S
    function formatReplayTime(sec) {
        if (isNaN(sec) || sec < 0) sec = 0;
        const m = Math.floor(sec / 60);
        const s = (sec % 60).toFixed(1);
        return `${m}:${s.padStart(4, '0')}`;
    }

    // Accurately determine roundDuration
    let roundDuration = 0;
    if (round.round_duration && Number(round.round_duration) > 0) {
        roundDuration = Number(round.round_duration);
    } else if (round.time_limit && Number(round.time_limit) > 0) {
        roundDuration = Number(round.time_limit);
    } else if (round.duration && Number(round.duration) > 0) {
        roundDuration = Number(round.duration);
    } else if (window.lastGameState && window.lastGameState.room_id === round.room_id && window.lastGameState.time_limit) {
        roundDuration = Number(window.lastGameState.time_limit);
    } else if (round.room_id) {
        const match = String(round.room_id).match(/_(\d+)$/);
        if (match && match[1]) {
            roundDuration = parseInt(match[1], 10);
        }
    }
    if (!roundDuration || roundDuration <= 0) {
        roundDuration = 45;
    }

    // START TIME LOGIC:
    let startTime = 0;
    if (round.round_start_time) {
        startTime = parseFloat(round.round_start_time);
        if (startTime > 1000000000000) startTime /= 1000.0;
    } else if (round.timestamp) {
        let tVal = 0;
        if (typeof round.timestamp === 'number') {
            tVal = round.timestamp > 1000000000000 ? round.timestamp / 1000.0 : round.timestamp;
        } else {
            const parsedDate = window.parseUTCTimestamp ? window.parseUTCTimestamp(round.timestamp) : new Date(round.timestamp);
            tVal = parsedDate.getTime() / 1000.0;
        }
        startTime = isNaN(tVal) ? (Date.now() / 1000) - roundDuration : tVal - roundDuration;
    } else {
        startTime = (Date.now() / 1000) - roundDuration;
    }

    // Normalize and convert all timestamps to SECONDS relative to epoch
    let processedWords = rawWords.map(w => {
        let ts = 0;
        if (w.timestamp !== undefined && w.timestamp !== null) {
            ts = parseFloat(w.timestamp);
        } else if (w.time !== undefined && w.time !== null) {
            ts = parseFloat(w.time);
        } else if (w.time_offset !== undefined && w.time_offset !== null) {
            ts = startTime + parseFloat(w.time_offset);
        } else {
            ts = startTime;
        }

        if (ts > 1000000000000) {
            ts = ts / 1000.0;
        }

        return {
            ...w,
            timestamp: ts
        };
    });

    // Sort words chronologically
    processedWords.sort((a, b) => {
        const tA = Number(a.timestamp) || 0;
        const tB = Number(b.timestamp) || 0;
        return tA - tB;
    });

    // If round_start_time was not explicitly saved, calibrate startTime to the word timestamp range
    if (!round.round_start_time && processedWords.length > 0) {
        const firstWordTs = processedWords[0].timestamp;
        if (firstWordTs < startTime || firstWordTs > startTime + roundDuration) {
            startTime = Math.max(0, firstWordTs - 2.0);
        }
    }

    // Fallback: If all words have nearly identical timestamps, distribute them evenly
    const allSameTime = processedWords.length > 1 && processedWords.every((w, idx, arr) => 
        idx === 0 || Math.abs(w.timestamp - arr[0].timestamp) < 0.1
    );

    if (allSameTime || (processedWords.length === 1 && Math.abs(processedWords[0].timestamp - startTime) < 0.1)) {
        console.log(`[Replay-Fallback] Batch/identical timestamps detected. Spacing ${processedWords.length} words evenly.`);
        const N = processedWords.length;
        processedWords = processedWords.map((w, idx) => {
            const offset = (idx + 1) * ((roundDuration * 0.85) / (N + 1));
            return {
                ...w,
                timestamp: startTime + offset
            };
        });
    }

    const sortedWords = processedWords;

    console.log(`[Review] Playback Setup: ${sortedWords.length} words, duration ${roundDuration}s, startTime ${startTime}`);
    if (sortedWords.length > 0) {
        console.log(`[Review] First Word: ${sortedWords[0].word} @ ${sortedWords[0].timestamp}, Rel: ${sortedWords[0].timestamp - startTime}`);
    }

    const userWordsMap = new Map();
    (sortedWords || []).forEach(w => {
        const rawStr = typeof w === 'string' ? w : (w.word || w.text || '');
        const key = String(rawStr || '').trim().toUpperCase();
        if (key && !userWordsMap.has(key)) {
            userWordsMap.set(key, (typeof w === 'string') ? { word: rawStr, points: calcWordScore(rawStr) } : w);
        }
    });

    const calcWordScore = (wStr) => {
        const l = (wStr || '').length;
        if (l <= 2) return 0;
        if (l <= 4) return 1;
        if (l === 5) return 2;
        if (l === 6) return 3;
        if (l === 7) return 5;
        if (l === 8) return 9;
        return 11 + (l - 9) * 4;
    };

    const renderWord = (word) => {
        const wTimestamp = parseFloat(word.timestamp) || 0;
        let relTimeSec = Math.max(0, wTimestamp - startTime);
        const timeStr = formatReplayTime(relTimeSec);

        // Styling based on points
        let ptsClass = 'walkthrough-pts';
        if (word.points < 0) ptsClass += ' penalty';
        if (word.is_bonus) ptsClass += ' bonus';

        const safeWord = String(word.word || '').replace(/'/g, "\\'");
        return `
        <div class="walkthrough-item reveal" style="cursor: pointer;" onclick="highlightWordPathOnReplay('${safeWord}', event)">
            <span class="walkthrough-time">${timeStr}</span>
            <span class="walkthrough-word">${word.word}</span>
            <span class="${ptsClass}">${word.points} pts</span>
        </div>
        `;
    };

    const renderAllWordItem = (wStr) => {
        const upper = String(wStr).trim().toUpperCase();
        const safeWord = upper.replace(/'/g, "\\'");
        const userObj = userWordsMap.get(upper);
        const isGot = !!userObj;

        let pts = isGot ? (userObj.points !== undefined ? userObj.points : calcWordScore(upper)) : calcWordScore(upper);
        if (pts < 0 || (userObj && userObj.is_penalty)) return '';
        let ptsClass = 'walkthrough-pts';

        if (isGot) {
            return `
            <div class="walkthrough-item reveal is-got" style="cursor: pointer;" onclick="highlightWordPathOnReplay('${safeWord}', event)">
                <span class="walkthrough-word">${upper}</span>
                <span class="${ptsClass}">+${pts} pts</span>
            </div>
            `;
        } else {
            return `
            <div class="walkthrough-item reveal is-missed" style="cursor: pointer;" onclick="highlightWordPathOnReplay('${safeWord}', event)">
                <span class="walkthrough-word">${upper}</span>
                <span class="${ptsClass}">${pts} pts</span>
            </div>
            `;
        }
    };

    const showUserWords = (keepProgressUI = false) => {
        const displayWords = [...sortedWords];

        if (walkthroughList) {
            const htmlContent = displayWords.map(w => renderWord(w)).join('');
            walkthroughList.innerHTML = htmlContent;
            if (sortedWords.length === 0) {
                walkthroughList.innerHTML = '<p class="placeholder walkthrough-empty-placeholder" style="text-align:center; padding:40px;">No words found in this round.</p>';
            }
            walkthroughList.scrollTop = 0;
        }

        if (skipBtn) skipBtn.classList.add('hidden');
        if (startBtn) {
            startBtn.classList.remove('hidden');
            updateStartBtnLabel("Watch Replay", "▶");
        }
        if (replayModal) replayModal.classList.remove('replay-active');
        if (walkthroughList) walkthroughList.classList.remove('collapsed-3');
        if (typeof window.updateReplayScroller === 'function') {
            setTimeout(window.updateReplayScroller, 50);
            setTimeout(window.updateReplayScroller, 200);
        }
        if (!keepProgressUI) {
            if (progressUI) progressUI.classList.add('hidden');
            if (progressBar) {
                progressBar.style.transition = 'none';
                progressBar.style.width = '0%';
                progressBar.offsetHeight; // Force reflow
                progressBar.style.transition = '';
            }
            if (currentTimeEl) {
                currentTimeEl.innerText = `0:00.0 / ${formatReplayTime(roundDuration)}`;
            }
        }

        const currentScoreEl = document.getElementById(useOverlay ? 'replay-current-score' : 'integrated-current-score');
        if (currentScoreEl) currentScoreEl.innerText = `${round.total_score} pts`;
    };

    const updateTimelineWordCountHeading = () => {
        const wcEl = document.getElementById('replay-timeline-word-count');
        if (!wcEl) return;
        const foundCount = (rawWords || []).filter(w => {
            if (!w || typeof w !== 'object') return !!w;
            return !(w.is_penalty || (w.points !== undefined && w.points < 0));
        }).length || Number(round.num_words || 0);
        const totalAvail = Number(round.total_words_avail || (Array.isArray(round.all_words) ? round.all_words.length : 0) || 0);
        wcEl.textContent = totalAvail > 0
            ? `(${foundCount} of ${totalAvail} words)`
            : `(${foundCount} words)`;
    };
    updateTimelineWordCountHeading();

    const showAllTabWords = async () => {
        if (!walkthroughList) return;

        let allWords = round.all_words || [];
        if (!allWords || allWords.length === 0) {
            walkthroughList.innerHTML = '<p class="placeholder" style="text-align:center; padding:30px; font-weight:600; color:rgba(255,255,255,0.7);">Loading all words...</p>';
            try {
                const params = new URLSearchParams();
                if (round.game_id) params.append('game_id', round.game_id);
                if (round.room_id) params.append('room_id', round.room_id);
                if (round.round_number) params.append('round_number', round.round_number);
                if (round.timestamp) params.append('timestamp', round.timestamp);
                if (round.username) params.append('username', round.username);
                const resp = await fetch(`/api/round-replay?${params.toString()}`);
                if (resp.ok) {
                    const data = await resp.json();
                    if (data && data.round && data.round.all_words) {
                        round.all_words = data.round.all_words;
                        allWords = round.all_words;
                        updateTimelineWordCountHeading();
                    }
                }
            } catch (e) {
                console.warn("[showAllTabWords] Fetch all words failed:", e);
            }
        }

        // Union allWords and user's found words so all words found by the player are guaranteed to show and highlight
        const mergedWordsSet = new Set();
        (allWords || []).forEach(w => {
            const str = (typeof w === 'object' ? (w.word || w.text || '') : String(w || '')).trim().toUpperCase();
            if (!str) return;
            const uo = userWordsMap.get(str);
            if (uo && (uo.is_penalty || (uo.points !== undefined && uo.points < 0))) return;
            mergedWordsSet.add(str);
        });
        userWordsMap.forEach((val, key) => {
            if (!key) return;
            if (val && (val.is_penalty || (val.points !== undefined && val.points < 0))) return;
            mergedWordsSet.add(key);
        });

        // Sort all words by length descending, then alphabetically
        const sortedAll = Array.from(mergedWordsSet).sort((a, b) => {
            const diff = b.length - a.length;
            if (diff !== 0) return diff;
            return a.localeCompare(b);
        });

        const html = sortedAll.map(w => renderAllWordItem(w)).join('');
        walkthroughList.innerHTML = html;
        walkthroughList.scrollTop = 0;

        if (typeof window.updateReplayScroller === 'function') {
            setTimeout(window.updateReplayScroller, 50);
            setTimeout(window.updateReplayScroller, 200);
        }
    };

    let currentTab = 'user'; // 'user' or 'all'
    const tabUserBtn = document.getElementById(useOverlay ? 'replay-tab-user-entry' : 'integrated-tab-user-entry');
    const tabAllBtn = document.getElementById(useOverlay ? 'replay-tab-all' : 'integrated-tab-all');

    const setTab = (tabName) => {
        currentTab = tabName;
        if (tabName === 'user') {
            if (tabUserBtn) {
                tabUserBtn.classList.add('active');
                tabUserBtn.setAttribute('aria-selected', 'true');
            }
            if (tabAllBtn) {
                tabAllBtn.classList.remove('active');
                tabAllBtn.setAttribute('aria-selected', 'false');
            }
            // Enable Watch Replay button
            if (startBtn) {
                startBtn.disabled = false;
                startBtn.classList.remove('disabled');
                startBtn.removeAttribute('aria-disabled');
            }
            showUserWords();
        } else {
            if (tabAllBtn) {
                tabAllBtn.classList.add('active');
                tabAllBtn.setAttribute('aria-selected', 'true');
            }
            if (tabUserBtn) {
                tabUserBtn.classList.remove('active');
                tabUserBtn.setAttribute('aria-selected', 'false');
            }
            // Disable Watch Replay button
            if (startBtn) {
                startBtn.disabled = true;
                startBtn.classList.add('disabled');
                startBtn.setAttribute('aria-disabled', 'true');
            }
            // Stop any ongoing replay
            if (window.replayInterval) {
                clearInterval(window.replayInterval);
                window.replayInterval = null;
            }
            if (skipBtn) skipBtn.classList.add('hidden');
            if (progressUI) progressUI.classList.add('hidden');
            if (replayModal) replayModal.classList.remove('replay-active');
            if (walkthroughList) walkthroughList.classList.remove('collapsed-3');
            showAllTabWords();
        }
    };

    if (tabUserBtn) {
        tabUserBtn.onclick = (e) => {
            e.stopPropagation();
            setTab('user');
        };
    }
    if (tabAllBtn) {
        tabAllBtn.onclick = (e) => {
            e.stopPropagation();
            setTab('all');
        };
    }

    // Default to User Entry tab initially
    setTab('user');

    // Interactive Replay
    if (startBtn) {
        startBtn.onclick = () => {
            if (currentTab === 'all') return; // Guard
            console.log(`[Review] Starting Replay...`);
            
            if (window.replayInterval) {
                clearInterval(window.replayInterval);
                window.replayInterval = null;
            }

            if (progressBar) {
                progressBar.style.transition = 'none';
                progressBar.style.width = '0%';
                progressBar.offsetHeight; // Force reflow
                progressBar.style.transition = '';
            }

            // On mobile devices, collapse words list to 3 visible words during replay
            if (replayModal) replayModal.classList.add('replay-active');
            if (walkthroughList) walkthroughList.classList.add('collapsed-3');
            if (typeof window.updateReplayScroller === 'function') {
                setTimeout(window.updateReplayScroller, 50);
                setTimeout(window.updateReplayScroller, 250);
            }

            startBtn.classList.add('hidden');
            if (skipBtn) skipBtn.classList.remove('hidden');
            if (progressUI) progressUI.classList.remove('hidden');

            let currentScore = 0;
            const currentScoreEl = document.getElementById(useOverlay ? 'replay-current-score' : 'integrated-current-score');
            if (currentScoreEl) currentScoreEl.innerText = "0 pts";
            if (currentTimeEl) currentTimeEl.innerText = `0:00.0 / ${formatReplayTime(roundDuration)}`;

            if (walkthroughList) walkthroughList.innerHTML = '';

            let wordIndex = 0;
            const playbackStartPerf = performance.now();
            const tick = 50; // 20 FPS for silky-smooth progress meter

            // Clear Highlights
            if (boardContainer) {
                boardContainer.querySelectorAll('.review-cell').forEach(c => c.classList.remove('highlight'));
            }

            window.replayInterval = setInterval(() => {
                const nowPerf = performance.now();
                const elapsed = (nowPerf - playbackStartPerf) / 1000;
                const displayElapsed = Math.min(elapsed, roundDuration);

                // Update Progress Meter
                if (progressBar) progressBar.style.width = `${Math.min(100, (displayElapsed / roundDuration) * 100)}%`;
                if (currentTimeEl) {
                    currentTimeEl.innerText = `${formatReplayTime(displayElapsed)} / ${formatReplayTime(roundDuration)}`;
                }

                // Append new words in order
                while (wordIndex < sortedWords.length) {
                    const word = sortedWords[wordIndex];
                    const wTimestamp = parseFloat(word.timestamp) || 0;
                    const relWordTime = Math.max(0, wTimestamp - startTime);

                    if (elapsed >= relWordTime || isNaN(relWordTime)) {
                        try {
                            if (walkthroughList) {
                                walkthroughList.insertAdjacentHTML('afterbegin', renderWord(word));
                                walkthroughList.scrollTop = 0;
                            }

                            currentScore += (Number(word.points) || 0);
                            if (currentScoreEl) currentScoreEl.innerText = `${currentScore} pts`;

                            // Highlight Path
                            const rows = round.board.length;
                            const firstRow = round.board[0];
                            const is3D = rows === 6 && Array.isArray(firstRow) && Array.isArray(firstRow[0]);

                            if (is3D) {
                                const path = findWordPathOnCube(word.word, round.board);
                                if (path && boardContainer) {
                                    const cells = boardContainer.querySelectorAll('.review-cell');
                                    cells.forEach(c => c.classList.remove('highlight'));
                                    path.forEach((p, i) => {
                                        const idx = p.f * 9 + p.r * 3 + p.c;
                                        setTimeout(() => {
                                            if (cells[idx]) cells[idx].classList.add('highlight');
                                        }, i * 40);
                                    });
                                }
                            } else {
                                const path = findWordPath(round.board, word.word);
                                if (path && boardContainer) {
                                    const cells = boardContainer.querySelectorAll('.review-cell');
                                    const gridCols = round.board[0].length;
                                    cells.forEach(c => c.classList.remove('highlight'));
                                    path.forEach((p, i) => {
                                        const idx = p.row * gridCols + p.col;
                                        setTimeout(() => {
                                            if (cells[idx]) cells[idx].classList.add('highlight');
                                        }, i * 40);
                                    });
                                }
                            }
                        } catch (err) {
                            console.error("[Review] Error processing word in replay:", err);
                        } finally {
                            wordIndex++;
                        }
                    } else {
                        break;
                    }
                }

                if (elapsed >= roundDuration) {
                    // Flush any remaining words before stopping
                    while (wordIndex < sortedWords.length) {
                        try {
                            const word = sortedWords[wordIndex];
                            currentScore += (Number(word.points) || 0);
                            if (currentScoreEl) currentScoreEl.innerText = `${currentScore} pts`;
                        } catch (err) {
                            console.error('[Review] Error flushing word at round end:', err);
                        } finally {
                            wordIndex++;
                        }
                    }
                    if (window.replayInterval) clearInterval(window.replayInterval);
                    window.replayInterval = null;
                    if (skipBtn) skipBtn.classList.add('hidden');
                    if (startBtn) {
                        startBtn.classList.remove('hidden');
                        updateStartBtnLabel("Replay", "↺");
                    }
                    if (progressBar) progressBar.style.width = '100%';
                    if (currentTimeEl) currentTimeEl.innerText = `${formatReplayTime(roundDuration)} / ${formatReplayTime(roundDuration)}`;
                    showUserWords(true);
                }
            }, tick);
        };
    }

    if (skipBtn) {
        skipBtn.onclick = () => {
            if (window.replayInterval) clearInterval(window.replayInterval);
            showUserWords();
        };
    }
};



// Global initialization for follow button
document.addEventListener('DOMContentLoaded', () => {
    async function followUserToRoom(roomId) {
        if (!roomId) return;

        console.log(`Following user to room: ${roomId}`);

        try {
            // 1. Fetch room state to check player count and rating limits
            const resp = await fetch(`/api/room/${roomId}/state`);
            const data = await resp.json();

            if (data.error) {
                alert('Error: ' + data.error);
                return;
            }

            // 2. Decide if join as player or spectator
            // Rule: Max 8 players; or rating outside set limits -> Spectator
            const playerCount = (data.players && data.players.length) || 0;
            const isFull = playerCount >= (Number(data.max_players) || 8);

            const roomMin = Number(data.min_rating) || 0;
            const roomMax = Number(data.max_rating) || 9999;
            const hasLimits = (roomMin > 0 || roomMax < 9999);

            let userRating = (data.your_rating !== undefined && data.your_rating !== null) ? Number(data.your_rating) : 1200;
            if (data.your_rating === undefined || data.your_rating === null) {
                if (typeof getUserConfigRating === 'function') {
                    userRating = getUserConfigRating(data.game_type, data.board_dimensions, data.time_limit);
                } else if (window.currentUserConfigRatings) {
                    const cfgKey = `${(data.game_type || '').replace('solo_', '')}|${data.board_dimensions}|${data.time_limit}`;
                    const rObj = window.currentUserConfigRatings[cfgKey];
                    if (rObj && rObj.rating !== undefined) userRating = rObj.rating;
                }
            }

            const currentUser = window.currentUser || '';
            const isGuest = !currentUser || currentUser.startsWith('Guest_') || Boolean(window.currentUserIsGuest);
            const isRatingOutOfRange = hasLimits && (userRating < roomMin || userRating > roomMax || isGuest);

            const shouldSpectate = isFull || isRatingOutOfRange;
            console.log(`Following user: Room ${roomId}, Population: ${playerCount} (Full: ${isFull}), User Rating: ${userRating} (Req: ${roomMin}-${roomMax}), Out of Range: ${isRatingOutOfRange} -> Spectator: ${shouldSpectate}`);

            // 3. Join the room
            const joinResp = await fetch(`/api/room/${roomId}/join`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ as_spectator: shouldSpectate })
            });
            const joinData = await joinResp.json();

            if (joinData.success) {
                const isSpectator = Boolean(joinData.role === 'spectator' || shouldSpectate);
                window.currentRoomId = roomId;
                window.isSpectatorMode = isSpectator;
                localStorage.setItem('last_joined_room', roomId);

                const playBtn = document.getElementById('play-btn');
                if (playBtn) {
                    playBtn.disabled = false;
                    playBtn.title = "";
                }
                if (window.updateManualToolState) window.updateManualToolState();

                if (typeof showPage === 'function') {
                    showPage('page-play');
                }

                if (window.startGamePolling) window.startGamePolling();

                // Force focus for Word Input if not spectator
                setTimeout(() => {
                    const input = document.getElementById('word-input');
                    if (input && !window.isSpectatorMode) {
                        input.disabled = false;
                        input.focus();
                    }
                }, 100);
            } else {
                alert('Failed to follow: ' + (joinData.error || 'Unknown error'));
            }

        } catch (err) {
            console.error('Follow error:', err);
            alert('Follow failed due to network error.');
        }
    }
    window.followUserToRoom = followUserToRoom;

    const followBtn = document.getElementById('profile-follow-btn');
    if (followBtn) {
        followBtn.addEventListener('click', () => {
            const roomId = document.getElementById('profile-current-room').value;
            followUserToRoom(roomId);
        });
    }

    // Modal Achievement Tab Listeners
    document.querySelectorAll('.modal-tabs .ach-tab').forEach(tab => {
        tab.addEventListener('click', () => {
            if (!currentAchConfig) return;
            const period = tab.dataset.period;
            showRoomAchievements(
                currentAchConfig.username,
                currentAchConfig.mode,
                currentAchConfig.board,
                currentAchConfig.time,
                period
            );
        });
    });

    // Profile Page Period Tab Listeners (Rankings & Exceptional)
    document.querySelectorAll('.ach-tab-profile').forEach(tab => {
        tab.addEventListener('click', () => {
            const period = tab.dataset.period;

            // Sync all profile timeframe tabs
            document.querySelectorAll(`.ach-tab-profile[data-period="${period}"]`).forEach(t => t.classList.add('active'));
            document.querySelectorAll(`.ach-tab-profile:not([data-period="${period}"])`).forEach(t => t.classList.remove('active'));

            // Refresh profile with new period
            const displayedName = document.getElementById('profile-username')?.innerText;
            if (displayedName && displayedName !== 'Player') {
                const activeTabEl = document.querySelector('.profile-tab-toggle.active');
                const activeTab = activeTabEl ? activeTabEl.dataset.tab : 'rankings';
                performProfileSearch(displayedName, activeTab, period);
            }
        });
    });
});

function updateRankingsFilterDropdowns(selectedMode) {
    const dimsSelect = document.getElementById('rankings-filter-dims');
    const timeSelect = document.getElementById('rankings-filter-time');
    if (!dimsSelect || !timeSelect) return;

    // Define valid dimensions and times per game mode matching the Lobby exactly
    const modeConfig = {
        'all': {
            dims: [
                { value: '4x4', text: '4x4' },
                { value: '4x6', text: '4x6' },
                { value: '5x7', text: '5x7' },
                { value: '6x8', text: '6x8' },
                { value: '3x3x3', text: '3x3x3 Cube' }
            ],
            times: [
                { value: '45', text: '45 Seconds' },
                { value: '180', text: '3 Minutes' },
                { value: '300', text: '5 Minutes' },
                { value: '600', text: '10 Minutes' }
            ]
        },
        'accumulative': {
            dims: [
                { value: '4x4', text: '4x4' },
                { value: '4x6', text: '4x6' },
                { value: '5x7', text: '5x7' },
                { value: '6x8', text: '6x8' }
            ],
            times: [
                { value: '45', text: '45 Seconds' },
                { value: '180', text: '3 Minutes' },
                { value: '600', text: '10 Minutes' }
            ]
        },
        'fcfs': {
            dims: [
                { value: '4x4', text: '4x4' },
                { value: '4x6', text: '4x6' },
                { value: '5x7', text: '5x7' },
                { value: '6x8', text: '6x8' }
            ],
            times: [
                { value: '45', text: '45 Seconds' },
                { value: '180', text: '3 Minutes' }
            ]
        },
        'split': {
            dims: [
                { value: '4x4', text: '4x4' },
                { value: '4x6', text: '4x6' },
                { value: '5x7', text: '5x7' },
                { value: '6x8', text: '6x8' }
            ],
            times: [
                { value: '45', text: '45 Seconds' },
                { value: '180', text: '3 Minutes' }
            ]
        },
        '3d': {
            dims: [
                { value: '3x3x3', text: '3x3x3 Cube' }
            ],
            times: [
                { value: '180', text: '3 Minutes' },
                { value: '300', text: '5 Minutes' },
                { value: '600', text: '10 Minutes' }
            ]
        }
    };

    const cfg = modeConfig[selectedMode] || modeConfig['all'];

    // Update Dimensions dropdown
    const currentDim = dimsSelect.value;
    dimsSelect.innerHTML = '<option value="all">All Sizes</option>' + 
        cfg.dims.map(d => `<option value="${d.value}">${d.text}</option>`).join('');
    if (cfg.dims.some(d => d.value === currentDim) || currentDim === 'all') {
        dimsSelect.value = currentDim;
    } else {
        dimsSelect.value = 'all';
    }

    // Update Time Limit dropdown
    const currentTime = timeSelect.value;
    timeSelect.innerHTML = '<option value="all">All Times</option>' + 
        cfg.times.map(t => `<option value="${t.value}">${t.text}</option>`).join('');
    if (cfg.times.some(t => t.value === currentTime) || currentTime === 'all') {
        timeSelect.value = currentTime;
    } else {
        timeSelect.value = 'all';
    }
}
window.updateRankingsFilterDropdowns = updateRankingsFilterDropdowns;

function renderRatingsGrid(configRatings, user = null) {
    const grid = document.getElementById('profile-ratings-grid');
    if (!grid) {
        console.warn('[Tools] #profile-ratings-grid not found in DOM.');
        return;
    }

    // Cache the original data and user on the element if not already there
    if (configRatings) grid._configRatings = configRatings;
    if (user) grid._user = user;

    const ratings = grid._configRatings || {};
    const u = grid._user || null;

    grid.innerHTML = '';

    const modeSelect = document.getElementById('rankings-filter-mode');
    const filterMode = modeSelect?.value || 'all';
    const filterDims = document.getElementById('rankings-filter-dims')?.value || 'all';
    const filterTime = document.getElementById('rankings-filter-time')?.value || 'all';

    const modes = ['accumulative', 'fcfs', 'split', '3d'];
    const boards = ['4x4', '4x6', '5x7', '6x8', '3x3x3'];
    const allTimes = [45, 180, 300, 600];

    const formatTimeShort = (s) => {
        if (s === 45) return '45s';
        if (s === 180) return '3m';
        if (s === 300) return '5m';
        if (s === 600) return '10m';
        return s + 's';
    };

    const formatTimeSpent = (totalSec) => {
        const sec = Math.max(0, Math.round(totalSec || 0));
        if (sec < 60) return `${sec}s`;
        const mins = Math.floor(sec / 60);
        const remSec = sec % 60;
        if (mins < 60) return remSec > 0 ? `${mins}m ${remSec}s` : `${mins}m`;
        const hrs = Math.floor(mins / 60);
        const remMins = mins % 60;
        return remMins > 0 ? `${hrs}h ${remMins}m` : `${hrs}h`;
    };

    const formatModeLabel = (m) => {
        if (m === '3d') return 'Cube';
        if (m === 'fcfs') return 'FCFS';
        if (m === 'split') return 'Split Points';
        if (m === 'accumulative') return 'Accumulative';
        return m;
    };

    // Populate "MOST PLAYED" dropdown (top 8 configurations sorted by time_spent descending)
    const mostPlayedSelect = document.getElementById('rankings-filter-most-played');
    if (mostPlayedSelect && configRatings) {
        const candidates = [];
        modes.forEach(mode => {
            boards.forEach(board => {
                if (mode === '3d' && board !== '3x3x3') return;
                if (mode !== '3d' && board === '3x3x3') return;
                allTimes.forEach(time => {
                    if (time >= 7200) return;
                    if (mode === '3d' && time !== 180 && time !== 300 && time !== 600) return;
                    if (mode === 'accumulative' && time !== 45 && time !== 180 && time !== 600) return;
                    if ((mode === 'fcfs' || mode === 'split') && time !== 45 && time !== 180) return;
                    const key = `${mode}|${board}|${time}`;
                    const cd = ratings[key] || {};
                    const timeSpent = Number(cd.time_spent || 0);
                    if (timeSpent > 0) {
                        candidates.push({ key, mode, board, time, timeSpent });
                    }
                });
            });
        });
        candidates.sort((a, b) => b.timeSpent - a.timeSpent);
        const top8 = candidates.slice(0, 8);
        mostPlayedSelect.innerHTML = '<option value="">Select A Configuration...</option>';
        if (top8.length === 0) {
            const emptyOpt = document.createElement('option');
            emptyOpt.value = '';
            emptyOpt.disabled = true;
            emptyOpt.textContent = 'No played configurations yet';
            mostPlayedSelect.appendChild(emptyOpt);
        } else {
            top8.forEach(item => {
                const opt = document.createElement('option');
                opt.value = item.key;
                opt.textContent = `${formatModeLabel(item.mode)} · ${item.board} · ${formatTimeShort(item.time)} (${formatTimeSpent(item.timeSpent)})`;
                mostPlayedSelect.appendChild(opt);
            });
        }
        const curCombo = `${filterMode}|${filterDims}|${filterTime}`;
        mostPlayedSelect.value = top8.some(t => t.key === curCombo) ? curCombo : '';
    }

    let visibleCount = 0;

    modes.forEach(mode => {
        if (filterMode !== 'all' && mode !== filterMode) return;

        boards.forEach(board => {
            if (filterDims !== 'all' && board !== filterDims) return;

            // COMPATIBILITY FILTER: 3x3x3 is for Cube ONLY; traditional boards for others
            if (mode === '3d' && board !== '3x3x3') return;
            if (mode !== '3d' && board === '3x3x3') return;

            allTimes.forEach(time => {
                if (time >= 7200) return;
                if (filterTime !== 'all' && String(time) !== filterTime) return;

                // COMPATIBILITY FILTER: Cube supports 3m (180), 5m (300), 10m (600)
                if (mode === '3d' && time !== 180 && time !== 300 && time !== 600) return;

                // COMPATIBILITY FILTER: Accumulative supports 45s (45), 3m (180), 10m (600)
                if (mode === 'accumulative' && time !== 45 && time !== 180 && time !== 600) return;

                // COMPATIBILITY FILTER: FCFS and Split support 45s (45) and 3m (180)
                if ((mode === 'fcfs' || mode === 'split') && time !== 45 && time !== 180) return;

                const configKey = `${mode}|${board}|${time}`;
                const configData = ratings[configKey] || { rating: 1200, games_played: 0, wins: 0, point_sum: 0, avg_score: 0, avg_words: 0, avg_pct_found: 0 };
                const rating = configData.rating;

                const rColor = window.getRatingColor ? window.getRatingColor(rating) : '#b3b3b3';

                const box = document.createElement('div');
                box.className = 'rating-box clickable';
                box.title = "Click to view achievements for this room type";
                box.style.cssText = 'cursor: pointer; display: flex; align-items: center; gap: 12px; padding: 12px 14px; border-radius: 12px; transition: background 0.2s, transform 0.2s; touch-action: manipulation; -webkit-tap-highlight-color: transparent; user-select: none; -webkit-user-select: none; outline: none;';
                box.innerHTML = `
                    <div class="rating-box-swatch" style="background: ${rColor};"></div>
                    <div class="rating-box-info" style="flex: 1;">
                        <div class="rating-box-mode" style="font-size: 0.65rem; color: var(--text-60, rgba(var(--text-primary-rgb), 0.6)); text-transform: uppercase; font-weight: 800;">${mode === '3d' ? 'CUBE' : mode}</div>
                        <div class="rating-box-config" style="font-weight: 700; color: var(--text-primary);">${board} | ${formatTimeShort(time)}</div>
                        <div style="display: flex; flex-direction: column; gap: 2px; margin-top: 4px; font-size: 0.65rem; color: var(--text-60, rgba(var(--text-primary-rgb), 0.6)); font-weight: 700;">
                           <div>Played: <span style="color: var(--text-primary);">${configData.games_played || 0}</span> | Wins: <span style="color: var(--text-primary);">${configData.wins || 0}</span></div>
                           <div>Avg Score: <span style="color: var(--text-primary);">${configData.avg_score || 0}</span> | Total Points: <span style="color: var(--text-primary);">${configData.point_sum || 0}</span></div>
                           <div>Avg Words: <span style="color: var(--text-primary);">${configData.avg_words || 0}</span> | Avg Found: <span style="color: var(--text-primary);">${configData.avg_pct_found || 0}%</span></div>
                        </div>
                    </div>
                    <div class="rating-box-value" style="color: ${rColor}; font-size: 1.25rem; font-weight: 900; margin: 0 15px;">${rating}</div>
                `;

                const handleBoxClick = (e) => {
                    if (e) {
                        try { e.preventDefault(); e.stopPropagation(); } catch (err) {}
                    }
                    const targetUsername = (u && u.username)
                        ? u.username
                        : (window.currentProfileUsername || document.getElementById('profile-username')?.innerText?.trim() || (typeof window.currentUser === 'object' ? window.currentUser?.username : window.currentUser) || (typeof currentUser !== 'undefined' ? (currentUser.username || currentUser) : null) || localStorage.getItem('morpheme_username') || null);
                    if (targetUsername) {
                        showRoomAchievements(targetUsername, mode, board, time);
                    } else {
                        console.warn('[Achievements] Could not determine username for achievement lookup.');
                    }
                };

                box.onclick = handleBoxClick;

                grid.appendChild(box);
                visibleCount++;
            });
        });
    });

    if (visibleCount === 0) {
        grid.innerHTML = '<p class="placeholder" style="grid-column: 1 / -1; text-align: center; padding: 40px; color: rgba(255,255,255,0.2);">No room types match the selected filters.</p>';
    }

    // Setup filter listeners once
    if (!grid._filtersInitialized) {
        const mostPlayedEl = document.getElementById('rankings-filter-most-played');
        const modeSelectEl = document.getElementById('rankings-filter-mode');
        const dimsSelectEl = document.getElementById('rankings-filter-dims');
        const timeSelectEl = document.getElementById('rankings-filter-time');

        const syncMostPlayedFromParams = () => {
            if (!mostPlayedEl) return;
            const combo = `${modeSelectEl?.value || 'all'}|${dimsSelectEl?.value || 'all'}|${timeSelectEl?.value || 'all'}`;
            const hasOpt = Array.from(mostPlayedEl.options).some(o => o.value === combo && combo !== '');
            mostPlayedEl.value = hasOpt ? combo : '';
        };

        if (mostPlayedEl) {
            mostPlayedEl.onchange = () => {
                const val = mostPlayedEl.value;
                if (!val) {
                    if (modeSelectEl) modeSelectEl.value = 'all';
                    updateRankingsFilterDropdowns('all');
                    if (dimsSelectEl) dimsSelectEl.value = 'all';
                    if (timeSelectEl) timeSelectEl.value = 'all';
                    renderRatingsGrid();
                    return;
                }
                const [m, d, t] = val.split('|');
                if (modeSelectEl && m) modeSelectEl.value = m;
                updateRankingsFilterDropdowns(m || 'all');
                if (dimsSelectEl && d) dimsSelectEl.value = d;
                if (timeSelectEl && t) timeSelectEl.value = t;
                renderRatingsGrid();
            };
        }
        if (modeSelectEl) {
            modeSelectEl.onchange = () => {
                updateRankingsFilterDropdowns(modeSelectEl.value);
                syncMostPlayedFromParams();
                renderRatingsGrid();
            };
        }
        const selects = ['rankings-filter-most-played', 'rankings-filter-mode', 'rankings-filter-dims', 'rankings-filter-time'];
        selects.forEach(id => {
            const el = document.getElementById(id);
            if (el) {
                if (id !== 'rankings-filter-mode' && id !== 'rankings-filter-most-played') {
                    el.onchange = () => {
                        syncMostPlayedFromParams();
                        renderRatingsGrid();
                    };
                }
                // Hover effect for select
                el.onmouseenter = () => el.style.borderColor = 'rgba(255,255,255,0.3)';
                el.onmouseleave = () => el.style.borderColor = 'rgba(255,255,255,0.1)';
            }
        });
        grid._filtersInitialized = true;
    }
}

function setupImageLightboxZoom(modal, img) {
    if (!modal || !img || img._zoomInit) return;
    img._zoomInit = true;

    const MIN_SCALE = 1;
    const MAX_SCALE = 6;
    let scale = 1, tx = 0, ty = 0;
    const pointers = new Map();
    let pinchStartDist = 0, pinchStartScale = 1;

    const apply = () => {
        img.style.transform = (scale === 1 && tx === 0 && ty === 0) ? '' : `translate(${tx}px, ${ty}px) scale(${scale})`;
        img.style.cursor = scale > 1 ? 'grab' : 'zoom-in';
    };
    img._resetZoom = () => {
        scale = 1; tx = 0; ty = 0;
        pointers.clear();
        apply();
    };

    // Zoom keeping the point under (clientX, clientY) fixed
    const zoomAt = (newScale, clientX, clientY) => {
        newScale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, newScale));
        const rect = img.getBoundingClientRect();
        const cx = clientX - (rect.left + rect.width / 2 - tx);
        const cy = clientY - (rect.top + rect.height / 2 - ty);
        const ratio = newScale / scale;
        tx = cx - (cx - tx) * ratio;
        ty = cy - (cy - ty) * ratio;
        scale = newScale;
        if (scale === 1) { tx = 0; ty = 0; }
        apply();
    };

    // Mouse wheel / trackpad pinch
    modal.addEventListener('wheel', (e) => {
        if (modal.classList.contains('hidden')) return;
        e.preventDefault();
        zoomAt(scale * Math.exp(-e.deltaY * 0.002), e.clientX, e.clientY);
    }, { passive: false });

    // Double-click / double-tap toggles zoom
    img.addEventListener('dblclick', (e) => {
        e.preventDefault();
        if (scale > 1) img._resetZoom();
        else zoomAt(2.5, e.clientX, e.clientY);
    });

    // Drag to pan, two-finger pinch to zoom
    img.addEventListener('pointerdown', (e) => {
        pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        try { img.setPointerCapture(e.pointerId); } catch (err) {}
        if (pointers.size === 2) {
            const [a, b] = [...pointers.values()];
            pinchStartDist = Math.hypot(a.x - b.x, a.y - b.y) || 1;
            pinchStartScale = scale;
        }
        if (scale > 1) img.style.cursor = 'grabbing';
    });
    img.addEventListener('pointermove', (e) => {
        const prev = pointers.get(e.pointerId);
        if (!prev) return;
        pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (pointers.size === 2) {
            const [a, b] = [...pointers.values()];
            const dist = Math.hypot(a.x - b.x, a.y - b.y) || 1;
            zoomAt(pinchStartScale * dist / pinchStartDist, (a.x + b.x) / 2, (a.y + b.y) / 2);
        } else if (pointers.size === 1 && scale > 1) {
            tx += e.clientX - prev.x;
            ty += e.clientY - prev.y;
            apply();
        }
    });
    const endPointer = (e) => {
        pointers.delete(e.pointerId);
        if (scale > 1) img.style.cursor = 'grab';
    };
    img.addEventListener('pointerup', endPointer);
    img.addEventListener('pointercancel', endPointer);

    apply();
}
window.setupImageLightboxZoom = setupImageLightboxZoom;

function setupImageLightbox() {
    const modal = document.getElementById('image-lightbox-modal');
    const closeBtn = document.getElementById('image-lightbox-close');
    const img = document.getElementById('image-lightbox-img');
    const captionEl = document.getElementById('image-lightbox-caption');

    if (modal) {
        if (modal._lightboxSetup) return;
        modal._lightboxSetup = true;

        setupImageLightboxZoom(modal, img);
        const closeModal = (e) => {
            if (e) {
                if (typeof e.preventDefault === 'function') e.preventDefault();
                if (typeof e.stopPropagation === 'function') e.stopPropagation();
            }
            modal.classList.add('hidden');
            modal.classList.remove('forced-show');
            modal.style.setProperty('display', 'none', 'important');
            if (img && typeof img._resetZoom === 'function') img._resetZoom();
            if (img) img.src = '';
        };
        if (closeBtn) {
            closeBtn.onclick = (e) => {
                closeModal(e);
            };
            closeBtn.ontouchend = (e) => {
                closeModal(e);
            };
        }
        modal.onclick = (e) => {
            // Dismiss if clicking backdrop or content container outside the actual image
            if (e.target !== img && e.target !== captionEl) {
                closeModal(e);
            }
        };

        // ESC key to close: use capture phase so lightbox intercepts Escape before any background modal receives it
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && !modal.classList.contains('hidden') && modal.style.display !== 'none') {
                e.preventDefault();
                e.stopPropagation();
                e.stopImmediatePropagation();
                closeModal(e);
            }
        }, true);
    }

    // Also setup achievement modal
    const achModal = document.getElementById('room-achievements-modal');
    const achClose = document.getElementById('achievement-modal-close');
    if (achModal) {
        const achCard = achModal.querySelector('.achievement-card');
        if (achCard && typeof initCustomScrollbarForElement === 'function') {
            initCustomScrollbarForElement(achCard, 'achievements-modal-scrollbar-track', 'achievements-modal-scrollbar-thumb');
        }
        if (achClose) {
            const close = () => {
                _currentAchRequestSeq++;
                achModal.classList.add('hidden');
                achModal.classList.remove('forced-show');
                achModal.style.display = 'none';
                achModal.style.opacity = '0';
                achModal.style.pointerEvents = 'none';
                if (achCard) {
                    achCard.scrollTop = 0;
                    if (typeof achCard._updateCustomScrollbar === 'function') {
                        achCard._updateCustomScrollbar();
                    }
                }
                achModal.scrollTop = 0;
                resetAchievementsModal();
            };
            achClose.onclick = close;
            achModal.onclick = (e) => {
                if (e.target === achModal) close();
            };
            document.addEventListener('keydown', (e) => {
                if (e.key === 'Escape' && achModal && !achModal.classList.contains('hidden')) {
                    close();
                }
            });
        }
    }
}

// Achievement state tracking for period switching and race condition prevention
let currentAchConfig = null;
let _currentAchRequestSeq = 0;

function resetAchievementsModal(username = '', mode = '', board = '', time = '') {
    const achModal = document.getElementById('room-achievements-modal');
    if (achModal) {
        achModal.scrollTop = 0;
        const card = achModal.querySelector('.achievement-card');
        if (card) {
            card.scrollTop = 0;
            if (typeof card._updateCustomScrollbar === 'function') {
                card._updateCustomScrollbar();
            }
        }
    }

    const titleTextEl = document.getElementById('achievement-title-text');
    const titleEl = document.getElementById('achievement-title');
    const subtitleEl = document.getElementById('achievement-subtitle');
    if (titleTextEl) titleTextEl.textContent = username ? `${username}'s Achievements` : 'Achievements';
    else if (titleEl) titleEl.textContent = username ? `${username}'s Achievements` : 'Achievements';
    if (subtitleEl) {
        if (mode && board && time) {
            subtitleEl.textContent = `${mode.charAt(0).toUpperCase() + mode.slice(1)} ${board} | ${time < 300 ? time + 's' : (time / 60) + 'm'}`;
        } else {
            subtitleEl.textContent = '-';
        }
    }

    const ratingEl = document.getElementById('achievement-rating-val');
    if (ratingEl) ratingEl.textContent = '-';

    const resetIds = [
        'ach-high-score', 'ach-max-words', 'ach-longest-word', 'ach-best-word',
        'ach-games-played', 'ach-wins', 'ach-win-rate', 'ach-total-words',
        'ach-avg-perf', 'ach-greatest-pe', 'ach-avg-pct', 'ach-avg-winrate',
        'ach-total-games', 'ach-avg-score', 'ach-avg-words', 'ach-avg-word-pts',
        'ach-avg-pct-header'
    ];
    resetIds.forEach(id => {
        const el = document.getElementById(id);
        if (el) el.textContent = '-';
    });

    const loadingHtml = '<tr><td colspan="6" style="text-align: center; padding: 25px; color: var(--text-40, rgba(var(--text-primary-rgb), 0.4)); font-style: italic;">Loading stats...</td></tr>';
    const tableIds = [
        'ach-table-perf', 'ach-table-wins', 'ach-table-recent', 'ach-table-words',
        'ach-table-scores', 'ach-table-wordcounts', 'ach-table-pcts', 'ach-table-obscure'
    ];
    tableIds.forEach(id => {
        const el = document.getElementById(id);
        if (el) el.innerHTML = loadingHtml;
    });
}

async function showRoomAchievements(username, mode, board, time, period = 'all') {
    const modal = document.getElementById('room-achievements-modal');
    if (!modal) { console.error('[Achievements] Modal element not found'); return; }

    const isOpening = modal.classList.contains('hidden') || modal.style.display === 'none' || !modal.style.display;
    const reqSeq = ++_currentAchRequestSeq;
    currentAchConfig = { username, mode, board, time };

    // Capture Scroll Position if filter changed on already-open modal; otherwise ensure top position
    const card = modal.querySelector('.achievement-card');
    let previousScroll = 0;
    if (!isOpening && card) {
        previousScroll = card.scrollTop;
    } else {
        if (card) {
            card.scrollTop = 0;
        }
        modal.scrollTop = 0;
    }

    // Show modal first so any crash in tab/title setup is visible
    modal.classList.remove('hidden');
    modal.classList.add('forced-show');
    modal.style.display = 'flex';
    modal.style.opacity = '1';
    modal.style.pointerEvents = 'auto';

    if (card) {
        if (isOpening) card.scrollTop = 0;
        if (typeof initCustomScrollbarForElement === 'function') {
            initCustomScrollbarForElement(card, 'achievements-modal-scrollbar-track', 'achievements-modal-scrollbar-thumb');
        }
        if (isOpening && typeof card._updateCustomScrollbar === 'function') {
            card._updateCustomScrollbar();
        }
    }

    // Update tab UI
    const tabs = document.querySelectorAll('.modal-tabs .ach-tab');
    tabs.forEach(tab => {
        if (tab.dataset.period === period) tab.classList.add('active');
        else tab.classList.remove('active');
    });

    // Check fast client memory cache for 0ms transition
    if (!window._achievementsMemoryCache) {
        window._achievementsMemoryCache = new Map();
    }
    const cacheKey = `${username.toLowerCase()}|${mode}|${board}|${time}|${period}`;
    const cachedEntry = window._achievementsMemoryCache.get(cacheKey);
    const now = Date.now();

    if (cachedEntry && (now - cachedEntry.time < 30000)) {
        renderRoomAchievementsData(cachedEntry.data, reqSeq, card, previousScroll, isOpening, username, mode, board, time);
        return;
    }

    // Immediately reset UI to prevent displaying the previous player's stats while loading
    resetAchievementsModal(username, mode, board, time);
    if (isOpening && card) card.scrollTop = 0;

    try {
        const response = await fetch(`/api/profile/${encodeURIComponent(username)}/achievements/${mode}/${board}/${time}?period=${period}&t=${Date.now()}`);
        const data = await response.json();

        // Discard if another request was initiated while in-flight
        if (reqSeq !== _currentAchRequestSeq) return;
        if (data.error) throw new Error(data.error);

        // Store in cache
        window._achievementsMemoryCache.set(cacheKey, { data, time: Date.now() });

        renderRoomAchievementsData(data, reqSeq, card, previousScroll, isOpening, username, mode, board, time);
    } catch (err) {
        if (reqSeq !== _currentAchRequestSeq) return;
        console.error("Failed to fetch achievements:", err);
    } finally {
        if (card && typeof card._updateCustomScrollbar === 'function') {
            card._updateCustomScrollbar();
        }
    }
}

function renderRoomAchievementsData(data, reqSeq, card, previousScroll, isOpening, username, mode, board, time) {
    if (reqSeq && reqSeq !== _currentAchRequestSeq) return;

    // Set titles (null-guarded)
    const titleTextEl = document.getElementById('achievement-title-text');
    const titleEl = document.getElementById('achievement-title');
    const subtitleEl = document.getElementById('achievement-subtitle');
    if (titleTextEl) titleTextEl.textContent = `${username}'s Achievements`;
    else if (titleEl) titleEl.textContent = `${username}'s Achievements`;
    if (subtitleEl) subtitleEl.textContent =
        `${mode.charAt(0).toUpperCase() + mode.slice(1)} ${board} | ${time < 300 ? time + 's' : (time / 60) + 'm'}`;

    // Update Rating
    document.getElementById('achievement-rating-val').textContent = data.rating || 1200;

    // Reset fields helpers
    const setFields = (obj, mapping) => {
        for (const [key, id] of Object.entries(mapping)) {
            const el = document.getElementById(id);
            if (el) {
                if (key.includes('word') && typeof obj[key] === 'object') {
                    el.textContent = obj[key].word ? `${obj[key].word} (${obj[key].points} pts)` : 'None';
                } else {
                    el.textContent = obj[key] || (typeof obj[key] === 'number' ? '0' : '-');
                }
            }
        }
    };

        // 1. Populate Global Stats (Top Sections) - Always All-Time
        if (data.global_stats) {
            setFields(data.global_stats, {
                'high_score': 'ach-high-score',
                'max_words': 'ach-max-words',
                'longest_word': 'ach-longest-word',
                'best_word': 'ach-best-word',
                'games_played': 'ach-games-played',
                'wins': 'ach-wins'
            });
            // Ensure labels are static
            document.getElementById('ach-label-bests').textContent = 'Personal Bests';
            document.getElementById('ach-label-stats').textContent = 'Lifetime Stats';

            // Win rate for global
            const games = data.global_stats.games_played || 0;
            const wins = data.global_stats.wins || 0;
            const gwr = data.global_stats.win_rate !== undefined
                ? Number(data.global_stats.win_rate).toFixed(1)
                : (games > 0 ? (wins / games * 100).toFixed(1) : '0.0');
            document.getElementById('ach-win-rate').textContent = gwr + '%';
            document.getElementById('ach-total-words').textContent = (data.global_stats.total_words ?? 0).toLocaleString();
            const achPtSumEl = document.getElementById('ach-pt-sum');
            if (achPtSumEl) {
                achPtSumEl.textContent = (data.global_stats.total_score ?? 0).toLocaleString();
            }

        }

        // 2. Populate Period Stats (Bottom Lists)
        if (!data.stats) {
            // Period specific tables - Clear ALL to prevent historical bleed-over
            if (document.getElementById('ach-table-perf')) document.getElementById('ach-table-perf').innerHTML = '';
            if (document.getElementById('ach-table-wins')) document.getElementById('ach-table-wins').innerHTML = '';
            if (document.getElementById('ach-table-recent')) document.getElementById('ach-table-recent').innerHTML = '';
            if (document.getElementById('ach-table-words')) document.getElementById('ach-table-words').innerHTML = '';
            if (document.getElementById('ach-table-scores')) document.getElementById('ach-table-scores').innerHTML = '';
            if (document.getElementById('ach-table-wordcounts')) document.getElementById('ach-table-wordcounts').innerHTML = '';
            if (document.getElementById('ach-table-pcts')) document.getElementById('ach-table-pcts').innerHTML = '';
            if (document.getElementById('ach-table-obscure')) document.getElementById('ach-table-obscure').innerHTML = '';
            return;
        }

        const stats = data.stats;

        // Cache all retrieved rounds in window.lastRenderedRounds by their unique game_id
        if (!window.lastRenderedRounds) window.lastRenderedRounds = [];
        const retrievedRounds = [
            ...(stats.exceptional_rounds || []),
            ...(stats.winning_rounds || []),
            ...(stats.recent_rounds || []),
            ...(stats.best_scores || []),
            ...(stats.best_word_counts || []),
            ...(stats.best_pcts || []),
            ...(stats.best_obscure || []),
            ...(stats.best_words_rounds || [])
        ];
        retrievedRounds.forEach(r => {
            if (r && r.game_id) {
                const exists = window.lastRenderedRounds.some(cr => cr.game_id === r.game_id);
                if (!exists) {
                    window.lastRenderedRounds.push(r);
                }
            }
        });

        // Average and Period specific labels
        const achAvgPerfEl = document.getElementById('ach-avg-perf');
        if (achAvgPerfEl) {
            achAvgPerfEl.textContent = stats.avg_perf || '-';
        }
        const achGreatestPeEl = document.getElementById('ach-greatest-pe');
        if (achGreatestPeEl) {
            achGreatestPeEl.textContent = stats.max_pe || '0';
        }
        document.getElementById('ach-avg-winrate').textContent = (stats.win_rate || 0) + '%';
        document.getElementById('ach-total-games').textContent = stats.games_played || '0';
        document.getElementById('ach-avg-score').textContent = (stats.avg_score || 0).toLocaleString();
        document.getElementById('ach-avg-words').textContent = stats.avg_words || '0';
        document.getElementById('ach-avg-word-pts').textContent = stats.avg_word_pts || '0';
        
        const achAvgPctEl = document.getElementById('ach-avg-pct');
        if (achAvgPctEl) {
            achAvgPctEl.textContent = (stats.avg_pct_found || 0) + '%';
            if (stats.max_pct_found > 50) {
                achAvgPctEl.textContent += ` (Max Words Found: ${stats.max_pct_found}%)`;
                achAvgPctEl.style.color = '#ff4a4a';
                achAvgPctEl.style.fontWeight = '800';
            } else {
                achAvgPctEl.style.color = '#60a5fa'; // Reset color
                achAvgPctEl.style.fontWeight = '800';
            }
        }

        const achAvgPctHeaderEl = document.getElementById('ach-avg-pct-header');
        if (achAvgPctHeaderEl) {
            achAvgPctHeaderEl.textContent = (stats.avg_pct_found || 0) + '%';
        }

        const parseDate = (isoStr) => {
            if (!isoStr) return new Date();
            const dateStr = isoStr.includes('Z') || isoStr.includes('+') ? isoStr.replace(' ', 'T') : isoStr.replace(' ', 'T') + 'Z';
            return new Date(dateStr);
        };

        const renderAchRow = (r, cols) => {
            // Cache if not present or upgrade if better data available
            if (!window.lastRenderedRounds) window.lastRenderedRounds = [];
            const existingIdx = window.lastRenderedRounds.findIndex(cr => cr.room_id === r.room_id && cr.round_number === r.round_number);

            if (existingIdx === -1) {
                window.lastRenderedRounds.push(r);
            } else if (r.game_id && !window.lastRenderedRounds[existingIdx].game_id) {
                // Overwrite with better data (contains game_id)
                window.lastRenderedRounds[existingIdx] = r;
            } else if (r.game_id && window.lastRenderedRounds[existingIdx].game_id !== r.game_id) {
                // If distinct game IDs for what looks like same room/round (collision?), push as new
                window.lastRenderedRounds.push(r);
            }

            return `
            <tr style="border-bottom: 1px solid rgba(var(--text-primary-rgb), 0.05); cursor: pointer; transition: background 0.2s;" 
                onmouseenter="this.style.background='rgba(var(--text-primary-rgb), 0.04)'" 
                onmouseleave="this.style.background='transparent'" 
                onclick="watchRoundHistory('${r.room_id}', ${r.round_number}, true, ${r.game_id || 'null'});">
                ${cols.map(c => `<td style="padding: 10px 15px; ${c.style || ''}">${c.val}</td>`).join('')}
                <td style="padding: 10px 15px; text-align: right;"><div style="background: rgba(var(--text-primary-rgb), 0.06); border: 1px solid rgba(var(--text-primary-rgb), 0.12); border-radius: 6px; padding: 4px 8px; display: inline-block;">📷</div></td>
            </tr>`;
        };

        // 1. Exceptional Performances
        const tablePerf = document.getElementById('ach-table-perf');
        if (tablePerf && stats.exceptional_rounds) {
            // Sort chronologically (Conveyor Belt): Timestamp DESC, then Ratio DESC
            const sortedByTimestamp = [...stats.exceptional_rounds].sort((a, b) => {
                const dateDiff = window.parseUTCTimestamp(b.timestamp) - window.parseUTCTimestamp(a.timestamp);
                if (dateDiff !== 0) return dateDiff;
                return b.ratio - a.ratio;
            });
            tablePerf.innerHTML = sortedByTimestamp.map(r => renderAchRow(r, [
                { val: r.performance_value, style: 'font-weight: 800; color: #3b82f6;' },
                { val: r.ratio + 'x', style: 'color: var(--text-70, rgba(var(--text-primary-rgb), 0.7));' },
                { val: r.total_score, style: 'font-weight: 700; color: var(--text-primary);' },
                { val: `<div style="font-size: 0.75rem; color: var(--text-primary);">${r.num_words} words</div><div style="font-size: 0.6rem; color: var(--text-50, rgba(var(--text-primary-rgb), 0.5));">${r.top_word}</div>` },
                { val: dateToShort(parseDate(r.timestamp)), style: 'font-size: 0.75rem; color: var(--text-60, rgba(var(--text-primary-rgb), 0.6));' }
            ])).join('');
        }

        // 2. Winning Rounds
        const tableWins = document.getElementById('ach-table-wins');
        if (tableWins && stats.winning_rounds) {
            // Sort by Score DESC (Impressiveness), then Timestamp DESC
            const sortedWins = [...stats.winning_rounds].sort((a, b) => {
                if (b.total_score !== a.total_score) return b.total_score - a.total_score;
                return window.parseUTCTimestamp(b.timestamp) - window.parseUTCTimestamp(a.timestamp);
            });
            tableWins.innerHTML = sortedWins.map(r => renderAchRow(r, [
                { val: r.total_score, style: 'font-weight: 800; color: #10b981;' },
                { val: r.performance_value, style: 'font-weight: 700; color: var(--text-primary);' },
                { val: r.all_players.length, style: 'color: var(--text-60, rgba(var(--text-primary-rgb), 0.6));' },
                { val: dateToShort(parseDate(r.timestamp)), style: 'font-size: 0.75rem; color: var(--text-60, rgba(var(--text-primary-rgb), 0.6));' }
            ])).join('');
        }

        // 3. Games Played (Recent list - keep as Recency)
        const tableRecent = document.getElementById('ach-table-recent');
        if (tableRecent && stats.recent_rounds) {
            // Sort by Timestamp (True Recency for "Recent" list)
            const sortedRecent = [...stats.recent_rounds].sort((a, b) => window.parseUTCTimestamp(b.timestamp) - window.parseUTCTimestamp(a.timestamp));
            tableRecent.innerHTML = sortedRecent.map(r => renderAchRow(r, [
                { val: r.total_score, style: 'font-weight: 700; color: var(--text-primary);' },
                { val: r.ratio + 'x', style: 'color: var(--text-60, rgba(var(--text-primary-rgb), 0.6)); font-size: 0.75rem;' },
                { val: r.is_win ? '<span style="color:#10b981">WIN</span>' : '<span style="color:var(--text-40, rgba(var(--text-primary-rgb), 0.4))">-</span>', style: 'font-weight: 800;' },
                { val: dateToShort(parseDate(r.timestamp)), style: 'font-size: 0.75rem; color: var(--text-60, rgba(var(--text-primary-rgb), 0.6));' }
            ])).join('');
        }

        // 4. Best Scores
        const tableScores = document.getElementById('ach-table-scores');
        if (tableScores && stats.best_scores) {
            const sortedByScore = [...stats.best_scores].sort((a, b) => b.total_score - a.total_score);
            tableScores.innerHTML = sortedByScore.map(r => renderAchRow(r, [
                { val: r.total_score, style: 'font-weight: 800; color: #d97706;' },
                { val: r.performance_value, style: 'font-weight: 700; color: var(--text-primary);' },
                { val: dateToShort(parseDate(r.timestamp)), style: 'font-size: 0.75rem; color: var(--text-60, rgba(var(--text-primary-rgb), 0.6));' }
            ])).join('');
        }

        // 5. Best Word Counts
        const tableWordCounts = document.getElementById('ach-table-wordcounts');
        if (tableWordCounts && stats.best_word_counts) {
            const sortedByCount = [...stats.best_word_counts].sort((a, b) => b.num_words - a.num_words);
            tableWordCounts.innerHTML = sortedByCount.map(r => renderAchRow(r, [
                { val: r.num_words, style: 'font-weight: 800; color: #8b5cf6;' },
                { val: `${r.avg_len} len | ${r.pct_found || 0}%`, style: 'color: var(--text-70, rgba(var(--text-primary-rgb), 0.7));' },
                { val: dateToShort(parseDate(r.timestamp)), style: 'font-size: 0.75rem; color: var(--text-60, rgba(var(--text-primary-rgb), 0.6));' }
            ])).join('');
        }

        // 5b. Best Percentages
        const tablePcts = document.getElementById('ach-table-pcts');
        if (tablePcts && stats.best_pcts) {
            const sortedByPct = [...stats.best_pcts].sort((a, b) => b.pct_found - a.pct_found);
            tablePcts.innerHTML = sortedByPct.map(r => renderAchRow(r, [
                { val: `${r.pct_found}%`, style: 'font-weight: 800; color: #ef4444;' },
                { val: `Pts: ${r.total_score}`, style: 'color: var(--text-70, rgba(var(--text-primary-rgb), 0.7));' },
                { val: dateToShort(parseDate(r.timestamp)), style: 'font-size: 0.75rem; color: var(--text-60, rgba(var(--text-primary-rgb), 0.6));' }
            ])).join('');
        }

        // 5c. Best Obscure Counts
        const tableObscure = document.getElementById('ach-table-obscure');
        if (tableObscure && stats.best_obscure) {
            const sortedByObscure = [...stats.best_obscure].sort((a, b) => b.obscure_count - a.obscure_count);
            tableObscure.innerHTML = sortedByObscure.map(r => renderAchRow(r, [
                { val: r.obscure_count, style: 'font-weight: 800; color: #3b82f6;' },
                { val: `Pts: ${r.total_score}`, style: 'color: var(--text-70, rgba(var(--text-primary-rgb), 0.7));' },
                { val: dateToShort(parseDate(r.timestamp)), style: 'font-size: 0.75rem; color: var(--text-60, rgba(var(--text-primary-rgb), 0.6));' }
            ])).join('');
        }

        // 6. Best Words (Individual)
        const tableWords = document.getElementById('ach-table-words');
        if (tableWords && stats.best_words) {
            const sortedByPoints = [...stats.best_words].sort((a, b) => b.points - a.points);
            tableWords.innerHTML = sortedByPoints.map(w => {
                const date = new Date(w.timestamp);
                const safeWord = String(w.word || '').replace(/'/g, "\\'");
                return `
                <tr style="border-bottom: 1px solid rgba(var(--text-primary-rgb), 0.05); cursor: pointer; transition: background 0.2s;" 
                    onmouseenter="this.style.background='rgba(var(--text-primary-rgb), 0.04)'" 
                    onmouseleave="this.style.background='transparent'" 
                    onclick="watchRoundHistory('${w.room_id}', ${w.round_number}, true, ${w.game_id || 'null'});">
                    <td style="padding: 10px 15px; font-weight: 800; color: var(--text-primary); text-transform: uppercase;">
                        <span class="clickable-word-link" onclick="event.stopPropagation(); if(window.lookupWord){window.lookupWord('${safeWord}', event);}else if(window.showWordDefinitionPopup){window.showWordDefinitionPopup('${safeWord}', event);}" title="Click to view definition for ${w.word}">${w.word}</span>
                    </td>
                    <td style="padding: 10px 15px; font-weight: 700; color: #d97706;">${w.points}</td>
                    <td style="padding: 10px 15px; color: var(--text-60, rgba(var(--text-primary-rgb), 0.6));">${w.word.length}</td>
                    <td style="padding: 10px 15px; font-size: 0.75rem; color: var(--text-60, rgba(var(--text-primary-rgb), 0.6));">${dateToShort(date)}</td>
                    <td style="padding: 10px 15px; text-align: right;"><div style="background: rgba(var(--text-primary-rgb), 0.06); border: 1px solid rgba(var(--text-primary-rgb), 0.12); border-radius: 6px; padding: 4px 8px; display: inline-block;">📷</div></td>
                </tr>`;
            }).join('');
        }

        function dateToShort(d) {
            return typeof window.formatAppDate === 'function' ? window.formatAppDate(d) : d.toLocaleDateString();
        }

        // Restore or Reset Scroll Position
        if (isOpening || previousScroll === 0) {
            if (card) card.scrollTop = 0;
            const achModal = document.getElementById('room-achievements-modal');
            if (achModal) achModal.scrollTop = 0;
            if (card && typeof card._updateCustomScrollbar === 'function') {
                card._updateCustomScrollbar();
            }
            setTimeout(() => {
                if (card) card.scrollTop = 0;
                if (achModal) achModal.scrollTop = 0;
                if (card && typeof card._updateCustomScrollbar === 'function') {
                    card._updateCustomScrollbar();
                }
            }, 0);
        } else if (card && previousScroll > 0) {
            setTimeout(() => {
                card.scrollTop = previousScroll;
                if (typeof card._updateCustomScrollbar === 'function') {
                    card._updateCustomScrollbar();
                }
            }, 0);
        } else if (card && typeof card._updateCustomScrollbar === 'function') {
            setTimeout(() => {
                card._updateCustomScrollbar();
            }, 50);
        }
}
window.showRoomAchievements = showRoomAchievements;

function showImageLightbox(url, caption = "") {
    if (!url) return;
    const modal = document.getElementById('image-lightbox-modal');
    const img = document.getElementById('image-lightbox-img');
    const captionEl = document.getElementById('image-lightbox-caption');

    if (!modal || !img) return;

    if (!modal._lightboxSetup && typeof setupImageLightbox === 'function') {
        setupImageLightbox();
    }
    if (typeof setupImageLightboxZoom === 'function') setupImageLightboxZoom(modal, img);
    if (typeof img._resetZoom === 'function') img._resetZoom();
    img.src = url;
    if (captionEl) captionEl.innerText = caption;

    modal.classList.remove('hidden');
    modal.classList.add('forced-show');
    modal.style.setProperty('display', 'flex', 'important');
    modal.style.setProperty('z-index', '2147483646', 'important');
}
window.showImageLightbox = showImageLightbox;

// Global Thumbnail Click Delegator:
// When any thumbnail (forum attachment, definition image, preview thumbnail, etc.) is clicked,
// display the enlarged image in front of the active window/modal and prevent bubbling so the
// underlying window stays open.
document.addEventListener('click', (e) => {
    const trigger = e.target.closest('.definition-image, .forum-lightbox-trigger, .reply-preview-thumb, .store-item-image img, .store-banner-showcase-img');
    if (trigger && !trigger.closest('#image-lightbox-modal')) {
        const url = trigger.getAttribute('data-url') || trigger.src;
        if (url) {
            e.preventDefault();
            e.stopPropagation();
            const caption = trigger.getAttribute('data-caption') || trigger.alt || trigger.title || '';
            if (typeof window.showImageLightbox === 'function') {
                window.showImageLightbox(url, caption);
            }
        }
    }
});

function updateProfileFieldCounter(key, text) {
    if (key === 'quote') {
        const counter = document.getElementById('profile-quote-counter');
        if (counter) {
            const raw = text || '';
            const actualText = (raw === 'Enter a personal quote') ? '' : raw;
            const remaining = Math.max(0, 150 - actualText.length);
            counter.textContent = `${remaining} remaining`;
            counter.style.color = (remaining === 0) ? '#f43f5e' : (remaining <= 20 ? '#fbbf24' : '');
        }
    } else if (key === 'description') {
        const counter = document.getElementById('profile-desc-counter');
        if (counter) {
            const raw = text || '';
            const actualText = (raw === 'Add a detailed description about yourself...' || raw.startsWith('Add a\n')) ? '' : raw;
            const remaining = Math.max(0, 10000 - actualText.length);
            counter.textContent = `${remaining} remaining`;
            counter.style.color = (remaining === 0) ? '#f43f5e' : (remaining <= 500 ? '#fbbf24' : '');
        }
    }
}
window.updateProfileFieldCounter = updateProfileFieldCounter;

function syncProfileSaveBarPosition() {
    const saveBar = document.getElementById('profile-save-bar');
    if (!saveBar || saveBar.classList.contains('hidden')) return;
    const hdr = document.querySelector('.header');
    const hdrRectBottom = hdr ? hdr.getBoundingClientRect().bottom : 0;
    const hdrBottom = hdrRectBottom > 0 ? Math.ceil(hdrRectBottom) + 3 : 0;
    saveBar.style.top = hdrBottom + 'px';
}
if (!window._profileSaveBarScrollBound) {
    window._profileSaveBarScrollBound = true;
    window.addEventListener('scroll', syncProfileSaveBarPosition, { passive: true });
    window.addEventListener('resize', syncProfileSaveBarPosition, { passive: true });
}

function setupProfileEditing(isOwner) {
    const saveBar = document.getElementById('profile-save-bar');
    const saveBtn = document.getElementById('profile-save-btn');
    if (saveBar) {
        saveBar.classList.toggle('hidden', !isOwner);
        if (isOwner) {
            requestAnimationFrame(syncProfileSaveBarPosition);
        }
    }
    if (saveBtn && !saveBtn._boundProfileSave) {
        saveBtn._boundProfileSave = true;
        saveBtn.addEventListener('click', () => {
            if (typeof window._flushPendingProfileSaves === 'function') {
                window._flushPendingProfileSaves();
            }
            saveBtn.textContent = 'Saved ✓';
            saveBtn.classList.add('is-saved');
            clearTimeout(saveBtn._savedTimer);
            saveBtn._savedTimer = setTimeout(() => {
                saveBtn.textContent = 'Save';
                saveBtn.classList.remove('is-saved');
            }, 1500);
        });
    }

    const quoteCounter = document.getElementById('profile-quote-counter');
    const descCounter = document.getElementById('profile-desc-counter');

    if (isOwner) {
        if (quoteCounter) quoteCounter.style.display = 'inline-block';
        if (descCounter) descCounter.style.display = 'inline-block';
        const qEl = document.getElementById('profile-quote-val');
        const dEl = document.getElementById('profile-description-val');
        updateProfileFieldCounter('quote', qEl ? qEl.innerText : '');
        updateProfileFieldCounter('description', dEl ? dEl.innerText : '');
    } else {
        if (quoteCounter) quoteCounter.style.display = 'none';
        if (descCounter) descCounter.style.display = 'none';
    }

    const editableFields = [
        { id: 'profile-full-name', key: 'full_name', placeholder: 'Full Name', max: 50 },
        { id: 'profile-age-val', key: 'age', placeholder: 'Age', max: 3 },
        { id: 'profile-gender-val', key: 'gender', placeholder: 'Gender', max: 25 },
        { id: 'profile-location-val', key: 'location', placeholder: 'Location', max: 100 },
        { id: 'profile-quote-val', key: 'quote', placeholder: 'Enter a personal quote', max: 150 },
        { id: 'profile-description-val', key: 'description', placeholder: 'Add a detailed description about yourself...', max: 10000 }
    ];

    editableFields.forEach(field => {
        const el = document.getElementById(field.id);
        if (!el) return;

        if (isOwner) {
            el.contentEditable = "true";
            el.title = "Click to edit";
            el.dataset.placeholder = field.placeholder;

            // Remove existing to avoid double listeners if re-rendered
            const newEl = el.cloneNode(true);
            el.parentNode.replaceChild(newEl, el);

            const checkEmptyState = () => {
                const text = newEl.innerText.trim();
                if (!text || text === field.placeholder) {
                    newEl.classList.add('is-empty');
                } else {
                    newEl.classList.remove('is-empty');
                }
            };
            checkEmptyState();

            let _lastSavedVal = (() => {
                const initRaw = newEl.innerText.trim();
                return (initRaw === field.placeholder ? '' : cleanProfileText(initRaw)).slice(0, field.max);
            })();

            const flushFieldSave = () => {
                const raw = newEl.innerText.trim();
                const cleaned = (raw === field.placeholder ? '' : cleanProfileText(raw)).slice(0, field.max);
                if (cleaned !== _lastSavedVal) {
                    _lastSavedVal = cleaned;
                    saveProfileField(field.key, cleaned);
                }
                return cleaned;
            };
            window._pendingProfileSaveFlushers = window._pendingProfileSaveFlushers || {};
            window._pendingProfileSaveFlushers[field.key] = flushFieldSave;

            newEl.addEventListener('focus', () => {
                if (newEl.innerText.trim() === field.placeholder) {
                    newEl.innerText = '';
                    checkEmptyState();
                }
            });

            newEl.addEventListener('blur', () => {
                const cleaned = flushFieldSave();
                if (!cleaned && (field.key === 'quote' || field.key === 'description')) {
                    newEl.innerText = field.placeholder;
                }
                updateProfileFieldCounter(field.key, cleaned);
                checkEmptyState();
                if (field.key === 'description' && typeof initCustomScrollbarForElement === 'function') {
                    initCustomScrollbarForElement('profile-description-val', 'profile-desc-scrollbar-track', 'profile-desc-scrollbar-thumb');
                }
            });

            newEl.addEventListener('input', () => {
                let current = newEl.innerText;
                if (current.length > field.max) {
                    newEl.innerText = current.slice(0, field.max);
                    const range = document.createRange();
                    const sel = window.getSelection();
                    range.selectNodeContents(newEl);
                    range.collapse(false);
                    sel.removeAllRanges();
                    sel.addRange(range);
                }
                updateProfileFieldCounter(field.key, newEl.innerText.trim() === field.placeholder ? '' : newEl.innerText);
                checkEmptyState();
                if (field.key === 'description' && typeof initCustomScrollbarForElement === 'function') {
                    initCustomScrollbarForElement('profile-description-val', 'profile-desc-scrollbar-track', 'profile-desc-scrollbar-thumb');
                }
            });

            newEl.addEventListener('keydown', (e) => {
                if (e.key === 'Enter') {
                    if (field.key !== 'description') {
                        e.preventDefault();
                        newEl.blur();
                        return;
                    }
                    e.preventDefault();
                    if (document.queryCommandSupported && document.queryCommandSupported('insertLineBreak')) {
                        document.execCommand('insertLineBreak');
                    } else if (document.queryCommandSupported && document.queryCommandSupported('insertText')) {
                        document.execCommand('insertText', false, '\n');
                    } else {
                        const sel = window.getSelection();
                        if (sel && sel.rangeCount > 0) {
                            const range = sel.getRangeAt(0);
                            range.deleteContents();
                            const br = document.createElement('br');
                            range.insertNode(br);
                            range.setStartAfter(br);
                            range.setEndAfter(br);
                            sel.removeAllRanges();
                            sel.addRange(range);
                        }
                    }
                    updateProfileFieldCounter(field.key, newEl.innerText);
                    checkEmptyState();
                    return;
                }
                const isNavOrControl = e.ctrlKey || e.metaKey || ['Backspace', 'Delete', 'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End', 'Tab'].includes(e.key);
                const sel = window.getSelection();
                const hasSelectedText = sel && sel.toString().length > 0;
                if (!isNavOrControl && !hasSelectedText && newEl.innerText.length >= field.max) {
                    e.preventDefault();
                }
            });

            newEl.addEventListener('paste', (e) => {
                e.preventDefault();
                const pasteText = (e.clipboardData || window.clipboardData).getData('text') || '';
                const sel = window.getSelection();
                const selectedLen = sel ? sel.toString().length : 0;
                const currentLen = newEl.innerText.length - selectedLen;
                const allowed = Math.max(0, field.max - currentLen);
                const insertText = pasteText.slice(0, allowed);
                document.execCommand('insertText', false, insertText);
                updateProfileFieldCounter(field.key, newEl.innerText);
            });
        } else {
            el.contentEditable = "false";
            el.title = "";
        }
    });
}

window._flushPendingProfileSaves = function() {
    if (!window._pendingProfileSaveFlushers) return;
    Object.values(window._pendingProfileSaveFlushers).forEach(fn => {
        try { if (typeof fn === 'function') fn(); } catch (e) {}
    });
};

async function saveProfileField(key, value) {
    let maxLen = 100;
    if (key === 'full_name') maxLen = 50;
    else if (key === 'age') maxLen = 3;
    else if (key === 'gender') maxLen = 25;
    else if (key === 'quote') maxLen = 150;
    else if (key === 'description') maxLen = 10000;
    const safeVal = (typeof value === 'string') ? value.slice(0, maxLen) : value;
    try {
        const response = await fetch('/api/profile/update', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            keepalive: true,
            body: JSON.stringify({ [key]: safeVal })
        });
        const data = await response.json();
        if (data.error) {
            console.error("Profile update failed:", data.error);
        }
    } catch (err) {
        console.error("Profile update error:", err);
    }
}

// --- Lists Tool Logic ---

let listsDataLoaded = false;
let currentWordsList = [];
let currentWordsRenderedCount = 0;
let currentWordsType = '';
let currentWordsOrder = 'alphabetical';
const WORDS_PAGE_SIZE = 200; // Smaller chunks for buttery-smooth mobile rendering
let currentProgressiveLoadId = 0;
let listsFetchAbortController = null;
let listsFetchTimeoutId = null; // Module-level so it can be cancelled on re-fetch
let listsShowAll = false;

function isNewWordList(type) {
    return type === 'new_added' || type === 'new_nwl' || type === 'new_csw' || type === 'all_new';
}
window.isNewWordList = isNewWordList;

function formatWordListDate(date) {
    if (!date) return '';
    if (typeof date === 'string') {
        const trimmed = date.trim();
        if (/^\d{2}\/\d{2}\/\d{4}$/.test(trimmed)) return trimmed;
        const m = trimmed.match(/^(\d{4})-(\d{2})-(\d{2})/);
        if (m) return `${m[3]}/${m[2]}/${m[1]}`;
    }
    if (typeof window.formatAppDate === 'function') {
        return window.formatAppDate(date);
    }
    return String(date);
}
window.formatWordListDate = formatWordListDate;

function parseWordDate(dateStr) {
    if (!dateStr || typeof dateStr !== 'string') return 0;
    const trimmed = dateStr.trim();
    const parts = trimmed.split('/');
    if (parts.length === 3) {
        return new Date(parseInt(parts[2], 10), parseInt(parts[1], 10) - 1, parseInt(parts[0], 10)).getTime();
    }
    const dashParts = trimmed.split('-');
    if (dashParts.length === 3) {
        return new Date(parseInt(dashParts[0], 10), parseInt(dashParts[1], 10) - 1, parseInt(dashParts[2], 10)).getTime();
    }
    return 0;
}
window.parseWordDate = parseWordDate;

function sortNewWordsList(arr, order, preserveWithinDate = false) {
    if (!arr || !arr.length) return [];
    const byDate = new Map();
    for (const item of arr) {
        const dStr = (typeof item === 'object' && item !== null && item.date) ? String(item.date).trim() : '';
        if (!byDate.has(dStr)) {
            byDate.set(dStr, []);
        }
        byDate.get(dStr).push(item);
    }

    const sortedDates = Array.from(byDate.keys()).sort((a, b) => {
        return parseWordDate(b) - parseWordDate(a);
    });

    const result = [];
    for (const d of sortedDates) {
        let group = [...byDate.get(d)];
        if (order === 'random') {
            for (let i = group.length - 1; i > 0; i--) {
                const j = Math.floor(Math.random() * (i + 1));
                const temp = group[i];
                group[i] = group[j];
                group[j] = temp;
            }
        } else if (!preserveWithinDate) {
            group.sort((a, b) => {
                const wordA = (typeof a === 'object' && a !== null) ? (a.word || '') : String(a);
                const wordB = (typeof b === 'object' && b !== null) ? (b.word || '') : String(b);
                return wordA.localeCompare(wordB);
            });
        }
        result.push(...group);
    }
    return result;
}
window.sortNewWordsList = sortNewWordsList;

function sortWordsAlphabetical(arr) {
    if (!arr || !arr.length) return [];
    if (typeof arr[0] === 'object' && arr[0] !== null && 'date' in arr[0]) {
        return sortNewWordsList(arr, 'alphabetical');
    }
    const copy = [...arr];
    copy.sort((a, b) => {
        const wordA = (typeof a === 'object' && a !== null) ? (a.word || '') : String(a);
        const wordB = (typeof b === 'object' && b !== null) ? (b.word || '') : String(b);
        return wordA.localeCompare(wordB);
    });
    return copy;
}
window.sortWordsAlphabetical = sortWordsAlphabetical;

function shuffleWordsArray(arr) {
    if (!arr || !arr.length) return [];
    if (typeof arr[0] === 'object' && arr[0] !== null && 'date' in arr[0]) {
        return sortNewWordsList(arr, 'random');
    }
    const copy = [...arr];
    for (let i = copy.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        const temp = copy[i];
        copy[i] = copy[j];
        copy[j] = temp;
    }
    return copy;
}
window.shuffleWordsArray = shuffleWordsArray;

function startProgressiveRendering() {
    const loadId = ++currentProgressiveLoadId;
    
    function renderChunk() {
        if (loadId !== currentProgressiveLoadId) return;
        const maxAllowed = listsShowAll ? Infinity : 10000;
        if (currentWordsRenderedCount >= Math.min(currentWordsList.length, maxAllowed)) {
            if ((currentWordsList.length > maxAllowed || window.listsServerTruncated) && !document.getElementById('list-truncation-notice')) {
                const scrollArea = document.getElementById('main-list-results');
                if (scrollArea) {
                    let noticeHtml = '';
                    const viewFullListSpan = `<span role="button" tabindex="0" class="view-full-list-link" style="text-decoration: underline; cursor: pointer;" onclick="if(window.openFullListModal)window.openFullListModal();">“View Full List”</span>`;
                    if (window.listsServerTruncated) {
                        noticeHtml = `
                            <div id="list-truncation-notice" style="padding: 15px; text-align: center; color: #ffb703; font-weight: 500; border-top: 1px dashed rgba(255, 255, 255, 0.1); margin-top: 10px;">
                                ⚠️ Showing the first 10,000 words. Please select the parameters above for more words and/or use ${viewFullListSpan}
                            </div>
                        `;
                    } else {
                        noticeHtml = `
                            <div id="list-truncation-notice" style="padding: 15px; text-align: center; color: #ffb703; font-weight: 500; border-top: 1px dashed rgba(255, 255, 255, 0.1); margin-top: 10px;">
                                ⚠️ Showing the first 10,000 words. Please select the parameters above for more words and/or use ${viewFullListSpan}<br>
                                <span style="font-size: 0.82rem; opacity: 0.8; font-weight: normal; display: inline-block; margin-top: 6px;">
                                    <button id="show-all-words-btn" style="background: rgba(255, 183, 3, 0.15); border: 1px solid #ffb703; color: #ffb703; padding: 4px 10px; border-radius: 4px; cursor: pointer; font-size: 0.8rem; font-weight: 600; margin-left: 5px; transition: all 0.2s;" onmouseover="this.style.background='rgba(255, 183, 3, 0.3)'" onmouseout="this.style.background='rgba(255, 183, 3, 0.15)'">Load All ${currentWordsList.length.toLocaleString()} Words</button>
                                </span>
                            </div>
                        `;
                    }
                    scrollArea.insertAdjacentHTML('beforeend', noticeHtml);
                    const btn = document.getElementById('show-all-words-btn');
                    if (btn) {
                        btn.onclick = () => {
                            listsShowAll = true;
                            const notice = document.getElementById('list-truncation-notice');
                            if (notice) notice.remove();
                            startProgressiveRendering();
                        };
                    }
                }
            }
            return;
        }
        
        renderNextWordsPage();
        setTimeout(renderChunk, 100);
    }
    
    renderChunk();
}

function renderNextWordsPage() {
    const scrollArea = document.getElementById('main-list-results');
    if (!scrollArea || currentWordsRenderedCount >= currentWordsList.length) return;

    const maxAllowed = listsShowAll ? Infinity : 10000;
    if (currentWordsRenderedCount >= maxAllowed) {
        if (!document.getElementById('list-truncation-notice')) {
            let noticeHtml = '';
            const viewFullListSpan = `<span role="button" tabindex="0" class="view-full-list-link" style="text-decoration: underline; cursor: pointer;" onclick="if(window.openFullListModal)window.openFullListModal();">“View Full List”</span>`;
            if (window.listsServerTruncated) {
                noticeHtml = `
                    <div id="list-truncation-notice" style="padding: 15px; text-align: center; color: #ffb703; font-weight: 500; border-top: 1px dashed rgba(255, 255, 255, 0.1); margin-top: 10px;">
                        ⚠️ Showing the first 10,000 words. Please select the parameters above for more words and/or use ${viewFullListSpan}
                    </div>
                `;
            } else {
                noticeHtml = `
                    <div id="list-truncation-notice" style="padding: 15px; text-align: center; color: #ffb703; font-weight: 500; border-top: 1px dashed rgba(255, 255, 255, 0.1); margin-top: 10px;">
                        ⚠️ Showing the first 10,000 words. Please select the parameters above for more words and/or use ${viewFullListSpan}<br>
                        <span style="font-size: 0.82rem; opacity: 0.8; font-weight: normal; display: inline-block; margin-top: 6px;">
                            <button id="show-all-words-btn" style="background: rgba(255, 183, 3, 0.15); border: 1px solid #ffb703; color: #ffb703; padding: 4px 10px; border-radius: 4px; cursor: pointer; font-size: 0.8rem; font-weight: 600; margin-left: 5px; transition: all 0.2s;" onmouseover="this.style.background='rgba(255, 183, 3, 0.3)'" onmouseout="this.style.background='rgba(255, 183, 3, 0.15)'">Load All ${currentWordsList.length.toLocaleString()} Words</button>
                        </span>
                    </div>
                `;
            }
            scrollArea.insertAdjacentHTML('beforeend', noticeHtml);
            const btn = document.getElementById('show-all-words-btn');
            if (btn) {
                btn.onclick = () => {
                    listsShowAll = true;
                    const notice = document.getElementById('list-truncation-notice');
                    if (notice) notice.remove();
                    startProgressiveRendering();
                };
            }
        }
        return;
    }

    const nextPageWords = currentWordsList.slice(
        currentWordsRenderedCount,
        Math.min(currentWordsRenderedCount + WORDS_PAGE_SIZE, maxAllowed)
    );

    let html = '';
    const isLikelihoodMode = (typeof currentWordsOrder !== 'undefined' && currentWordsOrder === 'likelihood') || (currentWordsType && currentWordsType.includes('likelihood'));
    if (isLikelihoodMode) {
        html = nextPageWords.map(item => {
            const word = (typeof item === 'object' && item !== null) ? item.word : item;
            const score = (typeof item === 'object' && item !== null && item.score !== undefined) ? item.score : '';
            return `
            <div class="list-item">
                <span class="likelihood-score">${score}</span> <span class="clickable-word-link" onclick="window.lookupWord('${word}', event)">${word}</span>
            </div>
        `;
        }).join('');
    } else if (isNewWordList(currentWordsType)) {
        const isMod = window.currentUserIsMod;
        html = nextPageWords.map(item => {
            const word = typeof item === 'object' && item !== null ? item.word : item;
            const date = typeof item === 'object' && item !== null ? formatWordListDate(item.date) : '';
            return `
                <div class="list-item${currentWordsType === 'new_added' ? ' added-word' : ''}" style="display: flex; justify-content: space-between; align-items: center;">
                    <span class="clickable-word-link" onclick="window.lookupWord('${word}', event)">${word}</span>
                    <span style="display: flex; align-items: center; gap: 8px;">
                        ${date ? `<span class="new-word-date">${date}</span>` : ''}
                        ${(isMod && currentWordsType === 'new_added') ? `<button onclick="removeAddedWordFromTools('${word}', this)" style="background:none; border:none; color:#f43f5e; cursor:pointer; font-weight:bold; padding:0 5px;" title="Remove">&times;</button>` : ''}
                    </span>
                </div>
            `;
        }).join('');
    } else if (currentWordsType === 'added') {
        const isMod = window.currentUserIsMod;
        html = nextPageWords.map(w => `
            <div class="list-item added-word" style="display: flex; justify-content: space-between; align-items: center;">
                <span class="clickable-word-link" onclick="window.lookupWord('${w}', event)">${w}</span>
                ${isMod ? `<button onclick="removeAddedWordFromTools('${w}', this)" style="background:none; border:none; color:#f43f5e; cursor:pointer; font-weight:bold; padding:0 5px;" title="Remove">&times;</button>` : ''}
            </div>
        `).join('');
    } else {
        html = nextPageWords.map(w => `<div class="list-item"><span class="clickable-word-link" onclick="window.lookupWord('${w}', event)">${w}</span></div>`).join('');
    }

    if (currentWordsRenderedCount === 0) {
        scrollArea.innerHTML = html;
        scrollArea.scrollTop = 0;
    } else {
        scrollArea.insertAdjacentHTML('beforeend', html);
    }

    currentWordsRenderedCount += nextPageWords.length;
}

function setupListsTool() {
    const modeSelect = document.getElementById('list-letter-mode-filter');
    const allOpt = document.getElementById('list-start-all-option');
    if (modeSelect && !modeSelect._modeSyncBound) {
        modeSelect._modeSyncBound = true;
        const syncDefaultLabel = () => {
            if (allOpt) {
                allOpt.textContent = (modeSelect.value === 'contains') ? 'Any' : 'All';
            }
        };
        modeSelect.addEventListener('change', syncDefaultLabel);
        syncDefaultLabel();
    }

    const updateBtn = document.getElementById('list-update-btn');
    if (updateBtn) {
        updateBtn.addEventListener('click', () => {
            listsDataLoaded = false; // Force refresh
            if (window._cachedFullWordLists) window._cachedFullWordLists = {};
            fetchListsData();
        });
    }

    const mainListEl = document.getElementById('main-list-results');
    if (mainListEl) {
        mainListEl.addEventListener('selectstart', (e) => e.preventDefault());
        mainListEl.addEventListener('dragstart', (e) => e.preventDefault());
    }

    const listsContEl = document.getElementById('lists-container');
    if (listsContEl) {
        listsContEl.addEventListener('selectstart', (e) => e.preventDefault());
        listsContEl.addEventListener('dragstart', (e) => e.preventDefault());
    }

    function scrollListsToTopOptions() {
        const scrollArea = document.getElementById('main-list-results');
        if (scrollArea) {
            scrollArea.scrollTo({ top: 0, behavior: 'smooth' });
        }
        const listsPane = document.getElementById('tool-lists');
        if (listsPane) {
            listsPane.scrollTo({ top: 0, behavior: 'smooth' });
        }
        const toolsContent = document.querySelector('.tools-content');
        if (toolsContent) {
            toolsContent.scrollTo({ top: 0, behavior: 'smooth' });
        }
    }

// --- View Full List Modal & Dynamic Incremental Word Loading ---
window.isFullListLoading = false;
var _fullListAllWords = [];
var _fullListRenderedStart = 0;
var _fullListRenderedEnd = 0;
const FULL_LIST_INITIAL_BATCH = 350; // Initial batch of words rendered on open / jump
const FULL_LIST_CHUNK_SIZE = 150;     // Words appended/prepended as user scrolls
const FULL_LIST_MAX_DOM = 3000;       // Maximum items retained in DOM to preserve 60fps
var _isGrowingFullList = false;
let _currentFullListJumpedWord = null;

function showFullListToast(msg, isError = false) {
    const toast = document.getElementById('full-list-jump-toast');
    if (!toast) return;
    toast.textContent = msg;
    toast.style.borderColor = isError ? 'rgba(244, 63, 94, 0.6)' : 'rgba(167, 139, 250, 0.6)';
    toast.style.color = isError ? '#fca5a5' : '#e9d5ff';
    toast.style.display = 'block';
    toast.style.opacity = '1';
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => {
        toast.style.opacity = '0';
        setTimeout(() => { toast.style.display = 'none'; }, 200);
    }, 2800);
}
window.showFullListToast = showFullListToast;

function generateFullListItemsHtml(slice) {
    if (!slice || slice.length === 0) return '';
    const wordType = (typeof currentWordsType !== 'undefined' ? currentWordsType : 'nwl');
    const wordOrder = (typeof currentWordsOrder !== 'undefined' ? currentWordsOrder : 'alphabetical');
    if (wordOrder === 'likelihood' || (wordType && wordType.includes('likelihood'))) {
        return slice.map(item => {
            const word = (typeof item === 'object' && item !== null) ? item.word : item;
            const score = (typeof item === 'object' && item !== null && item.score !== undefined) ? item.score : '';
            const isMatch = (_currentFullListJumpedWord && word.toUpperCase() === _currentFullListJumpedWord);
            const extraClass = isMatch ? ' jump-target-highlight' : '';
            return `<span class="full-list-item${extraClass}" data-word="${word}"><span class="likelihood-score">${score}</span> <span class="clickable-word-link" onclick="window.lookupWord('${word}', event)">${word}</span></span>`;
        }).join('');
    } else if (isNewWordList(wordType)) {
        return slice.map(item => {
            const word = typeof item === 'object' && item !== null ? item.word : item;
            const date = typeof item === 'object' && item !== null ? formatWordListDate(item.date) : '';
            const isMatch = (_currentFullListJumpedWord && word.toUpperCase() === _currentFullListJumpedWord);
            const extraClass = isMatch ? ' jump-target-highlight' : '';
            return `<span class="full-list-item${extraClass}" data-word="${word}"><span class="clickable-word-link" onclick="window.lookupWord('${word}', event)">${word}</span>${date ? ` <span class="new-word-date">${date}</span>` : ''}</span>`;
        }).join('');
    } else {
        return slice.map(w => {
            const isMatch = (_currentFullListJumpedWord && w.toUpperCase() === _currentFullListJumpedWord);
            const extraClass = isMatch ? ' jump-target-highlight' : '';
            return `<span class="full-list-item${extraClass}" data-word="${w}"><span class="clickable-word-link" onclick="window.lookupWord('${w}', event)">${w}</span></span>`;
        }).join('');
    }
}
window.generateFullListItemsHtml = generateFullListItemsHtml;

function appendNextFullListBatch() {
    const resultsEl = document.getElementById('full-list-modal-results');
    if (_isGrowingFullList || !resultsEl || !_fullListAllWords || _fullListRenderedEnd >= _fullListAllWords.length) {
        return false;
    }
    _isGrowingFullList = true;

    const total = _fullListAllWords.length;
    const nextEnd = Math.min(total, _fullListRenderedEnd + FULL_LIST_CHUNK_SIZE);
    if (nextEnd <= _fullListRenderedEnd) {
        _isGrowingFullList = false;
        return false;
    }

    const slice = _fullListAllWords.slice(_fullListRenderedEnd, nextEnd);
    const html = generateFullListItemsHtml(slice);
    resultsEl.insertAdjacentHTML('beforeend', html);
    _fullListRenderedEnd = nextEnd;

    // Smooth buffer management: trim from top only if DOM exceeds MAX_DOM
    if (_fullListRenderedEnd - _fullListRenderedStart > FULL_LIST_MAX_DOM) {
        const trimCount = FULL_LIST_CHUNK_SIZE;
        const anchor = resultsEl.children[trimCount];
        if (anchor) {
            const anchorTopBefore = anchor.getBoundingClientRect().top;
            for (let i = 0; i < trimCount; i++) {
                if (resultsEl.firstElementChild) resultsEl.firstElementChild.remove();
            }
            const anchorTopAfter = anchor.getBoundingClientRect().top;
            resultsEl.scrollTop += (anchorTopAfter - anchorTopBefore);
            _fullListRenderedStart += trimCount;
        }
    }

    updateFullListVirtualScrollbar();
    _isGrowingFullList = false;
    return true;
}

function prependPrevFullListBatch() {
    const resultsEl = document.getElementById('full-list-modal-results');
    if (_isGrowingFullList || !resultsEl || !_fullListAllWords || _fullListRenderedStart <= 0) {
        return false;
    }
    _isGrowingFullList = true;

    const prevStart = Math.max(0, _fullListRenderedStart - FULL_LIST_CHUNK_SIZE);
    if (prevStart >= _fullListRenderedStart) {
        _isGrowingFullList = false;
        return false;
    }

    const slice = _fullListAllWords.slice(prevStart, _fullListRenderedStart);
    const html = generateFullListItemsHtml(slice);

    const oldScrollHeight = resultsEl.scrollHeight;
    const oldScrollTop = resultsEl.scrollTop;

    resultsEl.insertAdjacentHTML('afterbegin', html);
    _fullListRenderedStart = prevStart;

    const heightDiff = resultsEl.scrollHeight - oldScrollHeight;
    resultsEl.scrollTop = oldScrollTop + heightDiff;

    // Smooth buffer management: trim from bottom only if DOM exceeds MAX_DOM
    if (_fullListRenderedEnd - _fullListRenderedStart > FULL_LIST_MAX_DOM) {
        const trimCount = FULL_LIST_CHUNK_SIZE;
        for (let i = 0; i < trimCount; i++) {
            if (resultsEl.lastElementChild) resultsEl.lastElementChild.remove();
        }
        _fullListRenderedEnd -= trimCount;
    }

    updateFullListVirtualScrollbar();
    _isGrowingFullList = false;
    return true;
}

function renderFullListInitial(startIndex, targetWordToHighlight = null) {
    const resultsEl = document.getElementById('full-list-modal-results');
    const countEl = document.getElementById('full-list-modal-count');
    if (!resultsEl) return;

    if (!_fullListAllWords || _fullListAllWords.length === 0) {
        resultsEl.innerHTML = '<div style="padding: 40px; text-align: center; color: rgba(255,255,255,0.6); font-size: 1rem; width: 100%;">No words found matching these filters.</div>';
        if (countEl) countEl.textContent = '0 words';
        updateFullListVirtualScrollbar();
        return;
    }

    const total = _fullListAllWords.length;
    const clampedStart = Math.max(0, Math.min(Math.max(0, total - FULL_LIST_INITIAL_BATCH), startIndex));
    const clampedEnd = Math.min(total, clampedStart + FULL_LIST_INITIAL_BATCH);

    _fullListRenderedStart = clampedStart;
    _fullListRenderedEnd = clampedEnd;

    const slice = _fullListAllWords.slice(clampedStart, clampedEnd);
    resultsEl.innerHTML = generateFullListItemsHtml(slice);

    if (countEl) {
        countEl.textContent = `Showing ${total.toLocaleString()} words`;
    }

    updateFullListVirtualScrollbar();

    if (targetWordToHighlight) {
        requestAnimationFrame(() => {
            let targetEl = null;
            try {
                targetEl = resultsEl.querySelector(`.full-list-item[data-word="${CSS.escape(targetWordToHighlight)}"]`);
            } catch (e) {}

            if (targetEl) {
                const targetTop = targetEl.offsetTop - (resultsEl.clientHeight / 2) + (targetEl.clientHeight / 2);
                resultsEl.scrollTop = Math.max(0, targetTop);
                targetEl.classList.add('jump-target-pulse');
                setTimeout(() => { targetEl.classList.remove('jump-target-pulse'); }, 2500);
            }
        });
    } else {
        resultsEl.scrollTop = 0;
    }
}
window.renderFullListWindow = renderFullListInitial;
window.renderFullListInitial = renderFullListInitial;

function updateFullListVirtualScrollbar() {
    const track = document.getElementById('full-list-scrollbar-track');
    const thumb = document.getElementById('full-list-scrollbar-thumb');
    const resultsEl = document.getElementById('full-list-modal-results');
    if (!track || !thumb || !resultsEl || !_fullListAllWords || _fullListAllWords.length === 0) {
        if (track) track.style.display = 'none';
        return;
    }

    const total = _fullListAllWords.length;
    const scrollHeight = resultsEl.scrollHeight;
    const clientHeight = resultsEl.clientHeight;

    if (scrollHeight <= clientHeight + 2 || clientHeight <= 0) {
        track.style.display = 'none';
        return;
    }
    track.style.display = 'block';

    const trackHeight = track.clientHeight || clientHeight || 400;
    const renderedSpan = Math.max(1, _fullListRenderedEnd - _fullListRenderedStart);

    let ratio;
    if (renderedSpan >= total) {
        ratio = clientHeight / Math.max(1, scrollHeight);
    } else {
        const domRatio = clientHeight / Math.max(1, scrollHeight);
        ratio = domRatio * (renderedSpan / total);
    }
    ratio = Math.max(0.06, Math.min(0.85, ratio));
    const thumbHeight = Math.max(36, Math.min(trackHeight * 0.85, trackHeight * ratio));
    thumb.style.height = `${thumbHeight}px`;

    const maxThumbTop = Math.max(0, trackHeight - thumbHeight);
    const maxScrollTop = Math.max(1, scrollHeight - clientHeight);

    let overallProgress = 0;
    if (renderedSpan >= total) {
        overallProgress = Math.min(1, Math.max(0, resultsEl.scrollTop / maxScrollTop));
    } else {
        const internalProgress = Math.min(1, Math.max(0, resultsEl.scrollTop / maxScrollTop));
        const currentWordIndex = _fullListRenderedStart + (internalProgress * renderedSpan);
        overallProgress = Math.min(1, Math.max(0, currentWordIndex / total));
    }
    const thumbTop = overallProgress * maxThumbTop;

    thumb.style.top = `${thumbTop}px`;
    thumb.style.setProperty('top', `${thumbTop}px`, 'important');
}

let _fullListScrollbarInitialized = false;
function initFullListVirtualScrollbar() {
    const results = document.getElementById('full-list-modal-results');
    const track = document.getElementById('full-list-scrollbar-track');
    const thumb = document.getElementById('full-list-scrollbar-thumb');
    if (!results || !track || !thumb) return;

    updateFullListVirtualScrollbar();

    if (_fullListScrollbarInitialized) return;
    _fullListScrollbarInitialized = true;

    let isDragging = false;
    let startY = 0;
    let startThumbTop = 0;
    let _dragRafId = null;

    function applyDragPosition(clientY) {
        if (!_fullListAllWords || _fullListAllWords.length === 0) return;
        const total = _fullListAllWords.length;
        const trackHeight = track.clientHeight || results.clientHeight || 400;
        const thumbHeight = thumb.offsetHeight || 36;
        const maxThumbTop = Math.max(0, trackHeight - thumbHeight);
        if (maxThumbTop <= 0) return;

        const deltaY = clientY - startY;
        let newThumbTop = Math.max(0, Math.min(maxThumbTop, startThumbTop + deltaY));

        thumb.style.top = `${newThumbTop}px`;
        thumb.style.setProperty('top', `${newThumbTop}px`, 'important');

        const progress = newThumbTop / maxThumbTop;
        const renderedSpan = Math.max(1, _fullListRenderedEnd - _fullListRenderedStart);

        if (renderedSpan >= total) {
            if (_dragRafId) cancelAnimationFrame(_dragRafId);
            const maxScrollTop = Math.max(0, results.scrollHeight - results.clientHeight);
            results.scrollTop = progress * maxScrollTop;
            return;
        }

        // At the very bottom, anchor to the last word so ZZZ is always visible
        const targetIndex = progress >= 1 ? total - 1 : Math.floor(progress * total);

        if (_dragRafId) cancelAnimationFrame(_dragRafId);
        _dragRafId = requestAnimationFrame(() => {
            _dragRafId = null;
            // At bottom: render the last batch ending at the final word, then scroll to bottom
            const start = progress >= 1
                ? Math.max(0, total - FULL_LIST_INITIAL_BATCH)
                : Math.max(0, targetIndex - Math.floor(FULL_LIST_INITIAL_BATCH / 2));
            renderFullListInitial(start);
            if (progress >= 1) {
                requestAnimationFrame(() => {
                    const r = document.getElementById('full-list-modal-results');
                    if (r) r.scrollTop = r.scrollHeight;
                });
            }
        });
    }

    function getClientY(e) {
        if (e.touches && e.touches.length > 0) return e.touches[0].clientY;
        if (e.changedTouches && e.changedTouches.length > 0) return e.changedTouches[0].clientY;
        return e.clientY;
    }

    function onPointerMove(e) {
        if (!isDragging) return;
        applyDragPosition(getClientY(e));
        if (e.cancelable !== false) e.preventDefault();
    }

    function onPointerUp(e) {
        if (isDragging) {
            isDragging = false;
            thumb.classList.remove('dragging');
            document.body.style.userSelect = '';
            try {
                if (e.pointerId && thumb.hasPointerCapture && thumb.hasPointerCapture(e.pointerId)) {
                    thumb.releasePointerCapture(e.pointerId);
                }
            } catch (_) {}
            window.removeEventListener('pointermove', onPointerMove);
            window.removeEventListener('pointerup', onPointerUp);
            window.removeEventListener('pointercancel', onPointerUp);
            window.removeEventListener('touchmove', onPointerMove);
            window.removeEventListener('touchend', onPointerUp);
            window.removeEventListener('touchcancel', onPointerUp);
            window.removeEventListener('mousemove', onPointerMove);
            window.removeEventListener('mouseup', onPointerUp);
        }
    }

    function onPointerDown(e) {
        isDragging = true;
        thumb.classList.add('dragging');
        startY = getClientY(e);
        startThumbTop = parseFloat(thumb.style.top) || 0;
        document.body.style.userSelect = 'none';

        try {
            if (e.pointerId && thumb.setPointerCapture) {
                thumb.setPointerCapture(e.pointerId);
            }
        } catch (_) {}

        window.addEventListener('pointermove', onPointerMove, { passive: false });
        window.addEventListener('pointerup', onPointerUp);
        window.addEventListener('pointercancel', onPointerUp);
        window.addEventListener('touchmove', onPointerMove, { passive: false });
        window.addEventListener('touchend', onPointerUp);
        window.addEventListener('touchcancel', onPointerUp);
        window.addEventListener('mousemove', onPointerMove);
        window.addEventListener('mouseup', onPointerUp);

        if (e.cancelable !== false) e.preventDefault();
    }

    thumb.addEventListener('pointerdown', onPointerDown);
    thumb.addEventListener('touchstart', onPointerDown, { passive: false });
    thumb.addEventListener('mousedown', onPointerDown);

    track.addEventListener('pointerdown', (e) => {
        if (e.target === thumb) return;
        const rect = track.getBoundingClientRect();
        const clickY = getClientY(e) - rect.top;
        const trackHeight = track.clientHeight || results.clientHeight || 400;
        const thumbHeight = thumb.offsetHeight || 36;
        const maxThumbTop = Math.max(0, trackHeight - thumbHeight);
        const targetThumbTop = Math.max(0, Math.min(maxThumbTop, clickY - thumbHeight / 2));
        thumb.style.top = `${targetThumbTop}px`;
        thumb.style.setProperty('top', `${targetThumbTop}px`, 'important');
        onPointerDown(e);
        applyDragPosition(getClientY(e));
    });

    if (window.ResizeObserver) {
        const ro = new ResizeObserver(() => {
            if (!isDragging) updateFullListVirtualScrollbar();
        });
        ro.observe(results);
    } else {
        window.addEventListener('resize', () => {
            if (!isDragging) updateFullListVirtualScrollbar();
        }, { passive: true });
    }

    // Smooth continuous window pagination with animation frame throttling
    let _scrollRafId = null;
    function checkAndGrowList() {
        if (isDragging || _isGrowingFullList) return;
        if (!_fullListAllWords || _fullListAllWords.length === 0) return;

        const scrollHeight = results.scrollHeight;
        const scrollTop = results.scrollTop;
        const clientHeight = results.clientHeight;
        const total = _fullListAllWords.length;

        // Approaching bottom -> grow downwards bit by bit smoothly
        if (scrollTop + clientHeight >= scrollHeight - 350 && _fullListRenderedEnd < total) {
            appendNextFullListBatch();
        }
        // Approaching top -> grow upwards bit by bit smoothly (if jumped or scrolled up)
        else if (scrollTop <= 300 && _fullListRenderedStart > 0) {
            prependPrevFullListBatch();
        }
    }

    results.addEventListener('scroll', () => {
        if (isDragging || _isGrowingFullList) return;
        updateFullListVirtualScrollbar();

        if (_scrollRafId) return;
        _scrollRafId = requestAnimationFrame(() => {
            _scrollRafId = null;
            checkAndGrowList();
        });
    }, { passive: true });

    // Wheel listener safety: guarantees continuous scrolling if user scrolls fast or at container boundaries
    results.addEventListener('wheel', (e) => {
        if (isDragging || _isGrowingFullList || !_fullListAllWords || _fullListAllWords.length === 0) return;
        const total = _fullListAllWords.length;

        if (e.deltaY > 0 && (results.scrollTop + results.clientHeight >= results.scrollHeight - 60) && _fullListRenderedEnd < total) {
            appendNextFullListBatch();
        } else if (e.deltaY < 0 && results.scrollTop <= 60 && _fullListRenderedStart > 0) {
            prependPrevFullListBatch();
        }
    }, { passive: true });

    // Touch swipe listener safety: ensures mobile continuous swiping never deadlocks
    let _touchStartY = 0;
    results.addEventListener('touchstart', (e) => {
        if (e.touches && e.touches.length > 0) _touchStartY = e.touches[0].clientY;
    }, { passive: true });

    results.addEventListener('touchmove', (e) => {
        if (isDragging || _isGrowingFullList || !_fullListAllWords || _fullListAllWords.length === 0) return;
        if (!e.touches || e.touches.length === 0) return;
        const currentY = e.touches[0].clientY;
        const deltaY = _touchStartY - currentY; // positive = swipe up = scroll down
        const total = _fullListAllWords.length;

        if (deltaY > 10 && (results.scrollTop + results.clientHeight >= results.scrollHeight - 60) && _fullListRenderedEnd < total) {
            _touchStartY = currentY;
            appendNextFullListBatch();
        } else if (deltaY < -10 && results.scrollTop <= 60 && _fullListRenderedStart > 0) {
            _touchStartY = currentY;
            prependPrevFullListBatch();
        }
    }, { passive: true });
}

function handleFullListWordJump() {
    const input = document.getElementById('full-list-jump-input');
    if (!input) return;
    const query = input.value.trim().toUpperCase();
    input.blur();
    if (!query) return;

    if (!_fullListAllWords || _fullListAllWords.length === 0) {
        _fullListAllWords = (typeof currentWordsList !== 'undefined' && currentWordsList) ? currentWordsList : [];
    }

    const total = _fullListAllWords.length;
    let targetIdx = -1;
    const wordType = (typeof currentWordsType !== 'undefined' ? currentWordsType : 'nwl');
    const orderSelect = document.getElementById('list-order-filter');
    const isNonAlphaOrder = orderSelect ? (orderSelect.value === 'random' || orderSelect.value === 'likelihood') : false;
    if (isNonAlphaOrder || (wordType && (wordType.includes('likelihood') || isNewWordList(wordType)))) {
        targetIdx = _fullListAllWords.findIndex(item => (typeof item === 'object' && item !== null ? item.word : item).toUpperCase() === query);
    } else {
        // High-speed binary search for 300,000+ words
        let low = 0;
        let high = total - 1;
        while (low <= high) {
            const mid = (low + high) >> 1;
            const w = (typeof _fullListAllWords[mid] === 'object' ? _fullListAllWords[mid].word : _fullListAllWords[mid]).toUpperCase();
            if (w === query) {
                targetIdx = mid;
                break;
            }
            if (w < query) low = mid + 1;
            else high = mid - 1;
        }
    }

    if (targetIdx === -1) {
        showFullListToast(`"${query}" was not found in this list.`, true);
        return;
    }

    // Center window around target word with equal runway above and below
    const halfBatch = Math.floor(FULL_LIST_INITIAL_BATCH / 2);
    const targetStart = Math.max(0, targetIdx - halfBatch);
    _currentFullListJumpedWord = query;
    renderFullListInitial(targetStart, query);
}
window.handleFullListWordJump = handleFullListWordJump;

function restoreOrRenderFullList(currentFilterKey) {
    const results = document.getElementById('full-list-modal-results');
    const hasSavedPlacement = (window._savedFullListFilterKey === currentFilterKey) &&
        (typeof window._savedFullListRenderedStart === 'number' || window._savedFullListWord);

    if (hasSavedPlacement) {
        let startIdx = 0;
        let wordToCenter = window._savedFullListWord || null;

        if (wordToCenter && _fullListAllWords && _fullListAllWords.length > 0) {
            const query = wordToCenter.toUpperCase();
            let foundIdx = -1;
            const wordType = (typeof currentWordsType !== 'undefined' ? currentWordsType : 'nwl');
            const orderSelect = document.getElementById('list-order-filter');
            const isRandomOrder = orderSelect ? (orderSelect.value === 'random') : false;
            if (isRandomOrder || (wordType && (wordType.includes('likelihood') || isNewWordList(wordType)))) {
                foundIdx = _fullListAllWords.findIndex(item => (typeof item === 'object' && item !== null ? item.word : item).toUpperCase() === query);
            } else {
                let low = 0, high = _fullListAllWords.length - 1;
                while (low <= high) {
                    const mid = (low + high) >> 1;
                    const w = (typeof _fullListAllWords[mid] === 'object' ? _fullListAllWords[mid].word : _fullListAllWords[mid]).toUpperCase();
                    if (w === query) { foundIdx = mid; break; }
                    if (w < query) low = mid + 1; else high = mid - 1;
                }
            }
            if (foundIdx !== -1) {
                const halfBatch = Math.floor(FULL_LIST_INITIAL_BATCH / 2);
                startIdx = Math.max(0, foundIdx - halfBatch);
            } else if (typeof window._savedFullListRenderedStart === 'number') {
                startIdx = window._savedFullListRenderedStart;
            }
        } else if (typeof window._savedFullListRenderedStart === 'number') {
            startIdx = window._savedFullListRenderedStart;
        }

        renderFullListInitial(startIdx, wordToCenter);

        if (typeof window._savedFullListScrollTop === 'number' && !wordToCenter && results) {
            const savedScroll = window._savedFullListScrollTop;
            requestAnimationFrame(() => {
                results.scrollTop = savedScroll;
                updateFullListVirtualScrollbar();
            });
            setTimeout(() => {
                results.scrollTop = savedScroll;
                updateFullListVirtualScrollbar();
            }, 30);
        }
    } else if (results && results.firstElementChild && results.scrollTop > 0) {
        const curScroll = results.scrollTop;
        const curStart = (typeof _fullListRenderedStart === 'number') ? _fullListRenderedStart : 0;
        renderFullListInitial(curStart);
        requestAnimationFrame(() => {
            if (results) results.scrollTop = curScroll;
            updateFullListVirtualScrollbar();
        });
    } else {
        renderFullListInitial(0);
    }
}

window.openFullListModal = function() {
    let modal = document.getElementById('full-list-modal');
    let results = document.getElementById('full-list-modal-results');
    if (!modal || !results) {
        console.error('[Full List] Modal or results element missing in DOM');
        return;
    }

    // PERMANENT INVARIANT (DO NOT REMOVE): Android Chrome produces a 2-3s black screen if soft keyboard opens in fullscreen.
    // Must immediately and explicitly exit fullscreen before rendering full list modal / focusing inputs.
    if (document.fullscreenElement || document.webkitFullscreenElement) {
        try {
            if (document.exitFullscreen) {
                document.exitFullscreen().catch(() => {});
            } else if (document.webkitExitFullscreen) {
                document.webkitExitFullscreen().catch(() => {});
            }
        } catch(e) {}
    }

    if (modal.parentElement !== document.body) {
        document.body.appendChild(modal);
    }

    const lengthSelect = document.getElementById('list-length-filter');
    const modeSelect = document.getElementById('list-letter-mode-filter');
    const startSelect = document.getElementById('list-start-filter');
    const typeSelect = document.getElementById('list-type-filter');
    const orderSelect = document.getElementById('list-order-filter');
    const selectedType = (typeof currentWordsType !== 'undefined' && currentWordsType) ? currentWordsType : (typeSelect ? typeSelect.value : 'nwl');
    const selectedLength = lengthSelect ? lengthSelect.value : 'all';
    const selectedMode = modeSelect ? modeSelect.value : 'starts_with';
    const selectedStart = startSelect ? startSelect.value : 'all';
    const selectedOrder = (typeof currentWordsOrder !== 'undefined' && currentWordsOrder) ? currentWordsOrder : (orderSelect ? orderSelect.value : 'alphabetical');
    const currentFilterKey = `${selectedType}_${selectedLength}_${selectedMode}_${selectedStart}_${selectedOrder}`;

    const titleEl = document.getElementById('list-display-title');
    const fullListTitle = document.getElementById('full-list-modal-title');
    if (fullListTitle) fullListTitle.textContent = (titleEl ? titleEl.textContent : 'Full List');

    const fullListJumpInput = document.getElementById('full-list-jump-input');
    if (fullListJumpInput) fullListJumpInput.value = '';

    const fullListJumpToast = document.getElementById('full-list-jump-toast');
    if (fullListJumpToast) fullListJumpToast.style.display = 'none';

    const fullListCount = document.getElementById('full-list-modal-count');

    window._lastFullListFilterKey = currentFilterKey;
    _currentFullListJumpedWord = null;

    modal.classList.remove('hidden');
    modal.classList.add('forced-show');
    document.body.style.position = 'fixed';
    document.body.style.width = '100%';
    document.body.style.height = '100%';
    document.body.style.overflow = 'hidden';
    document.documentElement.style.overflow = 'hidden';

    // 1. If full word list is already cached, restore immediately with all words!
    const cachedFullList = window._cachedFullWordLists && window._cachedFullWordLists[currentFilterKey];
    if (cachedFullList && (cachedFullList._isFull || cachedFullList.length > 10000 || (!window.listsServerTruncated && cachedFullList.length > 0))) {
        _fullListAllWords = cachedFullList;
        window.isFullListLoading = false;
        initFullListVirtualScrollbar();
        restoreOrRenderFullList(currentFilterKey);
        if (fullListCount) {
            fullListCount.textContent = `Showing ${_fullListAllWords.length.toLocaleString()} words`;
        }
        return;
    }

    // 2. Handle Words to Work on client-side
    if (selectedType === 'words_to_work_on') {
        const items = typeof getWordsToWorkOn === 'function' ? getWordsToWorkOn() : [];
        let words = items.map(it => (typeof it === 'object' && it !== null) ? it.word : it).filter(Boolean).map(w => String(w).toUpperCase().trim());
        if (selectedLength && selectedLength !== 'all') {
            const reqLen = parseInt(selectedLength, 10);
            words = words.filter(w => w.length === reqLen);
        }
        if (selectedStart && selectedStart !== 'all') {
            const reqStart = selectedStart.toUpperCase();
            words = words.filter(w => w.startsWith(reqStart));
        }
        if (selectedOrder === 'random') {
            words = (currentWordsList && currentWordsList.length > 0 && currentWordsType === 'words_to_work_on')
                ? [...currentWordsList]
                : shuffleWordsArray(words);
        } else {
            words.sort((a, b) => a.localeCompare(b));
        }
        words._isFull = true;
        _fullListAllWords = words;
        if (!window._cachedFullWordLists) window._cachedFullWordLists = {};
        window._cachedFullWordLists[currentFilterKey] = words;
        window.isFullListLoading = false;
        initFullListVirtualScrollbar();
        restoreOrRenderFullList(currentFilterKey);
        if (fullListCount) {
            fullListCount.textContent = `Showing ${words.length.toLocaleString()} words`;
        }
        return;
    }

    // 3. Check in-memory words from the main Lists tool view
    const inMemoryWords = (typeof currentWordsList !== 'undefined' && currentWordsList && currentWordsList.length > 0 && currentWordsType === selectedType) ? currentWordsList : null;

    if (inMemoryWords && !window.listsServerTruncated) {
        // Complete word set fits within server limit (<= 10,000 words), no network fetch needed
        inMemoryWords._isFull = true;
        _fullListAllWords = inMemoryWords;
        if (!window._cachedFullWordLists) window._cachedFullWordLists = {};
        window._cachedFullWordLists[currentFilterKey] = inMemoryWords;
        window.isFullListLoading = false;
        initFullListVirtualScrollbar();
        restoreOrRenderFullList(currentFilterKey);
        if (fullListCount) {
            fullListCount.textContent = `Showing ${inMemoryWords.length.toLocaleString()} words`;
        }
        return;
    }

    if (inMemoryWords && inMemoryWords.length > 0) {
        // Maintain first 10,000 words visible immediately while streaming remaining words in background
        _fullListAllWords = inMemoryWords;
        initFullListVirtualScrollbar();
        restoreOrRenderFullList(currentFilterKey);
        if (fullListCount) {
            fullListCount.innerHTML = `Showing ${inMemoryWords.length.toLocaleString()} words <span style="font-size:0.8rem; opacity:0.8;">(loading full set…)</span>`;
        }
    } else {
        // No words in memory yet, show prioritized loading indicator
        _fullListRenderedStart = 0;
        _fullListRenderedEnd = 0;
        results.innerHTML = '<div class="full-list-loading-state" style="padding: 48px 20px; text-align: center; color: #c4b5fd; font-size: 1rem; font-weight: 700; width: 100%; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 14px;"><div class="full-list-spinner" style="width: 32px; height: 32px; border: 3px solid rgba(167,139,250,0.25); border-top-color: #a78bfa; border-radius: 50%; animation: spin 0.8s linear infinite;"></div><span>Loading full word list…</span></div>';
        results.scrollTop = 0;
        if (fullListCount) {
            fullListCount.textContent = `Loading…`;
        }
    }

    if (window.isFullListLoading && window._lastFullListFilterKey === currentFilterKey) {
        return;
    }
    if (window._fullListAbortController) {
        try { window._fullListAbortController.abort(); } catch(e) {}
        window._fullListAbortController = null;
    }
    window.isFullListLoading = true;

    let url = `/api/tools/lists?list_type=${selectedType}&order=${selectedOrder}&no_limit=true`;
    if (selectedLength && selectedLength !== 'all') url += `&length=${selectedLength}`;
    if (selectedStart && selectedStart !== 'all') {
        url += (selectedMode === 'contains') ? `&contains=${selectedStart}` : `&starts_with=${selectedStart}`;
    }
    url += `&t=${Date.now()}`;

    const controller = new AbortController();
    window._fullListAbortController = controller;
    const fetchTimeout = setTimeout(() => controller.abort(), 90000);

    fetch(url, { signal: controller.signal })
        .then(r => {
            if (!r.ok) throw new Error(`HTTP error ${r.status}`);
            return r.json();
        })
        .then(data => {
            clearTimeout(fetchTimeout);
            if (window._fullListAbortController === controller) {
                window._fullListAbortController = null;
            }
            if (window._lastFullListFilterKey !== currentFilterKey) return;
            if (data && data.error) throw new Error(data.error);

            const rawWords = (data && (
                data[selectedType] ||
                (selectedType === 'all' ? data['all_words'] : null) ||
                (selectedType === 'likelihood' ? data['nwl_likelihood'] : null) ||
                data['all_words'] ||
                data['nwl'] ||
                data['csw'] ||
                data['added'] ||
                data['uniques'] ||
                data['new_added'] ||
                data['new_nwl'] ||
                data['new_csw'] ||
                data['all_new']
            )) || [];

            let processedWords;
            if (selectedOrder === 'likelihood' || (selectedType && selectedType.includes('likelihood'))) {
                processedWords = [...rawWords].sort((a, b) => {
                    const sa = (typeof a === 'object' && a !== null) ? (Number(a.score) || 0) : 0;
                    const sb = (typeof b === 'object' && b !== null) ? (Number(b.score) || 0) : 0;
                    if (sb !== sa) return sb - sa;
                    const wa = (typeof a === 'object' && a !== null) ? String(a.word || '') : String(a || '');
                    const wb = (typeof b === 'object' && b !== null) ? String(b.word || '') : String(b || '');
                    return wa.localeCompare(wb);
                });
            } else if (selectedOrder === 'random') {
                if (currentWordsList && currentWordsList.length > 0 && currentWordsType === selectedType) {
                    // Maintain the first 10,000 words in View Full List as that shown in Lists
                    const seenWords = [...currentWordsList];
                    const seenSet = new Set(seenWords.map(w => (typeof w === 'object' && w !== null ? (w.word || '') : w).toUpperCase().trim()));
                    const remaining = [];
                    for (let i = 0; i < rawWords.length; i++) {
                        const item = rawWords[i];
                        const w = (typeof item === 'object' && item !== null ? (item.word || '') : item).toUpperCase().trim();
                        if (!seenSet.has(w)) {
                            remaining.push(item);
                        }
                    }
                    const shuffledRemaining = isNewWordList(selectedType) ? sortNewWordsList(remaining, 'random') : shuffleWordsArray(remaining);
                    processedWords = seenWords.concat(shuffledRemaining);
                } else {
                    processedWords = isNewWordList(selectedType) ? sortNewWordsList(rawWords, 'random') : shuffleWordsArray(rawWords);
                }
            } else if (isNewWordList(selectedType)) {
                processedWords = sortNewWordsList(rawWords, selectedOrder, selectedType === 'new_added' || selectedType === 'all_new');
            } else {
                processedWords = sortWordsAlphabetical(rawWords);
            }

            processedWords._isFull = true;
            _fullListAllWords = processedWords;
            if (!window._cachedFullWordLists) window._cachedFullWordLists = {};
            window._cachedFullWordLists[currentFilterKey] = processedWords;
            window.isFullListLoading = false;
            initFullListVirtualScrollbar();
            restoreOrRenderFullList(currentFilterKey);
            if (fullListCount) {
                fullListCount.textContent = `Showing ${processedWords.length.toLocaleString()} words`;
            }
        })
        .catch(err => {
            clearTimeout(fetchTimeout);
            if (err && err.name === 'AbortError' && window._lastFullListFilterKey !== currentFilterKey) {
                return;
            }
            console.error('[Full List] Failed to fetch full word list:', err);
            window.isFullListLoading = false;
            if (_fullListAllWords && _fullListAllWords.length > 0) {
                if (fullListCount) {
                    fullListCount.innerHTML = `Showing ${_fullListAllWords.length.toLocaleString()} words <span style="font-size:0.78rem; opacity:0.8; color:#ffb703;">(full stream paused)</span>`;
                }
            } else {
                if (fullListCount) fullListCount.textContent = `Fetch error`;
                results.innerHTML = `<div class="full-list-error-state" style="padding: 40px 20px; text-align: center; color: #f87171; font-size: 1rem; width: 100%;">Unable to load words.<br><span style="font-size: 0.85rem; opacity: 0.75; display: inline-block; margin-top: 6px;">Please check your connection and try again.</span><br><button type="button" class="full-list-retry-btn" onclick="window.openFullListModal()" style="margin-top: 14px; background: rgba(167,139,250,0.25); border: 1px solid #a78bfa; color: #fff; padding: 8px 20px; border-radius: 8px; cursor: pointer; font-weight: 700;">Retry</button></div>`;
            }
        });
};

window.closeFullListModal = function() {
    const modal = document.getElementById('full-list-modal');
    const results = document.getElementById('full-list-modal-results');
    if (results) {
        window._savedFullListScrollTop = results.scrollTop;
        window._savedFullListRenderedStart = (typeof _fullListRenderedStart === 'number') ? _fullListRenderedStart : 0;
        window._savedFullListFilterKey = window._lastFullListFilterKey;
    }
    if (modal) {
        modal.classList.add('hidden');
        modal.classList.remove('forced-show');
        modal.style.height = '';
        modal.style.top = '';
        modal.style.left = '';
    }
    document.body.style.position = '';
    document.body.style.width = '';
    document.body.style.height = '';
    document.body.style.overflow = '';
    document.documentElement.style.overflow = '';
    window.isFullListLoading = false;
};

const fullListJumpBtnEl = document.getElementById('full-list-jump-btn');
if (fullListJumpBtnEl) {
    fullListJumpBtnEl.addEventListener('click', handleFullListWordJump);
}

const fullListJumpInputEl = document.getElementById('full-list-jump-input');
if (fullListJumpInputEl) {
    fullListJumpInputEl.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
            e.preventDefault();
            handleFullListWordJump();
        }
    });
    fullListJumpInputEl.addEventListener('input', () => {
        if (!fullListJumpInputEl.value.trim() && _currentFullListJumpedWord) {
            _currentFullListJumpedWord = null;
            document.querySelectorAll('.full-list-item.jump-target-highlight').forEach(el => {
                el.classList.remove('jump-target-highlight', 'jump-target-pulse');
            });
        }
    });
    fullListJumpInputEl.addEventListener('focus', () => {
        window.scrollTo(0, 0);
        document.body.scrollTop = 0;
        document.documentElement.scrollTop = 0;
    });
}

const viewFullBtnEl = document.getElementById('list-view-full-btn');
if (viewFullBtnEl) {
    viewFullBtnEl.addEventListener('click', window.openFullListModal);
}

const fullListCloseEl = document.getElementById('full-list-modal-close');
if (fullListCloseEl) {
    fullListCloseEl.addEventListener('click', window.closeFullListModal);
}

    const colHeaderTitle = document.getElementById('list-column-header-title');
    if (colHeaderTitle) {
        colHeaderTitle.addEventListener('click', (e) => {
            if (e.target.closest('#list-view-full-btn')) {
                return;
            }
            const filterRow = document.querySelector('.list-filter-row');
            if (filterRow) {
                filterRow.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        });
    }

    // Initialize custom draggable scrollbar
    initCustomScrollbar();
}

function initCustomScrollbarForElement(scrollAreaId, trackId, thumbId) {
    const scrollArea = typeof scrollAreaId === 'string' ? document.getElementById(scrollAreaId) : scrollAreaId;
    const track = typeof trackId === 'string' ? document.getElementById(trackId) : trackId;
    const thumb = typeof thumbId === 'string' ? document.getElementById(thumbId) : thumbId;
    if (!scrollArea || !track || !thumb) return;

    if (scrollArea._customScrollbarInitialized) {
        if (typeof scrollArea._updateCustomScrollbar === 'function') {
            scrollArea._updateCustomScrollbar();
        }
        return;
    }
    scrollArea._customScrollbarInitialized = true;

    let isDragging = false;
    let startY = 0;
    let startThumbTop = 0;
    let _rafId = null;

    function updateThumb() {
        if (isDragging) return; // Never override position while user is actively dragging

        const scrollHeight = scrollArea.scrollHeight;
        const clientHeight = scrollArea.clientHeight;
        const scrollTop = scrollArea.scrollTop;

        // Show scrollbar only if list content overflows
        if (scrollHeight <= clientHeight + 5 || clientHeight <= 0) {
            track.style.display = 'none';
            return;
        }
        track.style.display = 'block';

        const trackHeight = track.clientHeight || clientHeight;
        const ratio = Math.min(1, clientHeight / scrollHeight);
        const thumbHeight = Math.max(36, Math.min(trackHeight, trackHeight * ratio));
        thumb.style.height = `${thumbHeight}px`;

        const maxScrollTop = scrollHeight - clientHeight;
        const maxThumbTop = Math.max(0, trackHeight - thumbHeight);
        const thumbTop = maxScrollTop > 0 ? (scrollTop / maxScrollTop) * maxThumbTop : 0;
        thumb.style.top = `${thumbTop}px`;
        thumb.style.setProperty('top', `${thumbTop}px`, 'important');
    }

    function scheduleUpdate() {
        if (_rafId) return;
        _rafId = requestAnimationFrame(() => {
            _rafId = null;
            updateThumb();
        });
    }

    // Expose update function directly on the scrollArea DOM element
    scrollArea._updateCustomScrollbar = scheduleUpdate;

    // Cleanup previous observers on this scrollArea if re-initialized
    if (scrollArea._customScrollbarRO) {
        try { scrollArea._customScrollbarRO.disconnect(); } catch (_) {}
    }
    if (scrollArea._customScrollbarMO) {
        try { scrollArea._customScrollbarMO.disconnect(); } catch (_) {}
    }

    // Bind event listeners for scroll
    scrollArea.addEventListener('scroll', scheduleUpdate, { passive: true });

    // Watch with ResizeObserver throttled via requestAnimationFrame
    if (window.ResizeObserver) {
        const ro = new ResizeObserver(scheduleUpdate);
        ro.observe(scrollArea);
        scrollArea._customScrollbarRO = ro;
    } else {
        window.addEventListener('resize', scheduleUpdate, { passive: true });
    }

    // Watch with MutationObserver so newly appended/prepended children dynamically resize & reposition thumb
    if (window.MutationObserver) {
        const mo = new MutationObserver(scheduleUpdate);
        mo.observe(scrollArea, { childList: true, subtree: true });
        scrollArea._customScrollbarMO = mo;
    }

    function getClientY(e) {
        if (e.touches && e.touches.length > 0) return e.touches[0].clientY;
        if (e.changedTouches && e.changedTouches.length > 0) return e.changedTouches[0].clientY;
        return e.clientY !== undefined ? e.clientY : 0;
    }

    function onDragMove(e) {
        if (!isDragging) return;
        const clientY = getClientY(e);
        const deltaY = clientY - startY;

        const trackHeight = track.clientHeight || scrollArea.clientHeight;
        const thumbHeight = thumb.offsetHeight || parseFloat(thumb.style.height) || 36;
        const maxThumbTop = Math.max(0, trackHeight - thumbHeight);

        let newThumbTop = startThumbTop + deltaY;
        newThumbTop = Math.max(0, Math.min(maxThumbTop, newThumbTop));

        thumb.style.top = `${newThumbTop}px`;
        thumb.style.setProperty('top', `${newThumbTop}px`, 'important');

        const scrollHeight = scrollArea.scrollHeight;
        const clientHeight = scrollArea.clientHeight;
        const maxScrollTop = scrollHeight - clientHeight;
        if (maxThumbTop > 0) {
            scrollArea.scrollTop = (newThumbTop / maxThumbTop) * maxScrollTop;
        }

        if (e.cancelable !== false && typeof e.preventDefault === 'function') {
            e.preventDefault();
        }
    }

    function onDragEnd(e) {
        if (isDragging) {
            isDragging = false;
            thumb.classList.remove('dragging');
            document.body.style.userSelect = '';

            if (e && e.pointerId && typeof thumb.releasePointerCapture === 'function') {
                try { thumb.releasePointerCapture(e.pointerId); } catch (_) {}
            }

            document.removeEventListener('mousemove', onDragMove);
            document.removeEventListener('mouseup', onDragEnd);
            document.removeEventListener('touchmove', onDragMove);
            document.removeEventListener('touchend', onDragEnd);
            document.removeEventListener('touchcancel', onDragEnd);
            document.removeEventListener('pointermove', onDragMove);
            document.removeEventListener('pointerup', onDragEnd);
            document.removeEventListener('pointercancel', onDragEnd);

            updateThumb();
        }
    }

    function onDragStart(e) {
        isDragging = true;
        thumb.classList.add('dragging');
        startY = getClientY(e);
        startThumbTop = parseFloat(thumb.style.top) || thumb.offsetTop || 0;
        document.body.style.userSelect = 'none';

        if (e.pointerId && typeof thumb.setPointerCapture === 'function') {
            try { thumb.setPointerCapture(e.pointerId); } catch (_) {}
        }

        // Attach listeners while dragging
        document.addEventListener('mousemove', onDragMove, { passive: false });
        document.addEventListener('mouseup', onDragEnd);
        document.addEventListener('touchmove', onDragMove, { passive: false });
        document.addEventListener('touchend', onDragEnd);
        document.addEventListener('touchcancel', onDragEnd);
        document.addEventListener('pointermove', onDragMove, { passive: false });
        document.addEventListener('pointerup', onDragEnd);
        document.addEventListener('pointercancel', onDragEnd);
        
        if (e.cancelable !== false && typeof e.preventDefault === 'function') {
            e.preventDefault();
        }
    }

    // Pointer, touch, and mouse events for thumb
    thumb.addEventListener('pointerdown', onDragStart, { passive: false });
    thumb.addEventListener('mousedown', onDragStart);
    thumb.addEventListener('touchstart', onDragStart, { passive: false });

    // Click/tap on track to jump and drag
    function handleTrackJump(e) {
        if (e.target === thumb) return;
        const rect = track.getBoundingClientRect();
        const clientY = getClientY(e);
        const clickY = clientY - rect.top;
        const trackHeight = track.clientHeight || scrollArea.clientHeight;
        const thumbHeight = thumb.offsetHeight || parseFloat(thumb.style.height) || 36;

        let newThumbTop = clickY - thumbHeight / 2;
        const maxThumbTop = Math.max(0, trackHeight - thumbHeight);
        newThumbTop = Math.max(0, Math.min(maxThumbTop, newThumbTop));

        const scrollHeight = scrollArea.scrollHeight;
        const clientHeight = scrollArea.clientHeight;
        const maxScrollTop = scrollHeight - clientHeight;
        if (maxThumbTop > 0) {
            scrollArea.scrollTop = (newThumbTop / maxThumbTop) * maxScrollTop;
        }

        onDragStart(e);
    }

    track.addEventListener('pointerdown', handleTrackJump, { passive: false });
    track.addEventListener('mousedown', handleTrackJump);
    track.addEventListener('touchstart', handleTrackJump, { passive: false });
    track.addEventListener('wheel', (e) => {
        scrollArea.scrollTop += e.deltaY;
        if (e.cancelable !== false && typeof e.preventDefault === 'function') {
            e.preventDefault();
        }
    }, { passive: false });

    // Initial position triggers with RAF and timeouts to guarantee execution post-layout
    requestAnimationFrame(updateThumb);
    setTimeout(updateThumb, 50);
    setTimeout(updateThumb, 200);
}

function initCustomScrollbar() {
    initCustomScrollbarForElement('main-list-results', 'list-scrollbar-track', 'list-scrollbar-thumb');
    initCustomScrollbarForElement('combo-scroll-container', 'combo-scrollbar-track', 'combo-scrollbar-thumb');
}



window.removeAddedWordFromTools = async function(word, btnEl) {
    const targetUpper = String(word || '').trim().toUpperCase();
    if (!targetUpper) return;

    // Optimistically remove the row from the DOM immediately so the user sees instant feedback
    const rowEl = (btnEl && typeof btnEl.closest === 'function') ? btnEl.closest('.list-item') : null;
    const parentEl = rowEl ? rowEl.parentNode : null;
    const nextSibling = rowEl ? rowEl.nextSibling : null;
    const prevList = Array.isArray(currentWordsList) ? currentWordsList.slice() : null;
    const prevRenderedCount = currentWordsRenderedCount;

    if (rowEl && parentEl) {
        rowEl.remove();
        if (currentWordsRenderedCount > 0) currentWordsRenderedCount--;
    }

    if (Array.isArray(currentWordsList)) {
        currentWordsList = currentWordsList.filter(item => {
            const w = (typeof item === 'object' && item !== null) ? item.word : item;
            return String(w || '').trim().toUpperCase() !== targetUpper;
        });
        const countEl = document.getElementById('main-list-count');
        if (countEl) {
            countEl.textContent = `(${currentWordsList.length.toLocaleString()})`;
        }
        const scrollArea = document.getElementById('main-list-results');
        if (scrollArea && currentWordsList.length === 0) {
            scrollArea.innerHTML = '<div style="padding:20px; opacity:0.6; text-align:center;">No words found matching these filters.</div>';
        }
    }

    // Invalidate cached lists & combo cache so subsequent views stay in sync
    if (window._cachedFullWordLists) {
        Object.keys(window._cachedFullWordLists).forEach(k => {
            if (k.startsWith('added') || k.startsWith('new_added') || k.startsWith('all_new') || k.startsWith('all_words') || k.startsWith('all_likelihood')) {
                delete window._cachedFullWordLists[k];
            }
        });
    }
    if (window._comboClientCache) window._comboClientCache.clear();

    try {
        const response = await fetch('/api/mods/added_words/remove', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ word: targetUpper })
        });
        const data = await response.json();
        if (!data.success) {
            // Restore row on server rejection
            if (rowEl && parentEl) {
                parentEl.insertBefore(rowEl, nextSibling);
            }
            if (prevList) {
                currentWordsList = prevList;
                currentWordsRenderedCount = prevRenderedCount;
                const countEl = document.getElementById('main-list-count');
                if (countEl) countEl.textContent = `(${currentWordsList.length.toLocaleString()})`;
            }
            alert(data.error || "Failed to remove word.");
        }
    } catch (err) {
        console.error("Error removing word:", err);
        if (rowEl && parentEl) {
            parentEl.insertBefore(rowEl, nextSibling);
        }
        if (prevList) {
            currentWordsList = prevList;
            currentWordsRenderedCount = prevRenderedCount;
            const countEl = document.getElementById('main-list-count');
            if (countEl) countEl.textContent = `(${currentWordsList.length.toLocaleString()})`;
        }
    }
};

window.loadAddedWords = fetchListsData;
async function fetchListsData(typeOverride) {
    // Cancel previous progressive render chunk loop
    currentProgressiveLoadId++;
    listsShowAll = false;
    window._lastFullListFilterKey = null;
    window._savedFullListScrollTop = 0;

    // Cancel previous fetch if it's still running
    if (listsFetchAbortController) {
        listsFetchAbortController.abort();
    }
    // Cancel previous warning timer (prevents ghost warnings after fast loads)
    if (listsFetchTimeoutId) {
        clearTimeout(listsFetchTimeoutId);
        listsFetchTimeoutId = null;
    }
    listsFetchAbortController = new AbortController();
    const currentController = listsFetchAbortController;

    // Get Filter Values
    const lengthSelect = document.getElementById('list-length-filter');
    const modeSelect = document.getElementById('list-letter-mode-filter');
    const startSelect = document.getElementById('list-start-filter');
    const typeSelect = document.getElementById('list-type-filter');
    const orderSelect = document.getElementById('list-order-filter');
    
    // If we have a type override, update the select's value to keep UI in sync
    if (typeOverride && typeSelect) {
        typeSelect.value = typeOverride;
    }
    
    const selectedType = typeSelect ? typeSelect.value : 'nwl';
    const selectedLength = lengthSelect ? lengthSelect.value : 'all';
    const selectedMode = modeSelect ? modeSelect.value : 'starts_with';
    const selectedStart = startSelect ? startSelect.value : 'all';
    const selectedOrder = orderSelect ? orderSelect.value : 'alphabetical';

    const titleEl = document.getElementById('list-display-title');
    const countEl = document.getElementById('main-list-count');
    const scrollArea = document.getElementById('main-list-results');

    // Update UI title mapping
    const typeMap = {
        'nwl': 'NWL (North American)',
        'csw': 'CSW (International)',
        'csw_only': 'CSW Only',
        'nwl_likelihood': 'NWL Likelihood',
        'csw_likelihood': 'CSW Likelihood',
        'csw_only_likelihood': 'CSW Only Likelihood',
        'added_likelihood': 'AW Likelihood',
        'all_likelihood': 'All Likelihood',
        'likelihood': 'NWL Likelihood',
        'uniques': 'NWL Uniques',
        'added': 'Added Words',
        'new_added': 'New AW Words',
        'new_nwl': 'New NWL Words',
        'new_csw': 'New CSW Words',
        'all_new': 'All New Words',
        'words_to_work_on': 'Words to Work on',
        'all_words': 'All Words'
    };

    if (titleEl) {
        titleEl.innerText = typeMap[selectedType] || 'Word List';
    }

    if (selectedType === 'words_to_work_on') {
        if (listsFetchTimeoutId) {
            clearTimeout(listsFetchTimeoutId);
            listsFetchTimeoutId = null;
        }
        if (listsFetchAbortController === currentController) {
            listsFetchAbortController = null;
        }

        const items = typeof getWordsToWorkOn === 'function' ? getWordsToWorkOn() : [];
        let words = items.map(it => (typeof it === 'object' && it !== null) ? it.word : it).filter(Boolean).map(w => String(w).toUpperCase().trim());

        if (lengthSelect && lengthSelect.value !== 'all') {
            const reqLen = parseInt(lengthSelect.value, 10);
            words = words.filter(w => w.length === reqLen);
        }
        if (startSelect && startSelect.value !== 'all') {
            const reqChar = startSelect.value.toUpperCase();
            words = words.filter(w => selectedMode === 'contains' ? w.includes(reqChar) : w.startsWith(reqChar));
        }

        if (selectedOrder === 'random') {
            words = shuffleWordsArray(words);
        } else if (selectedOrder === 'likelihood') {
            const scrabbleFreq = {
                A: 9, B: 2, C: 2, D: 4, E: 12, F: 2, G: 3, H: 2, I: 9,
                J: 1, K: 1, L: 4, M: 2, N: 6, O: 8, P: 2, Q: 1, R: 6,
                S: 4, T: 6, U: 4, V: 2, W: 2, X: 1, Y: 2, Z: 1
            };
            words = words.map(w => {
                const counts = {};
                let score = 0;
                for (let i = 0; i < w.length; i++) {
                    const ch = w[i];
                    const base = scrabbleFreq[ch] || 0;
                    const seen = counts[ch] || 0;
                    score += Math.max(0, base - seen);
                    counts[ch] = seen + 1;
                }
                return { score, word: w };
            }).sort((a, b) => (b.score !== a.score) ? (b.score - a.score) : a.word.localeCompare(b.word));
        } else {
            words.sort((a, b) => a.localeCompare(b));
        }

        if (countEl) {
            countEl.textContent = words && words.length ? `(${words.length.toLocaleString()})` : '(0)';
        }

        currentWordsList = words;
        currentWordsRenderedCount = 0;
        currentWordsType = selectedType;
        currentWordsOrder = selectedOrder;
        window.listsServerTruncated = false;

        const currentFilterKey = `${selectedType}_${selectedLength}_${selectedStart}_${selectedOrder}`;
        if (!window._cachedFullWordLists) window._cachedFullWordLists = {};
        words._isFull = true;
        window._cachedFullWordLists[currentFilterKey] = words;

        if (!words || words.length === 0) {
            if (scrollArea) scrollArea.innerHTML = '<div style="padding:20px; opacity:0.6; text-align:center;">No words found in Words to Work on matching these filters.</div>';
            return;
        }

        startProgressiveRendering();
        listsDataLoaded = true;
        return;
    }

    if (scrollArea) {
        scrollArea.innerHTML = '<div style="padding:20px; opacity:0.6; text-align:center;">Loading list data...</div>';
    }
    if (countEl) countEl.innerText = '';

    const controller = currentController;
    const timeoutId = setTimeout(() => {
        if (listsFetchTimeoutId === timeoutId) {
            listsFetchTimeoutId = null;
        }
        controller.abort();
        if (scrollArea) {
            scrollArea.innerHTML = `
                <div style="padding:30px; text-align:center; color: #ffb703; font-weight: 500;">
                    <div style="font-size: 1.5rem; margin-bottom: 10px;">⚠️ Heavy Computation Warning</div>
                    <div>This list is taking longer than 3 minutes to load, especially if you are using data, and not wi-fi.</div>
                    <div style="margin-top: 15px; font-size: 0.95rem; opacity: 0.9; line-height: 1.6;">
                        Loading massive list configurations can overload the browser or server.
                    </div>
                </div>
            `;
        }
    }, 180000);
    listsFetchTimeoutId = timeoutId;

    try {
        // Build Query URL
        let url = `/api/tools/lists?list_type=${selectedType}&order=${selectedOrder}&`;

        if (lengthSelect && lengthSelect.value !== 'all') {
            url += `length=${lengthSelect.value}&`;
        }
        if (startSelect && startSelect.value !== 'all') {
            url += (selectedMode === 'contains') ? `contains=${startSelect.value}` : `starts_with=${startSelect.value}`;
        }

        const response = await fetch(url + `&t=${Date.now()}`, { signal: controller.signal });
        // Clear the warning timer — fetch completed in time
        if (listsFetchTimeoutId === timeoutId) {
            clearTimeout(timeoutId);
            listsFetchTimeoutId = null;
        }
        const data = await response.json();

        // Clear active fetch controller tracking if it is still this controller
        if (listsFetchAbortController === currentController) {
            listsFetchAbortController = null;
        }

        if (data.error) {
            console.error(data.error);
            if (scrollArea) scrollArea.innerHTML = `<div style="color:red; padding:20px; text-align:center;">Error: ${data.error}</div>`;
            return;
        }

        // The API returns an object where the key is the list type
        const words = data[selectedType] || [];
        console.log(`[Lists] Received ${words.length} words for type: ${selectedType}. First 5:`, words.slice(0, 5));
        
        if (countEl) {
            countEl.textContent = words && words.length ? `(${words.length.toLocaleString()})` : '(0)';
        }

        if (selectedOrder === 'likelihood' || (selectedType && selectedType.includes('likelihood'))) {
            currentWordsList = [...words].sort((a, b) => {
                const sa = (typeof a === 'object' && a !== null) ? (Number(a.score) || 0) : 0;
                const sb = (typeof b === 'object' && b !== null) ? (Number(b.score) || 0) : 0;
                if (sb !== sa) return sb - sa;
                const wa = (typeof a === 'object' && a !== null) ? String(a.word || '') : String(a || '');
                const wb = (typeof b === 'object' && b !== null) ? String(b.word || '') : String(b || '');
                return wa.localeCompare(wb);
            });
        } else if (isNewWordList(selectedType)) {
            currentWordsList = sortNewWordsList(words, selectedOrder, selectedType === 'new_added' || selectedType === 'all_new');
        } else {
            currentWordsList = (selectedOrder === 'random') ? shuffleWordsArray(words) : sortWordsAlphabetical(words);
        }
        currentWordsRenderedCount = 0;
        currentWordsType = selectedType;
        currentWordsOrder = selectedOrder;
        window.listsServerTruncated = data.is_truncated || false;

        const modalEl = document.getElementById('full-list-modal');
        const modalIsOpen = modalEl && !modalEl.classList.contains('hidden');
        const activeFilterKey = `${selectedType}_${lengthSelect ? lengthSelect.value : 'all'}_${selectedMode}_${startSelect ? startSelect.value : 'all'}_${selectedOrder}`;
        if (!data.is_truncated) {
            currentWordsList._isFull = true;
            if (!window._cachedFullWordLists) window._cachedFullWordLists = {};
            window._cachedFullWordLists[activeFilterKey] = currentWordsList;
        }

        if (modalIsOpen && window._lastFullListFilterKey === activeFilterKey) {
            if (!data.is_truncated) {
                _fullListAllWords = currentWordsList;
                window.isFullListLoading = false;
                initFullListVirtualScrollbar();
                restoreOrRenderFullList(activeFilterKey);
                const fullListCount = document.getElementById('full-list-modal-count');
                if (fullListCount) {
                    fullListCount.textContent = `Showing ${currentWordsList.length.toLocaleString()} words`;
                }
            } else {
                window.openFullListModal();
            }
        }

        if (!words || words.length === 0) {
            if (scrollArea) scrollArea.innerHTML = '<div style="padding:20px; opacity:0.6; text-align:center;">No words found matching these filters.</div>';
            return;
        }

        startProgressiveRendering();

        listsDataLoaded = true;

    } catch (err) {
        if (listsFetchTimeoutId === timeoutId) {
            clearTimeout(timeoutId);
            listsFetchTimeoutId = null;
        }
        if (listsFetchAbortController === currentController) {
            listsFetchAbortController = null;
        }
        if (err.name === 'AbortError') {
            console.log('[Lists] Fetch aborted (newer selection or timeout).');
            return;
        }
        console.error('Failed to fetch lists:', err);
        if (scrollArea) {
            scrollArea.innerHTML = '<div style="color:red; padding:20px; text-align:center;">Network error. Check console for details.</div>';
        }
    }
}

// --- Words to Work on Tool Logic ---

const WORDS_TO_WORK_ON_KEY = 'morpheme_words_to_work_on';
let selectedWorkOnIndex = null;

function getWordsToWorkOn() {
    try {
        const raw = localStorage.getItem(WORDS_TO_WORK_ON_KEY);
        if (!raw) return [];
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) return parsed;
        return [];
    } catch (e) {
        console.error('[Words to Work on] Error reading localStorage:', e);
        return [];
    }
}

function saveWordsToWorkOn(list) {
    try {
        localStorage.setItem(WORDS_TO_WORK_ON_KEY, JSON.stringify(list || []));
        if (window._cachedFullWordLists) {
            Object.keys(window._cachedFullWordLists).forEach(k => {
                if (k.startsWith('words_to_work_on')) {
                    delete window._cachedFullWordLists[k];
                }
            });
        }
    } catch (e) {
        console.error('[Words to Work on] Error saving localStorage:', e);
    }
}

window.getWordsToWorkOn = getWordsToWorkOn;
window.saveWordsToWorkOn = saveWordsToWorkOn;

async function checkWordMembership(word) {
    const clean = (word || '').trim().toUpperCase();
    if (!clean) return { valid: false, lists: [] };
    try {
        const resp = await fetch(`/api/tools/word-membership?word=${encodeURIComponent(clean)}`);
        if (!resp.ok) return { valid: false, lists: [] };
        return await resp.json();
    } catch (e) {
        console.error('[Words to Work on] Membership check failed:', e);
        return { valid: false, lists: [] };
    }
}
window.checkWordMembership = checkWordMembership;

async function addWordToWorkOn(rawWord) {
    const word = (rawWord || '').trim().toUpperCase();
    if (!word) return false;

    // Check if already in list
    const currentList = getWordsToWorkOn();
    const exists = currentList.some(item => {
        const w = (typeof item === 'object' && item !== null) ? item.word : item;
        return (w || '').toUpperCase() === word;
    });

    if (exists) {
        if (window.showAlertModal) {
            window.showAlertModal('Already on List', `"${word}" is already on your Words to Work on list.`);
        } else {
            alert(`"${word}" is already on your Words to Work on list.`);
        }
        return false;
    }

    // Verify validity across NWL, CSW, AW
    const info = await checkWordMembership(word);
    if (!info.valid || !info.lists || info.lists.length === 0) {
        if (window.showAlertModal) {
            window.showAlertModal('Invalid Word', `"${word}" is not a valid word and was not added.`);
        } else {
            alert(`"${word}" is not a valid word and was not added.`);
        }
        return false;
    }

    const newItem = {
        word: word,
        lists: info.lists,
        timestamp: Date.now()
    };

    // Newest words added go to the TOP of the table
    currentList.unshift(newItem);
    saveWordsToWorkOn(currentList);

    // Reset selected index
    selectedWorkOnIndex = null;
    renderWordsToWorkOnTable();

    // If Lists tool is currently showing words_to_work_on, refresh it
    const typeSelect = document.getElementById('list-type-filter');
    if (typeSelect && typeSelect.value === 'words_to_work_on' && typeof fetchListsData === 'function') {
        fetchListsData();
    }

    return true;
}
window.addWordToWorkOn = addWordToWorkOn;

function removeSelectedWordToWorkOn() {
    const input = document.getElementById('work-on-input');
    const inputWord = (input && input.value) ? input.value.trim().toUpperCase() : '';
    const currentList = getWordsToWorkOn();

    let removeIdx = -1;
    if (inputWord) {
        // If user typed in the textbox, ONLY remove if that exact typed word is on the list
        removeIdx = currentList.findIndex(item => {
            const w = (typeof item === 'object' && item !== null) ? item.word : item;
            return (w || '').toUpperCase() === inputWord;
        });
        if (removeIdx === -1) {
            // Typed word is not in the list; do NOT remove another word
            return;
        }
    } else {
        // If textbox is empty, fall back to explicitly selected table row
        if (selectedWorkOnIndex !== null && selectedWorkOnIndex >= 0 && selectedWorkOnIndex < currentList.length) {
            removeIdx = selectedWorkOnIndex;
        }
    }

    if (removeIdx === -1 || removeIdx >= currentList.length) return;

    currentList.splice(removeIdx, 1);
    saveWordsToWorkOn(currentList);
    selectedWorkOnIndex = null;

    if (input && inputWord) {
        input.value = '';
    }

    renderWordsToWorkOnTable();

    const typeSelect = document.getElementById('list-type-filter');
    if (typeSelect && typeSelect.value === 'words_to_work_on' && typeof fetchListsData === 'function') {
        fetchListsData();
    }
}
window.removeSelectedWordToWorkOn = removeSelectedWordToWorkOn;

function updateWorkOnRemoveBtnState() {
    const removeBtn = document.getElementById('work-on-remove-btn');
    if (!removeBtn) return;

    const input = document.getElementById('work-on-input');
    const inputWord = (input && input.value) ? input.value.trim().toUpperCase() : '';
    const currentList = getWordsToWorkOn();

    // Check if typed word in textbox is in list
    let wordInList = false;
    if (inputWord) {
        wordInList = currentList.some(item => {
            const w = (typeof item === 'object' && item !== null) ? item.word : item;
            return (w || '').toUpperCase() === inputWord;
        });
    }

    // If user has typed in the textbox:
    // The Remove button is enabled IF AND ONLY IF the typed text matches a word on the list.
    // If textbox is empty, the Remove button is enabled if a row is selected.
    let isRemovable = false;
    if (inputWord) {
        isRemovable = wordInList;
    } else {
        isRemovable = (selectedWorkOnIndex !== null && selectedWorkOnIndex >= 0 && selectedWorkOnIndex < currentList.length);
    }

    if (isRemovable) {
        removeBtn.disabled = false;
        removeBtn.style.cursor = 'pointer';
        removeBtn.style.opacity = '1';
        removeBtn.style.background = '#e11d48';
        removeBtn.style.color = '#ffffff';
        removeBtn.style.border = 'none';
    } else {
        removeBtn.disabled = true;
        removeBtn.style.cursor = 'not-allowed';
        removeBtn.style.opacity = '0.6';
        removeBtn.style.background = 'rgba(244, 63, 94, 0.2)';
        removeBtn.style.color = '#f43f5e';
        removeBtn.style.border = '1px solid rgba(244, 63, 94, 0.4)';
    }
}
window.updateWorkOnRemoveBtnState = updateWorkOnRemoveBtnState;

function clearAllWordsToWorkOn() {
    const doClear = () => {
        saveWordsToWorkOn([]);
        selectedWorkOnIndex = null;
        renderWordsToWorkOnTable();

        const typeSelect = document.getElementById('list-type-filter');
        if (typeSelect && typeSelect.value === 'words_to_work_on' && typeof fetchListsData === 'function') {
            fetchListsData();
        }
    };

    if (window.showConfirmModal) {
        window.showConfirmModal(
            'Clear All Words',
            'Are you sure you want to remove all words from your Words to Work on list?',
            doClear,
            'Yes',
            'No'
        );
    } else {
        if (confirm('Are you sure you want to remove all words from your Words to Work on list?')) {
            doClear();
        }
    }
}
window.clearAllWordsToWorkOn = clearAllWordsToWorkOn;

window._newWordsSets = window._newWordsSets || {};
async function ensureNewWordsSet(filterVal) {
    if (!['new_nwl', 'new_csw', 'new_added', 'all_new'].includes(filterVal)) return;
    if (window._newWordsSets[filterVal]) return;
    if (window._fetchingNewWordsSet && window._fetchingNewWordsSet[filterVal]) return;
    window._fetchingNewWordsSet = window._fetchingNewWordsSet || {};
    window._fetchingNewWordsSet[filterVal] = true;
    try {
        const resp = await fetch(`/api/tools/lists?list_type=${filterVal}&no_limit=true`);
        if (resp.ok) {
            const data = await resp.json();
            const list = data[filterVal] || data['new_added'] || data['new_csw'] || data['new_nwl'] || data['all_new'] || [];
            const set = new Set();
            list.forEach(item => {
                if (typeof item === 'string') set.add(item.toUpperCase().trim());
                else if (item && item.word) set.add(String(item.word).toUpperCase().trim());
            });
            window._newWordsSets[filterVal] = set;
            renderWordsToWorkOnTable();
        }
    } catch (e) {
        console.error('[Words to Work on] Failed to load word list for filter:', filterVal, e);
    } finally {
        if (window._fetchingNewWordsSet) {
            delete window._fetchingNewWordsSet[filterVal];
        }
    }
}
window.ensureNewWordsSet = ensureNewWordsSet;

function renderWordsToWorkOnTable() {
    const tableBody = document.getElementById('work-on-table-body');
    const totalCountEl = document.getElementById('work-on-total-count');
    const removeBtn = document.getElementById('work-on-remove-btn');
    const dictFilterEl = document.getElementById('work-on-dict-filter');
    if (!tableBody) return;

    const workOnScroll = document.getElementById('work-on-table-scroll');
    const prevScrollTop = workOnScroll ? workOnScroll.scrollTop : 0;

    const allItems = getWordsToWorkOn();
    const filterVal = dictFilterEl ? dictFilterEl.value : 'all';

    if (['new_nwl', 'new_csw', 'new_added', 'all_new'].includes(filterVal) && (!window._newWordsSets || !window._newWordsSets[filterVal])) {
        ensureNewWordsSet(filterVal);
    }

    // Filter items according to dropdown
    const filteredItems = [];
    allItems.forEach((it, origIdx) => {
        const itemObj = (typeof it === 'object' && it !== null) ? it : { word: it, lists: ['NWL', 'CSW'] };
        const lists = itemObj.lists || [];
        const word = (itemObj.word || '').toUpperCase().trim();
        let matches = false;
        if (filterVal === 'all') {
            matches = true;
        } else if (filterVal === 'csw_only') {
            matches = lists.includes('csw_only') || (lists.includes('CSW') && !lists.includes('NWL'));
        } else if (filterVal === 'new_nwl') {
            matches = lists.includes('new_nwl') || !!(window._newWordsSets && window._newWordsSets['new_nwl'] && window._newWordsSets['new_nwl'].has(word));
        } else if (filterVal === 'new_csw') {
            matches = lists.includes('new_csw') || !!(window._newWordsSets && window._newWordsSets['new_csw'] && window._newWordsSets['new_csw'].has(word));
        } else if (filterVal === 'new_added') {
            matches = lists.includes('new_added') || !!(window._newWordsSets && window._newWordsSets['new_added'] && window._newWordsSets['new_added'].has(word));
        } else if (filterVal === 'all_new') {
            matches = lists.includes('all_new') || lists.includes('new_nwl') || lists.includes('new_csw') || lists.includes('new_added') ||
                      !!(window._newWordsSets && window._newWordsSets['all_new'] && window._newWordsSets['all_new'].has(word)) ||
                      !!(window._newWordsSets && window._newWordsSets['new_added'] && window._newWordsSets['new_added'].has(word));
        } else {
            matches = lists.includes(filterVal);
        }
        if (matches) {
            filteredItems.push({ item: itemObj, origIdx: origIdx });
        }
    });

    if (totalCountEl) {
        if (filterVal === 'all') {
            totalCountEl.textContent = `Total Words: ${allItems.length.toLocaleString()}`;
        } else {
            totalCountEl.textContent = `Total Words: ${filteredItems.length.toLocaleString()} / ${allItems.length.toLocaleString()}`;
        }
    }

    // Update Remove button state based on selected row OR textbox content
    updateWorkOnRemoveBtnState();

    if (filteredItems.length === 0) {
        tableBody.innerHTML = `
            <div style="padding: 30px 20px; text-align: center; color: var(--text-secondary); opacity: 0.7; font-size: 0.95rem;">
                ${allItems.length === 0 ? 'No words in your list yet. Enter a word above to get started!' : 'No words in your list match the selected dictionary filter.'}
            </div>
        `;
        if (typeof initCustomScrollbarForElement === 'function') {
            initCustomScrollbarForElement('work-on-table-scroll', 'work-on-scrollbar-track', 'work-on-scrollbar-thumb');
        }
        return;
    }

    let rowsHtml = '';
    filteredItems.forEach((entry, displayIdx) => {
        const itemObj = entry.item;
        const origIdx = entry.origIdx;
        const word = (itemObj.word || '').toUpperCase();
        const lists = itemObj.lists || [];
        const isSelected = (selectedWorkOnIndex === origIdx);

        // Position number (1-based from top of table)
        const posNum = displayIdx + 1;

        // Render dictionary membership badges with high contrast across all layouts
        let badgesHtml = '<div style="display: flex; gap: 6px; justify-content: flex-end; align-items: center; width: 100%; white-space: nowrap;">';
        ['NWL', 'CSW', 'AW'].forEach(dictName => {
            if (lists.includes(dictName)) {
                let badgeClass = `work-on-badge work-on-badge-${dictName.toLowerCase()}`;
                badgesHtml += `<span class="${badgeClass}">${dictName}</span>`;
            }
        });
        badgesHtml += '</div>';

        const selectedClass = isSelected ? ' selected' : '';

        rowsHtml += `
            <div class="work-on-row${selectedClass}" data-orig-idx="${origIdx}" data-word="${word}" style="width: 100%; height: 44px; min-height: 44px; max-height: 44px; box-sizing: border-box; display: flex; align-items: center; justify-content: space-between;">
                <div class="work-on-col-num">
                    ${posNum}
                </div>
                <div class="work-on-col-word" style="flex: 1 1 0px; min-width: 0; text-align: left;">
                    <span class="clickable-word-link work-on-word-link" onclick="window.lookupWord('${word}', event)">
                        ${word}
                    </span>
                </div>
                <div class="work-on-col-lists" style="margin-left: auto; flex-shrink: 0; text-align: right; display: flex; justify-content: flex-end; align-items: center; white-space: nowrap;">
                    ${badgesHtml}
                </div>
            </div>
        `;
    });

    tableBody.innerHTML = rowsHtml;
    const targetRestore = prevScrollTop > 0
        ? prevScrollTop
        : ((typeof window._savedWorkOnScrollTop === 'number' && window._savedWorkOnScrollTop > 0) ? window._savedWorkOnScrollTop : 0);
    if (workOnScroll && targetRestore > 0) {
        workOnScroll.scrollTop = targetRestore;
    }

    // Attach row selection click listeners (clicking row toggles highlight/selection)
    tableBody.querySelectorAll('.work-on-row').forEach(row => {
        row.addEventListener('click', (e) => {
            // If user clicked the word link directly, don't toggle selection
            if (e.target.closest('.clickable-word-link')) return;

            const idx = parseInt(row.dataset.origIdx, 10);
            if (selectedWorkOnIndex === idx) {
                selectedWorkOnIndex = null;
            } else {
                selectedWorkOnIndex = idx;
            }
            renderWordsToWorkOnTable();
        });
    });

    if (typeof initCustomScrollbarForElement === 'function') {
        initCustomScrollbarForElement('work-on-table-scroll', 'work-on-scrollbar-track', 'work-on-scrollbar-thumb');
    }
}
window.renderWordsToWorkOnTable = renderWordsToWorkOnTable;

function restoreWordsToWorkOnPosition() {
    const workOnScroll = document.getElementById('work-on-table-scroll');
    const tableBody = document.getElementById('work-on-table-body');
    if (!workOnScroll || !tableBody) return;

    const wordToHighlight = window._savedWorkOnWord || null;
    const savedScrollTop = typeof window._savedWorkOnScrollTop === 'number' ? window._savedWorkOnScrollTop : null;

    if (!wordToHighlight && savedScrollTop === null) return;

    let targetRow = null;
    if (wordToHighlight) {
        try {
            targetRow = tableBody.querySelector(`.work-on-row[data-word="${CSS.escape(wordToHighlight)}"]`);
        } catch (_) {}
    }

    // Determine target scrollTop ONCE so subsequent ticks never get corrupted by scrolling offsets
    let targetScroll = null;
    if (savedScrollTop !== null && savedScrollTop >= 0) {
        targetScroll = savedScrollTop;
    } else if (targetRow) {
        const rowHeight = targetRow.offsetHeight || targetRow.clientHeight || 44;
        const containerHeight = workOnScroll.clientHeight || 440;
        const rowOffset = (targetRow.getBoundingClientRect().top - workOnScroll.getBoundingClientRect().top) + workOnScroll.scrollTop;
        targetScroll = Math.max(0, rowOffset - (containerHeight / 2) + (rowHeight / 2));
    }

    if (targetRow) {
        targetRow.classList.add('jump-target-pulse');
        setTimeout(() => {
            targetRow.classList.remove('jump-target-pulse');
        }, 2500);
    }

    if (targetScroll === null) return;

    const performScroll = () => {
        workOnScroll.scrollTop = targetScroll;
        if (typeof workOnScroll._updateCustomScrollbar === 'function') {
            workOnScroll._updateCustomScrollbar();
        } else if (typeof initCustomScrollbarForElement === 'function') {
            initCustomScrollbarForElement('work-on-table-scroll', 'work-on-scrollbar-track', 'work-on-scrollbar-thumb');
        }
    };

    // Apply immediately and across multiple animation frames / layout settling ticks
    performScroll();
    requestAnimationFrame(performScroll);
    setTimeout(performScroll, 40);
    setTimeout(performScroll, 120);
    setTimeout(performScroll, 250);
    setTimeout(performScroll, 400);
    setTimeout(performScroll, 600);

    if (wordToHighlight) {
        setTimeout(() => {
            window._savedWorkOnWord = null;
        }, 800);
    }
}
window.restoreWordsToWorkOnPosition = restoreWordsToWorkOnPosition;

function setupWordsToWorkOnTool() {
    const input = document.getElementById('work-on-input');
    const addBtn = document.getElementById('work-on-add-btn');
    const removeBtn = document.getElementById('work-on-remove-btn');
    const clearBtn = document.getElementById('work-on-clear-btn');
    const dictFilter = document.getElementById('work-on-dict-filter');

    if (addBtn && input) {
        const handleAdd = async () => {
            const word = input.value.trim().toUpperCase();
            if (!word) return;
            const ok = await addWordToWorkOn(word);
            if (ok) {
                input.value = '';
                input.focus();
            }
        };

        addBtn.addEventListener('click', handleAdd);
        input.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                handleAdd();
            }
        });

        const syncWithTypedWord = () => {
            const typed = input.value.trim().toUpperCase();
            const currentList = getWordsToWorkOn();
            const matchIdx = typed ? currentList.findIndex(item => {
                const w = (typeof item === 'object' && item !== null) ? item.word : item;
                return (w || '').toUpperCase() === typed;
            }) : -1;

            if (matchIdx !== -1) {
                if (selectedWorkOnIndex !== matchIdx) {
                    selectedWorkOnIndex = matchIdx;
                    renderWordsToWorkOnTable();
                } else {
                    updateWorkOnRemoveBtnState();
                }
            } else {
                // If user typed something that is NOT on the list, unselect any previous row selection
                if (typed && selectedWorkOnIndex !== null) {
                    selectedWorkOnIndex = null;
                    renderWordsToWorkOnTable();
                } else {
                    updateWorkOnRemoveBtnState();
                }
            }
        };

        input.addEventListener('input', syncWithTypedWord);
        input.addEventListener('keyup', syncWithTypedWord);
        input.addEventListener('change', syncWithTypedWord);
        input.addEventListener('cut', () => setTimeout(syncWithTypedWord, 0));
        input.addEventListener('paste', () => setTimeout(syncWithTypedWord, 0));
        input.addEventListener('blur', syncWithTypedWord);
    }

    if (removeBtn) {
        removeBtn.addEventListener('click', () => {
            removeSelectedWordToWorkOn();
        });
    }

    if (clearBtn) {
        clearBtn.addEventListener('click', () => {
            clearAllWordsToWorkOn();
        });
    }

    if (dictFilter) {
        dictFilter.addEventListener('change', () => {
            renderWordsToWorkOnTable();
        });
    }

    const workOnScroll = document.getElementById('work-on-table-scroll');
    if (workOnScroll && !workOnScroll._scrollTrackingBound) {
        workOnScroll._scrollTrackingBound = true;
        workOnScroll.addEventListener('scroll', () => {
            if (workOnScroll.scrollTop > 0) {
                window._savedWorkOnScrollTop = workOnScroll.scrollTop;
            }
        }, { passive: true });
    }
}
window.setupWordsToWorkOnTool = setupWordsToWorkOnTool;

// --- Sequence Tool Logic ---

function setupSequenceTool() {
    const searchBtn = document.getElementById('seq-search-btn');
    const input = document.getElementById('seq-input');

    if (searchBtn) {
        searchBtn.addEventListener('click', runSequenceSearch);
    }

    if (input) {
        input.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') runSequenceSearch();
        });
    }

    const toolsContent = document.querySelector('#page-tools .tools-content');
    if (toolsContent && !toolsContent._seqScrollBound) {
        toolsContent._seqScrollBound = true;
        toolsContent.addEventListener('scroll', () => {
            const activePane = document.querySelector('#page-tools .tool-pane.active');
            if (activePane && activePane.id === 'tool-sequence' && toolsContent.scrollTop > 0) {
                window._savedSequenceToolsContentScrollTop = toolsContent.scrollTop;
            }
        }, { passive: true });
    }
}

async function runSequenceSearch() {
    const inputEl = document.getElementById('seq-input');
    const modeEl = document.getElementById('seq-mode');
    const lengthEl = document.getElementById('seq-length');
    const dictEl = document.getElementById('seq-dict');
    const resultsContainer = document.getElementById('seq-results-container');

    const seq = inputEl.value.trim();
    const mode = modeEl.value;
    const length = lengthEl.value;
    const dictionary = dictEl ? dictEl.value : 'NWL';

    if (!seq) {
        resultsContainer.innerHTML = '<div class="seq-results-placeholder">Please enter a sequence.</div>';
        return;
    }

    resultsContainer.innerHTML = '<div style="padding:20px; text-align:center; color:#rgba(255,255,255,0.7);">Searching...</div>';

    if (window._seqSearchAbortController) {
        try { window._seqSearchAbortController.abort(); } catch (e) {}
    }
    window._seqSearchAbortController = new AbortController();
    const signal = window._seqSearchAbortController.signal;

    try {
        const response = await fetch('/api/tools/sequence', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            signal: signal,
            body: JSON.stringify({
                sequence: seq,
                mode: mode,
                length: length,
                dictionary: dictionary
            })
        });

        const data = await response.json();

        if (data.error) {
            resultsContainer.innerHTML = `<div style="padding:20px; color:#f43f5e;">Error: ${data.error}</div>`;
            return;
        }

        const words = data.results;
        const count = data.count;

        if (words.length === 0) {
            resultsContainer.innerHTML = '<div class="seq-results-placeholder">No words found.</div>';
            return;
        }

        // Render Results Table
        let html = `
            <div class="seq-results-header">
                Found ${count} words
            </div>
            <div class="list-scroll-area-wrapper" style="position: relative; flex: 1; min-height: 0; display: flex; flex-direction: column;">
                <div class="seq-scroll-area list-scroll-area" id="seq-list-results" style="height: 100%; overflow-y: auto; padding: 10px;">
                    <table class="group-table seq-output-table" style="width: 100%;">
                        <tbody>
        `;

        // Clickable words for Sequence search
        html += words.map(w => `
            <tr class="seq-word-row" data-word="${w}"><td class="seq-word-cell">
                <span class="clickable-word-link" onclick="window.lookupWord('${w}', event)" style="font-family: monospace;">${w}</span>
            </td></tr>
        `).join('');

        html += `
                        </tbody>
                    </table>
                </div>
                <div class="custom-scrollbar-track" id="seq-scrollbar-track">
                    <div class="custom-scrollbar-thumb" id="seq-scrollbar-thumb"></div>
                </div>
            </div>
        `;

        resultsContainer.innerHTML = html;
        initCustomScrollbarForElement('seq-list-results', 'seq-scrollbar-track', 'seq-scrollbar-thumb');

        const seqScrollArea = document.getElementById('seq-list-results');
        if (seqScrollArea) {
            seqScrollArea.addEventListener('scroll', () => {
                if (seqScrollArea.scrollTop > 0) {
                    window._savedSequenceScrollTop = seqScrollArea.scrollTop;
                }
            }, { passive: true });
        }

    } catch (err) {
        console.error("Sequence search failed:", err);
        resultsContainer.innerHTML = '<div style="padding:20px; color:#f43f5e;">Search failed.</div>';
    }
}

function restoreSequencePosition() {
    const seqScroll = document.getElementById('seq-list-results');
    const toolsContent = document.querySelector('#page-tools .tools-content');
    const seqPane = document.getElementById('tool-sequence');

    const wordToHighlight = window._savedSequenceWord || null;
    const savedScrollTop = (typeof window._savedSequenceScrollTop === 'number') ? window._savedSequenceScrollTop : null;
    const savedToolsContentScrollTop = (typeof window._savedSequenceToolsContentScrollTop === 'number') ? window._savedSequenceToolsContentScrollTop : null;

    if (!wordToHighlight && savedScrollTop === null && savedToolsContentScrollTop === null) return;

    let targetRow = null;
    if (wordToHighlight && seqScroll) {
        try {
            targetRow = seqScroll.querySelector(`.seq-word-row[data-word="${CSS.escape(wordToHighlight)}"]`) ||
                        seqScroll.querySelector(`[data-word="${CSS.escape(wordToHighlight)}"]`);
            if (!targetRow) {
                const links = seqScroll.querySelectorAll('.clickable-word-link');
                for (const link of links) {
                    if (link.textContent.trim().toUpperCase() === wordToHighlight) {
                        targetRow = link.closest('tr') || link;
                        break;
                    }
                }
            }
        } catch (_) {}
    }

    let targetScroll = null;
    if (savedScrollTop !== null && savedScrollTop >= 0) {
        targetScroll = savedScrollTop;
    } else if (targetRow && seqScroll) {
        const rowHeight = targetRow.offsetHeight || targetRow.clientHeight || 28;
        const containerHeight = seqScroll.clientHeight || 400;
        const rowOffset = (targetRow.getBoundingClientRect().top - seqScroll.getBoundingClientRect().top) + seqScroll.scrollTop;
        targetScroll = Math.max(0, rowOffset - (containerHeight / 2) + (rowHeight / 2));
    }

    if (targetRow) {
        targetRow.classList.add('jump-target-pulse');
        setTimeout(() => {
            targetRow.classList.remove('jump-target-pulse');
        }, 2500);
    }

    const performScroll = () => {
        if (seqScroll && targetScroll !== null) {
            seqScroll.scrollTop = targetScroll;
            if (typeof seqScroll._updateCustomScrollbar === 'function') {
                seqScroll._updateCustomScrollbar();
            } else if (typeof initCustomScrollbarForElement === 'function') {
                initCustomScrollbarForElement('seq-list-results', 'seq-scrollbar-track', 'seq-scrollbar-thumb');
            }
        }
        if (toolsContent && savedToolsContentScrollTop !== null && savedToolsContentScrollTop >= 0) {
            toolsContent.scrollTop = savedToolsContentScrollTop;
        }
        if (seqPane && window._savedToolScrollPositions && typeof window._savedToolScrollPositions['sequence'] === 'number') {
            seqPane.scrollTop = window._savedToolScrollPositions['sequence'];
        }

        if (targetRow) {
            const rect = targetRow.getBoundingClientRect();
            const isInView = (rect.top >= 0 && rect.bottom <= (window.innerHeight || document.documentElement.clientHeight));
            if (!isInView && typeof targetRow.scrollIntoView === 'function') {
                targetRow.scrollIntoView({ behavior: 'auto', block: 'center' });
            }
        }
    };

    performScroll();
    requestAnimationFrame(performScroll);
    setTimeout(performScroll, 30);
    setTimeout(performScroll, 100);
    setTimeout(performScroll, 250);
    setTimeout(performScroll, 450);

    if (wordToHighlight) {
        setTimeout(() => {
            window._savedSequenceWord = null;
        }, 1200);
    }
}
window.restoreSequencePosition = restoreSequencePosition;


// --- Manual Tool Logic ---

let manualSolvedWords = [];

function setupManualTool() {
    try {
        const solveBtn = document.getElementById('direct-solve-btn');
        if (solveBtn) {
            solveBtn.onclick = (e) => {
                console.log("Button clicked from onclick");
                runManualSolve();
            };
        }

        const clearBtn = document.getElementById('manual-clear-btn');
        if (clearBtn) {
            const handleClear = (e) => {
                if (e) e.preventDefault();
                console.log("[ManualSolver] Clear button clicked.");
                clearManualGrid();
            };
            clearBtn.onclick = handleClear;
            clearBtn.addEventListener('click', handleClear);
        }

        const dimSelect = document.getElementById('manual-dim');
        if (dimSelect) {
            dimSelect.onchange = (e) => renderManualGrid(e.target.value);
            renderManualGrid(dimSelect.value);
        }
    } catch (e) {
        console.error("Manual tool setup failed:", e);
    }
}

function clearManualGrid() {
    console.log("[ManualSolver] clearManualGrid initiated.");
    const gridEl = document.getElementById('manual-grid');
    if (gridEl) {
        // Query both class and input tags for bulletproof lookup
        const cells = gridEl.querySelectorAll('input, .manual-cell');
        console.log(`[ManualSolver] Clearing ${cells.length} grid inputs.`);
        cells.forEach(cell => {
            cell.value = '';
            cell.setAttribute('value', '');
        });
        if (cells[0]) {
            cells[0].focus();
        }
    } else {
        console.warn("[ManualSolver] #manual-grid element not found!");
    }
    
    manualSolvedWords = [];
    const res = document.getElementById('manual-results-container');
    if (res) {
        res.innerHTML = '<div class="seq-results-placeholder" style="padding: 20px; color: var(--muted-text);">Ready to solve...</div>';
    }
}

function renderManualGrid(dims) {
    const gridEl = document.getElementById('manual-grid');
    if (!gridEl) return;

    try {
        const [rows, cols] = dims.split('x').map(Number);
        if (window.innerWidth <= 900) {
            gridEl.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;
            gridEl.style.gridTemplateRows = `repeat(${rows}, auto)`;
            gridEl.style.width = '100%';
            gridEl.style.maxWidth = `${cols * 45}px`;
        } else {
            gridEl.style.gridTemplateColumns = `repeat(${cols}, 55px)`;
            gridEl.style.gridTemplateRows = `repeat(${rows}, 55px)`;
            gridEl.style.width = 'auto';
            gridEl.style.maxWidth = 'none';
        }
        gridEl.innerHTML = '';

        for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
                const input = document.createElement('input');
                input.className = 'manual-cell';
                input.maxLength = 2;
                input.placeholder = '?';
                input.oninput = (e) => {
                    const val = e.target.value.toUpperCase();
                    e.target.value = val;
                    if (val.length === 2 || (val.length === 1 && val !== 'Q')) {
                        if (input.nextElementSibling) input.nextElementSibling.focus();
                    }
                };
                input.onkeydown = (e) => {
                    if (e.key === 'Backspace' && !input.value) {
                        if (input.previousElementSibling) input.previousElementSibling.focus();
                    }
                };
                gridEl.appendChild(input);
            }
        }

        const res = document.getElementById('manual-results-container');
        if (res) {
            res.style.display = 'flex';
            res.innerHTML = '<div class="seq-results-placeholder" style="padding: 20px; color: var(--muted-text);">Ready to solve...</div>';
        }
    } catch (err) {
        console.error("Grid render failed:", err);
    }
}

async function runManualSolve() {
    const solveBtn = document.getElementById('direct-solve-btn');
    const gridEl = document.getElementById('manual-grid');
    const dictEl = document.getElementById('manual-dict');
    const dimSelect = document.getElementById('manual-dim');
    const resultsContainer = document.getElementById('manual-results-container');

    if (!gridEl || !dimSelect || !solveBtn || !resultsContainer) {
        alert("Tool elements not found. Please refresh.");
        return;
    }

    try {
        const [rows, cols] = dimSelect.value.split('x').map(Number);
        const cells = gridEl.querySelectorAll('.manual-cell');
        const board = [];
        let idx = 0;
        let missing = false;

        for (let r = 0; r < rows; r++) {
            const row = [];
            for (let c = 0; c < cols; c++) {
                const v = cells[idx++].value.trim().toUpperCase();
                if (!v) missing = true;
                row.push(v);
            }
            board.push(row);
        }

        if (missing) {
            alert("Please fill all cells first.");
            return;
        }

        solveBtn.innerText = "Solving...";
        solveBtn.disabled = true;

        const min_word_length = window._displayedParams ? (window._displayedParams.min || 3) : 3;
        const resp = await fetch('/api/tools/manual_solve', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ board, dictionary: dictEl.value, min_word_length })
        });
        const data = await resp.json();

        if (data.error) {
            alert("Solve error: " + data.error);
            return;
        }

        if (data.board_matches_active_room) {
            resultsContainer.innerHTML = '<div style="padding: 30px; text-align: center; color: #f87171;">⚠️ Active Room Match - Solve Blocked</div>';
            return;
        }

        manualSolvedWords = data.results;
        revealManualWords(true);

    } catch (err) {
        alert("Solve failed: " + err.message);
    } finally {
        solveBtn.innerText = "Solve";
        solveBtn.disabled = false;
    }
}

function revealManualWords(forceShow = false) {
    const resultsContainer = document.getElementById('manual-results-container');
    const revealBtn = document.getElementById('manual-reveal-btn');

    if (!forceShow && resultsContainer.style.display === 'flex') {
        resultsContainer.style.display = 'none';
        if (revealBtn) revealBtn.innerText = "Reveal Words";
        return;
    }

    if (manualSolvedWords.length === 0) {
        resultsContainer.innerHTML = '<div class="seq-results-placeholder" style="padding: 20px; color: var(--muted-text);">No words found on this board.</div>';
    } else {
        let html = `
            <div style="padding: 12px 20px; border-bottom: 1px solid rgba(var(--text-primary-rgb), 0.1); background: rgba(var(--text-primary-rgb), 0.05); font-weight: 700; color: #4facfe; text-transform: uppercase; letter-spacing: 1px; font-size: 0.85rem;">
                Found ${manualSolvedWords.length} words
            </div>
            <div style="flex: 1; overflow-y: auto; padding: 20px;">
                <div style="display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 10px;">
        `;

        html += manualSolvedWords.map(w => {
            let fontSize = "1.1rem";
            if (w.length >= 12) {
                fontSize = "0.75rem";
            } else if (w.length >= 10) {
                fontSize = "0.85rem";
            } else if (w.length >= 8) {
                fontSize = "0.95rem";
            }
            return `
                <div class="clickable-word-link" onclick="window.lookupWord('${w}', event)" title="${w}" style="padding: 10px 6px; background: rgba(var(--text-primary-rgb), 0.05); border: 1px solid rgba(var(--text-primary-rgb), 0.1); border-radius: 10px; color: var(--text-primary); font-family: 'JetBrains Mono', monospace; text-align: center; font-size: ${fontSize}; transition: all 0.2s; cursor: pointer; box-shadow: 0 2px 4px rgba(0,0,0,0.05); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">
                    ${w}
                </div>
            `;
        }).join('');

        html += `
                </div>
            </div>
        `;
        resultsContainer.innerHTML = html;
    }

    resultsContainer.style.display = 'flex';
    if (revealBtn) revealBtn.innerText = "Hide Words";
}

// --- Helper: Setup CC, FC, ADD buttons along bottom of panel (matching definition pop-ups) ---

window.setupWordDefActionButtons = function (prefix, word, dictionary = null) {
    const actionsEl = document.getElementById(`${prefix}-actions`);
    if (!actionsEl) return;
    if (!word) {
        actionsEl.style.display = 'none';
        return;
    }
    const cleanWord = String(word).trim().toUpperCase();
    const ccBtn = document.getElementById(`${prefix}-cc-btn`);
    const fcBtn = document.getElementById(`${prefix}-fc-btn`);
    const addBtn = document.getElementById(`${prefix}-add-btn`);
    const addedBadge = document.getElementById(`${prefix}-added-badge`);
    const actionRightEl = actionsEl.querySelector('.tool-def-action-right');

    actionsEl.style.display = 'flex';

    if (ccBtn) {
        ccBtn.onclick = (e) => {
            if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
            if (typeof window.searchWordInComboChecker === 'function') {
                window.searchWordInComboChecker(cleanWord, dictionary, 'page-tools');
            }
        };
    }

    if (fcBtn) {
        fcBtn.dataset.word = cleanWord;
        fcBtn.innerHTML = 'FC';
        fcBtn.title = 'Search word in Find Count (Tools)';
        fcBtn.onclick = (e) => {
            if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
            if (typeof window.navigateToFindCount === 'function') {
                window.navigateToFindCount(cleanWord, 'page-tools');
            }
        };

        if (!window._wordTallyCache) window._wordTallyCache = {};
        const updateFcBtn = (cnt) => {
            fcBtn.innerHTML = `FC <span class="fc-btn-count" style="font-size: 0.82em; font-weight: 600; margin-left: 2px;">(${cnt})</span>`;
            fcBtn.title = `Find Count (FC): found by ${cnt} player${cnt === 1 ? '' : 's'}`;
        };

        const now = Date.now();
        const cached = window._wordTallyCache[cleanWord];
        if (cached && (now - (cached.time || 0) < 5000)) {
            const cnt = (cached.data && typeof cached.data.count === 'number') ? cached.data.count : (typeof cached.count === 'number' ? cached.count : 0);
            updateFcBtn(cnt);
        } else {
            fetch(`/api/word_tally/${encodeURIComponent(cleanWord)}?t=${now}`)
                .then(res => res.json())
                .then(data => {
                    window._wordTallyCache[cleanWord] = { time: Date.now(), data: data, count: (data && typeof data.count === 'number') ? data.count : 0 };
                    const cnt = (data && typeof data.count === 'number') ? data.count : 0;
                    if (fcBtn.dataset.word === cleanWord) {
                        updateFcBtn(cnt);
                    }
                })
                .catch(err => {
                    console.error('[setupWordDefActionButtons] Error fetching word tally for FC:', err);
                });
        }
    }

    const currentList = (typeof getWordsToWorkOn === 'function') ? getWordsToWorkOn() : [];
    const isAlreadyOnList = currentList.some(item => {
        const w = (typeof item === 'object' && item !== null) ? item.word : item;
        return (w || '').toUpperCase() === cleanWord;
    });

    if (addBtn) {
        if (isAlreadyOnList) {
            if (actionRightEl) actionRightEl.style.display = 'none';
            addBtn.style.display = 'none';
            addBtn.textContent = 'ADD';
            addBtn.classList.remove('is-added');
            if (addedBadge) addedBadge.style.display = 'none';
            addBtn.onclick = null;
        } else {
            if (actionRightEl) actionRightEl.style.display = 'flex';
            addBtn.style.display = 'inline-flex';
            addBtn.style.pointerEvents = 'auto';
            addBtn.style.opacity = '1';
            addBtn.textContent = 'ADD';
            addBtn.classList.remove('is-added');
            if (addedBadge) addedBadge.style.display = 'none';
            addBtn.onclick = async (e) => {
                if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
                if (typeof addWordToWorkOn === 'function') {
                    const ok = await addWordToWorkOn(cleanWord);
                    if (ok) {
                        addBtn.textContent = 'ADDED';
                        addBtn.classList.add('is-added');
                        addBtn.style.pointerEvents = 'none';
                        if (addedBadge) addedBadge.style.display = 'none';
                    }
                }
            };
        }
    }
};

// --- Random Word Tool Logic ---

function setupRandomWordTool() {
    const modeSelect = document.getElementById('random-letter-mode-filter');
    const allOpt = document.getElementById('random-letter-all-option');
    if (modeSelect && !modeSelect._modeSyncBound) {
        modeSelect._modeSyncBound = true;
        const syncDefaultLabel = () => {
            if (allOpt) {
                allOpt.textContent = (modeSelect.value === 'contains') ? 'Any' : 'All';
            }
        };
        modeSelect.addEventListener('change', syncDefaultLabel);
        syncDefaultLabel();
    }

    const genBtn = document.getElementById('random-gen-btn');
    if (genBtn) {
        genBtn.addEventListener('click', generateRandomWord);
    }
    const lengthEl = document.getElementById('random-length');
    if (lengthEl) {
        lengthEl.addEventListener('change', () => {
            const displayEl = document.getElementById('random-word-display');
            const val = parseInt(lengthEl.value, 10);
            if (displayEl && !isNaN(val)) {
                window.applyDynamicSequenceStyle(displayEl, val);
            }
        });
    }
}

async function generateRandomWord() {
    const lengthEl = document.getElementById('random-length');
    const modeEl = document.getElementById('random-letter-mode-filter');
    const containsEl = document.getElementById('random-contains');
    const dictEl = document.getElementById('random-dict');
    const displayEl = document.getElementById('random-word-display');
    const genBtn = document.getElementById('random-gen-btn');
    const actionsEl = document.getElementById('random-word-actions');

    const length = lengthEl ? lengthEl.value : 'all';
    const letterMode = modeEl ? modeEl.value : 'starts_with';
    const contains = containsEl ? containsEl.value : 'all';
    const dictionary = dictEl ? dictEl.value : 'CSW';

    genBtn.innerText = "Generating...";
    genBtn.disabled = true;
    displayEl.innerHTML = ''; // Clear while loading
    if (actionsEl) actionsEl.style.display = 'none';
    const badgesEl = document.getElementById('random-word-badges');
    if (badgesEl) badgesEl.style.display = 'none';
    const defEl = document.getElementById('random-word-definition');
    if (defEl) defEl.innerHTML = '';

    try {
        const url = `/api/tools/random_word?length=${encodeURIComponent(length)}&dictionary=${encodeURIComponent(dictionary)}&contains=${encodeURIComponent(contains)}&letter_mode=${encodeURIComponent(letterMode)}`;
        const response = await fetch(url);
        const data = await response.json();

        if (data.error) {
            displayEl.innerHTML = `<span style="font-size: 1.5rem; color: #f43f5e;">${data.error}</span>`;
            if (actionsEl) actionsEl.style.display = 'none';
            return;
        }

        const word = data.word;
        const definition = data.definition || "No definition available.";

        // Add a class to re-trigger animation
        displayEl.classList.remove('random-word-large');
        void displayEl.offsetWidth; // Trigger reflow
        displayEl.classList.add('random-word-large');

        displayEl.innerText = word;
        window.applyDynamicSequenceStyle(displayEl, word);

        const badgesEl = document.getElementById('random-word-badges');
        const lenBadgeEl = document.getElementById('random-word-len-badge');
        const listsEl = document.getElementById('random-word-lists-container');
        const divBadgeEl = document.getElementById('random-word-div-badge');
        const dInfo = data && data.division_info;
        if (badgesEl && lenBadgeEl && listsEl) {
            lenBadgeEl.textContent = `${word.length}L`;
            listsEl.innerHTML = '';
            const lists = Array.isArray(data && data.lists) ? data.lists : [];
            ['NWL', 'CSW', 'AW'].forEach(dictName => {
                if (lists.includes(dictName)) {
                    const badge = document.createElement('span');
                    badge.className = `work-on-badge work-on-badge-${dictName.toLowerCase()}`;
                    badge.textContent = dictName;
                    listsEl.appendChild(badge);
                }
            });
            if (data && (data.is_new || lists.includes('all_new') || lists.includes('new_nwl') || lists.includes('new_csw') || lists.includes('new_added'))) {
                const newEl = document.createElement('span');
                newEl.className = 'work-on-new-label';
                newEl.textContent = 'NEW';
                newEl.title = 'Recently added to word list';
                listsEl.appendChild(newEl);
            }
            if (divBadgeEl) {
                if (dInfo && (dInfo.has_divisions || (dInfo.length && dInfo.length >= 5))) {
                    const divLabel = `Div ${dInfo.division || 1} of ${dInfo.max_divisions || 1} (${dInfo.points || dInfo.base_points || 0} of ${dInfo.max_points || 0} pts)`;
                    divBadgeEl.textContent = divLabel;
                    divBadgeEl.title = `Point Value: ${dInfo.points || dInfo.base_points || 0} pts (Division ${dInfo.division || 1} of ${dInfo.max_divisions || 1}, Max: ${dInfo.max_points || 0} pts)`;
                    divBadgeEl.style.display = 'inline-flex';
                } else if (dInfo && (dInfo.points || dInfo.base_points)) {
                    const pts = dInfo.points || dInfo.base_points || 1;
                    divBadgeEl.textContent = `${pts} pt${pts === 1 ? '' : 's'}`;
                    divBadgeEl.title = `Point Value: ${pts} pt${pts === 1 ? '' : 's'}`;
                    divBadgeEl.style.display = 'inline-flex';
                } else {
                    divBadgeEl.textContent = '';
                    divBadgeEl.style.display = 'none';
                }
            }
            badgesEl.style.display = 'flex';
        }

        if (defEl) {
            defEl.style.opacity = '0';
            let html = '';
            if (data.pronunciation) {
                html += `<div class="pronunciation" style="margin-bottom: 8px; font-size: 1.5rem; letter-spacing: 2px;">${data.pronunciation}</div>`;
            }
            html += `<div class="definition-text" style="font-size: 1.2rem; line-height: 1.5;">${window.formatDefinitionWithLinks(definition) || "No definition available."}</div>`;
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
            defEl.innerHTML = html;
            setTimeout(() => {
                defEl.style.transition = 'opacity 0.5s ease';
                defEl.style.opacity = '1';
                // Scroll smoothly on mobile viewports so the definition and Wikipedia button fit completely onto the screen
                const isMobile = window.innerWidth <= 900 || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
                if (isMobile) {
                    const wikiBtn = defEl.querySelector('.definition-wiki-row');
                    const actionsEl = document.querySelector('.random-word-container .tool-def-actions');
                    const contentEl = document.querySelector('#page-tools .tools-content');
                    if (contentEl) {
                        setTimeout(() => {
                            if (wikiBtn) {
                                wikiBtn.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                            } else if (actionsEl) {
                                actionsEl.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                            } else {
                                defEl.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                            }
                        }, 120);
                    }
                }
            }, 100);
        }

        // Setup CC, FC, ADD buttons along bottom of panel
        if (typeof window.setupWordDefActionButtons === 'function') {
            window.setupWordDefActionButtons('random-word', word, dictionary);
        }

    } catch (err) {
        console.error("Random word fetch failed:", err);
        displayEl.innerHTML = `<span style="font-size: 1.5rem; color: #f43f5e;">Error loading random word.</span>`;
        if (actionsEl) actionsEl.style.display = 'none';
    } finally {
        genBtn.innerText = "Generate Random Word";
        genBtn.disabled = false;
    }
}

// --- Word of the Day Tool Logic ---

function setupWotdTool() {
    // This is mainly for manual navigation/initialization
}

let lastWotdDate = null;

async function updateWotd() {
    const displayEl = document.getElementById('wotd-display');
    if (!displayEl) return;

    // Only skip if we already have the word for TODAY
    const todayStr = new Date().toISOString().split('T')[0];
    if (displayEl.innerText.trim() !== '' && lastWotdDate === todayStr) return;

    displayEl.innerHTML = '<span style="font-size: 1.5rem; opacity: 0.5;">Loading...</span>';

    try {
        const response = await fetch(`/api/tools/wotd?_t=${Date.now()}`);
        const data = await response.json();

        if (data.error) {
            displayEl.innerText = 'Error loading word';
            return;
        }

        displayEl.innerText = data.word;
        requestAnimationFrame(() => {
            window.applyDynamicValidationStyle(displayEl, data.word);
        });
        setTimeout(() => {
            window.applyDynamicValidationStyle(displayEl, data.word);
        }, 60);

        const badgesEl = document.getElementById('wotd-badges');
        const lenBadgeEl = document.getElementById('wotd-len-badge');
        const listsEl = document.getElementById('wotd-lists-container');
        if (badgesEl && lenBadgeEl && listsEl) {
            lenBadgeEl.textContent = `${data.word.length}L`;
            listsEl.innerHTML = '';
            const lists = Array.isArray(data && data.lists) ? data.lists : [];
            ['NWL', 'CSW', 'AW'].forEach(dictName => {
                if (lists.includes(dictName)) {
                    const badge = document.createElement('span');
                    badge.className = `work-on-badge work-on-badge-${dictName.toLowerCase()}`;
                    badge.textContent = dictName;
                    listsEl.appendChild(badge);
                }
            });
            if (data && (data.is_new || lists.includes('all_new') || lists.includes('new_nwl') || lists.includes('new_csw') || lists.includes('new_added'))) {
                const newEl = document.createElement('span');
                newEl.className = 'work-on-new-label';
                newEl.textContent = 'NEW';
                newEl.title = 'Recently added to word list';
                listsEl.appendChild(newEl);
            }
            badgesEl.style.display = 'flex';
        }

        lastWotdDate = data.date; // Use the date confirmed by the server
        const defEl = document.getElementById('wotd-definition');
        if (defEl) {
            let html = '';
            if (data.pronunciation) {
                html += `<div class="pronunciation" style="margin-bottom: 5px;">${data.pronunciation}</div>`;
            }
            html += `<div class="definition-text">${window.formatDefinitionWithLinks(data.definition) || "No definition available."}</div>`;
            const dInfo = data && data.division_info;
            if (dInfo && (dInfo.has_divisions || (dInfo.length && dInfo.length >= 5))) {
                const divLabel = `Div ${dInfo.division || 1} of ${dInfo.max_divisions || 1} (${dInfo.points || dInfo.base_points || 0} of ${dInfo.max_points || 0} pts)`;
                html += `<div class="definition-division-row"><span class="tool-def-division-badge" title="Point Value: ${dInfo.points || dInfo.base_points || 0} pts (Division ${dInfo.division || 1} of ${dInfo.max_divisions || 1}, Max: ${dInfo.max_points || 0} pts)">${divLabel}</span></div>`;
            } else if (dInfo && (dInfo.points || dInfo.base_points)) {
                const pts = dInfo.points || dInfo.base_points || 1;
                html += `<div class="definition-division-row"><span class="tool-def-division-badge" title="Point Value: ${pts} pt${pts === 1 ? '' : 's'}">${pts} pt${pts === 1 ? '' : 's'}</span></div>`;
            }
            if ((data.is_noun && data.wiki_url) || (data.wiki_url && data.is_noun !== false)) {
                const wikiTitle = data.wiki_title || data.word;
                const safeTitle = (wikiTitle || '').replace(/'/g, "\\'");
                const safeUrl = (data.wiki_url || '').replace(/'/g, "\\'");
                const safeWord = (data.word || '').replace(/'/g, "\\'");
                html += `<div class="definition-wiki-row"><button type="button" class="definition-wiki-link" onclick="if(window.openWikipediaModal)window.openWikipediaModal('${safeTitle}', '${safeUrl}', '${safeWord}');" title="Read Wikipedia article for ${wikiTitle}"><span>📖 Wikipedia:</span> <span class="wiki-title-text">${wikiTitle}</span> <span class="wiki-external-arrow">↗</span></button></div>`;
            }
            if (data.image_url) {
                html += `<div class="definition-image-container" style="margin-top: 15px; text-align: center;"><img src="${data.image_url}" class="definition-image" style="max-width: 100%; max-height: 180px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.1); box-shadow: 0 4px 15px rgba(0,0,0,0.4);" /></div>`;
            }
            defEl.innerHTML = html;
        }
    } catch (err) {
        console.error("WOTD fetch failed:", err);
        displayEl.innerText = 'Offline';
    }
}

// --- Subanagrams Tool Logic ---

let _subCurrentLetters = '';
let _subAllWords = [];
let _subFoundWords = new Set();
let _subIsRevealed = false;
let _subFeedbackTimeout = null;
let _subCurrentMode = 'word';
let _subCurrentMinLength = 2;
let _subAbortController = null;
let _isSubLoading = false;

function highlightToolInput(inputEl, isValid) {
    if (!inputEl) return;
    if (inputEl._borderTimeout) {
        clearTimeout(inputEl._borderTimeout);
        inputEl._borderTimeout = null;
    }
    const color = isValid ? '#4caf50' : '#ff5252';
    const shadow = isValid ? '0 0 10px rgba(76, 175, 80, 0.75)' : '0 0 10px rgba(255, 82, 82, 0.75)';

    inputEl.classList.remove('tool-input-valid', 'tool-input-invalid');
    inputEl.classList.add(isValid ? 'tool-input-valid' : 'tool-input-invalid');

    inputEl.style.setProperty('border-color', color, 'important');
    inputEl.style.setProperty('border-width', '2px', 'important');
    inputEl.style.setProperty('border-style', 'solid', 'important');
    inputEl.style.setProperty('box-shadow', shadow, 'important');
    inputEl.style.setProperty('outline', 'none', 'important');

    inputEl._borderTimeout = setTimeout(() => {
        if (inputEl) {
            inputEl.classList.remove('tool-input-valid', 'tool-input-invalid');
            inputEl.style.removeProperty('border-color');
            inputEl.style.removeProperty('border-width');
            inputEl.style.removeProperty('border-style');
            inputEl.style.removeProperty('box-shadow');
            inputEl.style.removeProperty('outline');
            inputEl._borderTimeout = null;
        }
    }, 500);
}
window.highlightToolInput = highlightToolInput;

function setupSubanagramsTool() {
    const findAllBtn = document.getElementById('sub-find-all-btn');
    const practiceBtn = document.getElementById('sub-practice-btn');
    const randomBtn = document.getElementById('sub-random-btn');
    const customInput = document.getElementById('sub-input');
    // Manual tab controls
    const dictSelect = document.getElementById('sub-dict');
    const minLenSelect = document.getElementById('sub-min-len');
    // Random tab controls
    const lengthSelect = document.getElementById('sub-length');
    const dictSelectRandom = document.getElementById('sub-dict-random');
    const minLenSelectRandom = document.getElementById('sub-min-len-random');
    const modeSelect = document.getElementById('sub-gen-mode');
    const mustHaveSelectRandom = document.getElementById('sub-must-have-random');
    // Practice section controls
    const wordInput = document.getElementById('sub-word-input');
    const submitBtn = document.getElementById('sub-submit-word-btn');
    const revealBtn = document.getElementById('sub-reveal-btn');
    const resetBtn = document.getElementById('sub-reset-btn');
    // Tabs
    const tabManual = document.getElementById('sub-tab-manual');
    const tabRandom = document.getElementById('sub-tab-random');
    const panelManual = document.getElementById('sub-panel-manual');
    const panelRandom = document.getElementById('sub-panel-random');

    // Helper: get active dict
    function getDict() {
        const manualActive = panelManual && panelManual.style.display !== 'none';
        return manualActive
            ? (dictSelect ? dictSelect.value : 'CSW')
            : (dictSelectRandom ? dictSelectRandom.value : 'CSW');
    }
    // Helper: get active min length
    function getMinLen() {
        const manualActive = panelManual && panelManual.style.display !== 'none';
        return manualActive
            ? parseInt(minLenSelect ? minLenSelect.value : '2') || 2
            : parseInt(minLenSelectRandom ? minLenSelectRandom.value : '2') || 2;
    }
    // Helper: get active must have letter
    function getMustHave() {
        return mustHaveSelectRandom ? (mustHaveSelectRandom.value || '').trim().toUpperCase() : '';
    }

    // Tab switching
    function switchTab(tab) {
        const isManual = tab === 'manual';
        if (tabManual) {
            tabManual.classList.toggle('active', isManual);
            tabManual.style.background = '';
            tabManual.style.borderBottom = '';
            tabManual.style.color = '';
        }
        if (tabRandom) {
            tabRandom.classList.toggle('active', !isManual);
            tabRandom.style.background = '';
            tabRandom.style.borderBottom = '';
            tabRandom.style.color = '';
        }
        if (panelManual) panelManual.style.display = isManual ? 'flex' : 'none';
        if (panelRandom) {
            panelRandom.style.display = isManual ? 'none' : 'flex';
            if (!isManual) clampMinLen();
        }
    }

    if (tabManual) tabManual.addEventListener('click', () => switchTab('manual'));
    if (tabRandom) tabRandom.addEventListener('click', () => switchTab('random'));

    // Enforce min ≤ seq length in Random tab
    function clampMinLen() {
        if (!lengthSelect || !minLenSelectRandom) return;
        const seqLen = parseInt(lengthSelect.value) || 8;
        Array.from(minLenSelectRandom.options).forEach(opt => {
            const val = parseInt(opt.value);
            opt.disabled = val > seqLen;
            opt.hidden = val > seqLen;
        });
        if (parseInt(minLenSelectRandom.value) > seqLen) {
            minLenSelectRandom.value = String(seqLen);
        }
    }
    if (lengthSelect) {
        lengthSelect.addEventListener('change', () => {
            clampMinLen();
        });
    }
    clampMinLen();

    if (findAllBtn) {
        findAllBtn.addEventListener('pointerdown', (e) => {
            if (document.activeElement === customInput) {
                e.preventDefault();
            }
        });
        findAllBtn.addEventListener('click', () => {
            const raw = customInput ? customInput.value.trim() : '';
            const dict = getDict();
            const minLen = getMinLen();
            if (raw) {
                findAndRevealAllSubanagrams(raw, dict, minLen);
            } else if (_subCurrentLetters) {
                findAndRevealAllSubanagrams(_subCurrentLetters, dict, minLen);
            } else {
                const len = lengthSelect ? parseInt(lengthSelect.value) || 8 : 8;
                const mode = modeSelect ? modeSelect.value : 'word';
                const mustHave = getMustHave();
                generateRandomSubanagrams(len, dict, mode, true, minLen, mustHave);
            }
        });
    }

    if (practiceBtn) {
        practiceBtn.addEventListener('click', () => {
            const raw = customInput ? customInput.value.trim() : '';
            const dict = getDict();
            const minLen = getMinLen();
            if (raw) {
                loadCustomSubanagrams(raw, dict, minLen);
            } else if (_subCurrentLetters) {
                _subIsRevealed = false;
                updateSubanagramsHeader();
                renderSubanagramsResults();
                const wi = document.getElementById('sub-word-input');
                if (wi) wi.focus();
            } else {
                const len = lengthSelect ? parseInt(lengthSelect.value) || 8 : 8;
                const mode = modeSelect ? modeSelect.value : 'word';
                const mustHave = getMustHave();
                generateRandomSubanagrams(len, dict, mode, false, minLen, mustHave);
            }
        });
    }

    if (randomBtn) {
        randomBtn.addEventListener('click', () => {
            const len = lengthSelect ? parseInt(lengthSelect.value) || 8 : 8;
            const dict = getDict();
            const mode = modeSelect ? modeSelect.value : 'word';
            const minLen = getMinLen();
            const mustHave = getMustHave();
            generateRandomSubanagrams(len, dict, mode, false, minLen, mustHave);
        });
    }

    if (customInput) {
        customInput.addEventListener('focus', function() { this.value = ''; });
        customInput.addEventListener('click', function() { this.value = ''; });
        const handleCustomEnter = (e) => {
            if (e.key === 'Enter' || e.keyCode === 13 || e.which === 13) {
                e.preventDefault();
                const raw = customInput.value.trim();
                const dict = getDict();
                const minLen = getMinLen();
                if (raw) {
                    findAndRevealAllSubanagrams(raw, dict, minLen);
                } else {
                    highlightToolInput(customInput, false);
                }
            }
        };
        customInput.addEventListener('keydown', handleCustomEnter);
        customInput.addEventListener('keypress', handleCustomEnter);
        customInput.addEventListener('search', () => {
            const raw = customInput.value.trim();
            const dict = getDict();
            const minLen = getMinLen();
            if (raw) {
                findAndRevealAllSubanagrams(raw, dict, minLen);
            } else {
                highlightToolInput(customInput, false);
            }
        });
    }

    // Dropdowns do not auto-generate or reload; user presses Random / Find All Words / Practice.

    if (submitBtn) {
        submitBtn.addEventListener('pointerdown', (e) => {
            e.preventDefault();
        });
        submitBtn.addEventListener('click', (e) => {
            e.preventDefault();
            submitSubanagramWord();
        });
    }

    if (wordInput) {
        wordInput.addEventListener('focus', function() { this.value = ''; });
        wordInput.addEventListener('click', function() { this.value = ''; });
        const handleWordEnter = (e) => {
            if (e.key === 'Enter' || e.keyCode === 13 || e.which === 13) {
                e.preventDefault();
                submitSubanagramWord();
            }
        };
        wordInput.addEventListener('keydown', handleWordEnter);
        wordInput.addEventListener('keypress', handleWordEnter);
        wordInput.addEventListener('search', () => {
            submitSubanagramWord();
        });
    }

    if (revealBtn) revealBtn.addEventListener('click', revealAllSubanagrams);
    if (resetBtn) resetBtn.addEventListener('click', resetFoundSubanagrams);
}

async function findAndRevealAllSubanagrams(rawLetters, dictionary, minLength = 2) {
    if (_subAbortController) {
        try { _subAbortController.abort(); } catch (e) {}
    }
    _subAbortController = new AbortController();
    const signal = _subAbortController.signal;
    _isSubLoading = true;

    const lettersDisplay = document.getElementById('sub-letters-display');
    const countInfo = document.getElementById('sub-count-info');
    const resultsContainer = document.getElementById('sub-results-container');
    const customInput = document.getElementById('sub-input');

    const clean = rawLetters.toUpperCase().replace(/[^A-Z*]/g, '');
    const starCount = (clean.match(/\*/g) || []).length;
    if (starCount > 2) {
        if (customInput) highlightToolInput(customInput, false);
        showSubFeedback('You can use at most 2 "*" wildcards.', 'error');
        _isSubLoading = false;
        return;
    }
    if (!clean || clean.length < 2) {
        if (customInput) highlightToolInput(customInput, false);
        showSubFeedback(clean ? 'Sequence must be at least 2 characters.' : 'Please enter valid letters (A-Z or up to 2 *)', 'error');
        _isSubLoading = false;
        return;
    }

    if (lettersDisplay) {
        lettersDisplay.textContent = clean;
        window.applyDynamicSequenceStyle(lettersDisplay, clean);
    }
    if (countInfo) countInfo.textContent = 'Finding all subanagrams...';
    if (resultsContainer) {
        resultsContainer.innerHTML = '<div class="seq-results-placeholder" style="padding:20px; text-align:center;">Finding all subanagrams...</div>';
    }

    try {
        const reqBody = {
            input: clean,
            dictionary: dictionary,
            min_length: minLength
        };
        if (dictionary === 'words_to_work_on') {
            const rawList = (typeof getWordsToWorkOn === 'function') ? getWordsToWorkOn() : [];
            reqBody.custom_words = rawList
                .map(it => (typeof it === 'object' && it !== null ? it.word : it))
                .filter(w => typeof w === 'string' && w.trim().length > 0)
                .map(w => w.trim().toUpperCase());
        }
        const response = await fetch('/api/tools/subanagrams', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(reqBody),
            signal: signal
        });

        if (signal.aborted) return;

        const data = await response.json();
        if (data.error) {
            if (customInput) highlightToolInput(customInput, false);
            showSubFeedback(data.error, 'error');
            if (countInfo) countInfo.textContent = '';
            if (resultsContainer) {
                resultsContainer.innerHTML = `<div class="seq-results-placeholder" style="padding:20px; text-align:center; color:#f43f5e;">${data.error}</div>`;
            }
            return;
        }

        _subCurrentLetters = data.letters;
        _subAllWords = data.results || [];
        _subFoundWords.clear();
        _subIsRevealed = true;
        _subCurrentMinLength = minLength;

        if (customInput) {
            customInput.value = _subCurrentLetters;
            highlightToolInput(customInput, _subAllWords.length > 0);
            customInput.focus();
            setTimeout(() => { if (customInput) customInput.focus(); }, 10);
        }
        if (lettersDisplay) {
            lettersDisplay.textContent = _subCurrentLetters;
            window.applyDynamicSequenceStyle(lettersDisplay, _subCurrentLetters);
        }

        updateSubanagramsHeader();
        renderSubanagramsResults();
        showSubFeedback(`Found ${_subAllWords.length} subanagrams for "${_subCurrentLetters}"`, 'success');

    } catch (err) {
        if (err.name === 'AbortError') return;
        if (customInput) highlightToolInput(customInput, false);
        console.error("Failed to find all subanagrams:", err);
        showSubFeedback('Failed to analyze sequence', 'error');
    } finally {
        if (!signal.aborted) {
            _isSubLoading = false;
        }
    }
}

async function generateRandomSubanagrams(length, dictionary, mode = 'word', instantReveal = false, minLength = 2, mustHave = null) {
    if (_subAbortController) {
        try { _subAbortController.abort(); } catch (e) {}
    }
    _subAbortController = new AbortController();
    const signal = _subAbortController.signal;
    _isSubLoading = true;

    if (mustHave === null || mustHave === undefined) {
        mustHave = (document.getElementById('sub-must-have-random')?.value || '').trim().toUpperCase();
    }

    const lettersDisplay = document.getElementById('sub-letters-display');
    const countInfo = document.getElementById('sub-count-info');
    const resultsContainer = document.getElementById('sub-results-container');
    const wordInput = document.getElementById('sub-word-input');
    const customInput = document.getElementById('sub-input');

    if (lettersDisplay) {
        lettersDisplay.textContent = '...';
        window.applyDynamicSequenceStyle(lettersDisplay, length);
    }
    if (countInfo) countInfo.textContent = 'Loading sequence...';
    if (resultsContainer) {
        resultsContainer.innerHTML = '<div class="seq-results-placeholder" style="padding:20px; text-align:center;">Generating letters...</div>';
    }

    try {
        let response;
        if (dictionary === 'words_to_work_on') {
            const rawList = (typeof getWordsToWorkOn === 'function') ? getWordsToWorkOn() : [];
            const customWords = rawList
                .map(it => (typeof it === 'object' && it !== null ? it.word : it))
                .filter(w => typeof w === 'string' && w.trim().length > 0)
                .map(w => w.trim().toUpperCase());
            response = await fetch('/api/tools/subanagrams/random', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    length: length,
                    dictionary: dictionary,
                    mode: mode,
                    min_length: minLength,
                    must_have: mustHave,
                    custom_words: customWords
                }),
                signal: signal
            });
        } else {
            response = await fetch(`/api/tools/subanagrams/random?length=${length}&dictionary=${dictionary}&mode=${mode}&min_length=${minLength}&must_have=${encodeURIComponent(mustHave || '')}`, {
                signal: signal
            });
        }

        if (signal.aborted) return;

        const data = await response.json();

        if (data.error) {
            showSubFeedback(data.error, 'error');
            if (lettersDisplay) lettersDisplay.textContent = '- - -';
            if (countInfo) countInfo.textContent = '';
            if (resultsContainer) {
                resultsContainer.innerHTML = `<div class="seq-results-placeholder" style="padding:20px; text-align:center; color:#f43f5e;">${data.error}</div>`;
            }
            return;
        }

        _subCurrentLetters = data.letters;
        _subAllWords = data.results || [];
        _subFoundWords.clear();
        _subIsRevealed = !!instantReveal;
        _subCurrentMode = data.mode || mode;
        _subCurrentMinLength = minLength;

        if (customInput) {
            customInput.value = _subCurrentLetters;
            customInput.focus();
            setTimeout(() => { if (customInput) customInput.focus(); }, 10);
        }
        if (lettersDisplay) {
            lettersDisplay.textContent = _subCurrentLetters;
            window.applyDynamicSequenceStyle(lettersDisplay, _subCurrentLetters);
        }
        if (wordInput) {
            wordInput.value = '';
            if (!instantReveal) wordInput.focus();
        }

        updateSubanagramsHeader();
        renderSubanagramsResults();
        
        const modeDesc = (_subCurrentMode === 'random') ? 'Totally Random Letters' : 'Word of Max Length Guaranteed';
        showSubFeedback(`Generated ${_subCurrentLetters.length}-letter sequence (${modeDesc} • ${_subAllWords.length} subanagrams)`, 'info');

    } catch (err) {
        if (err.name === 'AbortError') return;
        console.error("Failed to generate random subanagrams:", err);
        showSubFeedback('Failed to generate letters', 'error');
    } finally {
        if (!signal.aborted) {
            _isSubLoading = false;
        }
    }
}

async function loadCustomSubanagrams(rawLetters, dictionary, minLength = 2) {
    if (_subAbortController) {
        try { _subAbortController.abort(); } catch (e) {}
    }
    _subAbortController = new AbortController();
    const signal = _subAbortController.signal;
    _isSubLoading = true;

    const lettersDisplay = document.getElementById('sub-letters-display');
    const countInfo = document.getElementById('sub-count-info');
    const resultsContainer = document.getElementById('sub-results-container');
    const wordInput = document.getElementById('sub-word-input');
    const customInput = document.getElementById('sub-input');

    const clean = rawLetters.toUpperCase().replace(/[^A-Z*]/g, '');
    const starCount = (clean.match(/\*/g) || []).length;
    if (starCount > 2) {
        if (customInput) highlightToolInput(customInput, false);
        showSubFeedback('You can use at most 2 "*" wildcards.', 'error');
        _isSubLoading = false;
        return;
    }
    if (!clean || clean.length < 2) {
        if (customInput) highlightToolInput(customInput, false);
        showSubFeedback(clean ? 'Sequence must be at least 2 characters.' : 'Please enter valid letters (A-Z or up to 2 *)', 'error');
        _isSubLoading = false;
        return;
    }

    if (lettersDisplay) {
        lettersDisplay.textContent = clean;
        window.applyDynamicSequenceStyle(lettersDisplay, clean);
    }
    if (countInfo) countInfo.textContent = 'Analyzing sequence...';
    if (resultsContainer) {
        resultsContainer.innerHTML = '<div class="seq-results-placeholder" style="padding:20px; text-align:center;">Finding subanagrams...</div>';
    }

    try {
        const reqBody = {
            input: clean,
            dictionary: dictionary,
            min_length: minLength
        };
        if (dictionary === 'words_to_work_on') {
            const rawList = (typeof getWordsToWorkOn === 'function') ? getWordsToWorkOn() : [];
            reqBody.custom_words = rawList
                .map(it => (typeof it === 'object' && it !== null ? it.word : it))
                .filter(w => typeof w === 'string' && w.trim().length > 0)
                .map(w => w.trim().toUpperCase());
        }
        const response = await fetch('/api/tools/subanagrams', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(reqBody),
            signal: signal
        });

        if (signal.aborted) return;

        const data = await response.json();
        if (data.error) {
            if (customInput) highlightToolInput(customInput, false);
            showSubFeedback(data.error, 'error');
            if (countInfo) countInfo.textContent = '';
            if (resultsContainer) {
                resultsContainer.innerHTML = `<div class="seq-results-placeholder" style="padding:20px; text-align:center; color:#f43f5e;">${data.error}</div>`;
            }
            return;
        }

        _subCurrentLetters = data.letters;
        _subAllWords = data.results || [];
        _subFoundWords.clear();
        _subIsRevealed = false;
        _subCurrentMinLength = minLength;

        if (customInput) {
            customInput.value = _subCurrentLetters;
            highlightToolInput(customInput, _subAllWords.length > 0);
            customInput.focus();
            setTimeout(() => { if (customInput) customInput.focus(); }, 10);
        }
        if (lettersDisplay) {
            lettersDisplay.textContent = _subCurrentLetters;
            window.applyDynamicSequenceStyle(lettersDisplay, _subCurrentLetters);
        }
        if (wordInput) {
            wordInput.value = '';
            wordInput.focus();
        }

        updateSubanagramsHeader();
        renderSubanagramsResults();
        showSubFeedback(`Loaded "${_subCurrentLetters}" (${_subAllWords.length} subanagrams possible)`, 'info');

    } catch (err) {
        if (err.name === 'AbortError') return;
        if (customInput) highlightToolInput(customInput, false);
        console.error("Failed to load custom subanagrams:", err);
        showSubFeedback('Failed to analyze sequence', 'error');
    } finally {
        if (!signal.aborted) {
            _isSubLoading = false;
        }
    }
}

function highlightSubWordInput(isValid) {
    const wordInput = document.getElementById('sub-word-input');
    highlightToolInput(wordInput, isValid);
}

function submitSubanagramWord() {
    const wordInput = document.getElementById('sub-word-input');
    if (!wordInput) return;
    const word = wordInput.value.trim().toUpperCase();

    const refocus = () => {
        wordInput.value = '';
        wordInput.focus();
        setTimeout(() => { if (wordInput) wordInput.focus(); }, 10);
    };

    if (!word) {
        highlightSubWordInput(false);
        refocus();
        return;
    }

    if (!_subCurrentLetters || _subAllWords.length === 0) {
        showSubFeedback('Please load or generate a sequence first.', 'error');
        highlightSubWordInput(false);
        refocus();
        return;
    }

    if (_subFoundWords.has(word)) {
        showSubFeedback(`"${word}" is already in your found list!`, 'warning');
        highlightSubWordInput(false);
        refocus();
        return;
    }

    if (_subAllWords.includes(word)) {
        _subFoundWords.add(word);
        updateSubanagramsHeader();
        renderSubanagramsResults();

        if (_subFoundWords.size === _subAllWords.length) {
            showSubFeedback(`🎉 INCREDIBLE! You found all ${_subAllWords.length} subanagrams!`, 'success');
        } else {
            showSubFeedback(`✓ "${word}" found! (+${word.length} pts) [${_subFoundWords.size}/${_subAllWords.length}]`, 'success');
        }
        highlightSubWordInput(true);
        refocus();
    } else {
        const poolCounts = {};
        for (const ch of _subCurrentLetters) poolCounts[ch] = (poolCounts[ch] || 0) + 1;
        let canForm = true;
        for (const ch of word) {
            if (!poolCounts[ch] || poolCounts[ch] <= 0) {
                canForm = false;
                break;
            }
            poolCounts[ch]--;
        }

        if (!canForm) {
            showSubFeedback(`"${word}" cannot be formed from ${_subCurrentLetters}`, 'error');
        } else if (word.length < _subCurrentMinLength) {
            showSubFeedback(`"${word}" is too short (min ${_subCurrentMinLength} letters).`, 'warning');
        } else {
            showSubFeedback(`"${word}" is not a valid word in this dictionary.`, 'error');
        }
        highlightSubWordInput(false);
        refocus();
    }
}

function revealAllSubanagrams() {
    if (!_subAllWords || _subAllWords.length === 0) return;
    _subIsRevealed = true;
    updateSubanagramsHeader();
    renderSubanagramsResults();
    showSubFeedback(`Revealed all ${_subAllWords.length} subanagrams. (Found: ${_subFoundWords.size})`, 'info');
}

function resetFoundSubanagrams() {
    _subFoundWords.clear();
    _subIsRevealed = false;
    updateSubanagramsHeader();
    renderSubanagramsResults();
    const wordInput = document.getElementById('sub-word-input');
    if (wordInput) {
        wordInput.value = '';
        wordInput.focus();
    }
    showSubFeedback('Cleared found words.', 'info');
}

function updateSubanagramsHeader() {
    const countInfo = document.getElementById('sub-count-info');
    if (!countInfo) return;
    const total = _subAllWords.length;
    const found = _subFoundWords.size;
    let score = 0;
    _subFoundWords.forEach(w => { score += w.length; });
    countInfo.textContent = `Found: ${found} / ${total} subanagrams (Score: ${score})`;
}

function showSubFeedback(msg, type = 'info') {
    const el = document.getElementById('sub-feedback-msg');
    if (!el) return;
    if (_subFeedbackTimeout) clearTimeout(_subFeedbackTimeout);

    el.textContent = msg;
    if (type === 'success') {
        el.style.color = '#34d399';
    } else if (type === 'error') {
        el.style.color = '#f87171';
    } else if (type === 'warning') {
        el.style.color = '#fbbf24';
    } else {
        el.style.color = '#c4b5fd';
    }

    _subFeedbackTimeout = setTimeout(() => {
        el.textContent = '';
    }, 4000);
}

function renderSubanagramsResults() {
    const resultsContainer = document.getElementById('sub-results-container');
    if (!resultsContainer) return;

    if (!_subCurrentLetters || _subAllWords.length === 0) {
        resultsContainer.innerHTML = '<div class="seq-results-placeholder">Generate or enter a sequence to begin.</div>';
        return;
    }

    const total = _subAllWords.length;
    const foundList = Array.from(_subFoundWords).sort((a, b) => (-b.length + a.length) || a.localeCompare(b));

    let html = `
        <div class="list-scroll-area-wrapper" style="position: relative; flex: 1; min-height: 0; display: flex; flex-direction: column;">
            <div class="sub-scroll-area list-scroll-area" id="sub-list-results" style="height: 100%; overflow-y: auto; padding: 10px;">
    `;

    if (_subIsRevealed) {
        const grouped = {};
        _subAllWords.forEach(w => {
            const l = w.length;
            if (!grouped[l]) grouped[l] = [];
            grouped[l].push(w);
        });

        const lengths = Object.keys(grouped).map(Number).sort((a, b) => b - a);

        lengths.forEach(len => {
            const wordsInLen = grouped[len];
            html += `
                <div class="sub-group-header" style="font-size: 0.8rem; font-weight: 800; text-transform: uppercase; margin: 10px 0 4px 4px;">
                    ${len}-Letter Words (${wordsInLen.length})
                </div>
                <table class="group-table" style="width: 100%; margin-bottom: 8px;">
                    <tbody>
            `;
                wordsInLen.forEach(w => {
                const isFound = _subFoundWords.has(w);
                const color = isFound ? '#34d399' : '#94a3b8';
                const badge = isFound ? '<span style="color: #34d399; font-size: 0.85rem; font-weight: 700; margin-right: 6px;">✓</span>' : '<span style="opacity: 0.3; font-size: 0.85rem; margin-right: 6px;">•</span>';
                html += `
                    <tr><td style="padding: 5px 8px; border-bottom: 1px solid rgba(255,255,255,0.05);">
                        ${badge}
                        <span class="clickable-word-link" onclick="window.lookupWord('${w}', event)" style="font-family: monospace; color: ${color}; font-weight: ${isFound ? '700' : '500'}; font-size: 1.05rem; letter-spacing: 0.5px;">${w}</span>
                    </td></tr>
                `;
            });
            html += `</tbody></table>`;
        });

    } else {
        if (foundList.length === 0) {
            html += `
                <div class="sub-empty-prompt" style="padding: 30px 10px; text-align: center; font-size: 0.95rem;">
                    Type subanagrams formed from <strong class="sub-highlight-letters">${_subCurrentLetters}</strong> into the box above and press Enter!
                </div>
            `;
        } else {
            html += `<table class="group-table" style="width: 100%;"><tbody>`;
            foundList.forEach(w => {
                html += `
                    <tr><td style="padding: 6px 8px; border-bottom: 1px solid rgba(255,255,255,0.05); display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <span style="color: #34d399; font-weight: 700; font-size: 0.85rem; margin-right: 6px;">✓</span>
                            <span class="clickable-word-link" onclick="window.lookupWord('${w}', event)" style="font-family: monospace; font-weight: 700; font-size: 1.08rem; letter-spacing: 0.5px;">${w}</span>
                        </div>
                        <span class="sub-pts-badge" style="font-size: 0.8rem; font-weight: 600;">+${w.length} pts</span>
                    </td></tr>
                `;
            });
            html += `</tbody></table>`;
        }
    }

    html += `
            </div>
            <div class="custom-scrollbar-track" id="sub-scrollbar-track">
                <div class="custom-scrollbar-thumb" id="sub-scrollbar-thumb"></div>
            </div>
        </div>
    `;

    resultsContainer.innerHTML = html;
    initCustomScrollbarForElement('sub-list-results', 'sub-scrollbar-track', 'sub-scrollbar-thumb');
}

// --- Is Valid Tool Logic ---

function setupIsValidTool() {
    const checkBtn = document.getElementById('valid-check-btn');
    const input = document.getElementById('valid-input');

    if (checkBtn) {
        checkBtn.addEventListener('click', runValidationCheck);
    }

    if (input) {
        input.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') runValidationCheck();
        });
    }
}

async function runValidationCheck() {
    const inputEl = document.getElementById('valid-input');
    const dictEl = document.getElementById('valid-dict');
    const displayEl = document.getElementById('valid-result-display');
    const checkBtn = document.getElementById('valid-check-btn');
    const actionsEl = document.getElementById('valid-word-actions');

    const word = inputEl.value.trim();
    const dictionary = dictEl.value;

    if (!word) return;

    displayEl.innerText = '';
    const badgesEl = document.getElementById('valid-word-badges');
    if (badgesEl) badgesEl.style.display = 'none';
    const defEl = document.getElementById('valid-definition-display');
    if (defEl) defEl.style.opacity = '0';
    if (actionsEl) actionsEl.style.display = 'none';

    checkBtn.innerText = "Checking...";
    checkBtn.disabled = true;

    try {
        const response = await fetch('/api/tools/validate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ word: word, dictionary: dictionary })
        });

        const data = await response.json();
        const defEl = document.getElementById('valid-definition-display');

        if (data.error) {
            displayEl.innerHTML = `<span style="font-size: 1.5rem; color: #f43f5e;">${data.error}</span>`;
            if (defEl) defEl.style.opacity = '0';
            if (actionsEl) actionsEl.style.display = 'none';
            return;
        }

        const color = data.is_valid ? '#4ade80' : '#f43f5e';
        const statusText = data.is_valid ? 'IS VALID' : 'IS NOT VALID';

        displayEl.style.color = color;
        displayEl.classList.toggle('valid-word-ok', !!data.is_valid);
        displayEl.classList.toggle('valid-word-bad', !data.is_valid);
        displayEl.innerHTML = `<div class="valid-word-val" style="white-space: nowrap !important; word-break: keep-all !important; overflow-wrap: normal !important; text-align: center; width: 100%; font-weight: 900; line-height: 1.25; flex-shrink: 0;">${data.word}</div><div class="valid-status-val" style="white-space: nowrap !important; text-align: center; width: 100%; font-size: clamp(1.1rem, 3.2vw, 1.8rem); font-weight: 800; letter-spacing: 2.5px; text-transform: uppercase; opacity: 0.95; line-height: 1.35; margin-top: 6px; padding-bottom: 2px; flex-shrink: 0;">${statusText}</div>`;
        // Defer font-size fitting until after the DOM has fully laid out
        requestAnimationFrame(() => {
            window.applyDynamicValidationStyle(displayEl, data.word);
        });

        // Re-trigger animation
        displayEl.classList.remove('random-word-large');
        void displayEl.offsetWidth;
        displayEl.classList.add('random-word-large');

        const badgesEl = document.getElementById('valid-word-badges');
        const lenBadgeEl = document.getElementById('valid-word-len-badge');
        const listsEl = document.getElementById('valid-word-lists-container');
        const divBadgeEl = document.getElementById('valid-word-div-badge');
        const dInfo = data && data.division_info;
        if (badgesEl && lenBadgeEl && listsEl) {
            lenBadgeEl.textContent = `${data.word.length}L`;
            listsEl.innerHTML = '';
            const lists = Array.isArray(data && data.lists) ? data.lists : [];
            ['NWL', 'CSW', 'AW'].forEach(dictName => {
                if (lists.includes(dictName)) {
                    const badge = document.createElement('span');
                    badge.className = `work-on-badge work-on-badge-${dictName.toLowerCase()}`;
                    badge.textContent = dictName;
                    listsEl.appendChild(badge);
                }
            });
            if (data && (data.is_new || lists.includes('all_new') || lists.includes('new_nwl') || lists.includes('new_csw') || lists.includes('new_added'))) {
                const newEl = document.createElement('span');
                newEl.className = 'work-on-new-label';
                newEl.textContent = 'NEW';
                newEl.title = 'Recently added to word list';
                listsEl.appendChild(newEl);
            }
            if (divBadgeEl) {
                if (data.is_valid && dInfo && (dInfo.has_divisions || (dInfo.length && dInfo.length >= 5))) {
                    const divLabel = `Div ${dInfo.division || 1} of ${dInfo.max_divisions || 1} (${dInfo.points || dInfo.base_points || 0} of ${dInfo.max_points || 0} pts)`;
                    divBadgeEl.textContent = divLabel;
                    divBadgeEl.title = `Point Value: ${dInfo.points || dInfo.base_points || 0} pts (Division ${dInfo.division || 1} of ${dInfo.max_divisions || 1}, Max: ${dInfo.max_points || 0} pts)`;
                    divBadgeEl.style.display = 'inline-flex';
                } else if (data.is_valid && dInfo && (dInfo.points || dInfo.base_points)) {
                    const pts = dInfo.points || dInfo.base_points || 1;
                    divBadgeEl.textContent = `${pts} pt${pts === 1 ? '' : 's'}`;
                    divBadgeEl.title = `Point Value: ${pts} pt${pts === 1 ? '' : 's'}`;
                    divBadgeEl.style.display = 'inline-flex';
                } else {
                    divBadgeEl.textContent = '';
                    divBadgeEl.style.display = 'none';
                }
            }
            badgesEl.style.display = 'flex';
            badgesEl.style.justifyContent = 'center';
        }

        // Handle definition and pronunciation
        if (defEl) {
            if (data.is_valid && (data.definition || data.pronunciation || data.image_url)) {
                let html = '';
                if (data.pronunciation) {
                    html += `<div class="pronunciation" style="margin-bottom: 10px; font-size: 1.8rem; letter-spacing: 2px;">${data.pronunciation}</div>`;
                }
                if (data.definition) {
                    html += `<div class="definition-text" style="font-size: 1.3rem; line-height: 1.6; color: var(--text-primary); font-style: normal;">${window.formatDefinitionWithLinks(data.definition)}</div>`;
                }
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
                defEl.innerHTML = html;
                defEl.scrollTop = 0;
                setTimeout(() => {
                     defEl.style.transition = 'opacity 0.5s ease';
                     defEl.style.opacity = '1';
                     defEl.scrollTop = 0;
                 }, 100);
            } else {
                defEl.style.opacity = '0';
                setTimeout(() => defEl.innerHTML = '', 500);
            }
        }

        // Setup CC, FC, ADD buttons along bottom of panel if word is valid
        if (data.is_valid && typeof window.setupWordDefActionButtons === 'function') {
            window.setupWordDefActionButtons('valid-word', data.word, dictionary);
        } else if (actionsEl) {
            actionsEl.style.display = 'none';
        }

    } catch (err) {
        console.error("Validation check failed:", err);
        displayEl.innerHTML = `<span style="font-size: 1.5rem; color: #f43f5e;">Error checking word.</span>`;
        if (actionsEl) actionsEl.style.display = 'none';
    } finally {
        checkBtn.innerText = "Validate";
        checkBtn.disabled = false;
        
        // Clear input box after submission
        if (inputEl) {
            inputEl.value = '';
            const isMobile = /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
            if (isMobile) {
                inputEl.blur(); // Remove focus to hide mobile keyboard
            } else {
                inputEl.focus(); // Keep focus for next check
            }
        }
    }
}

// --- Private Messaging Logic ---

let pmPollingInterval = null;
let currentChatTarget = null;
// Use localStorage to sync notification state across multiple tabs
const getPMState = () => {
    try {
        const defaults = { lastNotifiedContext: null, lastUnreadCount: 0, activeChat: null, lastTimestamp: null };
        const saved = JSON.parse(localStorage.getItem('morpheme_pm_state') || '{}');
        return { ...defaults, ...saved };
    } catch (e) {
        return { lastNotifiedContext: null, lastUnreadCount: 0, activeChat: null, lastTimestamp: null };
    }
};
const setPMState = (state) => {
    localStorage.setItem('morpheme_pm_state', JSON.stringify(state));
};

function setupPrivateMessaging() {
    const closeBtn = document.getElementById('pm-close-btn');
    const sendBtn = document.getElementById('pm-send-btn');
    const input = document.getElementById('pm-input');

    if (closeBtn) {
        closeBtn.addEventListener('click', closePrivateChat);
    }

    if (sendBtn) sendBtn.addEventListener('click', sendPM);
    if (input) {
        input.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') sendPM();
        });
    }

    // ON INIT: Clear stale activeChat from localStorage to prevent stuck notifications
    const initialState = getPMState();
    initialState.activeChat = null;
    setPMState(initialState);

    // Escape key listener for PM box
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            const modal = document.getElementById('private-chat-modal');
            if (modal && !modal.classList.contains('hidden')) {
                closePrivateChat();
            }
        }
    });

    // Polling for new messages globally
    setInterval(checkForUnreadPMs, 5000);
}

function closePrivateChat() {
    const modal = document.getElementById('private-chat-modal');
    if (!modal) return;

    modal.classList.add('hidden');

    // Clear ALL UI elements immediately
    const history = document.getElementById('pm-history');
    if (history) {
        history.innerHTML = '';
        history.dataset.chatTarget = '';
    }

    const input = document.getElementById('pm-input');
    if (input) input.value = '';

    const nameEl = document.getElementById('pm-target-name');
    if (nameEl) nameEl.innerText = 'Chat';

    stopPMPolling();
    currentChatTarget = null;

    // Update shared state
    const pmState = getPMState();
    pmState.activeChat = null;
    setPMState(pmState);
}

window.openPrivateChat = openPrivateChat;
async function openPrivateChat(username, clearHistory = false) {
    // Check if current user is timed out before opening private chat
    try {
        const toResp = await fetch('/api/user/my_timeout_status?_t=' + Date.now(), { cache: 'no-store' });
        const toData = await toResp.json();
        if (toData && toData.timed_out) {
            if (typeof window.showTimeoutBanModal === 'function') {
                window.showTimeoutBanModal(toData);
            } else {
                const rText = toData.timeout_reason || 'Moderator timeout';
                alert(`Action Restricted: Your account is currently timed out (${toData.remaining} remaining).\nReason: ${rText}\n\nPrivate messaging is temporarily disabled.`);
            }
            return;
        }
    } catch (e) {
        console.warn("[PM] Could not check timeout status:", e);
    }

    currentChatTarget = username;

    if (clearHistory) {
        try {
            await fetch(`/api/pm/clear/${encodeURIComponent(username)}`, { method: 'POST' });
        } catch (err) {
            console.error("Failed to clear PMs on open:", err);
        }
    }

    const history = document.getElementById('pm-history');
    if (history) {
        history.dataset.chatTarget = username;
        history.innerHTML = '<div style="text-align:center; opacity:0.5; padding:20px;">Loading conversation...</div>';
    }

    const targetNameEl = document.getElementById('pm-target-name');
    if (targetNameEl) targetNameEl.innerText = username;

    const chatModal = document.getElementById('private-chat-modal');
    if (chatModal) {
        chatModal.classList.remove('hidden');
        chatModal.style.display = 'block';
    }

    // Update synchronized state to reflect we've interacted with this
    const pmState = getPMState();
    pmState.lastNotifiedContext = `OPEN:${username}`;
    pmState.activeChat = username;
    setPMState(pmState);

    await refreshConversation();
    startPMPolling();

    // Auto-focus input
    const pmInput = document.getElementById('pm-input');
    if (pmInput) pmInput.focus();
}

async function refreshConversation() {
    const targetAtStart = currentChatTarget;
    if (!targetAtStart) return;

    try {
        const response = await fetch(`/api/pm/conversation/${encodeURIComponent(targetAtStart)}?t=${Date.now()}`);
        const data = await response.json();

        // CHECK RACING CONDITION: 
        // 1. If global target changed
        // 2. If the UI element itself was repurposed or cleared
        const history = document.getElementById('pm-history');
        if (currentChatTarget !== targetAtStart || !history || history.dataset.chatTarget !== targetAtStart) {
            return;
        }

        if (data && Array.isArray(data.messages)) {
            renderPMHistory(data.messages);

            // Update high-water mark for notifications
            if (data.messages.length > 0) {
                const latest = data.messages[data.messages.length - 1];
                if (latest && latest.timestamp) {
                    const pmState = getPMState();
                    if (!pmState.lastTimestamp || latest.timestamp > pmState.lastTimestamp) {
                        pmState.lastTimestamp = latest.timestamp;
                        setPMState(pmState);
                    }
                }
            }
        } else if (data && data.error) {
            history.innerHTML = `<div style="text-align:center; color:#ef4444; opacity:0.8; padding:20px;">${data.error}</div>`;
        } else {
            renderPMHistory([]);
        }
    } catch (err) {
        console.error("Failed to fetch conversation:", err);
        const history = document.getElementById('pm-history');
        if (history && history.dataset.chatTarget === targetAtStart) {
            history.innerHTML = '<div style="text-align:center; opacity:0.4; padding:20px;">No messages yet. Say hello!</div>';
        }
    }
}

function renderPMHistory(messages) {
    const historyEl = document.getElementById('pm-history');
    if (!historyEl || !currentChatTarget || historyEl.dataset.chatTarget !== currentChatTarget) return;

    if (messages.length === 0) {
        historyEl.innerHTML = '<div style="text-align:center; opacity:0.3; padding:20px;">No messages yet. Say hello!</div>';
        return;
    }

    const html = messages.map(m => {
        const typeClass = m.is_me ? 'me' : 'them';
        const timeStr = typeof window.formatAppDate === 'function' ? window.formatAppDate(m.timestamp, true) : new Date(m.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

        return `
            <div class="pm-entry ${typeClass}">
                <div class="pm-bubble">${m.message}</div>
                <div class="pm-time">${timeStr}</div>
            </div>
        `;
    }).join('');

    historyEl.innerHTML = html;
    historyEl.scrollTop = historyEl.scrollHeight;
}

async function sendPM() {
    const input = document.getElementById('pm-input');
    const msg = input.value.trim();
    if (!msg || !currentChatTarget) return;

    try {
        const response = await fetch('/api/pm/send', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                recipient: currentChatTarget,
                message: msg
            })
        });

        const data = await response.json();
        if (data.success) {
            input.value = '';
            await refreshConversation();
        } else {
            alert(data.error || "Failed to send message");
        }
    } catch (err) {
        console.error("PM send error:", err);
    }
}

function startPMPolling() {
    stopPMPolling();
    pmPollingInterval = setInterval(refreshConversation, 3000);
}

function stopPMPolling() {
    if (pmPollingInterval) {
        clearInterval(pmPollingInterval);
        pmPollingInterval = null;
    }
}

// --- Friends Management ---

async function updateFriendButtonStatus(username, btn) {
    try {
        const response = await fetch(`/api/friends/status/${encodeURIComponent(username)}`);
        const data = await response.json();

        if (data.is_friend) {
            btn.innerText = 'Friends';
            btn.classList.add('is-friend');
        } else {
            btn.innerText = 'Add Friend';
            btn.classList.remove('is-friend');
        }
    } catch (err) {
        console.error("Error updating friend button:", err);
    }
}

async function handleFriendAction(username, btn) {
    const isFriend = btn.classList.contains('is-friend');
    const endpoint = isFriend ? '/api/friends/remove' : '/api/friends/add';

    try {
        const response = await fetch(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username })
        });
        const data = await response.json();

        if (data.success) {
            updateFriendButtonStatus(username, btn);
            if (typeof window.refreshPlayersFriendsCache === 'function') {
                window.refreshPlayersFriendsCache();
            }
        } else if (data.error) {
            alert(data.error);
        }
    } catch (err) {
        console.error("Friend action error:", err);
    }
}

window.fetchAndRenderFriends = fetchAndRenderFriends;

async function fetchAndRenderFriends() {
    const friendsList = document.getElementById('profile-friends-list');
    if (!friendsList) return;

    try {
        const response = await fetch('/api/friends/list');
        const data = await response.json();

        if (data.error) return;

        const unreadSenders = Array.isArray(window._unreadPMSenders) ? window._unreadPMSenders : [];
        const unreadBannerHtml = unreadSenders.length > 0
            ? `<div class="unread-pm-banner" style="grid-column: 1 / -1; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 10px 14px; margin-bottom: 6px; border-radius: 10px; background: rgba(239, 68, 68, 0.14); border: 1px solid rgba(239, 68, 68, 0.45);">
                <span style="font-weight: 700; font-size: 0.85rem; color: #fca5a5;">Unread Private Messages:</span>
                ${unreadSenders.map(s => {
                    const safeS = String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/'/g, "\\'");
                    return `<button type="button" onclick="window.openPrivateChat('${safeS}')" style="padding: 5px 12px; border-radius: 999px; border: 1px solid rgba(239,68,68,0.6); background: rgba(239,68,68,0.25); color: #fff; font-weight: 600; font-size: 0.82rem; cursor: pointer;">💬 ${String(s).replace(/</g, '&lt;')}</button>`;
                }).join('')}
            </div>`
            : '';

        if (data.friends.length === 0) {
            friendsList.innerHTML = unreadBannerHtml + '<p class="placeholder">You haven\'t added any friends yet.</p>';
            return;
        }

        const unreadSet = new Set(unreadSenders.map(s => String(s).toLowerCase()));
        friendsList.innerHTML = unreadBannerHtml + data.friends.map(friend => {
            const ratingColor = getRatingColor(friend.rating);
            const isOnline = friend.is_online;
            const hasUnread = unreadSet.has(String(friend.username).toLowerCase());
            const avatarHtml = friend.avatar_url
                ? `<div class="friend-avatar-mini" style="background-image: url('${friend.avatar_url}')"></div>`
                : `<div class="friend-avatar-mini" style="background-color: ${ratingColor}">${friend.username[0].toUpperCase()}</div>`;
            const canFollow = Boolean(isOnline && friend.room_id);
            const followBtnHtml = canFollow
                ? `<button type="button" class="follow-btn friend-follow-btn" onclick="event.stopPropagation(); if (window.followUserToRoom) window.followUserToRoom('${String(friend.room_id).replace(/'/g, "\\'")}');" title="Follow ${friend.username} to their room">Follow</button>`
                : '';
            const unreadBtnHtml = hasUnread
                ? `<button type="button" onclick="event.stopPropagation(); window.openPrivateChat('${String(friend.username).replace(/'/g, "\\'")}');" style="margin-top: 4px; padding: 3px 9px; border-radius: 999px; border: 1px solid rgba(239,68,68,0.7); background: #ef4444; color: #fff; font-size: 0.72rem; font-weight: 700; cursor: pointer;">Unread Message</button>`
                : '';

            return `
                <div class="friend-card ${isOnline ? 'online' : ''}" onclick="window.performProfileSearch('${friend.username}')">
                    ${avatarHtml}
                    <div class="friend-name-mini">
                        <span class="status-indicator-mini ${isOnline ? 'online' : 'offline'}" style="display:inline-block; vertical-align:middle; margin-right:5px; width:8px; height:8px;${isOnline ? '' : ' background:#f43f5e; box-shadow:0 0 8px rgba(244,63,94,0.4);'}" title="${isOnline ? 'Online' : 'Offline'}"></span>${friend.username}
                    </div>
                    <div class="friend-flag-mini">${window.getFlagHtml ? window.getFlagHtml(friend.country_flag) : (friend.country_flag || '🏳️')}</div>
                    ${followBtnHtml}
                    ${unreadBtnHtml}
                </div>
            `;
        }).join('');
    } catch (err) {
        console.error("Error fetching friends:", err);
    }
}

// Redundant local getRatingColor removed to use central definition in app.js

async function checkForUnreadPMs() {
    try {
        const response = await fetch('/api/pm/unread_count', { cache: 'no-store' });
        const data = await response.json();

        const count = data.count || 0;
        const senders = data.senders || [];
        const prevSendersKey = JSON.stringify(window._unreadPMSenders || []);
        window._unreadPMSenders = count > 0 && Array.isArray(senders) ? senders : [];
        if (JSON.stringify(window._unreadPMSenders) !== prevSendersKey && document.getElementById('profile-tab-friends')?.classList.contains('active')) {
            fetchAndRenderFriends();
        }
        const latestTimestamp = data.latest_timestamp;
        const pmState = getPMState();

        // Update nav badge if present
        const pmBadge = document.getElementById('pm-nav-badge');
        if (pmBadge) {
            if (count > 0) {
                pmBadge.textContent = count;
                pmBadge.classList.remove('hidden');
            } else {
                pmBadge.textContent = '';
                pmBadge.classList.add('hidden');
            }
        }

        if (count === 0) {
            // Remove lingering toast once all messages are read
            document.getElementById('pm-toast')?.remove();
            pmState.lastUnreadCount = 0;
            setPMState(pmState);
            return;
        }

        if (count > 0 && senders.length > 0 && latestTimestamp) {
            const latestSender = senders[senders.length - 1];
            const chatModal = document.getElementById('private-chat-modal');
            const isChatHidden = !chatModal || chatModal.classList.contains('hidden');

            const isAlreadyChatting = (currentChatTarget === latestSender && !isChatHidden);

            if (isAlreadyChatting) {
                document.getElementById('pm-toast')?.remove();
                pmState.lastTimestamp = latestTimestamp;
                pmState.lastUnreadCount = count;
                setPMState(pmState);
                return;
            }

            // Check if user explicitly clicked Dismiss on this notification (persisted locally + server-side)
            const dismissKey = `morpheme_pm_dismissed_ts_${String(window.currentUser || 'anon').toLowerCase()}`;
            const localDismissedTs = localStorage.getItem(dismissKey) || sessionStorage.getItem('morpheme_pm_dismissed_ts');
            const serverDismissedTs = data.dismissed_ts || null;
            let effectiveDismissedTs = localDismissedTs;
            if (serverDismissedTs && (!effectiveDismissedTs || String(serverDismissedTs) > String(effectiveDismissedTs))) {
                effectiveDismissedTs = String(serverDismissedTs);
                localStorage.setItem(dismissKey, effectiveDismissedTs);
            }
            const isDismissed = !!(effectiveDismissedTs && String(latestTimestamp) <= String(effectiveDismissedTs));

            if (!isDismissed) {
                // Keep the invitation toast visible and updated so user can open & respond at any time
                showPMNotification(latestSender, count, latestTimestamp);
            } else {
                document.getElementById('pm-toast')?.remove();
            }

            pmState.lastTimestamp = latestTimestamp;
            pmState.lastUnreadCount = count;
            setPMState(pmState);
        }
    } catch (err) {
        // Silent
    }
}

function showPMNotification(sender, count, timestamp) {
    const existing = document.getElementById('pm-toast');
    const titleText = count > 1 ? `New Private Messages (${count})` : 'New Private Message';
    const descText = count > 1 ? `<strong>${sender}</strong> and others sent messages` : `<strong>${sender}</strong> sent you a message`;

    if (existing) {
        // Update existing toast content so it stays fresh and accurate
        const title = existing.querySelector('.pm-toast-title');
        const text = existing.querySelector('.pm-toast-text');
        const respondBtn = existing.querySelector('.pm-toast-btn.respond');
        const dismissBtn = existing.querySelector('.pm-toast-btn.close');

        if (title) title.innerText = titleText;
        if (text) text.innerHTML = descText;
        if (respondBtn) {
            respondBtn.onclick = () => handleToastRespond(sender);
        }
        if (dismissBtn && timestamp) {
            dismissBtn.onclick = () => handleToastDismiss(timestamp);
        }
        return;
    }

    const toast = document.createElement('div');
    toast.id = 'pm-toast';
    toast.className = 'pm-toast-notification';
    const tsArg = timestamp ? `'${timestamp}'` : 'null';

    toast.innerHTML = `
        <div class="pm-toast-content">
            <div class="pm-toast-icon">✉️</div>
            <div class="pm-toast-details">
                <div class="pm-toast-title">${titleText}</div>
                <div class="pm-toast-text">${descText}</div>
            </div>
            <div class="pm-toast-actions">
                <button class="pm-toast-btn respond" onclick="handleToastRespond('${sender}')">Respond</button>
                <button class="pm-toast-btn close" onclick="handleToastDismiss(${tsArg})">Dismiss</button>
            </div>
        </div>
    `;
    document.body.appendChild(toast);
}

window.handleToastDismiss = (timestamp) => {
    const dismissKey = `morpheme_pm_dismissed_ts_${String(window.currentUser || 'anon').toLowerCase()}`;
    if (timestamp) {
        localStorage.setItem(dismissKey, String(timestamp));
        sessionStorage.setItem('morpheme_pm_dismissed_ts', String(timestamp));
    }
    document.getElementById('pm-toast')?.remove();
    fetch('/api/pm/dismiss', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ timestamp: timestamp || null })
    }).catch(err => console.warn('[PM] Failed to persist dismiss:', err));
};

window.handleToastRespond = (sender) => {
    const dismissKey = `morpheme_pm_dismissed_ts_${String(window.currentUser || 'anon').toLowerCase()}`;
    localStorage.removeItem(dismissKey);
    sessionStorage.removeItem('morpheme_pm_dismissed_ts');
    document.getElementById('pm-toast')?.remove();
    openPrivateChat(sender);
};

// Make openPrivateChat global for potential use elsewhere
window.openPrivateChat = openPrivateChat;

let unscrambleState = {
    solution: new Set(),
    found: [],
    incorrect: [],
    jumbled: "",
    isWaiting: false,
    isLoading: false,
    history: [],
    nextData: null
};

// Unscramble history starts completely fresh with 0 entries on each session
unscrambleState.history = [];
try {
    localStorage.removeItem('morpheme_unscramble_history');
} catch (e) {}

function saveUnscrambleHistory() {
    // In-memory session tracking only
}

window.clearUnscrambleHistory = function() {
    unscrambleState.history = [];
    try {
        localStorage.removeItem('morpheme_unscramble_history');
    } catch (e) {}
    renderUnscrambleFound();
};

function recordCurrentRoundToHistory() {
    if (!unscrambleState.jumbled || !unscrambleState.solution || unscrambleState.solution.size === 0) return;
    
    // Check if the latest history entry is already for this exact jumbled puzzle
    if (unscrambleState.history.length > 0 && unscrambleState.history[0].jumbled === unscrambleState.jumbled) {
        unscrambleState.history[0].found = [...unscrambleState.found];
        saveUnscrambleHistory();
        return;
    }
    
    unscrambleState.history.unshift({
        jumbled: unscrambleState.jumbled,
        found: [...unscrambleState.found],
        solutions: Array.from(unscrambleState.solution),
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
    });
    if (unscrambleState.history.length > 50) unscrambleState.history.pop();
    saveUnscrambleHistory();
}

function setupUnscrambleTool() {
    const genBtn = document.getElementById('unscramble-gen-btn');
    const checkBtn = document.getElementById('unscramble-check-btn');
    const revealBtn = document.getElementById('unscramble-reveal-btn');
    const input = document.getElementById('unscramble-input');

    if (genBtn) genBtn.onclick = () => startNewUnscramble();
    if (checkBtn) {
        checkBtn.addEventListener('pointerdown', (e) => {
            e.preventDefault();
        });
        checkBtn.onclick = () => checkUnscrambleGuess();
    }
    if (revealBtn) revealBtn.onclick = () => revealUnscrambleSolutions();

    if (input) {
        const handleUnscrambleEnter = (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                checkUnscrambleGuess();
            }
        };
        input.addEventListener('keydown', handleUnscrambleEnter);
        input.addEventListener('keypress', handleUnscrambleEnter);
        input.addEventListener('focus', () => {
            const isMobile = window.innerWidth <= 900 || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
            if (isMobile) {
                const contentEl = document.querySelector('#page-tools .tools-content');
                const gameAreaEl = document.querySelector('.unscramble-game-area');
                if (contentEl && gameAreaEl) {
                    setTimeout(() => {
                        contentEl.scrollTo({
                            top: gameAreaEl.offsetTop - 15,
                            behavior: 'smooth'
                        });
                    }, 200);
                }
            }
        });
    }

    // PURGE PREFETCH ON SETTING CHANGE
    const lengthSel = document.getElementById('unscramble-length');
    const dictSel = document.getElementById('unscramble-dict');
    const mustSel = document.getElementById('unscramble-must-have');

    if (lengthSel) {
        lengthSel.addEventListener('change', () => {
            const display = document.getElementById('unscramble-jumbled');
            const val = parseInt(lengthSel.value, 10);
            if (display && !isNaN(val)) {
                window.applyDynamicSequenceStyle(display, val);
            }
        });
    }

    [lengthSel, dictSel, mustSel].forEach(sel => {
        if (sel) {
            sel.addEventListener('change', () => {
                if (sel === dictSel && dictSel.value === 'words_to_work_on') {
                    const allWords = (typeof getWordsToWorkOn === 'function')
                        ? getWordsToWorkOn().map(it => (typeof it === 'object' && it !== null) ? it.word : it).filter(Boolean)
                        : [];
                    if (allWords.length > 0 && lengthSel) {
                        const currentLen = parseInt(lengthSel.value, 10);
                        const hasCurrentLen = allWords.some(w => w.length === currentLen);
                        if (!hasCurrentLen) {
                            const firstLen = allWords[0].length;
                            if (firstLen >= 3 && firstLen <= 21) {
                                lengthSel.value = String(firstLen);
                                const display = document.getElementById('unscramble-jumbled');
                                if (display) window.applyDynamicSequenceStyle(display, firstLen);
                            }
                        }
                    }
                }
                unscrambleState.nextData = null;
                prefetchUnscramble(); 
            });
        }
    });
}

function generateWordsToWorkOnUnscramble(len, must) {
    const rawList = (typeof getWordsToWorkOn === 'function') ? getWordsToWorkOn() : [];
    const words = rawList
        .map(it => (typeof it === 'object' && it !== null ? it.word : it))
        .filter(w => typeof w === 'string' && w.trim().length > 0)
        .map(w => w.trim().toUpperCase());

    const uniqueWords = Array.from(new Set(words));

    if (uniqueWords.length === 0) {
        return { error: 'Your "Words to Work on" list is empty. Add words to your list first!' };
    }

    let eligible = uniqueWords.filter(w => w.length === len);
    if (must) {
        eligible = eligible.filter(w => w.includes(must));
    }

    if (eligible.length === 0) {
        const matchingWithMust = must ? uniqueWords.filter(w => w.includes(must)) : uniqueWords;
        const availableLens = Array.from(new Set(matchingWithMust.map(w => w.length))).sort((a, b) => a - b);
        let msg = `No words of length ${len} found in "Words to Work on"`;
        if (must) msg += ` containing "${must}"`;
        if (availableLens.length > 0) {
            msg += `. Available lengths${must ? ' with that letter' : ''}: ${availableLens.join(', ')}.`;
        } else {
            msg += `.`;
        }
        return { error: msg };
    }

    // Pick a random target word
    const targetWord = eligible[Math.floor(Math.random() * eligible.length)];

    // Find anagrams in user's list
    const getSig = (w) => w.split('').sort().join('');
    const targetSig = getSig(targetWord);
    const anagrams = eligible.filter(w => getSig(w) === targetSig);

    // Shuffle targetWord using Fisher-Yates
    const chars = targetWord.split('');
    if (chars.length > 1) {
        let attempts = 0;
        let shuffled = '';
        do {
            for (let i = chars.length - 1; i > 0; i--) {
                const j = Math.floor(Math.random() * (i + 1));
                [chars[i], chars[j]] = [chars[j], chars[i]];
            }
            shuffled = chars.join('');
            attempts++;
        } while (shuffled === targetWord && attempts < 10);

        if (shuffled === targetWord && chars.length > 1) {
            for (let i = 0; i < chars.length; i++) {
                for (let j = i + 1; j < chars.length; j++) {
                    if (chars[i] !== chars[j]) {
                        [chars[i], chars[j]] = [chars[j], chars[i]];
                        shuffled = chars.join('');
                        break;
                    }
                }
                if (shuffled !== targetWord) break;
            }
        }
    }
    const jumbled = chars.join('');

    return {
        jumbled: jumbled,
        words: anagrams,
        count: anagrams.length
    };
}
window.generateWordsToWorkOnUnscramble = generateWordsToWorkOnUnscramble;

async function startNewUnscramble(keepFound = false) {
    if (unscrambleState.isLoading) {
        console.log('[Unscramble] Generation already in progress, skipping duplicate call.');
        return;
    }

    if (unscrambleNextTimeout) {
        clearTimeout(unscrambleNextTimeout);
        unscrambleNextTimeout = null;
    }

    if (!keepFound && unscrambleState.jumbled) {
        recordCurrentRoundToHistory();
    }

    unscrambleState.isLoading = true;
    unscrambleState.isWaiting = false;

    const lenInput = document.getElementById('unscramble-length');
    const dictInput = document.getElementById('unscramble-dict');
    const mustInput = document.getElementById('unscramble-must-have');
    const len = lenInput ? lenInput.value : 7;
    const dict = dictInput ? dictInput.value : 'NWL';
    const must = mustInput ? mustInput.value.trim().toUpperCase() : '';

    const display = document.getElementById('unscramble-jumbled');
    const info = document.getElementById('unscramble-count-info');
    const foundList = document.getElementById('unscramble-found-list');
    const input = document.getElementById('unscramble-input');
    const revealBtn = document.getElementById('unscramble-reveal-btn');
    const genBtn = document.getElementById('unscramble-gen-btn');
    const checkBtn = document.getElementById('unscramble-check-btn');

    if (display) {
        display.innerText = "Generating...";
        window.applyDynamicSequenceStyle(display, parseInt(len, 10) || 7);
    }

    const resContainer = document.getElementById('unscramble-found-container');
    if (resContainer) {
        resContainer.classList.remove('hidden');
        resContainer.style.display = 'flex';
    }

    if (revealBtn) {
        revealBtn.innerText = "Reveal";
        revealBtn.disabled = false;
        revealBtn.style.background = 'linear-gradient(135deg, #4facfe, #2980b9)';
    }
    if (genBtn) genBtn.disabled = false;
    if (checkBtn) checkBtn.disabled = false;

    if (input) {
        input.value = '';
        input.placeholder = "Loading...";
        input.disabled = true;
    }

    if (!keepFound) {
        unscrambleState.found = [];
        unscrambleState.incorrect = [];
        if (foundList) foundList.innerHTML = '';
    }

    try {
        let data;
        // USE PREFETCHED DATA IF AVAILABLE AND MATCHES SETTINGS
        if (unscrambleState.nextData && unscrambleState.nextData.len == len && unscrambleState.nextData.dict == dict && unscrambleState.nextData.must == must) {
            data = unscrambleState.nextData.data;
            unscrambleState.nextData = null;
            console.log("[Unscramble] Using prefetched unscramble data");
        } else if (dict === 'words_to_work_on') {
            data = generateWordsToWorkOnUnscramble(parseInt(len, 10) || 7, must);
        } else {
            const resp = await fetch(`/api/tools/unscramble/random?length=${len}&dictionary=${dict}&must_have=${encodeURIComponent(must)}`);
            data = await resp.json();
        }

        if (data.error) {
            alert(data.error);
            if (display) display.innerText = "Error";
            if (info) info.innerText = '';
            if (input) {
                input.placeholder = "Select Another Length...";
                input.disabled = true;
            }
            return;
        }

        unscrambleState.jumbled = data.jumbled;
        unscrambleState.solution = new Set(data.words.map(w => w.toUpperCase()));

        if (display) {
            display.innerText = data.jumbled.toUpperCase();
            window.applyDynamicSequenceStyle(display, data.jumbled);
        }
        if (info) info.innerText = `${data.count} word${data.count !== 1 ? 's' : ''} possible`;

        // FINAL SAFETY CHECK: If we requested a letter and it's missing, FORCE RE-FETCH
        if (must && !data.jumbled.toUpperCase().includes(must)) {
            console.error("CRITICAL: Scrambled word missing required letter. Auto-correcting...");
            unscrambleState.nextData = null;
            unscrambleState.isLoading = false;
            return startNewUnscramble(keepFound);
        }

        renderUnscrambleFound();

        if (input) {
            input.placeholder = "Type Here...";
            input.disabled = false;
            input.focus();
        }

        // TRIGGER PREFETCH FOR THE NEXT ONE
        prefetchUnscramble();

    } catch (err) {
        console.error("Unscramble Fetch Error:", err);
        if (display) display.innerText = "Network Error";
        if (input) {
            input.placeholder = "Error - Retry";
            input.disabled = false;
        }
    } finally {
        unscrambleState.isLoading = false;
    }
}

async function prefetchUnscramble() {
    const lenInput = document.getElementById('unscramble-length');
    const dictInput = document.getElementById('unscramble-dict');
    const mustInput = document.getElementById('unscramble-must-have');
    const len = lenInput ? lenInput.value : 7;
    const dict = dictInput ? dictInput.value : 'NWL';
    const must = mustInput ? mustInput.value.trim().toUpperCase() : '';

    if (dict === 'words_to_work_on') {
        const data = generateWordsToWorkOnUnscramble(parseInt(len, 10) || 7, must);
        if (!data.error) {
            unscrambleState.nextData = { data, len, dict, must };
            console.log("[Unscramble] Next Words to Work on unscramble prefetched");
        }
        return;
    }

    try {
        const resp = await fetch(`/api/tools/unscramble/random?length=${len}&dictionary=${dict}&must_have=${encodeURIComponent(must)}`);
        const data = await resp.json();
        if (!data.error) {
            unscrambleState.nextData = { data, len, dict, must };
            console.log("[Unscramble] Next unscramble prefetched");
        }
    } catch (e) { }
}

function renderUnscrambleHistory() {
    renderUnscrambleFound();
}

function checkUnscrambleGuess() {
    const input = document.getElementById('unscramble-input');
    if (!input || input.disabled) return;

    const guess = input.value.trim().toUpperCase();
    if (!guess) return;

    if (unscrambleState.solution && unscrambleState.solution.has(guess)) {
        if (!unscrambleState.found.includes(guess)) {
            unscrambleState.found.push(guess);
            renderUnscrambleFound();

            highlightToolInput(input, true);

            // Only auto-advance if ALL possible words are found
            if (unscrambleState.found.length === unscrambleState.solution.size) {
                recordCurrentRoundToHistory();
                input.disabled = true;
                setTimeout(() => startNewUnscramble(), 800);
            }
        }
    } else {
        // Track incorrect guess to show in table
        if (!unscrambleState.incorrect.includes(guess)) {
            unscrambleState.incorrect.push(guess);
            renderUnscrambleFound();
        }
        highlightToolInput(input, false);
    }

    input.value = '';
    if (!input.disabled) {
        input.focus();
        setTimeout(() => {
            if (input && !input.disabled) input.focus();
        }, 10);
    }
}

let unscrambleNextTimeout = null;

async function revealUnscrambleSolutions() {
    // If already waiting/countdown, clicking again SKIPS immediately
    if (unscrambleState.isWaiting) {
        startNewUnscramble();
        return;
    }

    unscrambleState.isWaiting = true;

    if (unscrambleNextTimeout) clearTimeout(unscrambleNextTimeout);

    if (!unscrambleState.solution || unscrambleState.solution.size === 0) {
        startNewUnscramble();
        return;
    }

    // 1. Record current round to history & Show all solutions (Found = Green, Missed = Red)
    recordCurrentRoundToHistory();
    renderUnscrambleFound(true);

    // 2. Lock tools except the reveal button (which now becomes "Next")
    const input = document.getElementById('unscramble-input');
    const revealBtn = document.getElementById('unscramble-reveal-btn');
    const genBtn = document.getElementById('unscramble-gen-btn');
    const checkBtn = document.getElementById('unscramble-check-btn');

    if (input) {
        input.value = '';
        input.disabled = true;
    }
    if (genBtn) genBtn.disabled = true;
    if (checkBtn) checkBtn.disabled = true;

    // 3. Start visible countdown
    let timeLeft = 2;
    const updateCountdown = () => {
        if (revealBtn) {
            revealBtn.innerText = `Next in ${timeLeft}s (Click to Skip)`;
            revealBtn.disabled = false; // ALLOW CLICK TO SKIP
            revealBtn.style.background = 'linear-gradient(135deg, #f39c12, #e67e22)';
        }
        if (timeLeft <= 0) {
            startNewUnscramble();
        } else {
            timeLeft--;
            unscrambleNextTimeout = setTimeout(updateCountdown, 1000);
        }
    };

    updateCountdown();
}

function renderUnscrambleFound(revealMissed = false) {
    const list = document.getElementById('unscramble-found-list');
    const resContainer = document.getElementById('unscramble-found-container');
    if (resContainer) {
        resContainer.classList.remove('hidden');
        resContainer.style.display = 'flex';
    }
    if (!list) return;

    let html = '';

    // 1. CURRENT ROUND SECTION
    if (unscrambleState.jumbled) {
        const solutions = Array.from(unscrambleState.solution).sort();

        html += `<div style="width: 100%; border-bottom: 1px solid rgba(255,255,255,0.12); padding-bottom: 14px; margin-bottom: 16px; display: flex; flex-direction: column; gap: 10px;">
                    <div style="font-size: 0.95rem; text-transform: uppercase; color: #ffd700; letter-spacing: 1.5px; font-weight: 800; text-shadow: 0 1px 3px rgba(0,0,0,0.5); word-break: break-all; overflow-wrap: anywhere;">Active: ${unscrambleState.jumbled.toUpperCase()} (${unscrambleState.found.length}/${solutions.length} Found)</div>
                    <div style="display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; width: 100%;">`;

        solutions.forEach(w => {
            const isFound = unscrambleState.found.includes(w);
            let style = "background: rgba(255, 255, 255, 0.08); color: #94a3b8; border: 1.5px dashed rgba(255, 255, 255, 0.22);";
            let displayWord = w.replace(/./g, '_');
            let isClickable = false;

            if (isFound) {
                style = "background: rgba(46, 204, 113, 0.25); border: 1.5px solid #2ecc71; color: #4ade80;";
                displayWord = w;
                isClickable = true;
            } else if (revealMissed) {
                style = "background: rgba(239, 68, 68, 0.25); border: 1.5px solid #ef4444; color: #fca5a5;";
                displayWord = w;
                isClickable = true;
            }

            const fontSize = w.length > 18 ? '0.92rem' : (w.length > 14 ? '1.02rem' : (w.length > 10 ? '1.12rem' : '1.22rem'));
            const padding = w.length > 18 ? '6px 10px' : (w.length > 14 ? '7px 12px' : '9px 18px');

            if (isClickable) {
                html += `<div class="clickable-word-link" onclick="window.lookupWord('${w}', event)" style="${style} padding: ${padding}; border-radius: 8px; font-weight: 700; font-size: ${fontSize}; box-shadow: 0 2px 6px rgba(0,0,0,0.3); cursor: pointer; transition: all 0.2s ease; text-shadow: 0 1px 2px rgba(0,0,0,0.4); white-space: nowrap; display: inline-flex; align-items: center; justify-content: center; min-height: 38px; box-sizing: border-box; max-width: 100%; word-break: break-all;">${displayWord}</div>`;
            } else {
                html += `<div style="${style} padding: ${padding}; border-radius: 8px; font-weight: 700; font-size: ${fontSize}; letter-spacing: ${w.length > 14 ? '1px' : '3px'}; box-shadow: 0 2px 6px rgba(0,0,0,0.2); user-select: none; white-space: nowrap; display: inline-flex; align-items: center; justify-content: center; min-height: 38px; box-sizing: border-box; max-width: 100%; word-break: break-all;">${displayWord}</div>`;
            }
        });

        // Incorrect Guesses for current round
        unscrambleState.incorrect.forEach(w => {
            const fontSize = w.length > 18 ? '0.88rem' : (w.length > 14 ? '0.98rem' : '1.08rem');
            const padding = w.length > 18 ? '6px 10px' : '7px 14px';
            html += `<div style="background: rgba(239, 68, 68, 0.18); color: #f87171; padding: ${padding}; border-radius: 8px; font-weight: 700; border: 1.5px dotted rgba(239, 68, 68, 0.5); font-size: ${fontSize}; text-decoration: line-through; white-space: nowrap; display: inline-flex; align-items: center; justify-content: center; min-height: 38px; box-sizing: border-box; max-width: 100%; word-break: break-all;">${w}</div>`;
        });

        html += `   </div>
                </div>`;
    }

    // 2. HISTORY SECTION
    html += `<div style="width: 100%; margin-top: 6px; padding-top: 4px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; border-bottom: 1px solid rgba(255,255,255,0.12); padding-bottom: 8px;">
                    <div style="font-size: 0.85rem; text-transform: uppercase; color: #f1f5f9; letter-spacing: 2px; font-weight: 800;">Session History (${unscrambleState.history.length})</div>
                    ${unscrambleState.history.length > 0 ? `<button onclick="window.clearUnscrambleHistory()" style="background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.25); color: #f8fafc; font-size: 0.78rem; font-weight: 700; padding: 4px 12px; border-radius: 6px; cursor: pointer; transition: all 0.2s;">Clear History</button>` : ''}
                </div>`;

    if (unscrambleState.history.length === 0) {
        html += `<div style="text-align: center; color: #94a3b8; font-size: 0.92rem; font-style: italic; padding: 18px 10px;">No rounds completed yet this session. Solve words or click Reveal to build your history!</div>`;
    } else {
        html += `
            <div class="unscramble-history-scroll-wrapper" style="position: relative; width: 100%;">
                <div id="unscramble-history-scroll" class="unscramble-history-list" style="display: flex; flex-direction: column; gap: 12px; width: 100%; max-height: 380px; overflow-y: auto; box-sizing: border-box; padding: 0 20px 6px 20px;">`;
        unscrambleState.history.forEach((h) => {
            const foundCount = h.found.length;
            const totalCount = h.solutions.length;
            const isPerfect = (foundCount === totalCount && totalCount > 0);
            const jumbledFontSize = h.jumbled.length > 16 ? '0.85rem' : (h.jumbled.length > 12 ? '0.92rem' : '1.05rem');

            html += `
                <div class="unscramble-history-item" style="background: rgba(15, 20, 38, 0.9); border-radius: 12px; padding: 12px 14px 14px 14px; border: 1.5px solid rgba(255, 255, 255, 0.14); display: flex; flex-direction: column; gap: 10px; box-shadow: 0 4px 12px rgba(0,0,0,0.35); width: 100%; box-sizing: border-box; min-height: fit-content; overflow: visible;">
                    <div class="unscramble-history-header" style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid rgba(255,255,255,0.08); padding-bottom: 8px; flex-wrap: nowrap; gap: 6px; width: 100%;">
                        <span class="unscramble-history-jumbled" style="font-weight: 800; color: #ffd700; font-size: ${jumbledFontSize}; letter-spacing: 1.5px; white-space: nowrap; flex-shrink: 0; max-width: 60%; overflow: hidden; text-overflow: ellipsis;">${h.jumbled.toUpperCase()}</span>
                        <div class="unscramble-history-meta" style="display: flex; align-items: center; gap: 6px; flex-shrink: 0;">
                            <span class="unscramble-history-pill" style="font-size: 0.8rem; color: ${isPerfect ? '#4ade80' : '#e2e8f0'}; font-weight: 700; background: ${isPerfect ? 'rgba(46, 204, 113, 0.18)' : 'rgba(255, 255, 255, 0.08)'}; padding: 2px 7px; border-radius: 5px; border: 1px solid ${isPerfect ? 'rgba(46, 204, 113, 0.4)' : 'rgba(255, 255, 255, 0.12)'}; white-space: nowrap;">
                                ${foundCount}/${totalCount} Found
                            </span>
                            <span class="unscramble-history-time" style="font-size: 0.75rem; color: #94a3b8; font-weight: 600; font-family: monospace; white-space: nowrap;">${h.timestamp}</span>
                        </div>
                    </div>
                    <!-- Full-width, generous space for every single word -->
                    <div class="unscramble-history-words" style="display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-start; width: 100%; align-items: center; min-height: 36px; box-sizing: border-box; overflow: visible;">
                        ${h.solutions.map(s => {
                            const wereFound = h.found.includes(s);
                            const color = wereFound ? '#4ade80' : '#fca5a5';
                            const bg = wereFound ? 'rgba(46, 204, 113, 0.22)' : 'rgba(239, 68, 68, 0.18)';
                            const bdr = wereFound ? 'rgba(46, 204, 113, 0.5)' : 'rgba(239, 68, 68, 0.4)';
                            const sFontSize = s.length > 18 ? '0.78rem' : (s.length > 14 ? '0.84rem' : '0.9rem');
                            const sPadding = s.length > 18 ? '4px 8px' : '6px 12px';
                            return `<span class="clickable-word-link" onclick="window.lookupWord('${s}', event)" style="font-size: ${sFontSize}; font-weight: 700; background: ${bg}; padding: ${sPadding}; border-radius: 8px; color: ${color}; border: 1.5px solid ${bdr}; cursor: pointer; text-shadow: 0 1px 2px rgba(0,0,0,0.4); white-space: nowrap; display: inline-flex; align-items: center; justify-content: center; box-shadow: 0 2px 5px rgba(0,0,0,0.25); min-height: 34px; height: auto; line-height: 1.2; box-sizing: border-box; text-decoration: none; overflow: visible; max-width: 100%; word-break: break-all;">${s}</span>`;
                        }).join('')}
                    </div>
                </div>
            `;
        });
        html += `
                </div>
                <div class="custom-scrollbar-track" id="unscramble-history-scrollbar-track" style="right: 2px; top: 2px; bottom: 2px;">
                    <div class="custom-scrollbar-thumb" id="unscramble-history-scrollbar-thumb"></div>
                </div>
            </div>`;
    }
    html += `</div>`;

    list.innerHTML = html;

    requestAnimationFrame(() => {
        if (typeof initCustomScrollbarForElement === 'function') {
            initCustomScrollbarForElement('unscramble-found-list', 'unscramble-scrollbar-track', 'unscramble-scrollbar-thumb');
        }
        if (unscrambleState.history.length > 0) {
            initCustomScrollbarForElement('unscramble-history-scroll', 'unscramble-history-scrollbar-track', 'unscramble-history-scrollbar-thumb');
        }
    });
}

window.startNewUnscramble = startNewUnscramble;
window.unscrambleState = unscrambleState;

// ==========================================
// FIND COUNT
// ==========================================
function setupFindCountTool() {
    const input = document.getElementById('find-count-input');
    const btn = document.getElementById('find-count-btn');
    
    if (btn) {
        btn.addEventListener('click', runFindCountSearch);
    }
    if (input) {
        input.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') runFindCountSearch();
        });
    }

    const moreBtn = document.getElementById('more-random-words-btn');
    if (moreBtn) {
        moreBtn.addEventListener('click', (e) => {
            if (e && e.isTrusted) {
                loadRandomSuggestedWords(true);
            }
        });
    }

    const dictSelect = document.getElementById('random-words-dict-select');
    if (dictSelect) {
        dictSelect.addEventListener('change', (e) => {
            if (e && e.isTrusted) {
                loadRandomSuggestedWords(true);
            }
        });
    }

    // Pre-fetch and lock initial 6 random words immediately on setup so they are fixed on page load
    loadRandomSuggestedWords(false);
}

let _isFetchingRandomWords = false;
let _randomWordsLoadedOnce = false;
let _cachedRandomWords = null;
let _initialDesktopRandomWords = null;
let _randomWordsFetchPromise = null;

function renderSuggestedWordsTable(tableBody, words) {
    if (!tableBody || !words || words.length === 0) return;
    tableBody.innerHTML = words.map(word => `
        <tr class="suggested-word-row" data-word="${word}">
            <td class="suggested-word-cell">${word}</td>
        </tr>
    `).join('');

    // Add click events to suggested rows
    tableBody.querySelectorAll('.suggested-word-row').forEach(row => {
        row.addEventListener('click', () => {
            const word = row.dataset.word;
            const input = document.getElementById('find-count-input');
            if (input && word) {
                input.value = word;
                runFindCountSearch();
            }
        });
        row.addEventListener('mouseenter', () => {
            row.style.background = 'rgba(var(--text-primary-rgb), 0.07)';
        });
        row.addEventListener('mouseleave', () => {
            row.style.background = '';
        });
    });
}

async function loadRandomSuggestedWords(force = false) {
    const tableBody = document.getElementById('random-words-table-body');
    if (!tableBody) return;

    const targetWords = _cachedRandomWords || _initialDesktopRandomWords;

    // 1. If words are already cached and not forcing a refresh, keep current display permanently
    if (!force && targetWords && targetWords.length > 0) {
        renderSuggestedWordsTable(tableBody, targetWords);
        return;
    }

    // 2. If a fetch request is already in progress, await existing promise to prevent duplicate concurrent fetches
    if (_randomWordsFetchPromise) {
        try {
            await _randomWordsFetchPromise;
        } catch (e) {}
        const currentWords = _cachedRandomWords || _initialDesktopRandomWords;
        if (!force && currentWords && currentWords.length > 0) {
            renderSuggestedWordsTable(tableBody, currentWords);
        }
        return;
    }

    // 3. If not forced and already loaded once, preserve display
    if (!force && _randomWordsLoadedOnce && _cachedRandomWords && _cachedRandomWords.length > 0) {
        renderSuggestedWordsTable(tableBody, _cachedRandomWords);
        return;
    }

    _isFetchingRandomWords = true;

    const dictSelect = document.getElementById('random-words-dict-select');
    const selectedDict = dictSelect ? dictSelect.value : 'ALL';

    if (tableBody.querySelectorAll('.suggested-word-row').length === 0) {
        tableBody.innerHTML = `
            <tr>
                <td style="padding: 12px; opacity: 0.6;">
                    <div class="loading-spinner" style="margin: 0 auto; width: 20px; height: 20px; border-width: 2px;"></div>
                </td>
            </tr>
        `;
    }

    _randomWordsFetchPromise = (async () => {
        try {
            const response = await fetch(`/api/tools/random-words?dictionary=${encodeURIComponent(selectedDict)}`);
            const data = await response.json();
            
            if (data.error) {
                if (tableBody.querySelectorAll('.suggested-word-row').length === 0) {
                    tableBody.innerHTML = `
                        <tr>
                            <td style="padding: 12px; color: #ff6b6b;">Error: ${data.error}</td>
                        </tr>
                    `;
                }
                return;
            }

            if (data.words && data.words.length > 0) {
                _initialDesktopRandomWords = data.words;
                _cachedRandomWords = data.words;
                _randomWordsLoadedOnce = true;
                renderSuggestedWordsTable(tableBody, data.words);
            } else {
                tableBody.innerHTML = `
                    <tr>
                        <td style="padding: 15px; opacity: 0.6;">No random words available.</td>
                    </tr>
                `;
            }
        } catch (err) {
            console.error('Failed to load random words:', err);
            if (tableBody.querySelectorAll('.suggested-word-row').length === 0) {
                tableBody.innerHTML = `
                    <tr>
                        <td style="padding: 15px; color: #ff6b6b;">Failed to load words.</td>
                    </tr>
                `;
            }
        } finally {
            _isFetchingRandomWords = false;
            _randomWordsFetchPromise = null;
        }
    })();

    await _randomWordsFetchPromise;
}
window.loadRandomSuggestedWords = loadRandomSuggestedWords;

window.scrollToFindCountBottom = function (smooth = false) {
    const toolsContent = document.querySelector('#page-tools .tools-content');
    if (toolsContent) {
        if (smooth && typeof toolsContent.scrollTo === 'function') {
            toolsContent.scrollTo({ top: toolsContent.scrollHeight, behavior: 'smooth' });
        } else {
            toolsContent.scrollTop = toolsContent.scrollHeight;
        }
    }

    const pane = document.getElementById('tool-find-count');
    if (pane) {
        if (smooth && typeof pane.scrollTo === 'function') {
            pane.scrollTo({ top: pane.scrollHeight, behavior: 'smooth' });
        } else {
            pane.scrollTop = pane.scrollHeight;
        }
    }

    const resultsContainer = document.getElementById('find-count-results-container');
    const tableWrapper = pane ? pane.querySelector('.history-table-wrapper') : null;
    const targetEl = tableWrapper || resultsContainer;
    if (targetEl && targetEl.offsetParent !== null) {
        try {
            targetEl.scrollIntoView({ behavior: smooth ? 'smooth' : 'auto', block: 'end', inline: 'nearest' });
        } catch (e) {
            try {
                targetEl.scrollIntoView(false);
            } catch (err) {}
        }
    }

    const layoutEl = document.querySelector('#page-tools .tools-split-layout');
    if (layoutEl && ((window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent))) {
        layoutEl.scrollLeft = layoutEl.clientWidth || layoutEl.scrollWidth;
    }
};

async function runFindCountSearch() {
    const input = document.getElementById('find-count-input');
    if (!input) return;
    
    const word = input.value.trim().toUpperCase();
    if (!word) return;
    
    const resultsContainer = document.getElementById('find-count-results-container');
    const summaryEl = document.getElementById('find-count-summary');
    const tableBody = document.getElementById('find-count-table-body');
    
    if (summaryEl) summaryEl.innerHTML = '<div class="loading-spinner">Searching...</div>';
    if (resultsContainer) resultsContainer.classList.remove('hidden');
    if (tableBody) tableBody.innerHTML = '';
    
    try {
        const response = await fetch(`/api/tools/find-count?word=${encodeURIComponent(word)}`);
        const data = await response.json();
        
        if (data.error) {
            if (summaryEl) summaryEl.innerText = `Error: ${data.error}`;
            return;
        }
        
        if (summaryEl) {
            const rawWord = String(data.word || word || '').trim().toUpperCase();
            const escapedWord = rawWord.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
            const safeJsWord = rawWord.replace(/\\/g, '\\\\').replace(/'/g, "\\'");
            const wordLink = `<span class="clickable-word-link find-count-word-link" onclick="if(window.lookupWord){window.lookupWord('${safeJsWord}',event);}else if(window.showWordDefinitionPopup){window.showWordDefinitionPopup('${safeJsWord}',event);}else if(window.fetchDefinition){window.fetchDefinition('${safeJsWord}');}" title="Click to view definition for ${escapedWord}" style="color: #38bdf8; font-weight: 700; text-decoration: underline; cursor: pointer;">${escapedWord}</span>`;

            let divisionBadgeHtml = '';
            if (data.has_divisions || (data.length && data.length >= 5)) {
                const divStr = data.division_str || `Division ${data.division || 1} of ${data.max_divisions || 1} (${data.points || data.base_points || 0} of ${data.max_points || 0} pts)`;
                divisionBadgeHtml = `<span class="find-count-division-badge">${divStr}</span>`;
            }

            if (data.is_valid) {
                summaryEl.innerHTML = `The word "${wordLink}" has been found ${data.count} ${data.count === 1 ? 'time' : 'times'} since Morpheme began in 2026. ${divisionBadgeHtml}`;
            } else {
                let html = `<span style="color: #ff6b6b; font-weight: 700;">⚠️ "${wordLink}" is not a valid word in Morpheme's dictionaries.</span>`;
                if (data.count > 0) {
                    html += `<br><span style="font-size: 0.95rem; opacity: 0.95;">However, it has been found ${data.count} ${data.count === 1 ? 'time' : 'times'} in custom rounds or historical matches.</span>`;
                }
                if (divisionBadgeHtml) {
                    html += `<br>${divisionBadgeHtml}`;
                }
                summaryEl.innerHTML = html;
            }
        }
        
        if (data.recent && data.recent.length > 0) {
            let rowsHtml = data.recent.map((item, index) => {
                const formattedDate = typeof window.formatAppDate === 'function' ? window.formatAppDate(item.timestamp, true) : item.timestamp;
                const flagHtml = window.getFlagHtml ? window.getFlagHtml(item.country_flag) : (item.country_flag || '');
                const safeUsername = (item.username || '').replace(/"/g, '&quot;');
                const safeRoomId = (item.room_id || '').replace(/"/g, '&quot;');
                const roundNum = item.round_number || '';
                const gameId = item.game_id || '';
                const safeTimestamp = (item.timestamp || '').replace(/"/g, '&quot;');
                const safeWord = (data.word || '').replace(/"/g, '&quot;');

                return `
                    <tr class="finder-row" data-index="${index}" data-username="${safeUsername}" data-room-id="${safeRoomId}" data-round-number="${roundNum}" data-game-id="${gameId}" data-timestamp="${safeTimestamp}" data-word="${safeWord}" title="Click row to watch Round Replay" style="cursor: pointer; border-bottom: 1px solid rgba(var(--text-primary-rgb), 0.05); transition: background 0.2s;">
                        <td style="padding: 12px; color: var(--accent-color); font-weight: 500; white-space: nowrap; word-break: normal;">
                            <div style="display: inline-flex; align-items: center; gap: 8px; white-space: nowrap;">
                                <span class="finder-username-link" data-username="${safeUsername}" title="View ${safeUsername}'s mini-profile" style="display: inline-flex; align-items: center; gap: 6px; cursor: pointer; text-decoration: underline; color: inherit;">
                                    ${flagHtml} <span style="font-weight: 600;">${safeUsername}</span>
                                </span>
                            </div>
                        </td>
                        <td style="padding: 12px; color: var(--muted-text); white-space: nowrap;">${formattedDate}</td>
                    </tr>
                `;
            }).join('');

            tableBody.innerHTML = rowsHtml;
            
            // Add click events to rows
            tableBody.querySelectorAll('.finder-row').forEach(row => {
                // 1. Username click links to their mini-profile
                const userLink = row.querySelector('.finder-username-link');
                if (userLink) {
                    userLink.addEventListener('click', (e) => {
                        e.stopPropagation();
                        const uname = userLink.dataset.username || row.dataset.username;
                        if (uname && uname !== 'System') {
                            if (typeof window.showMiniProfile === 'function') {
                                window.showMiniProfile(uname);
                            }
                        }
                    });
                }

                // 2. Anywhere else on the row opens the Round Replay
                row.addEventListener('click', () => {
                    const uname = row.dataset.username;
                    const rId = row.dataset.roomId;
                    const rNum = row.dataset.roundNumber;
                    const gId = row.dataset.gameId;
                    const ts = row.dataset.timestamp;
                    const targetWord = row.dataset.word;

                    if (typeof window.watchRoundHistory === 'function') {
                        window.watchRoundHistory(rId, rNum, false, gId, ts, targetWord, uname);
                    } else {
                        alert("Replay viewer context not loaded.");
                    }
                });

                row.addEventListener('mouseenter', () => {
                    row.style.background = 'rgba(var(--text-primary-rgb), 0.05)';
                });
                row.addEventListener('mouseleave', () => {
                    row.style.background = 'transparent';
                });
            });
        } else {
            tableBody.innerHTML = `
                <tr>
                    <td colspan="2" style="padding: 20px; text-align: center; color: var(--muted-text);">No one has found this word yet.</td>
                </tr>
            `;
        }
    } catch (err) {
        console.error('Find Count error:', err);
        if (summaryEl) summaryEl.innerText = 'Search failed. Please try again.';
    } finally {
        if (window._scrollFindCountToBottom) {
            window._scrollFindCountToBottom = false;
            if (typeof window.scrollToFindCountBottom === 'function') {
                window.scrollToFindCountBottom();
                requestAnimationFrame(() => window.scrollToFindCountBottom());
                setTimeout(() => window.scrollToFindCountBottom(), 50);
                setTimeout(() => window.scrollToFindCountBottom(), 150);
                setTimeout(() => window.scrollToFindCountBottom(), 300);
                setTimeout(() => window.scrollToFindCountBottom(), 500);
            }
        }
    }
}

// ==========================================
// PERSONAL TIMER
// ==========================================
let personalTimerInterval = null;
let personalTimerSeconds = 0;
let personalTimerPaused = false;

// Shared AudioContext for the Time's-Up gong (unlocked by a user gesture)
window._timerAudioCtx = window._timerAudioCtx || null;
window.unlockTimerAudio = function () {
    try {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!AC) return null;
        if (!window._timerAudioCtx) window._timerAudioCtx = new AC();
        if (window._timerAudioCtx.state === 'suspended') window._timerAudioCtx.resume();
        return window._timerAudioCtx;
    } catch (e) { return null; }
};

// Authentic gong sound ("Bells, Gong, Long Tail 01"):
// Plays the master-rendered gong recording with long resonant tail.
window.playTimerGong = function () {
    try {
        if (!window._gongAudioElement) {
            window._gongAudioElement = new Audio('/audio/gong.wav');
            window._gongAudioElement.preload = 'auto';
        }
        window._gongAudioElement.currentTime = 0;
        const playPromise = window._gongAudioElement.play();
        if (playPromise !== undefined) {
            playPromise.catch(e => {
                console.warn('[Personal Timer] Audio play blocked, falling back to synthesis:', e);
                window.playSynthesizedGong();
            });
        }
    } catch (e) {
        window.playSynthesizedGong();
    }
};

// Web Audio synthesis fallback
window.playSynthesizedGong = function () {
    const ctx = window.unlockTimerAudio();
    if (!ctx) return;
    const now = ctx.currentTime;
    const total = 9;

    const master = ctx.createGain();
    master.gain.value = 0.22;
    const tone = ctx.createBiquadFilter();
    tone.type = 'lowpass';
    tone.frequency.setValueAtTime(7000, now);
    tone.frequency.exponentialRampToValueAtTime(1800, now + total);
    master.connect(tone);

    const irLen = Math.floor(ctx.sampleRate * 2.2);
    const ir = ctx.createBuffer(2, irLen, ctx.sampleRate);
    for (let c = 0; c < 2; c++) {
        const d = ir.getChannelData(c);
        for (let i = 0; i < irLen; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / irLen, 2.5);
    }
    const reverb = ctx.createConvolver();
    reverb.buffer = ir;
    const wet = ctx.createGain();
    wet.gain.value = 0.35;
    tone.connect(ctx.destination);
    tone.connect(reverb);
    reverb.connect(wet);
    wet.connect(ctx.destination);

    const nLen = Math.floor(ctx.sampleRate * 0.25);
    const nBuf = ctx.createBuffer(1, nLen, ctx.sampleRate);
    const nd = nBuf.getChannelData(0);
    for (let i = 0; i < nLen; i++) nd[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / nLen, 3);
    const noise = ctx.createBufferSource();
    noise.buffer = nBuf;
    const nf = ctx.createBiquadFilter();
    nf.type = 'bandpass';
    nf.frequency.value = 900;
    nf.Q.value = 0.7;
    const ng = ctx.createGain();
    ng.gain.setValueAtTime(0.9, now);
    ng.gain.exponentialRampToValueAtTime(0.0001, now + 0.25);
    noise.connect(nf);
    nf.connect(ng);
    ng.connect(master);
    noise.start(now);

    const base = 82;
    const partials = [
        [1.00, 1.00, 0.012, 8.5], [1.59, 0.70, 0.02, 7.5], [2.14, 0.65, 0.04, 6.8],
        [2.30, 0.55, 0.06, 6.2], [2.65, 0.50, 0.10, 5.6], [2.92, 0.45, 0.14, 5.2],
        [3.50, 0.38, 0.22, 4.6], [4.07, 0.32, 0.30, 4.0], [4.60, 0.26, 0.40, 3.5],
        [5.43, 0.20, 0.55, 3.0], [6.80, 0.14, 0.70, 2.4], [8.20, 0.09, 0.85, 1.8]
    ];
    partials.forEach(([ratio, amp, attack, decay], idx) => {
        [0, 1].forEach(k => {
            const f = base * ratio * (k === 0 ? 1 : 1 + 0.0035 + idx * 0.0003);
            const osc = ctx.createOscillator();
            const g = ctx.createGain();
            osc.type = 'sine';
            osc.frequency.setValueAtTime(f * 1.03, now);
            osc.frequency.exponentialRampToValueAtTime(f, now + 0.5);
            g.gain.setValueAtTime(0.0001, now);
            g.gain.exponentialRampToValueAtTime(amp * 0.5, now + attack);
            g.gain.exponentialRampToValueAtTime(0.0001, now + attack + decay);
            osc.connect(g);
            g.connect(master);
            osc.start(now);
            osc.stop(now + attack + decay + 0.1);
        });
    });
};

// Demo: gong together with the red-flashing "Time's up!" notice
window.demoTimerAlarm = function () {
    window.playTimerGong();
    const box = document.getElementById('timer-alarm-demo-flash');
    if (box) {
        box.classList.remove('timer-flash');
        void box.offsetWidth;
        box.classList.add('timer-flash');
    }
    const defPanel = document.querySelector('.definitions-panel');
    if (defPanel) {
        defPanel.classList.remove('timer-flash');
        void defPanel.offsetWidth;
        defPanel.classList.add('timer-flash');
        clearTimeout(window._defDemoFlashTimeout);
        window._defDemoFlashTimeout = setTimeout(() => defPanel.classList.remove('timer-flash'), 5000);
    }
};

function setupPersonalTimer() {
    const startBtn = document.getElementById('timer-start-btn');
    const pauseBtn = document.getElementById('timer-pause-btn');
    const stopBtn = document.getElementById('timer-stop-btn');
    const displayContainer = document.getElementById('timer-display-container');
    const displayLabel = document.getElementById('timer-countdown-display');
    const hoursInput = document.getElementById('timer-hours');
    const minutesInput = document.getElementById('timer-minutes');
    const defPanel = document.querySelector('.definitions-panel');
    const defContent = document.getElementById('definition-content');
    const defHeader = document.getElementById('definition-header');
    if (!startBtn) return;

    try {
        if (!window._gongAudioElement) {
            window._gongAudioElement = new Audio('/audio/gong.wav');
            window._gongAudioElement.preload = 'auto';
        }
    } catch (e) {}

    function formatTime(totalSeconds) {
        const h = Math.floor(totalSeconds / 3600);
        const m = Math.floor((totalSeconds % 3600) / 60);
        const s = totalSeconds % 60;
        return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
    }

    function runCountdownStep() {
        personalTimerSeconds--;
        if (personalTimerSeconds <= 0) {
            // Time is up
            clearInterval(personalTimerInterval);
            personalTimerInterval = null;
            displayLabel.textContent = "00:00:00";
            if (pauseBtn) pauseBtn.style.display = 'none';

            // Flash definitions panel (red) and sound the gong at the same moment
            if (typeof window.playTimerGong === 'function') window.playTimerGong();
            if (defPanel) {
                defPanel.classList.add('timer-flash');
                if (defHeader) defHeader.style.display = 'none';
                if (defContent) defContent.innerHTML = `
                    <div style="display: flex; justify-content: center; align-items: center; height: 100%; text-align: center;">
                        <h2 style="font-size: 2.5rem; color: #fff; text-shadow: 0 0 20px rgba(0,0,0,0.9); font-weight: 900; text-transform: uppercase; letter-spacing: 5px; animation: textPulse 1s infinite; margin: 0;">Time is up!</h2>
                    </div>`;
            }
        } else {
            displayLabel.textContent = formatTime(personalTimerSeconds);
        }
    }

    startBtn.addEventListener('click', () => {
        const h = parseInt(hoursInput.value) || 0;
        const m = parseInt(minutesInput.value) || 0;
        const totalSecs = (h * 3600) + (m * 60);

        if (totalSecs <= 0) {
            alert('Please set a valid duration.');
            return;
        }

        personalTimerSeconds = totalSecs;
        personalTimerPaused = false;

        // UI Update
        startBtn.style.display = 'none';
        if (pauseBtn) {
            pauseBtn.textContent = 'Pause';
            pauseBtn.style.display = 'block';
        }
        stopBtn.style.display = 'block';
        displayContainer.style.display = 'block';
        displayLabel.textContent = formatTime(personalTimerSeconds);
        hoursInput.disabled = true;
        minutesInput.disabled = true;

        // Reset any previous flashing
        if (defPanel) defPanel.classList.remove('timer-flash');
        if (typeof window.unlockTimerAudio === 'function') window.unlockTimerAudio();

        clearInterval(personalTimerInterval);
        personalTimerInterval = setInterval(runCountdownStep, 1000);
    });

    if (pauseBtn) {
        pauseBtn.addEventListener('click', () => {
            if (!personalTimerPaused) {
                // Pause countdown
                clearInterval(personalTimerInterval);
                personalTimerInterval = null;
                personalTimerPaused = true;
                pauseBtn.textContent = 'Resume';
            } else {
                // Resume countdown
                if (personalTimerSeconds > 0) {
                    personalTimerPaused = false;
                    pauseBtn.textContent = 'Pause';
                    clearInterval(personalTimerInterval);
                    personalTimerInterval = setInterval(runCountdownStep, 1000);
                }
            }
        });
    }

    stopBtn.addEventListener('click', () => {
        clearInterval(personalTimerInterval);
        personalTimerInterval = null;
        personalTimerPaused = false;
        personalTimerSeconds = 0;

        startBtn.style.display = 'block';
        if (pauseBtn) {
            pauseBtn.textContent = 'Pause';
            pauseBtn.style.display = 'none';
        }
        stopBtn.style.display = 'none';
        displayContainer.style.display = 'none';
        hoursInput.disabled = false;
        minutesInput.disabled = false;

        if (defPanel) defPanel.classList.remove('timer-flash');
        if (defHeader) defHeader.style.display = '';
    });
}

// --- Global In-Place Word Definition Popover for Tools ---
window._wordDefCache = window._wordDefCache || new Map();

window.formatDefinitionWithLinks = function (text) {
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
            return `<span class="clickable-word-link" onclick="if(window.lookupWord){window.lookupWord('${w}',event);}else if(window.fetchDefinition){window.fetchDefinition('${w}');}" style="font-weight: 700; text-decoration: underline; cursor: pointer; color: #ffd700;" title="Click to view definition for ${w}">${w}</span>`;
        });
        return `<span class="def-inflections-container" style="color: inherit; opacity: 0.95;">[inflections: ${links.join(', ')}]</span>`;
    });
};

window.openWordInIsValid = function (word) {
    if (!word) return;
    window.hideWordDefinitionPopup();

    // Check if full list modal is currently open
    const fullListModal = document.getElementById('full-list-modal');
    const fullListResults = document.getElementById('full-list-modal-results');
    if (fullListModal && fullListModal.style.display !== 'none' && fullListResults) {
        // Save exact scroll position
        window._savedFullListScrollTop = fullListResults.scrollTop;
        if (typeof window.closeFullListModal === 'function') {
            window.closeFullListModal();
        } else {
            fullListModal.style.display = 'none';
            document.body.style.overflow = '';
            window.isFullListLoading = false;
        }
    }

    // 1. Save scroll position if we are currently in Lists tool
    const currentActivePane = document.querySelector('.tool-pane.active');
    if (currentActivePane && currentActivePane.id === 'tool-lists') {
        const listScrollArea = document.getElementById('main-list-results');
        if (listScrollArea) {
            window._savedListsScrollTop = listScrollArea.scrollTop;
        }
    }

    // 2. Switch tool navigation to "Is Valid"
    if (typeof window.showTool === 'function') {
        window.showTool('is-valid');
    } else {
        const navBtns = document.querySelectorAll('.tool-nav-btn');
        const isValidBtn = Array.from(navBtns).find(b => b.dataset.tool === 'is-valid');
        if (isValidBtn) isValidBtn.click();
    }

    // 3. Set dictionary select to "ALL"
    const dictEl = document.getElementById('valid-dict');
    if (dictEl) dictEl.value = 'ALL';

    // 4. Set input and run check
    const input = document.getElementById('valid-input');
    if (input) {
        input.value = word;
        if (typeof runValidationCheck === 'function') {
            runValidationCheck();
        }
    }

    // 5. Scroll to results if needed
    const container = document.getElementById('valid-results-container');
    if (container) container.scrollIntoView({ behavior: 'smooth', block: 'center' });
};

window._wordDefCache = window._wordDefCache || new Map();
let _defPopoverDocListenerAdded = false;

window.saveCurrentToolsPosition = function (wordClicked = null) {
    const fullListModal = document.getElementById('full-list-modal');
    const fullListResults = document.getElementById('full-list-modal-results');
    if (fullListModal && fullListModal.style.display !== 'none' && !fullListModal.classList.contains('hidden') && fullListResults) {
        window._savedFullListScrollTop = fullListResults.scrollTop;
        window._savedFullListRenderedStart = (typeof _fullListRenderedStart === 'number') ? _fullListRenderedStart : 0;
        window._savedFullListWord = wordClicked;
        window._savedFullListFilterKey = window._lastFullListFilterKey;
        window._wasFullListModalOpen = true;
    } else {
        window._wasFullListModalOpen = false;
    }

    const currentActivePane = document.querySelector('#page-tools .tool-pane.active') || document.querySelector('.tool-pane.active');
    const workOnPane = document.getElementById('tool-work-on');
    const isWorkOnActive = (currentActivePane && currentActivePane.id === 'tool-work-on') || (workOnPane && workOnPane.classList.contains('active'));

    if (currentActivePane) {
        const curId = currentActivePane.id.replace('tool-', '');
        window._savedOriginToolId = curId;
        window._savedToolScrollPositions = window._savedToolScrollPositions || {};
        window._savedToolScrollPositions[curId] = currentActivePane.scrollTop;

        if (curId === 'lists') {
            const listScrollArea = document.getElementById('main-list-results');
            if (listScrollArea) window._savedListsScrollTop = listScrollArea.scrollTop;
        } else if (curId === 'combo') {
            const comboScroll = document.getElementById('combo-scroll-container');
            if (comboScroll) window._savedComboScrollTop = comboScroll.scrollTop;
        } else if (curId === 'sequence') {
            const seqScroll = document.getElementById('seq-list-results');
            if (seqScroll && seqScroll.scrollTop > 0) window._savedSequenceScrollTop = seqScroll.scrollTop;
            const toolsContent = document.querySelector('#page-tools .tools-content');
            if (toolsContent && toolsContent.scrollTop > 0) window._savedSequenceToolsContentScrollTop = toolsContent.scrollTop;
            if (wordClicked) window._savedSequenceWord = String(wordClicked).trim().toUpperCase();
        }
    }

    if (isWorkOnActive) {
        const workOnScroll = document.getElementById('work-on-table-scroll');
        if (workOnScroll && workOnScroll.scrollTop > 0) {
            window._savedWorkOnScrollTop = workOnScroll.scrollTop;
        }
        if (wordClicked) {
            window._savedWorkOnWord = String(wordClicked).trim().toUpperCase();
        }
    } else if (wordClicked && !window._savedWorkOnWord) {
        window._savedWorkOnWord = String(wordClicked).trim().toUpperCase();
    }
};

window.hideWordDefinitionPopup = function () {
    const popover = document.getElementById('tool-word-def-popover');
    if (popover) {
        popover.classList.remove('active');
        setTimeout(() => {
            if (!popover.classList.contains('active')) {
                popover.style.display = 'none';
                popover.style.maxHeight = '';
            }
        }, 150);
    }
};

function getActiveToolsWordList(targetEl) {
    if (targetEl && targetEl.closest && targetEl.closest('#combo-explorer-section')) {
        const expDict = document.getElementById('combo-explorer-dict');
        if (expDict && expDict.value) {
            let val = expDict.value;
            if (val === 'AW') val = 'added_words';
            if (val.toUpperCase() === 'ALL') val = 'ALL';
            return val;
        }
    }

    const fullListModal = document.getElementById('full-list-modal');
    const isInsideFullList = fullListModal && (!fullListModal.classList.contains('hidden') || (targetEl && targetEl.closest && targetEl.closest('#full-list-modal')));
    const listsPane = document.getElementById('tool-lists');
    const isInsideLists = isInsideFullList || (targetEl && targetEl.closest && targetEl.closest('#tool-lists')) || (listsPane && listsPane.classList.contains('active'));

    if (isInsideLists) {
        const typeSelect = document.getElementById('list-type-filter');
        const selectedType = (typeof currentWordsType !== 'undefined' && currentWordsType) ? currentWordsType : (typeSelect ? typeSelect.value : 'nwl');
        const val = String(selectedType || '').toLowerCase();
        if (val === 'nwl' || val === 'nwl_likelihood' || val === 'likelihood') return 'NWL';
        if (val === 'csw' || val === 'csw_likelihood') return 'CSW';
        if (val === 'added' || val === 'added_likelihood' || val === 'added_words') return 'added_words';
        if (val === 'all_words' || val === 'all_likelihood' || val === 'all') return 'ALL';
        if (val === 'csw_only' || val === 'csw_only_likelihood') return 'csw_only';
        if (val === 'uniques') return 'NWL';
        if (val === 'new_added') return 'new_added';
        if (val === 'new_nwl') return 'new_nwl';
        if (val === 'new_csw') return 'new_csw';
        if (val === 'all_new') return 'all_new';
        if (val === 'words_to_work_on') {
            const woSelect = document.getElementById('work-on-dict-filter');
            const woVal = woSelect ? woSelect.value : '';
            if (woVal === 'AW') return 'added_words';
            if (woVal === 'CSW') return 'CSW';
            if (woVal === 'NWL') return 'NWL';
            if (woVal === 'csw_only') return 'csw_only';
            if (woVal === 'new_nwl') return 'new_nwl';
            if (woVal === 'new_csw') return 'new_csw';
            if (woVal === 'new_added') return 'new_added';
            if (woVal === 'all_new') return 'all_new';
            return 'ALL';
        }
        return 'NWL';
    }

    const workOnPane = document.getElementById('tool-work-on');
    if ((targetEl && targetEl.closest && targetEl.closest('#tool-work-on')) || (workOnPane && workOnPane.classList.contains('active'))) {
        const woSelect = document.getElementById('work-on-dict-filter');
        const woVal = woSelect ? woSelect.value : '';
        if (woVal === 'AW') return 'added_words';
        if (woVal === 'CSW') return 'CSW';
        if (woVal === 'NWL') return 'NWL';
        if (woVal === 'csw_only') return 'csw_only';
        if (woVal === 'new_nwl') return 'new_nwl';
        if (woVal === 'new_csw') return 'new_csw';
        if (woVal === 'new_added') return 'new_added';
        if (woVal === 'all_new') return 'all_new';
        return 'ALL';
    }

    const activePane = document.querySelector('#page-tools .tool-pane.active');
    if (activePane) {
        const dictSelect = activePane.querySelector('select[id$="-dict"], select[id$="-dict-select"]');
        if (dictSelect && dictSelect.value) {
            return dictSelect.value;
        }
    }

    return null;
}

window.searchWordInComboChecker = function (word, dictionary = null, originPage = null) {
    if (!word) return;
    let cleanWord = '';
    if (typeof word === 'object' && word !== null) {
        cleanWord = String(word.word || word.text || word.term || '').trim().toUpperCase();
    } else {
        cleanWord = String(word).trim().toUpperCase();
    }
    if (!cleanWord) return;

    window._navigatingViaDefPopup = true;

    if (typeof window.saveCurrentToolsPosition === 'function') {
        window.saveCurrentToolsPosition(cleanWord);
    }

    const activePage = document.querySelector('.page.active');
    const originPageId = originPage || ((activePage && activePage.id) ? activePage.id : (document.getElementById('page-play') && document.getElementById('page-play').classList.contains('active') ? 'page-play' : 'page-tools'));
    const activePane = document.querySelector('#page-tools .tool-pane.active');
    const curId = (originPageId === 'page-tools' && activePane) ? activePane.id.replace('tool-', '') : (originPageId === 'page-tools' ? 'lists' : null);

    let originSubtab = null;
    let savedSubtabScrollTop = 0;
    if (originPageId === 'page-mods') {
        const activeModBtn = document.querySelector('#page-mods .tools-sidebar .tool-nav-btn.active');
        originSubtab = activeModBtn ? activeModBtn.dataset.modTab : (document.querySelector('#page-mods .tool-pane.active') ? document.querySelector('#page-mods .tool-pane.active').id.replace('mod-tab-', '') : null);
        const modContent = document.querySelector('#page-mods .tools-content');
        savedSubtabScrollTop = modContent ? modContent.scrollTop : 0;
    } else if (originPageId === 'page-settings') {
        const activeSettingsBtn = document.querySelector('#page-settings .tools-sidebar .tool-nav-btn.active');
        originSubtab = activeSettingsBtn ? activeSettingsBtn.dataset.settingsTab : (document.querySelector('#page-settings .tool-pane.active') ? document.querySelector('#page-settings .tool-pane.active').id.replace('settings-tab-', '') : null);
        const settingsContent = document.querySelector('#page-settings .tools-content');
        savedSubtabScrollTop = settingsContent ? settingsContent.scrollTop : 0;
    }

    if (!Array.isArray(window._defPopupNavStack)) {
        window._defPopupNavStack = [];
    }
    const _replayOverlayCC = document.getElementById('history-review-overlay');
    const _wasHistoryReviewOpenCC = !!(_replayOverlayCC && !_replayOverlayCC.classList.contains('hidden'));
    const _profNameCC = (originPageId === 'page-profile') ? (document.getElementById('profile-username')?.textContent?.trim() || null) : null;
    window._defPopupNavStack.push({
        originPage: originPageId,
        originTool: curId,
        originSubtab: originSubtab,
        savedSubtabScrollTop: savedSubtabScrollTop,
        wasHistoryReviewOpen: _wasHistoryReviewOpenCC,
        profileUsername: _profNameCC,
        wasFullListModalOpen: !!window._wasFullListModalOpen,
        savedListsScrollTop: (typeof window._savedListsScrollTop === 'number') ? window._savedListsScrollTop : 0,
        savedWorkOnScrollTop: (typeof window._savedWorkOnScrollTop === 'number') ? window._savedWorkOnScrollTop : 0,
        savedSequenceScrollTop: (typeof window._savedSequenceScrollTop === 'number') ? window._savedSequenceScrollTop : 0,
        savedSequenceToolsContentScrollTop: (typeof window._savedSequenceToolsContentScrollTop === 'number') ? window._savedSequenceToolsContentScrollTop : 0,
        comboWord: (curId === 'combo' && document.getElementById('combo-input')) ? document.getElementById('combo-input').value : null,
        comboDict: (curId === 'combo' && document.getElementById('combo-dict')) ? document.getElementById('combo-dict').value : null,
        comboMainTab: window._activeComboMainTab || 'manual',
        comboSubtab: window._activeComboTab || 'mp',
        findCountWord: (curId === 'find-count' && document.getElementById('find-count-input')) ? document.getElementById('find-count-input').value : null
    });

    window._navigatedFromDefPopup = true;
    window._defPopupOriginTool = curId;
    window._defPopupOriginPage = originPageId;
    window._defPopupOriginSubtab = originSubtab;
    window._defPopupSavedSubtabScrollTop = savedSubtabScrollTop;

    if (typeof window.setDefBackNavVisibility === 'function') {
        window.setDefBackNavVisibility(true);
    }

    if (typeof window.hideWordDefinitionPopup === 'function') {
        window.hideWordDefinitionPopup();
    }
    if (_wasHistoryReviewOpenCC && _replayOverlayCC) {
        _replayOverlayCC.classList.add('hidden');
        _replayOverlayCC.classList.remove('forced-show');
        document.body.classList.remove('replay-overlay-open');
        document.documentElement.classList.remove('replay-overlay-open');
    }
    if (typeof window.closeFullListModal === 'function') {
        window.closeFullListModal();
    }

    // Ensure we navigate to the Tools page if coming from Play, Lobby, etc.
    if (typeof window.showPage === 'function') {
        const toolsPage = document.getElementById('page-tools');
        if (!toolsPage || !toolsPage.classList.contains('active')) {
            window.showPage('page-tools');
        }
    }

    const scrollComboToTop = () => {
        const toolsContent = document.querySelector('#page-tools .tools-content');
        if (toolsContent) toolsContent.scrollTop = 0;

        const comboScroll = document.getElementById('combo-scroll-container');
        if (comboScroll) {
            comboScroll.scrollTop = 0;
            if (typeof comboScroll._updateCustomScrollbar === 'function') {
                comboScroll._updateCustomScrollbar();
            }
        }

        const toolCombo = document.getElementById('tool-combo');
        if (toolCombo) toolCombo.scrollTop = 0;

        const mpContainer = document.getElementById('mp-container');
        if (mpContainer) mpContainer.scrollLeft = 0;

        const licContainer = document.getElementById('lic-container');
        if (licContainer) licContainer.scrollLeft = 0;

        const layoutEl = document.querySelector('#page-tools .tools-split-layout');
        if (layoutEl && ((window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent))) {
            layoutEl.scrollLeft = layoutEl.clientWidth || layoutEl.scrollWidth;
        }
    };

    const activateComboChecker = () => {
        // Reset saved scroll positions so we land at the top of Combo Checker
        window._savedComboScrollTop = 0;
        if (window._savedToolScrollPositions) {
            window._savedToolScrollPositions['combo'] = 0;
        }

        if (typeof window.showTool === 'function') {
            window.showTool('combo');
        }

        if (typeof window.switchComboMainTab === 'function') {
            window.switchComboMainTab('manual');
        }

        // Sync Combo Checker word list to the originating list / specified dictionary
        let targetDict = dictionary || window._defPopupExplorerDict || window._defPopupSourceList;
        if (targetDict) {
            let normalizedDict = targetDict;
            if (typeof normalizedDict === 'string') {
                const upper = normalizedDict.toUpperCase();
                if (upper.includes('+ AW') || upper.includes('+AW') || upper === 'AW' || upper === 'ALL' || upper === 'ADDED_WORDS') {
                    normalizedDict = 'ALL';
                } else if (upper.includes('CSW')) {
                    normalizedDict = 'CSW';
                } else if (upper.includes('NWL')) {
                    normalizedDict = 'NWL';
                }
            }
            const comboDict = document.getElementById('combo-dict');
            if (comboDict) {
                const optExists = Array.from(comboDict.options).some(opt => opt.value === normalizedDict);
                if (optExists) {
                    comboDict.value = normalizedDict;
                    try { comboDict.dispatchEvent(new Event('change', { bubbles: true })); } catch (err) {}
                }
            }
        }

        if (typeof window.switchComboTab === 'function') {
            window.switchComboTab('mp');
        }

        const comboInput = document.getElementById('combo-input');
        if (comboInput) {
            comboInput.value = cleanWord;
            if (typeof runComboSearch === 'function') {
                runComboSearch();
            } else if (typeof window.runComboSearch === 'function') {
                window.runComboSearch();
            }
        }

        scrollComboToTop();
    };

    activateComboChecker();
    requestAnimationFrame(activateComboChecker);
    setTimeout(activateComboChecker, 60);

    setTimeout(() => {
        scrollComboToTop();
        window._navigatingViaDefPopup = false;
    }, 600);
};

window.navigateToFindCount = function (word, originPage = null) {
    if (!word) return;
    const cleanWord = String(typeof word === 'object' ? (word.word || word) : word).trim().toUpperCase();
    if (!cleanWord) return;

    window._navigatingViaDefPopup = true;

    if (typeof window.saveCurrentToolsPosition === 'function') {
        window.saveCurrentToolsPosition(cleanWord);
    }

    const activePage = document.querySelector('.page.active');
    const originPageId = originPage || ((activePage && activePage.id) ? activePage.id : (document.getElementById('page-play') && document.getElementById('page-play').classList.contains('active') ? 'page-play' : 'page-tools'));
    const activePane = document.querySelector('#page-tools .tool-pane.active');
    const curId = (originPageId === 'page-tools' && activePane) ? activePane.id.replace('tool-', '') : (originPageId === 'page-tools' ? 'lists' : null);

    let originSubtab = null;
    let savedSubtabScrollTop = 0;
    if (originPageId === 'page-mods') {
        const activeModBtn = document.querySelector('#page-mods .tools-sidebar .tool-nav-btn.active');
        originSubtab = activeModBtn ? activeModBtn.dataset.modTab : (document.querySelector('#page-mods .tool-pane.active') ? document.querySelector('#page-mods .tool-pane.active').id.replace('mod-tab-', '') : null);
        const modContent = document.querySelector('#page-mods .tools-content');
        savedSubtabScrollTop = modContent ? modContent.scrollTop : 0;
    } else if (originPageId === 'page-settings') {
        const activeSettingsBtn = document.querySelector('#page-settings .tools-sidebar .tool-nav-btn.active');
        originSubtab = activeSettingsBtn ? activeSettingsBtn.dataset.settingsTab : (document.querySelector('#page-settings .tool-pane.active') ? document.querySelector('#page-settings .tool-pane.active').id.replace('settings-tab-', '') : null);
        const settingsContent = document.querySelector('#page-settings .tools-content');
        savedSubtabScrollTop = settingsContent ? settingsContent.scrollTop : 0;
    }

    if (!Array.isArray(window._defPopupNavStack)) {
        window._defPopupNavStack = [];
    }
    const _replayOverlayCC = document.getElementById('history-review-overlay');
    const _wasHistoryReviewOpenCC = !!(_replayOverlayCC && !_replayOverlayCC.classList.contains('hidden'));
    const _profNameCC = (originPageId === 'page-profile') ? (document.getElementById('profile-username')?.textContent?.trim() || null) : null;
    window._defPopupNavStack.push({
        originPage: originPageId,
        originTool: curId,
        originSubtab: originSubtab,
        savedSubtabScrollTop: savedSubtabScrollTop,
        wasHistoryReviewOpen: _wasHistoryReviewOpenCC,
        profileUsername: _profNameCC,
        wasFullListModalOpen: !!window._wasFullListModalOpen,
        savedListsScrollTop: (typeof window._savedListsScrollTop === 'number') ? window._savedListsScrollTop : 0,
        savedWorkOnScrollTop: (typeof window._savedWorkOnScrollTop === 'number') ? window._savedWorkOnScrollTop : 0,
        savedSequenceScrollTop: (typeof window._savedSequenceScrollTop === 'number') ? window._savedSequenceScrollTop : 0,
        savedSequenceToolsContentScrollTop: (typeof window._savedSequenceToolsContentScrollTop === 'number') ? window._savedSequenceToolsContentScrollTop : 0,
        comboWord: (curId === 'combo' && document.getElementById('combo-input')) ? document.getElementById('combo-input').value : null,
        comboDict: (curId === 'combo' && document.getElementById('combo-dict')) ? document.getElementById('combo-dict').value : null,
        comboMainTab: window._activeComboMainTab || 'manual',
        comboSubtab: window._activeComboTab || 'mp',
        findCountWord: (curId === 'find-count' && document.getElementById('find-count-input')) ? document.getElementById('find-count-input').value : null
    });

    window._navigatedFromDefPopup = true;
    window._defPopupOriginTool = curId;
    window._defPopupOriginPage = originPageId;
    window._defPopupOriginSubtab = originSubtab;
    window._defPopupSavedSubtabScrollTop = savedSubtabScrollTop;

    if (typeof window.setDefBackNavVisibility === 'function') {
        window.setDefBackNavVisibility(true);
    }

    if (typeof window.hideWordDefinitionPopup === 'function') {
        window.hideWordDefinitionPopup();
    }
    if (_wasHistoryReviewOpenCC && _replayOverlayCC) {
        _replayOverlayCC.classList.add('hidden');
        _replayOverlayCC.classList.remove('forced-show');
        document.body.classList.remove('replay-overlay-open');
        document.documentElement.classList.remove('replay-overlay-open');
    }
    if (typeof window.closeFullListModal === 'function') {
        window.closeFullListModal();
    }

    if (typeof window.showPage === 'function') {
        const toolsPage = document.getElementById('page-tools');
        if (!toolsPage || !toolsPage.classList.contains('active')) {
            window.showPage('page-tools');
        }
    }

    setTimeout(() => {
        window._navigatingViaDefPopup = false;
    }, 150);

    if (window._savedToolScrollPositions) {
        delete window._savedToolScrollPositions['find-count'];
    }
    window._scrollFindCountToBottom = true;
    if (typeof window.showTool === 'function') {
        window.showTool('find-count');
    }
    const fcInput = document.getElementById('find-count-input');
    if (fcInput) {
        fcInput.value = cleanWord;
        if (typeof runFindCountSearch === 'function') {
            runFindCountSearch();
        }
    }
    if (typeof window.scrollToFindCountBottom === 'function') {
        window.scrollToFindCountBottom();
        setTimeout(() => window.scrollToFindCountBottom(), 40);
        setTimeout(() => window.scrollToFindCountBottom(), 120);
        setTimeout(() => window.scrollToFindCountBottom(), 300);
    }
};

window.ensureDefPopoverInView = function () {
    const popover = document.getElementById('tool-word-def-popover');
    if (!popover || !popover.classList.contains('active')) return;

    const margin = 12; // Safety margin in px from viewport edges
    const viewportHeight = window.innerHeight || document.documentElement.clientHeight;
    const viewportWidth = window.innerWidth || document.documentElement.clientWidth;

    // Convert centered transform to pixel top/left before adjusting
    if (popover.style.transform && popover.style.transform.includes('translate(-50%')) {
        const initialRect = popover.getBoundingClientRect();
        popover.style.transform = 'scale(1) translateY(0)';
        popover.style.top = `${Math.round(initialRect.top)}px`;
        popover.style.left = `${Math.round(initialRect.left)}px`;
    }

    let rect = popover.getBoundingClientRect();
    if (!rect || rect.height === 0) return;

    // Constrain popover max-height if viewport is short (e.g. mobile landscape)
    const availableHeight = Math.max(100, viewportHeight - (margin * 2));
    if (rect.height > availableHeight) {
        popover.style.maxHeight = `${availableHeight}px`;
        const contentEl = popover.querySelector('.tool-def-content');
        if (contentEl) {
            contentEl.style.overflowY = 'auto';
            contentEl.style.webkitOverflowScrolling = 'touch';
        }
        rect = popover.getBoundingClientRect();
    }

    // If the window gets cut off along the bottom, move the window higher so all of it is visible
    if (rect.bottom > viewportHeight - margin) {
        const overflowBottom = rect.bottom - (viewportHeight - margin);
        const currentTop = parseFloat(popover.style.top) || rect.top;
        let newTop = currentTop - overflowBottom;

        // Ensure moving higher does not push top off the screen
        if (newTop < margin) {
            newTop = margin;
        }
        popover.style.top = `${Math.round(newTop)}px`;
        rect = popover.getBoundingClientRect();
    }

    // Ensure top is never cut off
    if (rect.top < margin) {
        popover.style.top = `${margin}px`;
        rect = popover.getBoundingClientRect();
    }

    // Ensure horizontal visibility
    if (rect.right > viewportWidth - margin) {
        const overflowRight = rect.right - (viewportWidth - margin);
        const currentLeft = parseFloat(popover.style.left) || rect.left;
        let newLeft = currentLeft - overflowRight;
        if (newLeft < margin) newLeft = margin;
        popover.style.left = `${Math.round(newLeft)}px`;
    } else if (rect.left < margin) {
        popover.style.left = `${margin}px`;
    }
};

window.showWordDefinitionPopup = async function (word, event) {
    if (!word) return;
    if (event && typeof event.stopPropagation === 'function') {
        event.stopPropagation();
    }
    const cleanWord = String(typeof word === 'object' ? (word.word || word) : word).trim().toUpperCase();
    if (!cleanWord) return;

    const evt = event || window.event;
    const target = evt ? (evt.currentTarget || evt.target) : null;
    const isFromExplorer = !!(target && target.closest && target.closest('#combo-explorer-section'));
    window._defPopupFromExplorer = isFromExplorer;
    if (isFromExplorer) {
        const expDict = document.getElementById('combo-explorer-dict');
        let dVal = expDict ? expDict.value : null;
        if (dVal === 'AW') dVal = 'added_words';
        if (dVal && dVal.toUpperCase() === 'ALL') dVal = 'ALL';
        window._defPopupExplorerDict = dVal;
    } else {
        window._defPopupExplorerDict = null;
    }
    window._defPopupSourceList = getActiveToolsWordList(target);

    let popover = document.getElementById('tool-word-def-popover');
    if (!popover) {
        popover = document.createElement('div');
        popover.id = 'tool-word-def-popover';
        popover.className = 'tool-def-popover';
        popover.innerHTML = `
            <div class="tool-def-popover-header">
                <div class="tool-def-header-left" style="display: flex; flex-direction: column; min-width: 0; flex: 1 1 auto; gap: 2px;">
                    <div class="tool-def-word-title" style="display: flex; align-items: center; gap: 5px; flex-wrap: wrap;">
                        <span id="tool-def-word-text"></span>
                        <span id="tool-def-len-badge" class="tool-def-len-badge"></span>
                        <span id="tool-def-division-badge" class="tool-def-division-badge" style="display: none;"></span>
                        <span id="tool-def-lists-container" class="tool-def-lists-container" style="display: inline-flex; gap: 4px; align-items: center; vertical-align: middle;"></span>
                    </div>
                    <div id="tool-def-pronunciation" class="tool-def-pronunciation" style="display: none; margin-bottom: 0;"></div>
                </div>
                <button type="button" class="tool-def-close-btn" onclick="window.hideWordDefinitionPopup()" title="Close">✕</button>
            </div>
            <div id="tool-def-content" class="tool-def-content">Loading definition...</div>
            <div class="tool-def-actions">
                <div class="tool-def-action-left">
                    <a href="javascript:void(0)" id="tool-def-cc-btn" class="tool-def-footer-link" title="Combo Checker (CC)">CC</a>
                </div>
                <div class="tool-def-action-center">
                    <a href="javascript:void(0)" id="tool-def-fc-btn" class="tool-def-footer-link" title="Find Count (FC)">FC</a>
                </div>
                <div class="tool-def-action-right">
                    <a href="javascript:void(0)" id="tool-def-add-btn" class="tool-def-footer-link tool-def-add-link" title="Add to Words to Work on">ADD</a>
                    <span id="tool-def-added-badge" class="tool-def-added-badge" style="display: none;">ADDED</span>
                </div>
            </div>
        `;
        document.body.appendChild(popover);
    } else if (popover.querySelector('#tool-def-isvalid-btn')) {
        // Upgrade existing popover footer markup if still present
        const actionsEl = popover.querySelector('.tool-def-actions');
        if (actionsEl) {
            actionsEl.innerHTML = `
                <div class="tool-def-action-left">
                    <a href="javascript:void(0)" id="tool-def-cc-btn" class="tool-def-footer-link" title="Combo Checker (CC)">CC</a>
                </div>
                <div class="tool-def-action-center">
                    <a href="javascript:void(0)" id="tool-def-fc-btn" class="tool-def-footer-link" title="Find Count (FC)">FC</a>
                </div>
                <div class="tool-def-action-right">
                    <a href="javascript:void(0)" id="tool-def-add-btn" class="tool-def-footer-link tool-def-add-link" title="Add to Words to Work on">ADD</a>
                    <span id="tool-def-added-badge" class="tool-def-added-badge" style="display: none;">ADDED</span>
                </div>
            `;
        }
    }

    // Reset previous inline max-height and overflow
    popover.style.maxHeight = '';
    const resetContentEl = popover.querySelector('.tool-def-content');
    if (resetContentEl) {
        resetContentEl.style.overflowY = '';
    }

    if (!_defPopoverDocListenerAdded) {
        _defPopoverDocListenerAdded = true;
        document.addEventListener('click', (e) => {
            const p = document.getElementById('tool-word-def-popover');
            if (p && p.classList.contains('active')) {
                if (Date.now() - (p._openedAt || 0) < 180) return;
                if (!p.contains(e.target) && !e.target.closest('#wikipedia-article-modal') && !e.target.closest('.clickable-word-link') && !e.target.closest('.full-list-item') && !e.target.closest('.notepad-word-line') && !e.target.closest('.notepad-scroll-btn') && !e.target.closest('.walkthrough-item')) {
                    window.hideWordDefinitionPopup();
                }
            }
        });

        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') {
                const wikiModal = document.getElementById('wikipedia-article-modal');
                if (wikiModal && !wikiModal.classList.contains('hidden') && wikiModal.style.display !== 'none') {
                    return; // Let Wikipedia modal close first
                }
                window.hideWordDefinitionPopup();
            }
        });
    }

    popover._openedAt = Date.now();

    const wordTextEl = document.getElementById('tool-def-word-text');
    const lenBadgeEl = document.getElementById('tool-def-len-badge');
    const pronEl = document.getElementById('tool-def-pronunciation');
    const contentEl = document.getElementById('tool-def-content');
    const ccBtn = document.getElementById('tool-def-cc-btn');
    const fcBtn = document.getElementById('tool-def-fc-btn');
    const addBtn = document.getElementById('tool-def-add-btn');
    const addedBadge = document.getElementById('tool-def-added-badge');

    let listsContainerEl = document.getElementById('tool-def-lists-container');
    if (!listsContainerEl) {
        const lenBadge = document.getElementById('tool-def-len-badge');
        if (lenBadge && lenBadge.parentNode) {
            listsContainerEl = document.createElement('span');
            listsContainerEl.id = 'tool-def-lists-container';
            listsContainerEl.className = 'tool-def-lists-container';
            listsContainerEl.style.cssText = 'display: inline-flex; gap: 4px; align-items: center; vertical-align: middle;';
            lenBadge.insertAdjacentElement('afterend', listsContainerEl);
        }
    }
    if (listsContainerEl) listsContainerEl.innerHTML = '';

    if (wordTextEl) {
        wordTextEl.textContent = cleanWord;
        if (cleanWord.length > 18) {
            wordTextEl.style.fontSize = '0.98rem';
        } else if (cleanWord.length > 14) {
            wordTextEl.style.fontSize = '1.05rem';
        } else {
            wordTextEl.style.fontSize = '';
        }
    }
    if (lenBadgeEl) lenBadgeEl.textContent = `${cleanWord.length}L`;
    if (pronEl) pronEl.style.display = 'none';

    // CC (Combo Checker) Click Handler
    if (ccBtn) {
        ccBtn.onclick = (e) => {
            if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
            const playActive = document.getElementById('page-play') && document.getElementById('page-play').classList.contains('active');
            if (typeof window.searchWordInComboChecker === 'function') {
                window.searchWordInComboChecker(cleanWord, null, playActive ? 'page-play' : null);
            }
        };
    }

    // FC (Find Count) Click Handler
    if (fcBtn) {
        fcBtn.dataset.word = cleanWord;
        fcBtn.innerHTML = 'FC';
        fcBtn.title = 'Search word in Find Count (Tools)';
        fcBtn.onclick = (e) => {
            if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
            const playActive = document.getElementById('page-play') && document.getElementById('page-play').classList.contains('active');
            window.navigateToFindCount(cleanWord, playActive ? 'page-play' : null);
        };

        if (!window._wordTallyCache) window._wordTallyCache = {};
        const updateFcPopover = (cnt) => {
            fcBtn.innerHTML = `FC <span class="fc-btn-count" style="font-size: 0.82em; font-weight: 600; margin-left: 2px;">(${cnt})</span>`;
            fcBtn.title = `Find Count (FC): found by ${cnt} player${cnt === 1 ? '' : 's'}`;
        };

        const now = Date.now();
        const cached = window._wordTallyCache[cleanWord];
        if (cached && (now - (cached.time || 0) < 5000)) {
            const cnt = (cached.data && typeof cached.data.count === 'number') ? cached.data.count : (typeof cached.count === 'number' ? cached.count : 0);
            updateFcPopover(cnt);
        } else {
            fetch(`/api/word_tally/${encodeURIComponent(cleanWord)}?t=${now}`)
                .then(res => res.json())
                .then(data => {
                    window._wordTallyCache[cleanWord] = { time: Date.now(), data: data, count: (data && typeof data.count === 'number') ? data.count : 0 };
                    const cnt = (data && typeof data.count === 'number') ? data.count : 0;
                    if (fcBtn.dataset.word === cleanWord) {
                        updateFcPopover(cnt);
                    }
                })
                .catch(err => {
                    console.error('[showWordDefinitionPopup] Error fetching word tally for FC:', err);
                });
        }
    }

    // ADD / ADDED Click Handler & State Check
    const currentList = (typeof getWordsToWorkOn === 'function') ? getWordsToWorkOn() : [];
    const isAlreadyOnList = currentList.some(item => {
        const w = (typeof item === 'object' && item !== null) ? item.word : item;
        return (w || '').toUpperCase() === cleanWord;
    });

    const actionRightEl = popover.querySelector('.tool-def-action-right');

    if (addBtn) {
        if (isAlreadyOnList) {
            // "If the word is already on their list, then don’t do anything (do not display “ADD”)."
            // Hide the container so CC and FC expand equally across the full width
            if (actionRightEl) actionRightEl.style.display = 'none';
            addBtn.style.display = 'none';
            addBtn.textContent = 'ADD';
            addBtn.classList.remove('is-added');
            if (addedBadge) addedBadge.style.display = 'none';
            addBtn.onclick = null;
        } else {
            if (actionRightEl) actionRightEl.style.display = 'flex';
            addBtn.style.display = 'inline-flex';
            addBtn.style.pointerEvents = 'auto';
            addBtn.style.opacity = '1';
            addBtn.textContent = 'ADD';
            addBtn.classList.remove('is-added');
            if (addedBadge) addedBadge.style.display = 'none';
            addBtn.onclick = async (e) => {
                if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
                if (typeof addWordToWorkOn === 'function') {
                    const ok = await addWordToWorkOn(cleanWord);
                    if (ok) {
                        // Make ADDED text extend across the entire ADD button, removing ADD text
                        addBtn.textContent = 'ADDED';
                        addBtn.classList.add('is-added');
                        addBtn.style.pointerEvents = 'none';
                        if (addedBadge) addedBadge.style.display = 'none';
                    }
                }
            };
        }
    }

    // Smart Positioning
    popover.style.display = 'flex';
    popover.style.setProperty('z-index', '2000000', 'important');

    if (target && typeof target.getBoundingClientRect === 'function') {
        const rect = target.getBoundingClientRect();
        const popWidth = Math.min(360, window.innerWidth - 16);
        const popHeight = Math.max(popover.offsetHeight || 0, 260);
        let left, top;

        const notepadCard = target.closest && target.closest('.notepad-card');
        if (notepadCard && typeof notepadCard.getBoundingClientRect === 'function') {
            const cardRect = notepadCard.getBoundingClientRect();
            // Check if there is room to the right of the notepad card
            if (window.innerWidth - cardRect.right >= popWidth + 14) {
                left = cardRect.right + 10;
                top = Math.max(10, Math.min(rect.top - 10, window.innerHeight - popHeight - 10));
            } else if (cardRect.left >= popWidth + 14) {
                // Room to the left of the notepad card
                left = cardRect.left - popWidth - 10;
                top = Math.max(10, Math.min(rect.top - 10, window.innerHeight - popHeight - 10));
            } else {
                // Mobile or narrow viewport: place centered horizontally, above or below clicked line
                left = Math.max(10, Math.round((window.innerWidth - popWidth) / 2));
                top = rect.bottom + 8;
                if (top + popHeight > window.innerHeight - 10 && rect.top > popHeight + 10) {
                    top = rect.top - popHeight - 8;
                } else if (top + popHeight > window.innerHeight - 10) {
                    top = Math.max(10, window.innerHeight - popHeight - 10);
                }
            }
        } else {
            left = rect.left;
            if (left + popWidth > window.innerWidth - 10) {
                left = window.innerWidth - popWidth - 10;
            }
            if (left < 10) left = 10;

            top = rect.bottom + 8;
            if (top + popHeight > window.innerHeight - 10 && rect.top > popHeight + 10) {
                top = rect.top - popHeight - 8;
            } else if (top + popHeight > window.innerHeight - 10) {
                top = Math.max(10, window.innerHeight - popHeight - 10);
            }
            if (top < 10) top = 10;
        }

        popover.style.left = `${left}px`;
        popover.style.top = `${top}px`;
        popover.style.transform = 'scale(1) translateY(0)';
    } else {
        const popWidth = Math.min(360, window.innerWidth - 16);
        const popHeight = Math.max(popover.offsetHeight || 0, 260);
        popover.style.left = `${Math.max(10, Math.round((window.innerWidth - popWidth) / 2))}px`;
        popover.style.top = `${Math.max(10, Math.round((window.innerHeight - popHeight) / 2))}px`;
        popover.style.transform = 'scale(1) translateY(0)';
    }

    // Activate transition
    void popover.offsetWidth;
    popover.classList.add('active');

    // Immediately ensure the popover is completely within viewport
    window.ensureDefPopoverInView();

    // Attach ResizeObserver and window resize/orientationchange listeners to keep popover in view
    if (window.ResizeObserver && !popover._defResizeObserver) {
        popover._defResizeObserver = new ResizeObserver(() => {
            if (popover && popover.classList.contains('active')) {
                window.ensureDefPopoverInView();
            }
        });
        popover._defResizeObserver.observe(popover);
    }
    if (!window._defPopoverResizeBound) {
        window._defPopoverResizeBound = true;
        window.addEventListener('resize', () => window.ensureDefPopoverInView(), { passive: true });
        window.addEventListener('orientationchange', () => window.ensureDefPopoverInView(), { passive: true });
    }

    function renderDefData(data) {
        let divBadgeEl = document.getElementById('tool-def-division-badge');
        if (!divBadgeEl) {
            const lenBadge = document.getElementById('tool-def-len-badge');
            if (lenBadge && lenBadge.parentNode) {
                divBadgeEl = document.createElement('span');
                divBadgeEl.id = 'tool-def-division-badge';
                divBadgeEl.className = 'tool-def-division-badge';
                lenBadge.insertAdjacentElement('afterend', divBadgeEl);
            }
        }
        if (divBadgeEl) {
            const dInfo = data && data.division_info;
            if (dInfo && (dInfo.has_divisions || (dInfo.length && dInfo.length >= 5))) {
                divBadgeEl.textContent = `Div ${dInfo.division || 1} of ${dInfo.max_divisions || 1} (${dInfo.points || dInfo.base_points || 0} of ${dInfo.max_points || 0} pts)`;
                divBadgeEl.title = `Current Point Value: ${dInfo.points || dInfo.base_points || 0} pts (Division ${dInfo.division || 1} of ${dInfo.max_divisions || 1}, Max: ${dInfo.max_points || 0} pts)`;
                divBadgeEl.style.display = 'inline-flex';
            } else if (dInfo) {
                divBadgeEl.textContent = `${dInfo.points || dInfo.base_points || 1} pt${(dInfo.points || dInfo.base_points || 1) === 1 ? '' : 's'}`;
                divBadgeEl.title = `Point Value: ${dInfo.points || dInfo.base_points || 1} pt${(dInfo.points || dInfo.base_points || 1) === 1 ? '' : 's'}`;
                divBadgeEl.style.display = 'inline-flex';
            } else {
                divBadgeEl.style.display = 'none';
            }
        }

        if (listsContainerEl) {
            listsContainerEl.innerHTML = '';
            const lists = Array.isArray(data && data.lists) ? data.lists : [];
            ['NWL', 'CSW', 'AW'].forEach(dictName => {
                if (lists.includes(dictName)) {
                    const badge = document.createElement('span');
                    badge.className = `work-on-badge work-on-badge-${dictName.toLowerCase()}`;
                    badge.textContent = dictName;
                    listsContainerEl.appendChild(badge);
                }
            });
            if (data && (data.is_new || lists.includes('all_new') || lists.includes('new_nwl') || lists.includes('new_csw') || lists.includes('new_added'))) {
                const newEl = document.createElement('span');
                newEl.className = 'work-on-new-label';
                newEl.textContent = 'NEW';
                newEl.title = 'Recently added to word list';
                listsContainerEl.appendChild(newEl);
            }
        }

        if (data && data.pronunciation && pronEl) {
            pronEl.textContent = data.pronunciation;
            pronEl.style.display = 'block';
        } else if (pronEl) {
            pronEl.style.display = 'none';
        }

        if (contentEl) {
            let html = '';
            if (data && data.definition && data.definition.trim()) {
                html += window.formatDefinitionWithLinks(data.definition);
            } else {
                html += '<span style="opacity: 0.6; font-style: italic;">No definition available for this word.</span>';
            }
            if (data && ((data.is_noun && data.wiki_url) || (data.wiki_url && data.is_noun !== false))) {
                const wikiTitle = data.wiki_title || cleanWord;
                const safeTitle = (wikiTitle || '').replace(/'/g, "\\'");
                const safeUrl = (data.wiki_url || '').replace(/'/g, "\\'");
                const safeWord = (cleanWord || '').replace(/'/g, "\\'");
                html += `<div class="definition-wiki-row"><button type="button" class="definition-wiki-link" onclick="if(window.openWikipediaModal)window.openWikipediaModal('${safeTitle}', '${safeUrl}', '${safeWord}');" title="Read Wikipedia article for ${wikiTitle}"><span>📖 Wikipedia:</span> <span class="wiki-title-text">${wikiTitle}</span> <span class="wiki-external-arrow">↗</span></button></div>`;
            }
            if (data && data.image_url) {
                html += `<div class="definition-image-container" style="margin-top: 12px; text-align: center;"><img src="${data.image_url}" class="definition-image" style="max-width: 100%; max-height: 160px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.1); box-shadow: 0 4px 15px rgba(0,0,0,0.4);" /></div>`;
            }
            contentEl.innerHTML = html;

            // If images are present, re-check visibility once loaded
            const defImages = contentEl.querySelectorAll('img');
            defImages.forEach(img => {
                if (!img.complete) {
                    img.addEventListener('load', () => window.ensureDefPopoverInView(), { once: true });
                    img.addEventListener('error', () => window.ensureDefPopoverInView(), { once: true });
                }
            });

            // Adjust popover position after content rendering
            window.ensureDefPopoverInView();
            requestAnimationFrame(() => window.ensureDefPopoverInView());
        }
    }

    if (!window._wordDefCache) window._wordDefCache = new Map();

    if (window._wordDefCache.has(cleanWord)) {
        const cached = window._wordDefCache.get(cleanWord);
        if (cached && Array.isArray(cached.lists) && cached.division_info) {
            renderDefData(cached);
            return;
        }
    }
    if (window._gameDefCache && window._gameDefCache.has(cleanWord)) {
        const gCached = window._gameDefCache.get(cleanWord);
        if (gCached && Array.isArray(gCached.lists) && gCached.division_info) {
            window._wordDefCache.set(cleanWord, gCached);
            renderDefData(gCached);
            return;
        }
    }

    if (contentEl) contentEl.innerHTML = '<span style="opacity: 0.6;">Loading definition...</span>';

    try {
        const res = await fetch('/api/tools/validate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ word: cleanWord, dictionary: 'ALL' })
        });
        const data = await res.json();
        window._wordDefCache.set(cleanWord, data);
        renderDefData(data);
    } catch (err) {
        if (contentEl) contentEl.innerHTML = '<span style="color: #f87171;">Failed to load definition.</span>';
    }
};

window.lookupWord = function (word, event) {
    if (event && typeof event.stopPropagation === 'function') {
        event.stopPropagation();
    }
    const evt = event || window.event;
    const target = evt ? (evt.target || evt.currentTarget) : null;
    if (target && target.closest) {
        if (target.closest('#tool-work-on')) {
            const workOnScroll = document.getElementById('work-on-table-scroll');
            if (workOnScroll) {
                window._savedWorkOnScrollTop = workOnScroll.scrollTop;
                window._savedWorkOnWord = String(word).trim().toUpperCase();
            }
        } else if (target.closest('#tool-sequence')) {
            const seqScroll = document.getElementById('seq-list-results');
            if (seqScroll) {
                window._savedSequenceScrollTop = seqScroll.scrollTop;
            }
            const toolsContent = document.querySelector('#page-tools .tools-content');
            if (toolsContent) {
                window._savedSequenceToolsContentScrollTop = toolsContent.scrollTop;
            }
            window._savedSequenceWord = String(word).trim().toUpperCase();
        }
    }
    window.showWordDefinitionPopup(word, event);
};

window.findWordPath = findWordPath;

window.highlightWordPathOnReplay = function(wordText, event) {
    const cleanWord = String(wordText || '').trim().toUpperCase();
    if (!cleanWord) return;

    // Pause ongoing replay playback if running so user can examine word and board
    if (window.replayInterval) {
        clearInterval(window.replayInterval);
        window.replayInterval = null;
        const startBtn = document.getElementById('start-replay-btn') || document.getElementById('integrated-start-btn');
        const skipBtn = document.getElementById('skip-replay-btn') || document.getElementById('integrated-skip-btn');
        if (startBtn) startBtn.classList.remove('hidden');
        if (skipBtn) skipBtn.classList.add('hidden');
    }

    // Clear any pending highlight timer wave from rapid clicking
    if (window._replayHighlightTimeouts && Array.isArray(window._replayHighlightTimeouts)) {
        window._replayHighlightTimeouts.forEach(t => clearTimeout(t));
    }
    window._replayHighlightTimeouts = [];

    const round = window.currentActiveReplayRound;
    if (round && round.board) {
        let board = round.board;
        if (board && typeof board === 'object' && !Array.isArray(board)) {
            board = board.board;
        }
        if (board) {
            const rows = board.length;
            const firstRow = board[0];
            const is3D = rows === 6 && Array.isArray(firstRow) && Array.isArray(firstRow[0]);

            // Locate active board container(s)
            const containers = [
                document.getElementById('review-board-container'),
                document.getElementById('integrated-board-container')
            ].filter(el => el && el.querySelectorAll('.review-cell').length > 0);

            if (containers.length > 0) {
                containers.forEach(boardContainer => {
                    const cells = boardContainer.querySelectorAll('.review-cell');
                    cells.forEach(c => c.classList.remove('highlight'));

                    if (is3D) {
                        if (typeof findWordPathOnCube === 'function') {
                            const path = findWordPathOnCube(cleanWord, board);
                            if (path) {
                                path.forEach((p, i) => {
                                    const idx = p.f * 9 + p.r * 3 + p.c;
                                    const tid = setTimeout(() => {
                                        if (cells[idx]) cells[idx].classList.add('highlight');
                                    }, i * 40);
                                    window._replayHighlightTimeouts.push(tid);
                                });
                            }
                        }
                    } else {
                        if (typeof findWordPath === 'function') {
                            const path = findWordPath(board, cleanWord);
                            if (path) {
                                const gridCols = (board[0] && Array.isArray(board[0])) ? board[0].length : 4;
                                path.forEach((p, i) => {
                                    const idx = p.row * gridCols + p.col;
                                    const tid = setTimeout(() => {
                                        if (cells[idx]) cells[idx].classList.add('highlight');
                                    }, i * 40);
                                    window._replayHighlightTimeouts.push(tid);
                                });
                            }
                        }
                    }
                });
            }
        }
    }

    const evt = event || window.event;
    if (evt && typeof evt.stopPropagation === 'function') {
        evt.stopPropagation();
    }

    // Visually mark selected item in the walkthrough list
    const clickedItem = evt ? (evt.currentTarget || (evt.target && evt.target.closest('.walkthrough-item'))) : null;
    if (clickedItem) {
        const parentList = clickedItem.parentElement;
        if (parentList) {
            parentList.querySelectorAll('.walkthrough-item.selected').forEach(el => el.classList.remove('selected'));
            clickedItem.classList.add('selected');
        }
    }

    // Display definition popup
    if (typeof window.showWordDefinitionPopup === 'function') {
        window.showWordDefinitionPopup(cleanWord, evt);
    }
};

// Change Password / Email Account Settings Logic
async function loadAccountCredentialsInfo() {
    const emailDisplay = document.getElementById('email-current-display');
    const guestBanner = document.getElementById('account-guest-banner');
    const pwdForm = document.getElementById('form-change-password');
    const emailForm = document.getElementById('form-change-email');

    try {
        const resp = await fetch('/api/user/account-info');
        const data = await resp.json();
        
        if (data.is_guest || !data.success) {
            if (guestBanner) guestBanner.classList.remove('hidden');
            if (emailDisplay) emailDisplay.textContent = 'Guest (No email registered)';
            if (pwdForm) {
                pwdForm.querySelectorAll('input, button').forEach(el => el.disabled = true);
            }
            if (emailForm) {
                emailForm.querySelectorAll('input, button').forEach(el => el.disabled = true);
            }
        } else {
            if (guestBanner) guestBanner.classList.add('hidden');
            if (emailDisplay) {
                emailDisplay.textContent = data.email || 'None set';
                emailDisplay.style.color = data.email ? '#38bdf8' : '#94a3b8';
            }
            if (pwdForm) {
                pwdForm.querySelectorAll('input, button').forEach(el => el.disabled = false);
            }
            if (emailForm) {
                emailForm.querySelectorAll('input, button').forEach(el => el.disabled = false);
            }
        }
    } catch (e) {
        console.error('[AccountSettings] Error fetching account info:', e);
        if (emailDisplay) emailDisplay.textContent = 'Error loading email';
    }
}
window.loadAccountCredentialsInfo = loadAccountCredentialsInfo;

function setupAccountSettings() {
    const pwdForm = document.getElementById('form-change-password');
    const emailForm = document.getElementById('form-change-email');
    
    if (pwdForm) {
        pwdForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const currentPwd = document.getElementById('pwd-current')?.value.trim();
            const newPwd = document.getElementById('pwd-new')?.value.trim();
            const confirmPwd = document.getElementById('pwd-confirm')?.value.trim();
            const alertEl = document.getElementById('password-alert');
            const submitBtn = document.getElementById('btn-change-password');

            const showAlert = (msg, isError) => {
                if (!alertEl) return;
                alertEl.style.display = 'block';
                alertEl.style.background = isError ? 'rgba(239, 68, 68, 0.15)' : 'rgba(34, 197, 94, 0.15)';
                alertEl.style.border = isError ? '1px solid rgba(239, 68, 68, 0.4)' : '1px solid rgba(34, 197, 94, 0.4)';
                alertEl.style.color = isError ? '#fca5a5' : '#86efac';
                alertEl.textContent = msg;
            };

            if (!currentPwd) {
                showAlert('Please enter your current password.', true);
                return;
            }
            if (!newPwd) {
                showAlert('Please enter a new password.', true);
                return;
            }
            if (newPwd.length < 4) {
                showAlert('New password must be at least 4 characters long.', true);
                return;
            }
            if (newPwd !== confirmPwd) {
                showAlert('New password entries do not match. Please re-enter.', true);
                return;
            }

            if (submitBtn) {
                submitBtn.disabled = true;
                submitBtn.textContent = 'Updating Password...';
            }

            try {
                const resp = await fetch('/api/user/change-password', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        current_password: currentPwd,
                        new_password: newPwd,
                        confirm_password: confirmPwd
                    })
                });
                const data = await resp.json();
                if (data.success) {
                    showAlert('✓ ' + (data.message || 'Password successfully changed!'), false);
                    pwdForm.reset();
                } else {
                    showAlert('✗ ' + (data.error || 'Failed to change password.'), true);
                }
            } catch (err) {
                showAlert('✗ Connection error: ' + err.message, true);
            } finally {
                if (submitBtn) {
                    submitBtn.disabled = false;
                    submitBtn.textContent = 'Change Password';
                }
            }
        });
    }

    if (emailForm) {
        emailForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const newEmail = document.getElementById('email-new')?.value.trim();
            const emailDisplay = document.getElementById('email-current-display');
            const alertEl = document.getElementById('email-alert');
            const submitBtn = document.getElementById('btn-change-email');

            const showAlert = (msg, isError) => {
                if (!alertEl) return;
                alertEl.style.display = 'block';
                alertEl.style.background = isError ? 'rgba(239, 68, 68, 0.15)' : 'rgba(34, 197, 94, 0.15)';
                alertEl.style.border = isError ? '1px solid rgba(239, 68, 68, 0.4)' : '1px solid rgba(34, 197, 94, 0.4)';
                alertEl.style.color = isError ? '#fca5a5' : '#86efac';
                alertEl.textContent = msg;
            };

            if (!newEmail) {
                showAlert('Please enter a new email address.', true);
                return;
            }

            const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
            if (!emailRegex.test(newEmail)) {
                showAlert('Please enter a valid email address.', true);
                return;
            }

            if (submitBtn) {
                submitBtn.disabled = true;
                submitBtn.textContent = 'Updating Email...';
            }

            try {
                const resp = await fetch('/api/user/change-email', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ new_email: newEmail })
                });
                const data = await resp.json();
                if (data.success) {
                    showAlert('✓ ' + (data.message || 'Email successfully changed!'), false);
                    if (emailDisplay) {
                        emailDisplay.textContent = data.email || newEmail;
                        emailDisplay.style.color = '#38bdf8';
                    }
                    emailForm.reset();
                } else {
                    showAlert('✗ ' + (data.error || 'Failed to change email.'), true);
                }
            } catch (err) {
                showAlert('✗ Connection error: ' + err.message, true);
            } finally {
                if (submitBtn) {
                    submitBtn.disabled = false;
                    submitBtn.textContent = 'Change Email';
                }
            }
        });
    }
}

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', setupAccountSettings);
} else {
    setupAccountSettings();
}

// ==========================================
// NEW USERS TOOL
// ==========================================
// PLAYER ACTIVITY & STATS / NEW USERS TOOL
// ==========================================
function bindNewUsersWheelScroll(scrollArea) {
    if (!scrollArea || scrollArea._newUsersWheelBound) return;
    scrollArea._newUsersWheelBound = true;
    scrollArea.addEventListener('wheel', (e) => {
        if (scrollArea.scrollHeight > scrollArea.clientHeight && Math.abs(e.deltaY) >= Math.abs(e.deltaX)) {
            const prev = scrollArea.scrollTop;
            scrollArea.scrollTop += e.deltaY;
            if (scrollArea.scrollTop !== prev && e.cancelable) {
                e.preventDefault();
            }
        }
    }, { passive: false });
}

window.loadNewUsersTool = async function(forceRefresh = false) {
    const tableBody = document.getElementById('new-users-table-body');
    const weekCountEl = document.getElementById('new-users-week-count');
    const weekCountBadgeEl = document.getElementById('new-users-week-count-badge');
    const totalCountEl = document.getElementById('new-users-total-count');
    const regCountEl = document.getElementById('player-stats-reg-count');
    const onlineCountEl = document.getElementById('player-stats-online-count');
    const todayUsersEl = document.getElementById('player-stats-today-users');
    const todayGuestsEl = document.getElementById('player-stats-today-guests');

    if (!tableBody && !onlineCountEl && !regCountEl) return;

    try {
        if (typeof initCustomScrollbarForElement === 'function') {
            initCustomScrollbarForElement('new-users-table-scroll', 'new-users-scrollbar-track', 'new-users-scrollbar-thumb');
        }
        const response = await fetch('/api/tools/new-users');
        if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);
        const data = await response.json();

        const onlineCount = data.online_count || 0;
        const regCount = data.registered_users !== undefined ? data.registered_users : (data.total_users || 0);
        const usersToday = data.unique_users_today || 0;
        const guestsToday = data.unique_guests_today || 0;
        const weekCount = data.registrations_this_week || 0;

        if (onlineCountEl) onlineCountEl.textContent = onlineCount.toLocaleString();
        if (regCountEl) regCountEl.textContent = regCount.toLocaleString();
        if (totalCountEl) totalCountEl.textContent = regCount.toLocaleString();
        if (todayUsersEl) todayUsersEl.textContent = usersToday.toLocaleString();
        if (todayGuestsEl) todayGuestsEl.textContent = guestsToday.toLocaleString();
        if (weekCountEl) weekCountEl.textContent = weekCount.toLocaleString();
        if (weekCountBadgeEl) weekCountBadgeEl.textContent = weekCount.toLocaleString();

        if (tableBody) {
            if (data.users && data.users.length > 0) {
                tableBody.innerHTML = data.users.map(user => {
                    const formattedDate = user.created_at
                        ? (typeof window.formatAppDate === 'function' ? window.formatAppDate(user.created_at, true) : user.created_at)
                        : '-';
                    const flagHtml = window.getFlagHtml ? window.getFlagHtml(user.country_flag) : (user.country_flag || '');

                    return `
                        <tr class="finder-row" data-username="${user.username}" style="cursor: pointer; border-bottom: 1px solid rgba(var(--text-primary-rgb), 0.05); transition: background 0.2s;">
                            <td style="padding: 12px 16px; color: var(--accent-color); font-weight: 500; white-space: nowrap; word-break: normal;">
                                <div style="display: inline-flex; align-items: center; gap: 8px; white-space: nowrap;">
                                    ${flagHtml} <span style="white-space: nowrap; font-weight: 600; color: var(--text-primary);">${user.username}</span>
                                </div>
                            </td>
                            <td style="padding: 12px 16px; color: var(--muted-text); white-space: nowrap;">${formattedDate}</td>
                        </tr>
                    `;
                }).join('');

                // Click listener to open mini-profile
                tableBody.querySelectorAll('.finder-row').forEach(row => {
                    row.addEventListener('click', () => {
                        const username = row.dataset.username;
                        if (username && typeof window.showMiniProfile === 'function') {
                            window.showMiniProfile(username);
                        }
                    });
                    row.addEventListener('mouseenter', () => {
                        row.style.background = 'rgba(var(--text-primary-rgb), 0.05)';
                    });
                    row.addEventListener('mouseleave', () => {
                        row.style.background = 'transparent';
                    });
                });
            } else {
                tableBody.innerHTML = `
                    <tr>
                        <td colspan="2" style="padding: 20px; text-align: center; opacity: 0.6;">No registered users found.</td>
                    </tr>
                `;
            }
        }
    } catch (err) {
        console.error('[Player Stats / New Users] Failed to load data:', err);
        if (tableBody) {
            tableBody.innerHTML = `
                <tr>
                    <td colspan="2" style="padding: 20px; text-align: center; color: #f87171;">Failed to load player stats. Please try again.</td>
                </tr>
            `;
        }
    } finally {
        const scrollArea = document.getElementById('new-users-table-scroll');
        if (scrollArea) {
            bindNewUsersWheelScroll(scrollArea);
            if (typeof window.attachHorizontalScrollChainingPrevention === 'function') {
                window.attachHorizontalScrollChainingPrevention(scrollArea);
            }
            if (typeof scrollArea._updateCustomScrollbar === 'function') {
                scrollArea._updateCustomScrollbar();
            } else if (typeof initCustomScrollbarForElement === 'function') {
                initCustomScrollbarForElement('new-users-table-scroll', 'new-users-scrollbar-track', 'new-users-scrollbar-thumb');
            }
        }
    }
};

window.switchPlayerStatsSubtab = function(subtab) {
    const actBtn = document.getElementById('subtab-btn-activity');
    const newBtn = document.getElementById('subtab-btn-new-users');
    const actPane = document.getElementById('subtab-pane-activity');
    const newPane = document.getElementById('subtab-pane-new-users');

    if (subtab === 'activity') {
        if (actBtn) actBtn.classList.add('active');
        if (newBtn) newBtn.classList.remove('active');
        if (actPane) actPane.style.display = 'block';
        if (newPane) newPane.style.display = 'none';
    } else {
        if (newBtn) newBtn.classList.add('active');
        if (actBtn) actBtn.classList.remove('active');
        if (newPane) {
            newPane.style.display = 'flex';
        }
        if (actPane) actPane.style.display = 'none';

        const scrollArea = document.getElementById('new-users-table-scroll');
        if (scrollArea) {
            bindNewUsersWheelScroll(scrollArea);
            if (typeof window.attachHorizontalScrollChainingPrevention === 'function') {
                window.attachHorizontalScrollChainingPrevention(scrollArea);
            }
            if (typeof scrollArea._updateCustomScrollbar === 'function') {
                scrollArea._updateCustomScrollbar();
            } else if (typeof initCustomScrollbarForElement === 'function') {
                initCustomScrollbarForElement('new-users-table-scroll', 'new-users-scrollbar-track', 'new-users-scrollbar-thumb');
            }
        }
    }
};

window.loadPlayerStatsTool = window.loadNewUsersTool;

window.refreshCurrentToolDates = function() {
    try {
        const newUsersPane = document.getElementById('tool-new-users');
        if (newUsersPane && newUsersPane.classList.contains('active') && typeof window.loadNewUsersTool === 'function') {
            window.loadNewUsersTool(true);
        }
        const fcPane = document.getElementById('tool-find-count');
        const fcInput = document.getElementById('find-count-input');
        if (fcPane && fcPane.classList.contains('active') && fcInput && fcInput.value.trim() && typeof window.executeFindCountSearch === 'function') {
            window.executeFindCountSearch();
        }
        if (window._activeProfileUser && window._activeProfileUser.recent_rounds) {
            const listContainer = document.getElementById('profile-history-list');
            if (listContainer && typeof window.renderRoundItem === 'function') {
                listContainer.innerHTML = window._activeProfileUser.recent_rounds.map(r => window.renderRoundItem(r)).join('');
            }
        }
        if (typeof window.updateDisplayedProfileTimes === 'function') {
            window.updateDisplayedProfileTimes();
        }
    } catch (e) {
        console.error('[refreshCurrentToolDates] Error refreshing dates:', e);
    }
};

/* ==========================================================================
   REVERSE DICTIONARY TOOL (Key Word in Definition)
   ========================================================================== */

window.setupReverseDictionaryTool = function() {
    const input = document.getElementById('reverse-dict-input');
    const clearBtn = document.getElementById('reverse-dict-clear-btn');
    const modeSelect = document.getElementById('reverse-dict-mode');
    const dictSelect = document.getElementById('reverse-dict-dict');
    const lengthSelect = document.getElementById('reverse-dict-length');
    const searchBtn = document.getElementById('reverse-dict-search-btn');

    if (input) {
        input.addEventListener('input', () => {
            if (clearBtn) {
                clearBtn.style.display = input.value.trim().length > 0 ? 'flex' : 'none';
            }
        });

        input.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                window.performReverseDictSearch();
            }
        });
    }

    // Only load/update the list when the user presses the Search button (or Enter), not on dropdown changes.

    const scrollArea = document.getElementById('reverse-dict-table-scroll');
    if (scrollArea && !scrollArea._reverseDictScrollAttached) {
        scrollArea._reverseDictScrollAttached = true;
        scrollArea.addEventListener('scroll', () => {
            if (scrollArea.scrollTop + scrollArea.clientHeight >= scrollArea.scrollHeight - 400) {
                window.renderReverseDictNextChunk();
            }
        }, { passive: true });
    }

    if (typeof initCustomScrollbarForElement === 'function') {
        initCustomScrollbarForElement('reverse-dict-table-scroll', 'reverse-dict-scrollbar-track', 'reverse-dict-scrollbar-thumb');
    }
};

window.resetReverseDictLengthOptions = function() {
    const lengthSelect = document.getElementById('reverse-dict-length');
    if (!lengthSelect) return;
    let html = '<option value="all" selected>All Lengths</option>';
    for (let i = 2; i <= 28; i++) {
        html += `<option value="${i}">${i} Letters</option>`;
    }
    lengthSelect.innerHTML = html;
};

window.updateReverseDictLengthOptions = function(results, preservedVal, serverLengthCounts, totalCount) {
    const lengthSelect = document.getElementById('reverse-dict-length');
    if (!lengthSelect) return;

    let counts = {};
    let total = 0;

    if (serverLengthCounts && typeof serverLengthCounts === 'object') {
        counts = serverLengthCounts;
        total = totalCount || 0;
        if (total === 0) {
            for (const k in counts) total += counts[k];
        }
    } else {
        if (!Array.isArray(results) || results.length === 0) {
            window.resetReverseDictLengthOptions();
            lengthSelect.value = 'all';
            return;
        }
        for (let i = 0; i < results.length; i++) {
            const item = results[i];
            const len = item.len || (item.word ? item.word.length : 0);
            if (len > 0) {
                counts[len] = (counts[len] || 0) + 1;
                total++;
            }
        }
    }

    const sortedLengths = Object.keys(counts).map(n => parseInt(n, 10)).sort((a, b) => a - b);
    if (sortedLengths.length === 0) {
        window.resetReverseDictLengthOptions();
        lengthSelect.value = 'all';
        return;
    }

    let html = `<option value="all">All Lengths (${total.toLocaleString()})</option>`;
    for (let i = 0; i < sortedLengths.length; i++) {
        const len = sortedLengths[i];
        html += `<option value="${len}">${len} Letters (${counts[len].toLocaleString()})</option>`;
    }
    lengthSelect.innerHTML = html;

    if (preservedVal && (preservedVal === 'all' || counts[preservedVal])) {
        lengthSelect.value = String(preservedVal);
    } else {
        lengthSelect.value = 'all';
    }
};

window.filterReverseDictByLength = function(len, evt) {
    if (evt) {
        evt.stopPropagation();
        evt.preventDefault();
    }
    const lengthSelect = document.getElementById('reverse-dict-length');
    if (lengthSelect) {
        const targetStr = String(len);
        if (lengthSelect.value === targetStr) {
            lengthSelect.value = 'all';
        } else {
            lengthSelect.value = targetStr;
        }
        window.applyReverseDictLengthFilter();
    }
};

window.clearReverseDictInput = function() {
    const input = document.getElementById('reverse-dict-input');
    const clearBtn = document.getElementById('reverse-dict-clear-btn');
    const lengthSelect = document.getElementById('reverse-dict-length');
    const statusBar = document.getElementById('reverse-dict-count-text');
    const metaBadges = document.getElementById('reverse-dict-meta-badges');
    const table = document.getElementById('reverse-dict-table');
    const tbody = document.getElementById('reverse-dict-table-body');
    const placeholder = document.getElementById('reverse-dict-placeholder');
    const scrollArea = document.getElementById('reverse-dict-table-scroll');

    window._reverseDictAllResults = null;
    window._reverseDictFilteredList = [];
    window._reverseDictRenderedIndex = 0;
    window._reverseDictLastQuery = '';
    window._reverseDictLastMode = 'similar';
    window._reverseDictLastDict = 'all';
    window._reverseDictTotalCount = 0;
    window._reverseDictLengthCounts = null;
    window._reverseDictMatchedTerms = [];
    window._reverseDictHighlightRegex = null;

    if (input) {
        input.value = '';
        input.focus();
    }
    if (clearBtn) clearBtn.style.display = 'none';
    if (lengthSelect) {
        window.resetReverseDictLengthOptions();
        lengthSelect.value = 'all';
    }
    if (statusBar) statusBar.textContent = 'Enter a search term above and press Enter.';
    if (metaBadges) metaBadges.innerHTML = '';
    if (tbody) tbody.innerHTML = '';
    if (table) table.style.display = 'none';
    if (placeholder) {
        placeholder.style.display = 'flex';
        placeholder.innerHTML = `
            <div style="font-size: 2.2rem; margin-bottom: 8px;">📖</div>
            <div style="font-size: 1.05rem; font-weight: 700; margin-bottom: 4px; color: var(--text-primary);">Find Words by Meaning</div>
            <div style="font-size: 0.85rem; max-width: 480px; margin: 0 auto; line-height: 1.45; color: var(--muted-text);">
                Search definitions by entering any keyword, inflection, or concept. Choose <strong>Exact</strong> to match the word and its grammatical variations, or <strong>Similar to</strong> to uncover synonyms and related concepts.
            </div>
        `;
    }
    if (scrollArea && typeof scrollArea._updateCustomScrollbar === 'function') {
        scrollArea.scrollTop = 0;
        scrollArea._updateCustomScrollbar();
    }
};

window.buildReverseDictHighlightRegex = function(query, matchedTerms) {
    const termSet = new Set();
    if (Array.isArray(matchedTerms)) {
        matchedTerms.forEach(t => {
            if (t && typeof t === 'string' && t.trim().length >= 2) {
                termSet.add(t.trim().toLowerCase());
            }
        });
    }
    if (query) {
        const qWords = query.toLowerCase().match(/[a-z0-9]+/g) || [];
        qWords.forEach(w => {
            if (w.length >= 2) {
                termSet.add(w);
                termSet.add(w + 's');
                termSet.add(w + 'es');
                if (w.endsWith('s')) termSet.add(w.slice(0, -1));
                if (w.endsWith('es')) termSet.add(w.slice(0, -2));
            }
        });
    }

    if (termSet.size === 0) return null;

    // Sort terms descending by length so longer phrases match before substrings
    const sortedTerms = Array.from(termSet).sort((a, b) => b.length - a.length);
    const regexPattern = sortedTerms.map(t => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|');
    if (!regexPattern) return null;

    try {
        return new RegExp(`(\\b(?:${regexPattern})\\b)`, 'gi');
    } catch (e) {
        return null;
    }
};

window.highlightKeywordsInDefinition = function(defn, query, mode, matchedTerms, precompiledRegex) {
    if (!defn) return '';

    // Escape HTML first
    let escaped = defn
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');

    const regex = precompiledRegex !== undefined ? precompiledRegex : window.buildReverseDictHighlightRegex(query, matchedTerms);
    if (!regex) return escaped;

    try {
        regex.lastIndex = 0;
        return escaped.replace(regex, '<mark class="reverse-dict-highlight">$1</mark>');
    } catch (e) {
        return escaped;
    }
};

window._reverseDictChunkSize = 80;
window._reverseDictRenderedIndex = 0;
window._reverseDictFilteredList = [];

window.renderReverseDictNextChunk = function() {
    const tbody = document.getElementById('reverse-dict-table-body');
    const scrollArea = document.getElementById('reverse-dict-table-scroll');
    const list = window._reverseDictFilteredList;
    if (!tbody || !Array.isArray(list) || window._reverseDictRenderedIndex >= list.length) {
        return;
    }

    const start = window._reverseDictRenderedIndex;
    const chunkSize = window._reverseDictChunkSize || 80;
    const end = Math.min(start + chunkSize, list.length);
    window._reverseDictRenderedIndex = end;

    const query = window._reverseDictLastQuery || '';
    const mode = window._reverseDictLastMode || 'similar';
    const matchedTerms = window._reverseDictMatchedTerms || [];
    const highlightRegex = window._reverseDictHighlightRegex || window.buildReverseDictHighlightRegex(query, matchedTerms);

    let rowsHtml = '';
    for (let i = start; i < end; i++) {
        const item = list[i];
        const word = item.word || '';
        const safeJsWord = escapeHtml(word).replace(/'/g, "\\'");
        const escapedWord = escapeHtml(word);
        const wordLen = item.len || word.length;
        const highlightedDefn = window.highlightKeywordsInDefinition(item.definition || '', query, mode, matchedTerms, highlightRegex);

        const lists = item.lists || [];
        let badgesHtml = '<div class="reverse-dict-badges-wrapper">';
        ['NWL', 'CSW', 'AW'].forEach(dictName => {
            if (lists.includes(dictName)) {
                badgesHtml += `<span class="work-on-badge work-on-badge-${dictName.toLowerCase()}">${dictName}</span>`;
            }
        });
        badgesHtml += '</div>';

        rowsHtml += `
            <tr class="reverse-dict-row" data-word="${escapedWord}">
                <td class="col-num">${i + 1}</td>
                <td class="col-word">
                    <span class="reverse-dict-word-text" onclick="window.showWordDefinitionPopup('${safeJsWord}', event)" title="Click to view definition for ${escapedWord}">${escapedWord}</span>
                    <span class="reverse-dict-length-badge" onclick="window.filterReverseDictByLength(${wordLen}, event)" title="Filter by ${wordLen} letters">${wordLen}</span>
                </td>
                <td class="col-definition">${highlightedDefn}</td>
                <td class="col-dicts">${badgesHtml}</td>
            </tr>
        `;
    }

    if (start === 0) {
        tbody.innerHTML = rowsHtml;
    } else {
        tbody.insertAdjacentHTML('beforeend', rowsHtml);
    }

    if (scrollArea && typeof scrollArea._updateCustomScrollbar === 'function') {
        scrollArea._updateCustomScrollbar();
    }
};

window.applyReverseDictLengthFilter = function() {
    const lengthSelect = document.getElementById('reverse-dict-length');
    const countText = document.getElementById('reverse-dict-count-text');
    const table = document.getElementById('reverse-dict-table');
    const tbody = document.getElementById('reverse-dict-table-body');
    const placeholder = document.getElementById('reverse-dict-placeholder');
    const scrollArea = document.getElementById('reverse-dict-table-scroll');

    const allResults = window._reverseDictAllResults;
    const query = window._reverseDictLastQuery || '';
    const totalCount = window._reverseDictTotalCount || (allResults ? allResults.length : 0);
    const lengthCounts = window._reverseDictLengthCounts || {};

    if (!Array.isArray(allResults) || allResults.length === 0) {
        return;
    }

    const selectedLength = lengthSelect ? lengthSelect.value : 'all';

    if (selectedLength !== 'all') {
        const targetLen = parseInt(selectedLength, 10);
        window._reverseDictFilteredList = allResults.filter(item => (item.len || (item.word ? item.word.length : 0)) === targetLen)
            .sort((a, b) => String(a.word || '').localeCompare(String(b.word || '')));
    } else {
        window._reverseDictFilteredList = allResults.slice().sort((a, b) => {
            const lenA = a.len || (a.word ? a.word.length : 0);
            const lenB = b.len || (b.word ? b.word.length : 0);
            if (lenA !== lenB) return lenA - lenB;
            return String(a.word || '').localeCompare(String(b.word || ''));
        });
    }

    const filtered = window._reverseDictFilteredList;

    if (filtered.length === 0) {
        if (countText) {
            countText.innerHTML = `No words of length <strong style="color: #38bdf8;">${selectedLength}</strong> found for <strong style="color: var(--text-primary);">&ldquo;${escapeHtml(query)}&rdquo;</strong> <span style="color: var(--muted-text); font-size: 0.85em;">(${totalCount.toLocaleString()} total)</span>`;
        }
        if (table) table.style.display = 'none';
        if (tbody) tbody.innerHTML = '';
        if (placeholder) {
            placeholder.style.display = 'flex';
            placeholder.innerHTML = `
                <div style="font-size: 2rem; margin-bottom: 8px;">🔍</div>
                <div style="font-size: 1rem; font-weight: 700; color: var(--text-primary); margin-bottom: 4px;">No Words with ${selectedLength} Letters</div>
                <div style="font-size: 0.85rem; color: var(--muted-text); max-width: 440px; line-height: 1.45;">
                    None of the ${totalCount.toLocaleString()} matching words have exactly ${selectedLength} letters. Select another length or choose <strong>All Lengths</strong>.
                </div>
            `;
        }
        if (scrollArea && typeof scrollArea._updateCustomScrollbar === 'function') {
            scrollArea.scrollTop = 0;
            scrollArea._updateCustomScrollbar();
        }
        return;
    }

    // Update status counter
    if (countText) {
        if (selectedLength === 'all') {
            countText.innerHTML = `Found <strong style="color: #38bdf8;">${totalCount.toLocaleString()}</strong> word${totalCount === 1 ? '' : 's'} for <strong style="color: var(--text-primary);">&ldquo;${escapeHtml(query)}&rdquo;</strong>`;
        } else {
            countText.innerHTML = `Found <strong style="color: #38bdf8;">${filtered.length.toLocaleString()}</strong> word${filtered.length === 1 ? '' : 's'} (${selectedLength} letters) for <strong style="color: var(--text-primary);">&ldquo;${escapeHtml(query)}&rdquo;</strong> <span style="color: var(--muted-text); font-size: 0.85em;">(${totalCount.toLocaleString()} total)</span>`;
        }
    }

    if (placeholder) placeholder.style.display = 'none';
    if (table) table.style.display = 'table';

    window._reverseDictRenderedIndex = 0;
    window.renderReverseDictNextChunk();

    if (scrollArea) {
        scrollArea.scrollTop = 0;
        if (typeof scrollArea._updateCustomScrollbar === 'function') {
            scrollArea._updateCustomScrollbar();
        }
    }
};

window.performReverseDictSearch = async function() {
    const input = document.getElementById('reverse-dict-input');
    const searchBtn = document.getElementById('reverse-dict-search-btn');
    const modeSelect = document.getElementById('reverse-dict-mode');
    const dictSelect = document.getElementById('reverse-dict-dict');
    const lengthSelect = document.getElementById('reverse-dict-length');
    const countText = document.getElementById('reverse-dict-count-text');
    const metaBadges = document.getElementById('reverse-dict-meta-badges');
    const table = document.getElementById('reverse-dict-table');
    const tbody = document.getElementById('reverse-dict-table-body');
    const placeholder = document.getElementById('reverse-dict-placeholder');
    const scrollArea = document.getElementById('reverse-dict-table-scroll');

    const query = input ? input.value.trim() : '';
    if (!query) {
        if (input) input.focus();
        return;
    }

    const mode = modeSelect ? modeSelect.value : 'similar';
    const dictFilter = dictSelect ? dictSelect.value : 'all';
    const preservedLength = lengthSelect ? lengthSelect.value : 'all';

    // Show searching state
    if (searchBtn) searchBtn.disabled = true;
    if (countText) {
        countText.innerHTML = `<span class="reverse-dict-searching-spinner" style="display:inline-block; vertical-align:middle; margin-right:6px;"></span> Searching definitions for <strong style="color: var(--text-primary);">&ldquo;${escapeHtml(query)}&rdquo;</strong>...`;
    }
    if (metaBadges) metaBadges.innerHTML = '';
    if (placeholder) {
        placeholder.style.display = 'flex';
        placeholder.innerHTML = `
            <div class="reverse-dict-spinner" style="margin-bottom: 12px;"></div>
            <div style="font-size: 1rem; font-weight: 600; color: var(--text-primary);">Searching 827,000+ definitions...</div>
            <div style="font-size: 0.85rem; color: var(--muted-text); margin-top: 4px;">Analyzing keywords, grammatical inflections, and semantic concepts</div>
        `;
    }
    if (table) table.style.display = 'none';

    try {
        const url = `/api/tools/reverse-dictionary?query=${encodeURIComponent(query)}&mode=${encodeURIComponent(mode)}&dict=${encodeURIComponent(dictFilter)}`;
        const res = await fetch(url);
        const data = await res.json();

        if (!res.ok || data.error) {
            throw new Error(data.error || 'Server error searching definitions');
        }

        const count = data.count || 0;
        const results = data.results || [];
        const matchedTerms = data.matched_terms || [];
        const lengthCounts = data.length_counts || {};

        window._reverseDictAllResults = results;
        window._reverseDictLastQuery = query;
        window._reverseDictLastMode = mode;
        window._reverseDictLastDict = dictFilter;
        window._reverseDictTotalCount = count;
        window._reverseDictLengthCounts = lengthCounts;
        window._reverseDictMatchedTerms = matchedTerms;
        window._reverseDictHighlightRegex = window.buildReverseDictHighlightRegex(query, matchedTerms);

        if (metaBadges) metaBadges.innerHTML = '';

        if (count === 0 || results.length === 0) {
            if (lengthSelect) {
                window.resetReverseDictLengthOptions();
                lengthSelect.value = 'all';
            }
            if (countText) {
                countText.innerHTML = `No definitions found matching <strong style="color: var(--text-primary);">&ldquo;${escapeHtml(query)}&rdquo;</strong>.`;
            }
            if (table) table.style.display = 'none';
            if (tbody) tbody.innerHTML = '';
            if (placeholder) {
                placeholder.style.display = 'flex';
                placeholder.innerHTML = `
                    <div style="font-size: 2rem; margin-bottom: 8px;">🔍</div>
                    <div style="font-size: 1rem; font-weight: 700; color: var(--text-primary); margin-bottom: 4px;">No Matching Definitions</div>
                    <div style="font-size: 0.85rem; color: var(--muted-text); max-width: 440px; line-height: 1.45;">
                        No words matched <em>"${escapeHtml(query)}"</em> in this dictionary mode. Try switching to <strong>Similar to</strong> or searching for a root concept or synonym.
                    </div>
                `;
            }
            if (scrollArea && typeof scrollArea._updateCustomScrollbar === 'function') {
                scrollArea.scrollTop = 0;
                scrollArea._updateCustomScrollbar();
            }
            return;
        }

        // Dynamically update length selector options with counts for each letter length
        window.updateReverseDictLengthOptions(results, preservedLength, lengthCounts, count);

        // Apply length filtering and render table
        window.applyReverseDictLengthFilter();
    } catch (err) {
        console.error('[ReverseDictionary] Search error:', err);
        if (countText) countText.textContent = 'Error executing search. Please try again.';
        if (table) table.style.display = 'none';
        if (placeholder) {
            placeholder.style.display = 'flex';
            placeholder.innerHTML = `
                <div style="font-size: 2rem; color: #ef4444; margin-bottom: 8px;">⚠️</div>
                <div style="font-size: 1rem; font-weight: 700; color: #ef4444; margin-bottom: 4px;">Search Failed</div>
                <div style="font-size: 0.85rem; color: var(--muted-text); max-width: 400px;">
                    ${escapeHtml(err.message || 'Unable to connect to dictionary server.')}
                </div>
            `;
        }
    } finally {
        if (searchBtn) searchBtn.disabled = false;
        if (typeof window.updateWordChartScrollbars === 'function') {
            setTimeout(window.updateWordChartScrollbars, 50);
        }
    }
};

/* ==========================================================================
   WORD CHART TOOL (Points, Divisions & Dictionary Word Counts)
   ========================================================================== */

window._wordChartData = null;
window._wordChartLoading = false;
window._wordChartCacheByDict = window._wordChartCacheByDict || {};
window._wordChartPrefetchPromise = null;

window.prefetchWordChart = function() {
    if (window._wordChartCacheByDict['ALL'] || window._wordChartPrefetchPromise) return;
    window._wordChartPrefetchPromise = fetch('/api/tools/word-chart?dict=ALL')
        .then(res => res.ok ? res.json() : null)
        .then(data => {
            if (data) {
                window._wordChartCacheByDict['ALL'] = data;
                window._wordChartData = data;
            }
            return data;
        })
        .catch(() => null)
        .finally(() => {
            window._wordChartPrefetchPromise = null;
        });
};

window.switchWordChartSubtab = function(tabKey) {
    const btnPoints = document.getElementById('subtab-btn-wc-points');
    const btnDicts = document.getElementById('subtab-btn-wc-dicts');
    const btnLookup = document.getElementById('subtab-btn-wc-lookup');

    const panePoints = document.getElementById('subtab-pane-wc-points');
    const paneDicts = document.getElementById('subtab-pane-wc-dicts');
    const paneLookup = document.getElementById('subtab-pane-wc-lookup');

    if (btnPoints) btnPoints.classList.toggle('active', tabKey === 'points');
    if (btnDicts) btnDicts.classList.toggle('active', tabKey === 'dicts');
    if (btnLookup) btnLookup.classList.toggle('active', tabKey === 'lookup');

    const isDesktop = window.innerWidth > 900;
    const showDisplay = isDesktop ? 'flex' : 'block';

    if (panePoints) {
        panePoints.style.display = tabKey === 'points' ? showDisplay : 'none';
        panePoints.classList.toggle('active', tabKey === 'points');
    }
    if (paneDicts) {
        paneDicts.style.display = tabKey === 'dicts' ? showDisplay : 'none';
        paneDicts.classList.toggle('active', tabKey === 'dicts');
    }
    if (paneLookup) {
        paneLookup.style.display = tabKey === 'lookup' ? showDisplay : 'none';
        paneLookup.classList.toggle('active', tabKey === 'lookup');
    }

    if (typeof window.updateWordChartScrollbars === 'function') {
        setTimeout(window.updateWordChartScrollbars, 40);
        setTimeout(window.updateWordChartScrollbars, 150);
    }

    if (tabKey === 'lookup') {
        const inp = document.getElementById('wc-word-input');
        if (inp) setTimeout(() => inp.focus(), 60);
    }
};

window.updateWordChartScrollbars = function() {
    if (typeof initCustomScrollbarForElement !== 'function') return;
    initCustomScrollbarForElement('wc-points-table-scroll', 'wc-points-scrollbar-track', 'wc-points-scrollbar-thumb');
    initCustomScrollbarForElement('wc-dicts-table-scroll', 'wc-dicts-scrollbar-track', 'wc-dicts-scrollbar-thumb');

    const s1 = document.getElementById('wc-points-table-scroll');
    if (s1 && typeof s1._updateCustomScrollbar === 'function') s1._updateCustomScrollbar();

    const s2 = document.getElementById('wc-dicts-table-scroll');
    if (s2 && typeof s2._updateCustomScrollbar === 'function') s2._updateCustomScrollbar();
};

window.loadWordChartTool = async function(forceRefresh = false) {
    const dictSelect = document.getElementById('wc-examples-dict');
    const dictVal = dictSelect ? dictSelect.value : 'ALL';
    if (!forceRefresh && window._wordChartCacheByDict[dictVal]) {
        window._wordChartData = window._wordChartCacheByDict[dictVal];
        window.renderWordChartUI(window._wordChartData);
        return;
    }
    if (window._wordChartLoading) return;
    window._wordChartLoading = true;

    const refreshBtn = document.getElementById('wc-refresh-tally-btn');
    if (refreshBtn && forceRefresh) {
        refreshBtn.disabled = true;
        refreshBtn.innerHTML = '⏳ Repopulating Examples...';
    }

    try {
        let data = null;
        if (!forceRefresh && dictVal === 'ALL' && window._wordChartPrefetchPromise) {
            data = await window._wordChartPrefetchPromise;
        }
        if (!data) {
            const res = await fetch(`/api/tools/word-chart?dict=${encodeURIComponent(dictVal)}`);
            if (res.ok) data = await res.json();
        }
        if (data) {
            window._wordChartCacheByDict[dictVal] = data;
            window._wordChartData = data;
            window.renderWordChartUI(data);
        }
    } catch (e) {
        console.error('[WordChart] Error loading data:', e);
    } finally {
        window._wordChartLoading = false;
window._wordChartCacheByDict = window._wordChartCacheByDict || {};
window._wordChartPrefetchPromise = null;

window.prefetchWordChart = function() {
    if (window._wordChartCacheByDict['ALL'] || window._wordChartPrefetchPromise) return;
    window._wordChartPrefetchPromise = fetch('/api/tools/word-chart?dict=ALL')
        .then(res => res.ok ? res.json() : null)
        .then(data => {
            if (data) {
                window._wordChartCacheByDict['ALL'] = data;
                window._wordChartData = data;
            }
            return data;
        })
        .catch(() => null)
        .finally(() => {
            window._wordChartPrefetchPromise = null;
        });
};
        if (refreshBtn) {
            refreshBtn.disabled = false;
            refreshBtn.innerHTML = '🔄 Repopulate Examples';
        }
    }
};

window.renderWordChartUI = function(data) {
    if (!data) return;
    if (data.points_and_divisions) {
        window.renderWordChartPoints(data.points_and_divisions);
    }
    if (data.dict_totals && data.dict_distributions) {
        window.renderWordChartDicts(data.dict_totals, data.dict_distributions);
    }
    if (data.examples) {
        window.renderWordChartExamples(data.examples);
    }
};

window.renderWordChartPoints = function(pointsList) {
    const tbody = document.getElementById('wc-points-tbody');
    if (!tbody || !Array.isArray(pointsList)) return;

    const filteredList = pointsList.filter(item => !(String(item.length) === '2' || item.length === 2));
    let html = '';
    filteredList.forEach((item, idx) => {
        const isLast = (idx === filteredList.length - 1);
        const baseScoreStr = typeof item.base_score === 'number' ? `${item.base_score} pt${item.base_score !== 1 ? 's' : ''}` : item.base_score;
        const numDivsStr = item.num_divisions === 1 ? '1 Division' : `${item.num_divisions} Divisions`;

        let hardBadgeStyle = 'color: #94a3b8; font-weight: 500;';
        if (item.hard_threshold.includes('All Words')) {
            hardBadgeStyle = 'color: #f43f5e; font-weight: 700;';
        } else if (item.hard_threshold.includes('Divisions') || item.hard_threshold.includes('Division 2')) {
            hardBadgeStyle = 'color: #fb923c; font-weight: 600;';
        }

        const borderStyle = isLast ? 'border-bottom: none;' : 'border-bottom: 1px solid rgba(var(--text-primary-rgb), 0.06);';
        const firstTdRadius = isLast ? 'border-bottom-left-radius: 7px;' : '';
        const lastTdRadius = isLast ? 'border-bottom-right-radius: 7px;' : '';

        html += `
            <tr style="${borderStyle}">
                <td style="padding: 9px 12px; text-align: left; font-weight: 700; color: var(--text-primary); ${firstTdRadius}">
                    ${item.length_label}
                </td>
                <td style="padding: 9px 12px; font-weight: 600;">
                    ${baseScoreStr}
                </td>
                <td style="padding: 9px 12px; color: #38bdf8; font-weight: 600;">
                    ${numDivsStr}
                </td>
                <td style="padding: 9px 12px; color: #a78bfa; font-weight: 700;">
                    ${item.division_points_range}
                </td>
                <td style="padding: 9px 12px; ${hardBadgeStyle}">
                    ${item.hard_threshold}
                </td>
                <td style="padding: 9px 12px; color: #10b981; font-weight: 600;">
                    ${item.bonus_premium}
                </td>
                <td style="padding: 9px 12px; color: #34d399; font-weight: 700; ${lastTdRadius}">
                    ${item.total_bonus_score}
                </td>
            </tr>
        `;
    });

    tbody.innerHTML = html;
    if (typeof window.updateWordChartScrollbars === 'function') {
        window.updateWordChartScrollbars();
    }
};

window.renderWordChartDicts = function(totals, dists) {
    const nwlTotalEl = document.getElementById('wc-nwl-total');
    const cswTotalEl = document.getElementById('wc-csw-total');
    const awTotalEl = document.getElementById('wc-aw-total');
    const longTotalEl = document.getElementById('wc-long-total');
    const allTotalEl = document.getElementById('wc-all-total');

    if (nwlTotalEl) nwlTotalEl.textContent = (totals.nwl || 0).toLocaleString();
    if (cswTotalEl) cswTotalEl.textContent = (totals.csw || 0).toLocaleString();
    if (awTotalEl) awTotalEl.textContent = (totals.aw || 0).toLocaleString();
    if (longTotalEl) longTotalEl.textContent = (totals.long || 0).toLocaleString();
    if (allTotalEl) allTotalEl.textContent = (totals.all || 0).toLocaleString();

    const tbody = document.getElementById('wc-dicts-tbody');
    if (!tbody || !dists) return;

    const lengths = [];
    for (let i = 3; i <= 15; i++) {
        lengths.push(String(i));
    }
    lengths.push('16+');

    let html = '';
    lengths.forEach(lenKey => {
        const nwlCnt = (dists.nwl && dists.nwl[lenKey]) || 0;
        const cswCnt = (dists.csw && dists.csw[lenKey]) || 0;
        const awCnt = (dists.aw && dists.aw[lenKey]) || 0;
        const longCnt = (dists.long && dists.long[lenKey]) || 0;
        const allCnt = (dists.all && dists.all[lenKey]) || 0;

        const lenLabel = lenKey === '16+' ? '16+ Letters' : `${lenKey} Letters`;

        html += `
            <tr style="border-bottom: 1px solid rgba(var(--text-primary-rgb), 0.06);">
                <td style="padding: 8px 12px; text-align: left; font-weight: 600; opacity: 0.85;">${lenLabel}</td>
                <td style="padding: 8px 12px; font-weight: ${nwlCnt > 0 ? '700' : 'normal'}; color: ${nwlCnt > 0 ? '#60a5fa' : 'inherit'};">${nwlCnt.toLocaleString()}</td>
                <td style="padding: 8px 12px; font-weight: ${cswCnt > 0 ? '700' : 'normal'}; color: ${cswCnt > 0 ? '#fbbf24' : 'inherit'};">${cswCnt.toLocaleString()}</td>
                <td style="padding: 8px 12px; font-weight: ${awCnt > 0 ? '700' : 'normal'}; color: ${awCnt > 0 ? '#c084fc' : 'inherit'};">${awCnt.toLocaleString()}</td>
                <td style="padding: 8px 12px; font-weight: ${longCnt > 0 ? '700' : 'normal'}; color: ${longCnt > 0 ? '#f87171' : 'inherit'};">${longCnt.toLocaleString()}</td>
                <td style="padding: 8px 12px; font-weight: 700; color: #34d399;">${allCnt.toLocaleString()}</td>
            </tr>
        `;
    });

    // Grand total row
    html += `
        <tr style="background: rgba(var(--text-primary-rgb), 0.06); font-weight: 800; border-top: 2px solid rgba(var(--text-primary-rgb), 0.18);">
            <td style="padding: 10px 12px; text-align: left; color: var(--text-primary); border-bottom-left-radius: 7px;">Total</td>
            <td style="padding: 10px 12px; color: #60a5fa;">${(totals.nwl || 0).toLocaleString()}</td>
            <td style="padding: 10px 12px; color: #fbbf24;">${(totals.csw || 0).toLocaleString()}</td>
            <td style="padding: 10px 12px; color: #c084fc;">${(totals.aw || 0).toLocaleString()}</td>
            <td style="padding: 10px 12px; color: #f87171;">${(totals.long || 0).toLocaleString()}</td>
            <td style="padding: 10px 12px; color: #34d399; font-size: 0.95rem; border-bottom-right-radius: 7px;">${(totals.all || 0).toLocaleString()}</td>
        </tr>
    `;

    tbody.innerHTML = html;
    if (typeof window.updateWordChartScrollbars === 'function') {
        window.updateWordChartScrollbars();
    }
};

window.renderWordChartExamples = function(examples) {
    const container = document.getElementById('wc-examples-container');
    if (!container || !examples) return;

    let html = '';
    const lengths = [5, 6, 7, 8, 9];
    lengths.forEach(len => {
        const item = examples[String(len)];
        if (!item) return;

        let divsHtml = '';
        const divs = item.divisions || {};
        for (let d = 1; d <= item.max_divisions; d++) {
            const divData = divs[String(d)];
            if (!divData) continue;

            const isHard = d >= item.threshold;
            const wordsList = (divData.words || []).map(w => {
                const safeW = escapeHtml(w.word || '');
                return `<span class="wc-word-pill" onclick="window.showWordDefinitionPopup('${safeW}', event)" title="Found ${w.count} times in tally" style="display: inline-block; cursor: pointer; padding: 2px 7px; border-radius: 4px; background: rgba(var(--text-primary-rgb), 0.06); font-size: 0.75rem; font-weight: 600; margin: 2px;">${safeW} <span style="opacity: 0.6; font-size: 0.7em;">(${w.count})</span></span>`;
            }).join(' ');

            const wcNum = (typeof divData.word_count === 'number') ? divData.word_count : null;
            const wcLabel = wcNum !== null ? `${wcNum.toLocaleString()} word${wcNum === 1 ? '' : 's'}` : '';

            divsHtml += `
                <div class="wc-division-row" style="background: rgba(var(--text-primary-rgb), 0.02); border: 1px solid rgba(var(--text-primary-rgb), 0.08); border-radius: 6px; padding: 8px 10px; margin-bottom: 6px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; flex-wrap: wrap; gap: 4px;">
                        <span style="font-weight: 700; font-size: 0.8rem; color: ${isHard ? '#fb923c' : '#38bdf8'};">
                            Division ${d} of ${item.max_divisions} (${divData.points} pts)${wcLabel ? ` <span style="opacity: 0.85; font-weight: 600;">— ${wcLabel}</span>` : ''}
                        </span>
                        <span style="font-size: 0.72rem; color: var(--muted-text);">
                            ${escapeHtml(divData.range_str || '')}
                        </span>
                    </div>
                    <div style="line-height: 1.4;">
                        ${wordsList || '<span style="opacity: 0.5; font-size: 0.75rem;">None recorded yet</span>'}
                    </div>
                </div>
            `;
        }

        html += `
            <div class="wc-example-card" style="background: rgba(var(--text-primary-rgb), 0.03); border: 1px solid rgba(var(--text-primary-rgb), 0.12); border-radius: 8px; padding: 12px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <strong style="font-size: 0.9rem; color: var(--text-primary);">${len} Letters</strong>
                    <span style="font-size: 0.75rem; color: #a78bfa; font-weight: 600;">Max Finds: ${item.max_count || 0}</span>
                </div>
                ${divsHtml}
            </div>
        `;
    });

    container.innerHTML = html;
    if (typeof window.updateWordChartScrollbars === 'function') {
        window.updateWordChartScrollbars();
    }
};

window.lookupWordChartWord = async function() {
    const input = document.getElementById('wc-word-input');
    const card = document.getElementById('wc-word-result-card');
    const searchBtn = document.getElementById('wc-word-search-btn');

    const word = input ? input.value.trim().toUpperCase() : '';
    if (!word) {
        if (input) input.focus();
        return;
    }

    if (searchBtn) searchBtn.disabled = true;
    if (card) {
        card.style.display = 'block';
        card.innerHTML = `<div style="text-align: center; padding: 15px; color: var(--muted-text);"><span class="reverse-dict-searching-spinner" style="display:inline-block; vertical-align:middle; margin-right:6px;"></span> Checking division & points for <strong>${escapeHtml(word)}</strong>...</div>`;
    }

    try {
        const res = await fetch(`/api/tools/word-chart/lookup?word=${encodeURIComponent(word)}`);
        const data = await res.json();

        if (!res.ok || data.error) {
            throw new Error(data.error || 'Word lookup failed');
        }

        const safeWord = escapeHtml(data.word || word);
        const safeJsWord = safeWord.replace(/'/g, "\\'");
        const isHard = Boolean(data.is_hard);
        const hardBadge = isHard 
            ? '<span style="background: rgba(244, 63, 94, 0.15); color: #f43f5e; border: 1px solid rgba(244, 63, 94, 0.3); border-radius: 12px; padding: 3px 8px; font-size: 0.75rem; font-weight: 700;">Hard Word</span>'
            : '<span style="background: rgba(74, 222, 128, 0.15); color: #4ade80; border: 1px solid rgba(74, 222, 128, 0.3); border-radius: 12px; padding: 3px 8px; font-size: 0.75rem; font-weight: 600;">Standard</span>';

        const lists = data.lists || [];
        const wordLen = data.length || (data.word || word).length;
        let badgesHtml = '<div style="display: inline-flex; gap: 4px; align-items: center; vertical-align: middle;">';
        badgesHtml += `<span class="tool-def-len-badge">${wordLen}L</span>`;
        badgesHtml += '<span class="tool-def-lists-container" style="display: inline-flex; gap: 4px; align-items: center; vertical-align: middle;">';
        ['NWL', 'CSW', 'AW'].forEach(dictName => {
            if (lists.includes(dictName)) {
                badgesHtml += `<span class="work-on-badge work-on-badge-${dictName.toLowerCase()}">${dictName}</span>`;
            }
        });
        if (data && (data.is_new || lists.includes('all_new') || lists.includes('new_nwl') || lists.includes('new_csw') || lists.includes('new_added'))) {
            badgesHtml += '<span class="work-on-new-label" title="Recently added to word list">NEW</span>';
        }
        badgesHtml += '</span></div>';

        card.innerHTML = `
            <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 10px; margin-bottom: 12px;">
                <div>
                    <span class="reverse-dict-word-text" onclick="window.showWordDefinitionPopup('${safeJsWord}', event)" title="Click to view definition" style="font-size: 1.3rem; font-weight: 800; cursor: pointer; color: var(--accent-color, #38bdf8); text-decoration: underline; text-underline-offset: 3px;">
                        ${safeWord}
                    </span>
                    <div style="margin-top: 4px;">${badgesHtml}</div>
                </div>
                <div style="display: flex; gap: 6px; align-items: center;">
                    ${hardBadge}
                </div>
            </div>

            <!-- Metric Cards Grid -->
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 10px;">
                <div class="wc-metric-card" style="background: rgba(var(--text-primary-rgb), 0.04); border-radius: 8px; padding: 10px; text-align: center;">
                    <div style="font-size: 1.15rem; font-weight: 800; color: #38bdf8; white-space: nowrap;">${data.points} pt${data.points !== 1 ? 's' : ''} of ${(data.max_points !== undefined && data.max_points !== null ? data.max_points : data.points)} pt${(data.max_points !== undefined && data.max_points !== null ? data.max_points : data.points) !== 1 ? 's' : ''}</div>
                    <div style="font-size: 0.7rem; color: var(--muted-text); text-transform: uppercase; font-weight: 600; margin-top: 2px;">Dynamic Value</div>
                </div>
                <div class="wc-metric-card" style="background: rgba(var(--text-primary-rgb), 0.04); border-radius: 8px; padding: 10px; text-align: center;">
                    <div style="font-size: 1.15rem; font-weight: 800; color: #a78bfa; white-space: nowrap;">Div ${data.division} of ${data.max_divisions}</div>
                    <div style="font-size: 0.7rem; color: var(--muted-text); text-transform: uppercase; font-weight: 600; margin-top: 2px;">Division Status</div>
                </div>
                <div class="wc-metric-card" style="background: rgba(var(--text-primary-rgb), 0.04); border-radius: 8px; padding: 10px; text-align: center;">
                    <div style="font-size: 1.15rem; font-weight: 800; color: #fbbf24; white-space: nowrap;">${data.find_count} finds</div>
                    <div style="font-size: 0.7rem; color: var(--muted-text); text-transform: uppercase; font-weight: 600; margin-top: 2px;">Tally History</div>
                </div>
                <div class="wc-metric-card" style="background: rgba(var(--text-primary-rgb), 0.04); border-radius: 8px; padding: 10px; text-align: center;">
                    <div style="font-size: 1.15rem; font-weight: 800; color: #34d399; white-space: nowrap;">${data.bonus_word_points} pts</div>
                    <div style="font-size: 0.7rem; color: var(--muted-text); text-transform: uppercase; font-weight: 600; margin-top: 2px;">As Bonus Word</div>
                </div>
            </div>
        `;
    } catch (err) {
        card.innerHTML = `
            <div style="color: #f43f5e; padding: 10px; text-align: center;">
                <strong>Error:</strong> ${escapeHtml(err.message || 'Word not found')}
            </div>
        `;
    } finally {
        if (searchBtn) searchBtn.disabled = false;
        if (typeof window.updateWordChartScrollbars === 'function') {
            setTimeout(window.updateWordChartScrollbars, 50);
        }
    }
};

// Event listener initialization for Word Chart tool
document.addEventListener('DOMContentLoaded', () => {
    const wcInput = document.getElementById('wc-word-input');
    if (wcInput) {
        wcInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                window.lookupWordChartWord();
            }
        });
    }

    initGoodAtFriendsDropdown();

    const goodAtWordFilter = document.getElementById('good-at-word-filter');
    if (goodAtWordFilter) {
        goodAtWordFilter.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                window.loadWordsGoodAtTool(null, true);
            }
        });
    }
});

// ==========================================
// WORDS USER IS GOOD AT - FRIENDS DROPDOWN
// ==========================================
let goodAtFriendsCache = null;
let isFetchingGoodAtFriends = false;
const goodAtDropdownState = {
    matches: [],
    selectedIndex: -1,
    query: ''
};

function escapeHtmlTools(str) {
    if (!str) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}

async function fetchGoodAtFriendsList(force = false) {
    if (goodAtFriendsCache !== null && !force) return goodAtFriendsCache;
    if (isFetchingGoodAtFriends) return goodAtFriendsCache || [];
    isFetchingGoodAtFriends = true;
    try {
        const res = await fetch('/api/friends/list');
        if (res.ok) {
            const data = await res.json();
            goodAtFriendsCache = data.friends || [];
            return goodAtFriendsCache;
        } else if (res.status === 401) {
            goodAtFriendsCache = null;
            return null;
        }
    } catch (e) {
        console.warn('[tools] Failed to fetch friends list:', e);
    } finally {
        isFetchingGoodAtFriends = false;
    }
    return goodAtFriendsCache || [];
}

window.refreshGoodAtFriends = function(force = true) {
    if (force) goodAtFriendsCache = null;
    return fetchGoodAtFriendsList(force);
};

function filterGoodAtFriends(friends, query) {
    if (friends === null) return null; // Not logged in
    if (!Array.isArray(friends)) return [];
    if (!query) return friends;
    const qLower = query.toLowerCase();
    return friends.filter(f => {
        const uname = (f.username || '').toLowerCase();
        return uname.startsWith(qLower);
    });
}

window.hideGoodAtFriendsDropdown = function() {
    const dropdown = document.getElementById('good-at-friends-dropdown');
    if (dropdown) {
        dropdown.classList.add('hidden');
        dropdown.innerHTML = '';
    }
    goodAtDropdownState.matches = [];
    goodAtDropdownState.selectedIndex = -1;
    goodAtDropdownState.query = '';
};

function renderGoodAtFriendsDropdown(friends, query, selectedIdx = 0) {
    const dropdown = document.getElementById('good-at-friends-dropdown');
    if (!dropdown) return;

    if (friends === null) {
        dropdown.innerHTML = `
            <div class="friends-dropdown-empty">
                Please log in to view your friends list.
            </div>
        `;
        dropdown.classList.remove('hidden');
        goodAtDropdownState.matches = [];
        goodAtDropdownState.selectedIndex = -1;
        return;
    }

    if (friends.length === 0) {
        let emptyMessage = 'No friends found on your list.';
        if (query) {
            emptyMessage = `No friends starting with "<strong>${escapeHtmlTools(query)}</strong>"`;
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
        goodAtDropdownState.matches = [];
        goodAtDropdownState.selectedIndex = -1;
        return;
    }

    goodAtDropdownState.matches = friends;
    goodAtDropdownState.selectedIndex = Math.max(0, Math.min(selectedIdx, friends.length - 1));
    goodAtDropdownState.query = query;

    const itemsHtml = friends.map((friend, idx) => {
        const uname = friend.username || '';
        const qLen = query ? query.length : 0;
        let nameHtml;
        if (qLen > 0 && uname.toLowerCase().startsWith(query.toLowerCase())) {
            const matched = uname.slice(0, qLen);
            const rest = uname.slice(qLen);
            nameHtml = `<strong>${escapeHtmlTools(matched)}</strong>${escapeHtmlTools(rest)}`;
        } else {
            nameHtml = escapeHtmlTools(uname);
        }

        const initial = uname ? uname[0].toUpperCase() : '?';
        const avatarStyle = friend.avatar_url ? `style="background-image: url('${friend.avatar_url}');"` : '';
        const flagHtml = window.getFlagHtml ? window.getFlagHtml(friend.country_flag) : (friend.country_flag || '');
        const onlineDot = friend.is_online ? '<span class="friends-dropdown-online" title="Online"></span>' : '';

        return `
            <div class="friends-dropdown-item ${idx === goodAtDropdownState.selectedIndex ? 'active' : ''}" data-index="${idx}" role="option">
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

    const activeItem = dropdown.querySelector(`.friends-dropdown-item[data-index="${goodAtDropdownState.selectedIndex}"]`);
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

let goodAtJustSelected = false;

function selectGoodAtFriendItem(friend) {
    if (!friend || !friend.username) return;
    const input = document.getElementById('good-at-user-input');
    if (!input) return;

    goodAtJustSelected = true;
    input.value = friend.username;
    window.hideGoodAtFriendsDropdown();
    input.focus();

    window.loadWordsGoodAtTool(friend.username, true);
}

function updateGoodAtDropdownSelection(newIndex) {
    const dropdown = document.getElementById('good-at-friends-dropdown');
    if (!dropdown || dropdown.classList.contains('hidden') || goodAtDropdownState.matches.length === 0) return;

    const count = goodAtDropdownState.matches.length;
    if (newIndex < 0) newIndex = count - 1;
    if (newIndex >= count) newIndex = 0;

    goodAtDropdownState.selectedIndex = newIndex;

    const items = dropdown.querySelectorAll('.friends-dropdown-item');
    items.forEach((item, idx) => {
        if (idx === newIndex) {
            item.classList.add('active');
            const itemTop = item.offsetTop;
            const itemBottom = itemTop + item.offsetHeight;
            if (itemTop < dropdown.scrollTop) {
                dropdown.scrollTop = itemTop;
            } else if (itemBottom > dropdown.scrollTop + dropdown.clientHeight) {
                dropdown.scrollTop = itemBottom - dropdown.clientHeight;
            }
        } else {
            item.classList.remove('active');
        }
    });
}

function initGoodAtFriendsDropdown() {
    const input = document.getElementById('good-at-user-input');
    const dropdown = document.getElementById('good-at-friends-dropdown');
    if (!input || !dropdown) return;

    const showDropdownWithMatches = async (showAll = false) => {
        const friends = await fetchGoodAtFriendsList();
        const query = showAll ? '' : (input.value || '').trim();
        const matches = filterGoodAtFriends(friends, query);
        renderGoodAtFriendsDropdown(matches, query, 0);
    };

    // When clicking or focusing the textbox:
    input.addEventListener('focus', () => {
        if (goodAtJustSelected) {
            goodAtJustSelected = false;
            return;
        }
        input.select();
        showDropdownWithMatches(true);
    });
    input.addEventListener('click', () => {
        if (goodAtJustSelected) {
            goodAtJustSelected = false;
            return;
        }
        showDropdownWithMatches(true);
    });

    // When typing:
    input.addEventListener('input', () => {
        goodAtJustSelected = false;
        showDropdownWithMatches(false);
    });

    // Keyboard navigation:
    input.addEventListener('keydown', (e) => {
        if (dropdown.classList.contains('hidden')) {
            if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                e.preventDefault();
                showDropdownWithMatches(true);
            } else if (e.key === 'Enter') {
                e.preventDefault();
                window.loadWordsGoodAtTool(null, true);
            }
            return;
        }

        if (e.key === 'ArrowDown') {
            e.preventDefault();
            updateGoodAtDropdownSelection(goodAtDropdownState.selectedIndex + 1);
        } else if (e.key === 'ArrowUp') {
            e.preventDefault();
            updateGoodAtDropdownSelection(goodAtDropdownState.selectedIndex - 1);
        } else if (e.key === 'Enter') {
            e.preventDefault();
            if (goodAtDropdownState.matches && goodAtDropdownState.matches.length > 0 && goodAtDropdownState.selectedIndex >= 0) {
                const sel = goodAtDropdownState.matches[goodAtDropdownState.selectedIndex];
                if (sel) {
                    selectGoodAtFriendItem(sel);
                    return;
                }
            }
            window.hideGoodAtFriendsDropdown();
            window.loadWordsGoodAtTool(null, true);
        } else if (e.key === 'Escape') {
            e.preventDefault();
            window.hideGoodAtFriendsDropdown();
        } else if (e.key === 'Tab') {
            if (goodAtDropdownState.matches && goodAtDropdownState.matches.length > 0 && goodAtDropdownState.selectedIndex >= 0) {
                const sel = goodAtDropdownState.matches[goodAtDropdownState.selectedIndex];
                if (sel) {
                    e.preventDefault();
                    selectGoodAtFriendItem(sel);
                }
            } else {
                window.hideGoodAtFriendsDropdown();
            }
        }
    });

    // Touch and click handling:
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
            if (!isNaN(idx) && goodAtDropdownState.matches[idx]) {
                e.preventDefault();
                selectGoodAtFriendItem(goodAtDropdownState.matches[idx]);
            }
        }
    });

    dropdown.addEventListener('click', (e) => {
        const item = e.target.closest('.friends-dropdown-item');
        if (item) {
            const idx = parseInt(item.dataset.index, 10);
            if (!isNaN(idx) && goodAtDropdownState.matches[idx]) {
                selectGoodAtFriendItem(goodAtDropdownState.matches[idx]);
            }
        }
    });

    // Outside pointerdown handler:
    document.addEventListener('pointerdown', (e) => {
        if (!dropdown.classList.contains('hidden')) {
            if (!input.contains(e.target) && !dropdown.contains(e.target)) {
                window.hideGoodAtFriendsDropdown();
            }
        }
    });
}

// ==========================================
// WORDS USER IS GOOD AT TOOL
// ==========================================
window.goodAtCurrentPage = 1;
window.goodAtCurrentUsername = '';
window._goodAtFilterDebounce = null;

window.debounceGoodAtFilter = function() {
    if (window._goodAtFilterDebounce) clearTimeout(window._goodAtFilterDebounce);
    window._goodAtFilterDebounce = setTimeout(() => {
        window.loadWordsGoodAtTool(null, true);
    }, 250);
};

window.prevGoodAtPage = function() {
    if (window.goodAtCurrentPage > 1) {
        window.goodAtCurrentPage--;
        window.loadWordsGoodAtTool(null, false);
    }
};

window.nextGoodAtPage = function() {
    window.goodAtCurrentPage++;
    window.loadWordsGoodAtTool(null, false);
};

window.getGoodAtMaxDivisions = function(lengthVal) {
    if (!lengthVal || lengthVal === 'all') return 5;
    if (lengthVal === '16+' || lengthVal === '16_plus') return 5;
    const lenNum = parseInt(lengthVal, 10);
    if (isNaN(lenNum)) return 5;
    if (lenNum <= 4) return 1;
    if (lenNum === 5) return 2;
    if (lenNum === 6) return 3;
    return 5;
};

window.updateGoodAtDivisionOptions = function() {
    const lengthSelect = document.getElementById('good-at-length-select');
    const divisionSelect = document.getElementById('good-at-division-select');
    if (!divisionSelect) return;

    const lengthVal = lengthSelect ? lengthSelect.value : 'all';
    const maxDiv = window.getGoodAtMaxDivisions(lengthVal);
    const prevVal = divisionSelect.value || 'all';

    let html = '<option value="all">Division: All</option>';
    for (let d = 1; d <= maxDiv; d++) {
        html += `<option value="${d}">Division ${d}</option>`;
    }
    divisionSelect.innerHTML = html;

    if (prevVal !== 'all') {
        const prevNum = parseInt(prevVal, 10);
        if (!isNaN(prevNum) && prevNum >= 1 && prevNum <= maxDiv) {
            divisionSelect.value = String(prevNum);
        } else {
            divisionSelect.value = 'all';
        }
    } else {
        divisionSelect.value = 'all';
    }
};

window.onGoodAtLengthChange = function() {
    window.updateGoodAtDivisionOptions();
    window.loadWordsGoodAtTool(null, true);
};

window.loadWordsGoodAtTool = async function(targetUsername, resetPage) {
    const userInput = document.getElementById('good-at-user-input');
    const wordFilterInput = document.getElementById('good-at-word-filter');
    const lengthSelect = document.getElementById('good-at-length-select');
    const divisionSelect = document.getElementById('good-at-division-select');
    const wordlistSelect = document.getElementById('good-at-wordlist-select');
    const sortSelect = document.getElementById('good-at-sort-select');
    const tbody = document.getElementById('good-at-table-body');
    const searchBtn = document.getElementById('good-at-search-btn');
    const summaryBanner = document.getElementById('good-at-summary-banner');
    const pagination = document.getElementById('good-at-pagination');
    const pageInfo = document.getElementById('good-at-page-info');
    const prevBtn = document.getElementById('good-at-prev-btn');
    const nextBtn = document.getElementById('good-at-next-btn');

    if (resetPage) {
        window.goodAtCurrentPage = 1;
    }

    let username = '';
    if (targetUsername) {
        username = targetUsername.trim();
        if (userInput) userInput.value = username;
    } else if (userInput) {
        username = userInput.value.trim();
    }

    if (!username) {
        if (searchBtn) searchBtn.disabled = false;
        if (summaryBanner) summaryBanner.style.display = 'none';
        if (pagination) pagination.style.display = 'none';
        if (pageInfo) pageInfo.textContent = '';
        if (tbody) {
            tbody.innerHTML = `
                <tr>
                    <td colspan="5" style="padding: 40px 20px; text-align: center; color: var(--muted-text); font-size: 0.95rem;">
                        Enter a player's username above or select from your friends list to view the words they are good at.
                    </td>
                </tr>
            `;
        }
        return;
    }

    const wordFilter = wordFilterInput ? wordFilterInput.value.trim() : '';
    const lengthFilter = lengthSelect ? lengthSelect.value : 'all';
    const divisionFilter = divisionSelect ? divisionSelect.value : 'all';
    const wordlistFilter = wordlistSelect ? wordlistSelect.value : 'all';
    const sortBy = sortSelect ? sortSelect.value : 'count';
    const page = window.goodAtCurrentPage || 1;

    if (searchBtn) searchBtn.disabled = true;
    if (tbody) {
        tbody.innerHTML = `
            <tr>
                <td colspan="5" style="padding: 30px; text-align: center; color: var(--muted-text);">
                    <span class="reverse-dict-searching-spinner" style="display:inline-block; vertical-align:middle; margin-right:6px;"></span>
                    Loading words...
                </td>
            </tr>
        `;
    }

    try {
        const queryParams = new URLSearchParams({
            username: username,
            search: wordFilter,
            length: lengthFilter,
            division: divisionFilter,
            wordlist: wordlistFilter,
            sort: sortBy,
            all: '1'
        });

        const res = await fetch(`/api/tools/words-good-at?${queryParams.toString()}`);
        const data = await res.json();

        if (!res.ok || !data.success) {
            throw new Error(data.error || 'Failed to load words');
        }

        window.goodAtCurrentUsername = data.username;

        // Update Summary Banner
        if (summaryBanner) {
            summaryBanner.style.display = 'grid';
            const statUser = document.getElementById('good-at-stat-user');
            const statUnique = document.getElementById('good-at-stat-unique');
            const statFinds = document.getElementById('good-at-stat-finds');
            const statRarest = document.getElementById('good-at-stat-rarest');

            if (statUser) {
                const fHtml = (window.getFlagHtml && data.country_flag) ? window.getFlagHtml(data.country_flag) : (data.country_flag ? data.country_flag + ' ' : '');
                statUser.innerHTML = `${fHtml}${typeof escapeHtmlTools === 'function' ? escapeHtmlTools(data.username) : data.username}`;
            }
            if (statUnique) statUnique.textContent = (data.total_unique_words || 0).toLocaleString();
            if (statFinds) statFinds.textContent = (data.total_finds || 0).toLocaleString();
            if (statRarest) {
                const rDiv = data.rarest_division || 1;
                statRarest.innerHTML = `<span class="header-full">Division ${rDiv}</span><span class="header-compact">Div ${rDiv}</span>`;
            }
        }

        // Render Words Table
        const words = data.words || [];
        if (words.length === 0) {
            if (tbody) {
                tbody.innerHTML = `
                    <tr>
                        <td colspan="5" style="padding: 30px; text-align: center; color: var(--muted-text);">
                            No matching words found for ${escapeHtml(data.username)}${wordFilter ? ` matching "${escapeHtml(wordFilter)}"` : ''}.
                        </td>
                    </tr>
                `;
            }
            if (pagination) {
                pagination.style.display = 'none';
                pagination.classList.add('hidden-pagination');
            }
            if (pageInfo) pageInfo.textContent = '';
        } else {
            if (tbody) {
                tbody.innerHTML = words.map((w) => {
                    const safeWord = escapeHtml(w.word);
                    const safeJsWord = safeWord.replace(/'/g, "\\'");
                    
                    const ptFull = `${w.points} pt${w.points !== 1 ? 's' : ''}`;
                    let divBadge = '';
                    if (w.division >= 4) {
                        divBadge = `<span class="good-at-div-badge div-high">Division ${w.division} (${ptFull})</span>`;
                    } else if (w.division >= 2) {
                        divBadge = `<span class="good-at-div-badge div-mid">Division ${w.division} (${ptFull})</span>`;
                    } else {
                        divBadge = `<span class="good-at-div-badge div-low">Division 1 (${ptFull})</span>`;
                    }

                    // Relative date
                    let dateStr = '-';
                    if (w.last_found_at) {
                        try {
                            const d = new Date(w.last_found_at);
                            dateStr = d.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
                        } catch (e) {
                            dateStr = String(w.last_found_at).slice(0, 10);
                        }
                    }

                    return `
                        <tr style="border-bottom: 1px solid rgba(var(--text-primary-rgb), 0.06); transition: background 0.1s ease;">
                            <td class="good-at-cell-word" style="padding: 10px 14px; font-weight: 700;">
                                <span class="reverse-dict-word-text" onclick="window.showWordDefinitionPopup('${safeJsWord}', event)" title="Click to view definition" style="cursor: pointer; color: var(--accent-color, #38bdf8); text-decoration: underline; text-underline-offset: 3px; font-size: 0.98rem; letter-spacing: 0.03em;">
                                    ${safeWord}
                                </span>
                            </td>
                            <td class="good-at-cell-len" style="padding: 10px 14px; text-align: center; color: var(--muted-text); font-weight: 600;">
                                ${w.length}L
                            </td>
                            <td class="good-at-cell-finds" style="padding: 10px 14px; text-align: center; font-weight: 800; color: #10b981;">
                                ${w.find_count.toLocaleString()}
                            </td>
                            <td class="good-at-cell-div" style="padding: 10px 14px; text-align: center;">
                                ${divBadge}
                            </td>
                            <td class="good-at-cell-date" style="padding: 10px 14px; text-align: right; color: var(--muted-text); font-size: 0.8rem;">
                                ${dateStr}
                            </td>
                        </tr>
                    `;
                }).join('');
            }
            if (typeof initCustomScrollbarForElement === 'function') {
                initCustomScrollbarForElement('good-at-results-wrapper', 'good-at-scrollbar-track', 'good-at-scrollbar-thumb');
                requestAnimationFrame(() => {
                    initCustomScrollbarForElement('good-at-results-wrapper', 'good-at-scrollbar-track', 'good-at-scrollbar-thumb');
                });
            }
        }
    } catch (err) {
        if (tbody) {
            tbody.innerHTML = `
                <tr>
                    <td colspan="5" style="padding: 30px; text-align: center; color: #f43f5e;">
                        <strong>Notice:</strong> ${escapeHtml(err.message || 'Error loading player word data')}
                    </td>
                </tr>
            `;
        }
        if (pagination) {
            pagination.style.display = 'none';
            pagination.classList.add('hidden-pagination');
        }
        if (pageInfo) pageInfo.textContent = '';
        if (summaryBanner) summaryBanner.style.display = 'none';
    } finally {
        if (searchBtn) searchBtn.disabled = false;
    }
};

